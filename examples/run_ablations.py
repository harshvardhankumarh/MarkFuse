"""Controlled ablation studies for the Markdown Fused Kernel Framework.

Measures:
  1. Workspace memory pooling: NoReuseMemoryPlanner vs first_fit vs exact_shape_first
     (buffer count, peak footprint bytes, and execution latency).
  2. Ping-pong DMA double buffering: double_buffer=False vs double_buffer=True
     on memory-streaming SIMD reductions and elementwise kernels.
  3. Hardware matmul unit dispatch: --mode simd (pure MLIR SIMD loops) vs --mode auto
     (amx_matrix_engine BLAS/AMX + barrier-synchronized vectorized SIMD epilogues).
  4. Operator fusion: Fused Multi-Stage Block vs PyTorch Eager (Llama-layer forward).
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import time
import torch

from fused_kernel.arch import load_arch_spec
from fused_kernel.compiler import FusedKernelCompiler
from fused_kernel.ir import build_fused_ir
from fused_kernel.md_parser import parse_markdown_file
from fused_kernel.planners import GreedyPoolMemoryPlanner, NoReuseMemoryPlanner
from fused_kernel.scheduler import plan_schedule

ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = ROOT / "kernels"


def bench_us(fn, warmup: int = 8, iters: int = 30) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        times: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e6)
    times.sort()
    return times[len(times) // 2]


def _pool_footprint_bytes(ir, schedule, dim_map: dict[str, int], elem_bytes: int = 4) -> int:
    total = 0
    for wp in schedule.workspace_pools:
        max_elems = 0
        for sd in wp.shape_dims:
            elems = 1
            for d in sd:
                if d.endswith("/2"):
                    elems *= dim_map[d[:-2]] // 2
                else:
                    elems *= dim_map.get(d, 1)
            max_elems = max(max_elems, elems)
        total += max_elems * elem_bytes
    return total


def ablation_1_workspace_pooling(arch, out_base: Path) -> None:
    print("=" * 92)
    print("ABLATION 1: Workspace Memory Planning (NoReuse vs first_fit vs exact_shape_first)")
    print("=" * 92)

    gemma_mod = parse_markdown_file(KERNELS_DIR / "gemma4_decode_kernel.md")
    llama_mod = parse_markdown_file(KERNELS_DIR / "llama_fused.md")

    targets = [
        (gemma_mod, "gemma4_prefill_kv_block", {"M": 128, "H": 1536, "D": 256, "F": 6144}),
        (gemma_mod, "gemma4_decode_step", {"M": 1, "S": 256, "H": 1536, "D": 256, "F": 6144}),
        (llama_mod, "llama_qkv_block", {"M": 128, "H": 2048, "HQ": 2048, "HKV": 256}),
        (llama_mod, "llama_head_prefill_attn", {"M": 128, "D": 128}),
        (llama_mod, "llama_head_decode_attn", {"M": 1, "S": 256, "D": 128}),
        (llama_mod, "llama_o_ffn_block", {"M": 128, "H": 2048, "HQ": 2048, "F": 8192}),
    ]

    planners = [
        ("NoReuse", NoReuseMemoryPlanner()),
        ("first_fit", GreedyPoolMemoryPlanner(pool_strategy="first_fit", consumer_first=False)),
        ("exact_shape_first", GreedyPoolMemoryPlanner(pool_strategy="exact_shape_first", consumer_first=True)),
    ]

    hdr = (
        f"{'Kernel':<26} | {'Interms':>7} | "
        f"{'Pools (NR/FF/EX)':>17} | {'SP/DDR':>7} | "
        f"{'NoReuse MB':>10} {'FirstFit MB':>11} {'Exact MB':>9} | {'Saved (Exact)':>13} | {'DDR Avoided':>11}"
    )
    print(hdr)
    print("-" * len(hdr))

    for mod, kname, dim_map in targets:
        ir = build_fused_ir(mod.kernels[kname], mod.custom_ops)
        counts: list[int] = []
        mbs: list[float] = []
        dfs_sched = None
        for _, planner in planners:
            sched = plan_schedule(ir, arch, memory_planner=planner)
            counts.append(len(sched.workspace_pools))
            mbs.append(_pool_footprint_bytes(ir, sched, dim_map) / (1024 * 1024))
            dfs_sched = sched
        saved_pct = (1.0 - mbs[2] / max(mbs[0], 1e-12)) * 100.0 if mbs[0] > 0 else 0.0
        sp_c = dfs_sched.scratchpad_pool_count if dfs_sched else 0
        ddr_c = dfs_sched.ddr_pool_count if dfs_sched else 0
        ddr_kb = (dfs_sched.ddr_bytes_avoided / 1024.0) if dfs_sched else 0.0
        print(
            f"{kname:<26} | {ir_interm_count(planners[0][1], ir):>7} | "
            f"{counts[0]:>4}/{counts[1]:>4}/{counts[2]:>4}    | {sp_c:>3}/{ddr_c:<3} | "
            f"{mbs[0]:>10.2f} {mbs[1]:>11.2f} {mbs[2]:>9.2f} | {saved_pct:>12.1f}% | {ddr_kb:>8.1f} KB"
        )

    # Runtime latency comparison: NoReuse vs ExactShapeFirst on Gemma-4 prefill & Llama O+FFN
    print("\nRuntime Impact of Workspace Pooling (ExactShapeFirst vs NoReuse, Apple M4):")
    M, H, D, F_dim = 64, 1024, 128, 4096
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(M, H, generator=rng)
    attn_ctx = torch.randn(M, H, generator=rng)
    in_nw = torch.ones(H)
    wq = torch.randn(H, D, generator=rng) * 0.02
    wk = torch.randn(H, D, generator=rng) * 0.02
    wv = torch.randn(H, D, generator=rng) * 0.02
    qnw = torch.ones(D)
    knw = torch.ones(D)
    cos_t = torch.randn(M, D // 2, generator=rng)
    sin_t = torch.randn(M, D // 2, generator=rng)
    wo = torch.randn(D, H, generator=rng) * 0.02
    wo_ffn = torch.randn(H, H, generator=rng) * 0.02
    panw = torch.ones(H)
    pfnw = torch.ones(H)
    wg = torch.randn(H, F_dim, generator=rng) * 0.02
    wu = torch.randn(H, F_dim, generator=rng) * 0.02
    wd = torch.randn(F_dim, H, generator=rng) * 0.02
    pfonw = torch.ones(H)

    for label, md_name, kname, args in [
        (
            "gemma4_prefill_kv_block",
            "gemma4_decode_kernel.md",
            "gemma4_prefill_kv_block",
            (x, in_nw, wq, wk, wv, qnw, knw, cos_t, sin_t, wo, panw, pfnw, wg, wu, wd, pfonw),
        ),
        (
            "llama_o_ffn_block",
            "llama_fused.md",
            "llama_o_ffn_block",
            (attn_ctx, x, wo_ffn, panw, wg, wu, wd),
        ),
    ]:
        t_nr_us = 0.0
        t_ex_us = 0.0
        for mode_lbl, pl in [("noreuse", NoReuseMemoryPlanner()), ("exact", GreedyPoolMemoryPlanner("exact_shape_first"))]:
            comp = FusedKernelCompiler(arch, memory_planner=pl)
            ck = [
                c
                for c in comp.compile_markdown(KERNELS_DIR / md_name, out_base / f"pool_{mode_lbl}_{label}")
                if c.name == kname
            ][0]
            fn = ck.load_python_callable()
            t = bench_us(lambda f=fn: f(*args), warmup=5, iters=20)
            if mode_lbl == "noreuse":
                t_nr_us = t
            else:
                t_ex_us = t
        print(
            f"  {label:<25}: NoReuse={t_nr_us / 1000.0:6.2f} ms | ExactPool={t_ex_us / 1000.0:6.2f} ms | Speedup={t_nr_us / t_ex_us:5.2f}x"
        )


def ir_interm_count(planner: MemoryPlanner, ir) -> int:
    _pools, t2p, unpooled = planner.assign_workspace_pools(ir, "no_reuse")
    del _pools, t2p
    return unpooled


def ablation_2_double_buffering(arch, out_base: Path) -> None:
    print("\n" + "=" * 92)
    print("ABLATION 2: Ping-Pong DMA Double Buffering (double_buffer=False vs double_buffer=True)")
    print("=" * 92)

    no_db_levels = tuple(replace(lvl, double_buffer=False) for lvl in arch.memory_hierarchy)
    arch_nodma = replace(arch, memory_hierarchy=no_db_levels)

    comp_db = FusedKernelCompiler(arch)
    comp_nodb = FusedKernelCompiler(arch_nodma)

    M, H, F2 = 512, 2048, 8192
    x = torch.randn(M, H)
    w = torch.ones(H)
    gate = torch.randn(M * F2)
    up = torch.randn(M * F2)

    cases = [
        ("fused_rmsnorm.md", "fused_rmsnorm", (x, w), f"M={M}, N={H}"),
        ("fused_softmax.md", "fused_softmax", (x,), f"M={M}, N={H}"),
        ("vllm_custom_ops.md", "vllm_rms_norm", (x, w), f"M={M}, N={H}"),
        ("vllm_custom_ops.md", "vllm_silu_and_mul", (gate, up), f"elems={M*F2}"),
    ]

    hdr = f"{'Kernel':<22} {'Shape':<16} | {'DMA Off (us)':>12} {'DMA On (us)':>12} | {'Gain':>8} {'MaxErr':>9}"
    print(hdr)
    print("-" * len(hdr))
    for md_file, kname, args, shape_s in cases:
        ck_off = [c for c in comp_nodb.compile_markdown(KERNELS_DIR / md_file, out_base / f"nodb_{kname}") if c.name == kname][0]
        ck_on = [c for c in comp_db.compile_markdown(KERNELS_DIR / md_file, out_base / f"db_{kname}") if c.name == kname][0]
        assert not ck_off.schedule.double_buffered
        assert ck_on.schedule.double_buffered
        fn_off = ck_off.load_python_callable()
        fn_on = ck_on.load_python_callable()
        err = float((fn_off(*args) - fn_on(*args)).abs().max())
        t_off = bench_us(lambda f=fn_off: f(*args), warmup=10, iters=40)
        t_on = bench_us(lambda f=fn_on: f(*args), warmup=10, iters=40)
        print(f"{kname:<22} {shape_s:<16} | {t_off:>12.1f} {t_on:>12.1f} | {t_off / t_on:>7.2f}x {err:>9.2e}")


def ablation_3_matmul_dispatch(arch, out_base: Path) -> None:
    print("\n" + "=" * 92)
    print("ABLATION 3: Hardware Dispatch Mode (--mode simd vs --mode auto [amx_matrix_engine])")
    print("=" * 92)

    comp = FusedKernelCompiler(arch)
    gemma_mods = {}
    llama_mods = {}
    for mode in ("simd", "auto"):
        gemma_mods[mode] = {
            c.name: c for c in comp.compile_markdown(KERNELS_DIR / "gemma4_decode_kernel.md", out_base / f"disp_{mode}_gemma", mode=mode)
        }
        llama_mods[mode] = {
            c.name: c for c in comp.compile_markdown(KERNELS_DIR / "llama_fused.md", out_base / f"disp_{mode}_llama", mode=mode)
        }

    rng = torch.Generator().manual_seed(42)
    M, P, S, H, D, F_dim = 64, 64, 128, 1024, 128, 4096
    V = 8192

    x_p = torch.randn(P, H, generator=rng)
    x_1 = torch.randn(1, H, generator=rng)
    in_nw = torch.ones(H)
    wq = torch.randn(H, H, generator=rng) * 0.02
    wk_gqa = torch.randn(H, 256, generator=rng) * 0.02
    wv_gqa = torch.randn(H, 256, generator=rng) * 0.02
    wq_d = torch.randn(H, D, generator=rng) * 0.02
    wk_d = torch.randn(H, D, generator=rng) * 0.02
    wv_d = torch.randn(H, D, generator=rng) * 0.02
    qnw = torch.ones(D)
    knw = torch.ones(D)
    cos_p = torch.randn(P, D // 2, generator=rng)
    sin_p = torch.randn(P, D // 2, generator=rng)
    cos_1 = torch.randn(1, D // 2, generator=rng)
    sin_1 = torch.randn(1, D // 2, generator=rng)
    k_cache = torch.randn(S, D, generator=rng)
    v_cache = torch.randn(S, D, generator=rng)
    wo_d = torch.randn(D, H, generator=rng) * 0.02
    wo_h = torch.randn(H, H, generator=rng) * 0.02
    panw = torch.ones(H)
    pfnw = torch.ones(H)
    wg = torch.randn(H, F_dim, generator=rng) * 0.02
    wu = torch.randn(H, F_dim, generator=rng) * 0.02
    wd = torch.randn(F_dim, H, generator=rng) * 0.02
    pfonw = torch.ones(H)
    lm_w = torch.randn(H, V, generator=rng) * 0.02

    benchmarks = [
        (
            "llama_qkv_block",
            f"M={P}, H={H}",
            llama_mods,
            (x_p, in_nw, wq, wk_gqa, wv_gqa),
        ),
        (
            "llama_o_ffn_block",
            f"M={P}, H={H}, F={F_dim}",
            llama_mods,
            (x_p, x_p, wo_h, panw, wg, wu, wd),
        ),
        (
            "gemma4_prefill_kv_block",
            f"P={P}, H={H}, F={F_dim}",
            gemma_mods,
            (x_p, in_nw, wq_d, wk_d, wv_d, qnw, knw, cos_p, sin_p, wo_d, panw, pfnw, wg, wu, wd, pfonw),
        ),
        (
            "gemma4_decode_step",
            f"S={S}, H={H}, F={F_dim}",
            gemma_mods,
            (x_1, in_nw, wq_d, wk_d, wv_d, qnw, knw, cos_1, sin_1, k_cache, v_cache, wo_d, panw, pfnw, wg, wu, wd, pfonw),
        ),
        (
            "llama_lm_head",
            f"M=1, H={H}, V={V}",
            llama_mods,
            (x_1, in_nw, lm_w),
        ),
    ]

    hdr = f"{'Kernel':<26} {'Config':<22} | {'SIMD (ms)':>10} {'AMX Auto (ms)':>13} | {'Speedup':>9} {'MaxErr':>9}"
    print(hdr)
    print("-" * len(hdr))
    for kname, cfg_s, mod_dict, args in benchmarks:
        fn_simd = mod_dict["simd"][kname].load_python_callable()
        fn_auto = mod_dict["auto"][kname].load_python_callable()
        out_s = fn_simd(*args)
        out_a = fn_auto(*args)
        if isinstance(out_s, tuple):
            err = max(float((a - b).abs().max()) for a, b in zip(out_s, out_a))
        else:
            err = float((out_s - out_a).abs().max())
        t_s = bench_us(lambda f=fn_simd: f(*args), warmup=2, iters=8) / 1000.0
        t_a = bench_us(lambda f=fn_auto: f(*args), warmup=5, iters=20) / 1000.0
        print(f"{kname:<26} {cfg_s:<22} | {t_s:>10.2f} {t_a:>13.3f} | {t_s / t_a:>8.2f}x {err:>9.2e}")


def ablation_4_block_fusion_vs_pytorch(arch, out_base: Path) -> None:
    print("\n" + "=" * 92)
    print("ABLATION 4: Multi-Stage Operator Fusion (Fused MD vs PyTorch Eager CPU)")
    print("=" * 92)

    comp = FusedKernelCompiler(arch)
    llama = {c.name: c.load_python_callable() for c in comp.compile_markdown(KERNELS_DIR / "llama_fused.md", out_base / "fusion_llama")}

    M, H, F_dim = 128, 2048, 5632
    rng = torch.Generator().manual_seed(11)
    x = torch.randn(M, H, generator=rng)
    in_nw = torch.ones(H)
    panw = torch.ones(H)
    wq = torch.randn(H, H, generator=rng) * 0.02
    wk = torch.randn(H, 256, generator=rng) * 0.02
    wv = torch.randn(H, 256, generator=rng) * 0.02
    wo = torch.randn(H, H, generator=rng) * 0.02
    wg = torch.randn(H, F_dim, generator=rng) * 0.02
    wu = torch.randn(H, F_dim, generator=rng) * 0.02
    wd = torch.randn(F_dim, H, generator=rng) * 0.02
    attn_ctx = torch.randn(M, H, generator=rng)

    def eager_qkv():
        hn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * in_nw
        return hn @ wq, hn @ wk, hn @ wv

    def eager_o_ffn():
        h_mid = (attn_ctx @ wo) + x
        h_norm = h_mid * torch.rsqrt(h_mid.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * panw
        sw = torch.nn.functional.silu(h_norm @ wg) * (h_norm @ wu)
        return (sw @ wd) + h_mid

    def fused_qkv():
        return llama["llama_qkv_block"](x, in_nw, wq, wk, wv, eps=1e-5)

    def fused_o_ffn():
        return llama["llama_o_ffn_block"](attn_ctx, x, wo, panw, wg, wu, wd, eps=1e-5)

    hdr = f"{'Block Stage':<24} {'Shape':<20} | {'Eager (ms)':>10} {'Fused MD (ms)':>13} | {'Speedup':>9} {'MaxErr':>9}"
    print(hdr)
    print("-" * len(hdr))
    for lbl, shp, fe, ff in [
        ("llama_qkv_block", f"M={M}, H={H}", eager_qkv, fused_qkv),
        ("llama_o_ffn_block", f"M={M}, H={H}, F={F_dim}", eager_o_ffn, fused_o_ffn),
    ]:
        re = fe()
        rf = ff()
        if isinstance(re, tuple):
            err = max(float((a - b).abs().max()) for a, b in zip(re, rf))
        else:
            err = float((re - rf).abs().max())
        te = bench_us(fe, warmup=5, iters=20) / 1000.0
        tf = bench_us(ff, warmup=5, iters=20) / 1000.0
        print(f"{lbl:<24} {shp:<20} | {te:>10.2f} {tf:>13.2f} | {te / tf:>8.2f}x {err:>9.2e}")


def main() -> None:
    arch = load_arch_spec(ROOT / "configs" / "apple_m4_neon.json")
    out_base = ROOT / "build" / "ablations"
    out_base.mkdir(parents=True, exist_ok=True)
    ablation_1_workspace_pooling(arch, out_base)
    ablation_2_double_buffering(arch, out_base)
    ablation_3_matmul_dispatch(arch, out_base)
    ablation_4_block_fusion_vs_pytorch(arch, out_base)


if __name__ == "__main__":
    main()
