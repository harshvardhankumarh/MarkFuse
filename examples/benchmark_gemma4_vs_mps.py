"""Benchmark Single Fused Gemma 4 Kernels vs PyTorch Metal (MPS) across prompt sizes & decode lengths."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F

from fused_kernel.compiler import FusedKernelCompiler

ROOT = Path(__file__).resolve().parents[1]


def build_rope_cache(max_seq_len: int, head_dim: int, theta: float = 1_000_000.0, rot_frac: float = 0.25):
    half = head_dim // 2
    rot_dims = max(1, int(half * rot_frac))
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dims, dtype=torch.float32) / rot_dims))
    if rot_dims < half:
        inv_freq = torch.cat([inv_freq, torch.zeros(half - rot_dims, dtype=torch.float32)])
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs).contiguous(), torch.sin(freqs).contiguous()


def rmsnorm_gemma(val: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return val * torch.rsqrt(val.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w)


def apply_rope(val: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    half = val.shape[-1] // 2
    v0, v1 = val[:, :half], val[:, half:]
    return torch.cat([v0 * cos_t - v1 * sin_t, v1 * cos_t + v0 * sin_t], dim=-1)


@torch.no_grad()
def pytorch_block_step(
    x: torch.Tensor,
    weights: dict[str, torch.Tensor],
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    k_cache_slice: torch.Tensor | None,
    v_cache_slice: torch.Tensor | None,
    k_write_slot: torch.Tensor,
    v_write_slot: torch.Tensor,
    eps: float,
    inv_sqrt_d: float,
    attn_cap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h_norm = rmsnorm_gemma(x, weights["in_norm_w"], eps)
    q = h_norm @ weights["wq"]
    k = h_norm @ weights["wk"]
    v = h_norm @ weights["wv"]
    q_rot = apply_rope(rmsnorm_gemma(q, weights["q_norm_w"], eps), cos_t, sin_t)
    k_rot = apply_rope(rmsnorm_gemma(k, weights["k_norm_w"], eps), cos_t, sin_t)

    k_write_slot.copy_(k_rot)
    v_write_slot.copy_(v)
    if k_cache_slice is not None and v_cache_slice is not None:
        k_all = k_cache_slice
        v_all = v_cache_slice
    else:
        k_all = k_rot
        v_all = v

    scores = (q_rot @ k_all.t()) * inv_sqrt_d
    attn_probs = torch.softmax(attn_cap * torch.tanh(scores / attn_cap), dim=-1)
    attn_ctx = attn_probs @ v_all
    attn_proj = attn_ctx @ weights["wo"]
    h_mid = rmsnorm_gemma(attn_proj, weights["post_attn_norm_w"], eps) + x
    h_ffn_in = rmsnorm_gemma(h_mid, weights["pre_ffn_norm_w"], eps)
    geglu_h = F.gelu(h_ffn_in @ weights["w_gate"], approximate="tanh") * (h_ffn_in @ weights["w_up"])
    out = rmsnorm_gemma(geglu_h @ weights["w_down"], weights["post_ffn_norm_w"], eps) + h_mid
    return out, k_rot, v


def run_fused_sequence(
    prefill_fn,
    decode_fn,
    x_prompt: torch.Tensor,
    step_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    weights_list: list[torch.Tensor],
    cos_prompt: torch.Tensor,
    sin_prompt: torch.Tensor,
    head_dim: int,
    eps: float,
    inv_sqrt_d: float,
    attn_cap: float,
) -> tuple[float, float, torch.Tensor]:
    prompt_len = x_prompt.shape[0]
    gen_len = len(step_inputs)
    max_seq = prompt_len + gen_len
    hidden = x_prompt.shape[1]

    k_buf = torch.empty((max_seq, head_dim), dtype=torch.float32)
    v_buf = torch.empty((max_seq, head_dim), dtype=torch.float32)
    prefill_out = torch.empty((prompt_len, hidden), dtype=torch.float32)
    step_out = torch.empty((1, hidden), dtype=torch.float32)

    (
        in_norm_w, wq, wk, wv, q_norm_w, k_norm_w,
        wo, post_attn_norm_w, pre_ffn_norm_w, w_gate, w_up, w_down, post_ffn_norm_w,
    ) = weights_list

    t0 = time.perf_counter()
    prefill_fn(
        x_prompt, in_norm_w, wq, wk, wv, q_norm_w, k_norm_w, cos_prompt, sin_prompt,
        wo, post_attn_norm_w, pre_ffn_norm_w, w_gate, w_up, w_down, post_ffn_norm_w,
        out=prefill_out,
        k_rot=k_buf[:prompt_len],
        v=v_buf[:prompt_len],
        eps=eps, inv_sqrt_d=inv_sqrt_d, attn_cap=attn_cap,
    )
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for step_idx, (x_s, c_s, s_s) in enumerate(step_inputs):
        pos = prompt_len + step_idx
        decode_fn(
            x_s, in_norm_w, wq, wk, wv, q_norm_w, k_norm_w, c_s, s_s,
            k_buf[:pos], v_buf[:pos],
            wo, post_attn_norm_w, pre_ffn_norm_w, w_gate, w_up, w_down, post_ffn_norm_w,
            out=step_out,
            k_rot=k_buf[pos:pos + 1],
            v=v_buf[pos:pos + 1],
            eps=eps, inv_sqrt_d=inv_sqrt_d, attn_cap=attn_cap,
        )
    decode_ms = (time.perf_counter() - t1) * 1000.0
    return prefill_ms, decode_ms, step_out.clone()


@torch.no_grad()
def run_mps_sequence(
    x_prompt: torch.Tensor,
    step_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    weights: dict[str, torch.Tensor],
    cos_prompt: torch.Tensor,
    sin_prompt: torch.Tensor,
    head_dim: int,
    eps: float,
    inv_sqrt_d: float,
    attn_cap: float,
) -> tuple[float, float, torch.Tensor]:
    prompt_len = x_prompt.shape[0]
    gen_len = len(step_inputs)
    max_seq = prompt_len + gen_len

    k_buf = torch.empty((max_seq, head_dim), device="mps", dtype=torch.float32)
    v_buf = torch.empty((max_seq, head_dim), device="mps", dtype=torch.float32)

    torch.mps.synchronize()
    t0 = time.perf_counter()
    _out_p, _, _ = pytorch_block_step(
        x_prompt, weights, cos_prompt, sin_prompt,
        k_buf[:prompt_len], v_buf[:prompt_len],
        k_buf[:prompt_len], v_buf[:prompt_len],
        eps, inv_sqrt_d, attn_cap,
    )
    torch.mps.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    out_s = _out_p[-1:]
    for step_idx, (x_s, c_s, s_s) in enumerate(step_inputs):
        pos = prompt_len + step_idx
        out_s, _, _ = pytorch_block_step(
            x_s, weights, c_s, s_s,
            k_buf[:pos + 1], v_buf[:pos + 1],
            k_buf[pos:pos + 1], v_buf[pos:pos + 1],
            eps, inv_sqrt_d, attn_cap,
        )
    torch.mps.synchronize()
    decode_ms = (time.perf_counter() - t1) * 1000.0
    return prefill_ms, decode_ms, out_s.cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark single fused Gemma 4 decode kernel vs PyTorch Metal (MPS).")
    parser.add_argument("--prompts", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--gen-lens", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--head-dim", type=int, default=256)
    parser.add_argument("--ffn-dim", type=int, default=6144)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "PyTorch MPS backend is unavailable in this environment (torch.backends.mps.is_available() == False)."
        )

    out_dir = ROOT / "build" / "gemma4_bench"
    compiler = FusedKernelCompiler.from_arch_file(ROOT / "configs" / "apple_m4_neon.json")
    t_comp = time.perf_counter()
    compiled = compiler.compile_markdown(
        ROOT / "kernels" / "gemma4_decode_kernel.md",
        out_dir,
        reference_elements=16384,
    )
    compile_ms = (time.perf_counter() - t_comp) * 1000.0
    by_name = {ck.name: ck for ck in compiled}
    prefill_ck = by_name["gemma4_prefill_kv_block"]
    decode_ck = by_name["gemma4_decode_step"]
    prefill_fn = prefill_ck.load_python_callable()
    decode_fn = decode_ck.load_python_callable()

    print(f"Compiled 2 single fused Gemma4 kernels in {compile_ms:.1f} ms")
    print(f"  prefill : {prefill_ck.wrappers.dylib_path.name} "
          f"({len(prefill_ck.ir.stages)} stages -> {prefill_ck.schedule.pooled_workspace_count} reused pools from {prefill_ck.schedule.unpooled_workspace_count} tensors)")
    print(f"  decode  : {decode_ck.wrappers.dylib_path.name} "
          f"({len(decode_ck.ir.stages)} stages -> {decode_ck.schedule.pooled_workspace_count} reused pools from {decode_ck.schedule.unpooled_workspace_count} tensors)")
    weight_bytes = (4 * args.hidden * args.head_dim + 3 * args.hidden * args.ffn_dim + 4 * args.hidden + 2 * args.head_dim) * 4
    print(f"Shapes    : hidden={args.hidden}, head_dim={args.head_dim}, ffn_dim={args.ffn_dim} "
          f"(~{weight_bytes / (1024 * 1024):.1f} MB FP32 weights/block), warmup={args.warmup}, trials={args.trials}")

    torch.manual_seed(42)
    h, d, f = args.hidden, args.head_dim, args.ffn_dim
    max_total = max(args.prompts) + max(args.gen_lens) + 4
    eps = 1e-6
    inv_sqrt_d = 1.0 / math.sqrt(d)
    attn_cap = 50.0

    weights_cpu = {
        "in_norm_w": torch.randn(h, dtype=torch.float32) * 0.1,
        "wq": torch.randn(h, d, dtype=torch.float32) * 0.08,
        "wk": torch.randn(h, d, dtype=torch.float32) * 0.08,
        "wv": torch.randn(h, d, dtype=torch.float32) * 0.08,
        "q_norm_w": torch.randn(d, dtype=torch.float32) * 0.1,
        "k_norm_w": torch.randn(d, dtype=torch.float32) * 0.1,
        "wo": torch.randn(d, h, dtype=torch.float32) * 0.08,
        "post_attn_norm_w": torch.randn(h, dtype=torch.float32) * 0.1,
        "pre_ffn_norm_w": torch.randn(h, dtype=torch.float32) * 0.1,
        "w_gate": torch.randn(h, f, dtype=torch.float32) * 0.08,
        "w_up": torch.randn(h, f, dtype=torch.float32) * 0.08,
        "w_down": torch.randn(f, h, dtype=torch.float32) * 0.08,
        "post_ffn_norm_w": torch.randn(h, dtype=torch.float32) * 0.1,
    }
    weights_list_cpu = [
        weights_cpu["in_norm_w"], weights_cpu["wq"], weights_cpu["wk"], weights_cpu["wv"],
        weights_cpu["q_norm_w"], weights_cpu["k_norm_w"], weights_cpu["wo"],
        weights_cpu["post_attn_norm_w"], weights_cpu["pre_ffn_norm_w"],
        weights_cpu["w_gate"], weights_cpu["w_up"], weights_cpu["w_down"], weights_cpu["post_ffn_norm_w"],
    ]
    weights_mps = {k: v.to("mps") for k, v in weights_cpu.items()}
    cos_all, sin_all = build_rope_cache(max_total, d)
    x_all_cpu = torch.randn(max_total, h, dtype=torch.float32) * 0.25

    header = (
        f"{'Prompt':>6} {'Gen':>5} | {'Fused Prefill':>13} {'MPS Prefill':>11} | "
        f"{'Fused Dec ms/tok':>16} {'MPS Dec ms/tok':>14} | "
        f"{'Fused tok/s':>11} {'MPS tok/s':>9} | {'Dec Speedup':>11} {'Total Fused':>11} {'Total MPS':>10} {'MaxErr':>8}"
    )
    print("\n" + header)
    print("-" * len(header))

    for prompt_len in args.prompts:
        for gen_len in args.gen_lens:
            x_prompt_cpu = x_all_cpu[:prompt_len].contiguous()
            cos_p_cpu = cos_all[:prompt_len].contiguous()
            sin_p_cpu = sin_all[:prompt_len].contiguous()
            steps_cpu = [
                (
                    x_all_cpu[prompt_len + s:prompt_len + s + 1].contiguous(),
                    cos_all[prompt_len + s:prompt_len + s + 1].contiguous(),
                    sin_all[prompt_len + s:prompt_len + s + 1].contiguous(),
                )
                for s in range(gen_len)
            ]

            x_prompt_mps = x_prompt_cpu.to("mps")
            cos_p_mps = cos_p_cpu.to("mps")
            sin_p_mps = sin_p_cpu.to("mps")
            steps_mps = [(xs.to("mps"), cs.to("mps"), ss.to("mps")) for xs, cs, ss in steps_cpu]

            for _ in range(args.warmup):
                run_fused_sequence(
                    prefill_fn, decode_fn, x_prompt_cpu, steps_cpu, weights_list_cpu,
                    cos_p_cpu, sin_p_cpu, d, eps, inv_sqrt_d, attn_cap,
                )
                run_mps_sequence(
                    x_prompt_mps, steps_mps, weights_mps,
                    cos_p_mps, sin_p_mps, d, eps, inv_sqrt_d, attn_cap,
                )

            f_prefill_list, f_decode_list = [], []
            m_prefill_list, m_decode_list = [], []
            f_last = m_last = None
            for _ in range(args.trials):
                fp, fd, f_last = run_fused_sequence(
                    prefill_fn, decode_fn, x_prompt_cpu, steps_cpu, weights_list_cpu,
                    cos_p_cpu, sin_p_cpu, d, eps, inv_sqrt_d, attn_cap,
                )
                mp, md, m_last = run_mps_sequence(
                    x_prompt_mps, steps_mps, weights_mps,
                    cos_p_mps, sin_p_mps, d, eps, inv_sqrt_d, attn_cap,
                )
                f_prefill_list.append(fp)
                f_decode_list.append(fd)
                m_prefill_list.append(mp)
                m_decode_list.append(md)

            fp_med = sorted(f_prefill_list)[len(f_prefill_list) // 2]
            fd_med = sorted(f_decode_list)[len(f_decode_list) // 2]
            mp_med = sorted(m_prefill_list)[len(m_prefill_list) // 2]
            md_med = sorted(m_decode_list)[len(m_decode_list) // 2]

            f_ms_tok = fd_med / gen_len
            m_ms_tok = md_med / gen_len
            f_tok_s = 1000.0 / f_ms_tok
            m_tok_s = 1000.0 / m_ms_tok
            dec_speedup = m_ms_tok / f_ms_tok
            max_err = float((f_last - m_last).abs().max().item())

            print(
                f"{prompt_len:>6} {gen_len:>5} | "
                f"{fp_med:>10.2f} ms {mp_med:>8.2f} ms | "
                f"{f_ms_tok:>13.4f} ms {m_ms_tok:>11.4f} ms | "
                f"{f_tok_s:>11.1f} {m_tok_s:>9.1f} | "
                f"{dec_speedup:>10.2f}x {fp_med + fd_med:>8.2f} ms {mp_med + md_med:>7.2f} ms {max_err:>8.2e}"
            )


if __name__ == "__main__":
    main()
