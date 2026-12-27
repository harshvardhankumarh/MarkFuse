"""End-to-end demonstration: compile Markdown fused kernels and benchmark vs PyTorch."""

from __future__ import annotations

from pathlib import Path
import time
import torch
import torch.nn.functional as F

from fused_kernel.compiler import FusedKernelCompiler

ROOT = Path(__file__).resolve().parents[1]


def bench(fn, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1000.0


def main() -> None:
    out_dir = ROOT / "build" / "demo"
    compiler = FusedKernelCompiler.from_arch_file(ROOT / "configs" / "apple_m4_neon.json")

    print("=" * 72)
    print("1) Compiling fused_swiglu_residual from Markdown -> MLIR -> ARM64 NEON")
    print("=" * 72)
    ck_swiglu = compiler.compile_markdown(
        ROOT / "kernels" / "fused_swiglu.md", out_dir, reference_elements=262144
    )[0]
    print(ck_swiglu.schedule.render_report())
    print("\nMulti-level op expansion traces:")
    for tr in ck_swiglu.ir.expansion_traces:
        print(f"  - {tr}")

    fn_swiglu = ck_swiglu.load_python_callable()
    n = 262144
    gate = torch.randn(n, dtype=torch.float32)
    up = torch.randn(n, dtype=torch.float32)
    bias = torch.randn(n, dtype=torch.float32)
    res = torch.randn(n, dtype=torch.float32)
    out = torch.empty_like(gate)

    fn_swiglu(gate, up, bias, res, out=out, alpha=0.5)
    ref = F.silu(gate + bias) * up * 0.5 + res
    max_err = (out - ref).abs().max().item()

    ms_fused = bench(lambda: fn_swiglu(gate, up, bias, res, out=out, alpha=0.5))
    ms_torch = bench(lambda: F.silu(gate + bias) * up * 0.5 + res)
    print(f"\n[fused_swiglu_residual] N={n} max_abs_err={max_err:.2e}")
    print(f"  Compiled NEON fused kernel : {ms_fused:.3f} ms")
    print(f"  PyTorch eager unfused ops  : {ms_torch:.3f} ms")

    print("\n" + "=" * 72)
    print("2) Compiling fused_rmsnorm from Markdown -> MLIR -> ARM64 NEON")
    print("=" * 72)
    ck_rms = compiler.compile_markdown(
        ROOT / "kernels" / "fused_rmsnorm.md", out_dir, reference_elements=2048
    )[0]
    print(ck_rms.schedule.render_report())
    fn_rms = ck_rms.load_python_callable()

    m, k = 128, 2048
    x = torch.randn(m, k, dtype=torch.float32)
    w = torch.randn(k, dtype=torch.float32)
    out_rms = torch.empty_like(x)
    fn_rms(x, w, out=out_rms, eps=1e-5)
    ref_rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w
    print(f"\n[fused_rmsnorm] shape=({m}, {k}) max_abs_err={(out_rms - ref_rms).abs().max().item():.2e}")


if __name__ == "__main__":
    main()
