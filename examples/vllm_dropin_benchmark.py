"""Benchmark vLLM Drop-In Custom Ops (`RMSNorm`, `FusedAddRMSNorm`, `SiluAndMul`, `GeluAndMul`, `RotaryEmbedding`):
PyTorch Eager vs `torch.compile` vs Markdown-Compiled Fused Kernels."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from fused_kernel.vllm_ops import (
    FusedGeluAndMul,
    FusedRMSNorm,
    FusedRotaryEmbedding,
    FusedSiluAndMul,
    compile_vllm_custom_ops,
    register_torch_library_ops,
)

ROOT = Path(__file__).resolve().parents[1]


class NativeRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is not None:
            x = x + residual
            normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
            return normed, x
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class NativeSiluAndMul(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]


class NativeGeluAndMul(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return F.gelu(x[..., :d], approximate="tanh") * x[..., d:]


def bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e6)
    return sorted(times)[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark vLLM drop-in custom ops: Eager vs torch.compile vs Fused MD.")
    parser.add_argument("--arch", default=str(ROOT / "configs" / "apple_m4_neon.json"))
    parser.add_argument("--batch-tokens", type=int, nargs="+", default=[1, 64, 512])
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--ffn-dim", type=int, default=8192)
    args = parser.parse_args()

    compile_vllm_custom_ops(args.arch)
    register_torch_library_ops(args.arch)
    print(f"Target Arch: {args.arch} | hidden={args.hidden}, ffn_dim={args.ffn_dim}")
    print(f"Registered PyTorch dispatcher ops: torch.ops.fused_kernel.{{rms_norm,silu_and_mul,gelu_and_mul}}\n")

    fused_rms = FusedRMSNorm(args.hidden, eps=1e-6, arch_path=args.arch)
    native_rms = NativeRMSNorm(args.hidden, eps=1e-6)
    native_rms.weight.data.copy_(fused_rms.weight.data)
    comp_rms = torch.compile(native_rms)

    fused_silu = FusedSiluAndMul(arch_path=args.arch)
    native_silu = NativeSiluAndMul()
    comp_silu = torch.compile(native_silu)

    fused_gelu = FusedGeluAndMul(arch_path=args.arch)
    native_gelu = NativeGeluAndMul()
    comp_gelu = torch.compile(native_gelu)

    fused_rope = FusedRotaryEmbedding(128, 128, arch_path=args.arch)

    header = f"{'Op':<18} {'Tokens':>6} | {'Eager (us)':>10} {'torch.compile (us)':>18} {'Fused MD (us)':>13} | {'vs Eager':>8} {'vs Compile':>10} {'MaxErr':>8}"
    print(header)
    print("-" * len(header))

    with torch.no_grad():
        for m in args.batch_tokens:
            x = torch.randn(m, args.hidden, dtype=torch.float32)
            res = torch.randn(m, args.hidden, dtype=torch.float32)
            ffn_in = torch.randn(m, args.ffn_dim * 2, dtype=torch.float32)

            for op_name, fn_e, fn_c, fn_f in [
                ("RMSNorm", lambda: native_rms(x), lambda: comp_rms(x), lambda: fused_rms(x)),
                ("FusedAddRMSNorm", lambda: native_rms(x, res), lambda: comp_rms(x, res), lambda: fused_rms(x, res)),
                ("SiluAndMul", lambda: native_silu(ffn_in), lambda: comp_silu(ffn_in), lambda: fused_silu(ffn_in)),
                ("GeluAndMul", lambda: native_gelu(ffn_in), lambda: comp_gelu(ffn_in), lambda: fused_gelu(ffn_in)),
            ]:
                ref = fn_e()
                got = fn_f()
                err = float((ref[0] - got[0]).abs().max()) if isinstance(ref, tuple) else float((ref - got).abs().max())
                te = bench_us(fn_e)
                try:
                    tc = bench_us(fn_c)
                    tc_str = f"{tc:>15.1f}"
                    speed_c = f"{tc / bench_us(fn_f):>9.2f}x"
                except Exception:
                    tc = float("nan")
                    tc_str = f"{'N/A':>15}"
                    speed_c = f"{'N/A':>10}"
                tf = bench_us(fn_f)
                if not math.isnan(tc) if "math" in globals() else tc == tc:
                    speed_c = f"{tc / tf:>9.2f}x"
                print(
                    f"{op_name:<18} {m:>6} | {te:>10.1f} {tc_str}   {tf:>13.1f} | {te / tf:>7.2f}x {speed_c} {err:>8.2e}"
                )

            pos = torch.arange(m, dtype=torch.long)
            q = torch.randn(m, 128, dtype=torch.float32)
            k = torch.randn(m, 128, dtype=torch.float32)

            def native_rope_fn():
                c = fused_rope.cos_cache.index_select(0, pos)
                s = fused_rope.sin_cache.index_select(0, pos)
                return (
                    torch.cat([q[:, :64] * c - q[:, 64:] * s, q[:, 64:] * c + q[:, :64] * s], dim=-1),
                    torch.cat([k[:, :64] * c - k[:, 64:] * s, k[:, 64:] * c + k[:, :64] * s], dim=-1),
                )

            comp_rope = torch.compile(native_rope_fn)
            rq, _ = native_rope_fn()
            fq, _ = fused_rope(pos, q, k)
            err_r = float((rq - fq).abs().max())
            te = bench_us(native_rope_fn)
            try:
                tc = bench_us(comp_rope)
                tc_str = f"{tc:>15.1f}"
            except Exception:
                tc = float("nan")
                tc_str = f"{'N/A':>15}"
            tf = bench_us(lambda: fused_rope(pos, q, k))
            speed_c = f"{tc / tf:>9.2f}x" if tc == tc else f"{'N/A':>10}"
            print(
                f"{'RotaryEmbedding':<18} {m:>6} | {te:>10.1f} {tc_str}   {tf:>13.1f} | {te / tf:>7.2f}x {speed_c} {err_r:>8.2e}"
            )


if __name__ == "__main__":
    main()
