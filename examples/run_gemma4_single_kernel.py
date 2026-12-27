"""Compile ONE single fused kernel (`gemma4_decoder_block`) from Markdown and verify against PyTorch."""

from __future__ import annotations

import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F

from fused_kernel.compiler import FusedKernelCompiler

ROOT = Path(__file__).resolve().parents[1]


def build_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0, rot_frac: float = 1.0):
    half = head_dim // 2
    rot_dims = max(1, int(half * rot_frac))
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dims, dtype=torch.float32) / rot_dims))
    if rot_dims < half:
        inv_freq = torch.cat([inv_freq, torch.zeros(half - rot_dims, dtype=torch.float32)])
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs).contiguous(), torch.sin(freqs).contiguous()


def main() -> None:
    out_dir = ROOT / "build" / "gemma4_single"
    compiler = FusedKernelCompiler.from_arch_file(ROOT / "configs" / "apple_m4_neon.json")

    t0 = time.perf_counter()
    ck = compiler.compile_markdown(
        ROOT / "kernels" / "gemma4_single_kernel.md",
        out_dir,
        reference_elements=16384,
    )[0]
    compile_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Compiled `{ck.name}` as 1 SINGLE FUSED KERNEL in {compile_ms:.1f} ms")
    print(ck.schedule.render_report())
    print(f"\nSingle compiled binary : {ck.wrappers.dylib_path}")
    print(f"Single MLIR file       : {ck.llvm.mlir_path}")
    print(f"Single ASM file        : {ck.llvm.asm_path}")

    fn = ck.load_python_callable()

    torch.manual_seed(7)
    seq_len, hidden, head_dim, ffn_dim = 24, 128, 64, 256
    d2 = head_dim // 2
    eps = 1e-6

    x = torch.randn(seq_len, hidden, dtype=torch.float32) * 0.25
    in_norm_w = torch.randn(hidden, dtype=torch.float32) * 0.1
    wq = torch.randn(hidden, head_dim, dtype=torch.float32) * 0.1
    wk = torch.randn(hidden, head_dim, dtype=torch.float32) * 0.1
    wv = torch.randn(hidden, head_dim, dtype=torch.float32) * 0.1
    q_norm_w = torch.randn(head_dim, dtype=torch.float32) * 0.1
    k_norm_w = torch.randn(head_dim, dtype=torch.float32) * 0.1
    cos_t, sin_t = build_rope_cache(seq_len, head_dim, theta=1_000_000.0, rot_frac=0.25)
    wo = torch.randn(head_dim, hidden, dtype=torch.float32) * 0.1
    post_attn_norm_w = torch.randn(hidden, dtype=torch.float32) * 0.1
    pre_ffn_norm_w = torch.randn(hidden, dtype=torch.float32) * 0.1
    w_gate = torch.randn(hidden, ffn_dim, dtype=torch.float32) * 0.1
    w_up = torch.randn(hidden, ffn_dim, dtype=torch.float32) * 0.1
    w_down = torch.randn(ffn_dim, hidden, dtype=torch.float32) * 0.1
    post_ffn_norm_w = torch.randn(hidden, dtype=torch.float32) * 0.1

    t_run0 = time.perf_counter()
    out = fn(
        x, in_norm_w, wq, wk, wv, q_norm_w, k_norm_w, cos_t, sin_t,
        wo, post_attn_norm_w, pre_ffn_norm_w, w_gate, w_up, w_down, post_ffn_norm_w,
        eps=eps, inv_sqrt_d=1.0 / math.sqrt(head_dim), attn_cap=50.0,
    )
    run_ms = (time.perf_counter() - t_run0) * 1000.0

    # PyTorch reference
    def ref_rmsnorm(t, w):
        return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w)

    def ref_rope(t):
        t0, t1 = t[:, :d2], t[:, d2:]
        return torch.cat([t0 * cos_t - t1 * sin_t, t1 * cos_t + t0 * sin_t], dim=-1)

    rx = ref_rmsnorm(x, in_norm_w)
    rq = ref_rope(ref_rmsnorm(rx @ wq, q_norm_w))
    rk = ref_rope(ref_rmsnorm(rx @ wk, k_norm_w))
    rv = rx @ wv
    r_probs = torch.softmax(50.0 * torch.tanh(((rq @ rk.t()) / math.sqrt(head_dim)) / 50.0), dim=-1)
    r_mid = ref_rmsnorm((r_probs @ rv) @ wo, post_attn_norm_w) + x
    r_ffn_in = ref_rmsnorm(r_mid, pre_ffn_norm_w)
    r_geglu = F.gelu(r_ffn_in @ w_gate, approximate="tanh") * (r_ffn_in @ w_up)
    r_out = ref_rmsnorm(r_geglu @ w_down, post_ffn_norm_w) + r_mid

    max_err = (out - r_out).abs().max().item()
    print(f"\nSingle-kernel execution time : {run_ms:.3f} ms")
    print(f"Max abs error vs PyTorch     : {max_err:.2e}")


if __name__ == "__main__":
    main()
