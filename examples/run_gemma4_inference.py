"""End-to-end Gemma 4 Transformer Decoder Block + LM-Head Softcap inference using compiled fused kernels."""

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
    out_dir = ROOT / "build" / "gemma4"
    compiler = FusedKernelCompiler.from_arch_file(ROOT / "configs" / "apple_m4_neon.json")

    print("Compiling Gemma 4 fused kernels (SIMD + amx_matrix_engine matmul unit)...")
    t_compile0 = time.perf_counter()
    compiled_list = compiler.compile_markdown(
        ROOT / "kernels" / "gemma4_kernels.md",
        out_dir,
        reference_elements=16384,
    )
    compile_ms = (time.perf_counter() - t_compile0) * 1000.0
    kernels = {ck.name: ck for ck in compiled_list}
    fns = {name: ck.load_python_callable() for name, ck in kernels.items()}

    print(f"Compiled {len(compiled_list)} Gemma 4 kernels in {compile_ms:.1f} ms:")
    for name, ck in kernels.items():
        engine = ck.schedule.matmul_unit_name or "SIMD"
        print(
            f"  - {name:26s} | engine={engine:18s} | est_speedup={ck.schedule.speedup_vs_unfused:.2f}x"
        )

    # Mini Gemma-4-shaped block dimensions (non-multiples of tile sizes to exercise tail paths)
    torch.manual_seed(42)
    seq_len = 24
    hidden = 128
    head_dim = 64
    ffn_dim = 256
    vocab = 320
    eps = 1e-6

    x = torch.randn(seq_len, hidden, dtype=torch.float32) * 0.25
    in_norm_w = torch.randn(hidden, dtype=torch.float32) * 0.1
    post_attn_norm_w = torch.randn(hidden, dtype=torch.float32) * 0.1
    pre_ffn_norm_w = torch.randn(hidden, dtype=torch.float32) * 0.1
    post_ffn_norm_w = torch.randn(hidden, dtype=torch.float32) * 0.1
    final_norm_w = torch.randn(hidden, dtype=torch.float32) * 0.1

    wq = torch.randn(hidden, head_dim, dtype=torch.float32) * 0.1
    wk = torch.randn(hidden, head_dim, dtype=torch.float32) * 0.1
    wv = torch.randn(hidden, head_dim, dtype=torch.float32) * 0.1
    wo = torch.randn(head_dim, hidden, dtype=torch.float32) * 0.1
    q_norm_w = torch.randn(head_dim, dtype=torch.float32) * 0.1
    k_norm_w = torch.randn(head_dim, dtype=torch.float32) * 0.1

    w_gate = torch.randn(hidden, ffn_dim, dtype=torch.float32) * 0.1
    w_up = torch.randn(hidden, ffn_dim, dtype=torch.float32) * 0.1
    w_down = torch.randn(ffn_dim, hidden, dtype=torch.float32) * 0.1
    lm_head = torch.randn(hidden, vocab, dtype=torch.float32) * 0.1

    cos_t, sin_t = build_rope_cache(seq_len, head_dim, theta=1_000_000.0, rot_frac=0.25)

    # --- Execute compiled Gemma 4 inference pipeline ---
    h_norm = fns["gemma4_rmsnorm_unit"](x, in_norm_w, eps=eps)
    q = fns["gemma4_proj_linear"](h_norm, wq)
    k = fns["gemma4_proj_linear"](h_norm, wk)
    v = fns["gemma4_proj_linear"](h_norm, wv)

    # QK-Norm + Proportional p-RoPE
    q = fns["gemma4_rmsnorm_unit"](q, q_norm_w, eps=eps)
    k = fns["gemma4_rmsnorm_unit"](k, k_norm_w, eps=eps)
    d2 = head_dim // 2
    q0, q1 = q[:, :d2].contiguous(), q[:, d2:].contiguous()
    k0, k1 = k[:, :d2].contiguous(), k[:, d2:].contiguous()
    qr0, qr1 = fns["gemma4_rope"](q0, q1, cos_t, sin_t)
    kr0, kr1 = fns["gemma4_rope"](k0, k1, cos_t, sin_t)
    q_rot = torch.cat([qr0, qr1], dim=-1)
    k_rot = torch.cat([kr0, kr1], dim=-1)

    # Attention scores + softcap -> softmax -> value projection
    attn_scores = fns["gemma4_attn_score_softcap"](
        q_rot, k_rot.t().contiguous(), inv_sqrt_d=1.0 / math.sqrt(head_dim), attn_cap=50.0
    )
    # Use softcap_softmax with large cap or standard softmax; here attn_scores already softcapped
    attn_probs = fns["gemma4_softcap_softmax"](attn_scores, cap=1000.0)
    attn_ctx = fns["gemma4_proj_linear"](attn_probs, v)
    attn_out = fns["gemma4_proj_linear"](attn_ctx, wo)

    # Post-attention RMSNorm + Residual
    h_mid = fns["gemma4_rmsnorm_residual"](attn_out, post_attn_norm_w, x, eps=eps)

    # Pre-FFN RMSNorm -> Dual-Matmul Fused GeGLU -> Down Proj -> Post-FFN RMSNorm + Residual
    h_ffn_in = fns["gemma4_rmsnorm_unit"](h_mid, pre_ffn_norm_w, eps=eps)
    geglu_hidden = fns["gemma4_geglu_ffn"](h_ffn_in, w_gate, w_up)
    ffn_down = fns["gemma4_proj_linear"](geglu_hidden, w_down)
    h_block_out = fns["gemma4_rmsnorm_residual"](ffn_down, post_ffn_norm_w, h_mid, eps=eps)

    # Final Norm -> LM Head -> Logit Softcap + Softmax
    h_final = fns["gemma4_rmsnorm_unit"](h_block_out, final_norm_w, eps=eps)
    logits = fns["gemma4_proj_linear"](h_final, lm_head)
    probs = fns["gemma4_softcap_softmax"](logits, cap=30.0)

    # --- PyTorch Reference ---
    def ref_rmsnorm(t, w):
        return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w)

    def ref_rope(t):
        t0, t1 = t[:, :d2], t[:, d2:]
        return torch.cat([t0 * cos_t - t1 * sin_t, t1 * cos_t + t0 * sin_t], dim=-1)

    rx = ref_rmsnorm(x, in_norm_w)
    rq = ref_rope(ref_rmsnorm(rx @ wq, q_norm_w))
    rk = ref_rope(ref_rmsnorm(rx @ wk, k_norm_w))
    rv = rx @ wv
    r_scores = 50.0 * torch.tanh(((rq @ rk.t()) / math.sqrt(head_dim)) / 50.0)
    r_probs = torch.softmax(1000.0 * torch.tanh(r_scores / 1000.0), dim=-1)
    r_attn = (r_probs @ rv) @ wo
    r_mid = ref_rmsnorm(r_attn, post_attn_norm_w) + x
    r_ffn_in = ref_rmsnorm(r_mid, pre_ffn_norm_w)
    r_geglu = F.gelu(r_ffn_in @ w_gate, approximate="tanh") * (r_ffn_in @ w_up)
    r_out = ref_rmsnorm(r_geglu @ w_down, post_ffn_norm_w) + r_mid
    r_logits = ref_rmsnorm(r_out, final_norm_w) @ lm_head
    r_final_probs = torch.softmax(30.0 * torch.tanh(r_logits / 30.0), dim=-1)

    max_err_block = (h_block_out - r_out).abs().max().item()
    max_err_probs = (probs - r_final_probs).abs().max().item()
    print(f"\nGemma 4 Block End-to-End Verification:")
    print(f"  Transformer block max_abs_err : {max_err_block:.2e}")
    print(f"  LM-head softcap+softmax err   : {max_err_probs:.2e}")


if __name__ == "__main__":
    main()
