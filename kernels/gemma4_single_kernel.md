# Single Fused Gemma 4 Inference Kernel (Whole Decoder Block + LM-Head)

- **Imports**: `custom_ops.md`

## Fused Kernel: gemma4_decoder_block
- **Inputs**: `x: f32[M, H]`, `in_norm_w: f32[H]`, `wq: f32[H, D]`, `wk: f32[H, D]`, `wv: f32[H, D]`, `q_norm_w: f32[D]`, `k_norm_w: f32[D]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`, `wo: f32[D, H]`, `post_attn_norm_w: f32[H]`, `pre_ffn_norm_w: f32[H]`, `w_gate: f32[H, F]`, `w_up: f32[H, F]`, `w_down: f32[F, H]`, `post_ffn_norm_w: f32[H]`
- **Outputs**: `out: f32[M, H]`
- **Params**: `eps: f32 = 1e-6`, `inv_sqrt_d: f32 = 0.125`, `attn_cap: f32 = 50.0`
- **Description**: Compiles the entire Gemma 4 Transformer Decoder Block (Pre-RMSNorm -> Q/K/V Matmuls -> QK-Norm -> RoPE -> Attention Score + Soft-Cap + Softmax -> Attn@V -> O-Proj + Post-Attn RMSNorm + Residual -> Pre-FFN RMSNorm -> Dual-Matmul GeGLU -> Down-Proj + Post-FFN RMSNorm + Residual) into ONE single fused kernel using pooled workspace memory and both SIMD + dedicated matmul units.

```kernel
h_norm = rmsnorm_gemma(x, in_norm_w, eps)
q = matmul(h_norm, wq)
k = matmul(h_norm, wk)
v = matmul(h_norm, wv)
q_norm = rmsnorm_gemma(q, q_norm_w, eps)
k_norm = rmsnorm_gemma(k, k_norm_w, eps)
q_rot = rope(q_norm, cos_t, sin_t)
k_rot = rope(k_norm, cos_t, sin_t)
scores = matmul(q_rot, transpose(k_rot))
attn_probs = softmax(softcap(mul_scalar(scores, inv_sqrt_d), attn_cap))
attn_ctx = matmul(attn_probs, v)
attn_proj = matmul(attn_ctx, wo)
h_mid = add(rmsnorm_gemma(attn_proj, post_attn_norm_w, eps), x)
h_ffn_in = rmsnorm_gemma(h_mid, pre_ffn_norm_w, eps)
gate = matmul(h_ffn_in, w_gate)
up = matmul(h_ffn_in, w_up)
geglu_h = geglu(gate, up)
ffn_down = matmul(geglu_h, w_down)
out = add(rmsnorm_gemma(ffn_down, post_ffn_norm_w, eps), h_mid)
```
