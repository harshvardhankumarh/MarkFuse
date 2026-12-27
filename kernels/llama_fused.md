# Fused Llama / SmolLM2 / Gemma-Style Causal Transformer Inference Kernels

- **Imports**: `custom_ops.md`

## Custom Op: rmsnorm
- **Inputs**: `x`, `w`, `eps`
- **Outputs**: `y`
- **Description**: Standard Llama/Qwen RMSNorm (`x * rsqrt(mean(x^2) + eps) * w`)

```kernel
sq = mul(x, x)
mean_sq = mean(sq)
inv_rms = rsqrt(add(mean_sq, eps))
y = mul(mul(x, inv_rms), w)
```

## Custom Op: causal_softmax
- **Inputs**: `x`
- **Outputs**: `probs`
- **Description**: Row-wise causal attention softmax masking future columns `j > i`

```kernel
masked = causal_mask(x)
row_max = max_reduce(masked)
ex = exp(sub(masked, row_max))
denom = sum(ex)
probs = div(ex, denom)
```

## Fused Kernel: llama_qkv_block
- **Inputs**: `x: f32[M, H]`, `in_norm_w: f32[H]`, `wq: f32[H, HQ]`, `wk: f32[H, HKV]`, `wv: f32[H, HKV]`
- **Outputs**: `q: f32[M, HQ]`, `k: f32[M, HKV]`, `v: f32[M, HKV]`
- **Params**: `eps: f32 = 1e-5`
- **Description**: Fused input RMSNorm followed by multi-head Q and GQA K/V projections.

```kernel
h_norm = rmsnorm(x, in_norm_w, eps)
q = matmul(h_norm, wq)
k = matmul(h_norm, wk)
v = matmul(h_norm, wv)
```

## Fused Kernel: llama_qkv_bias_block
- **Inputs**: `x: f32[M, H]`, `in_norm_w: f32[H]`, `wq: f32[H, HQ]`, `wk: f32[H, HKV]`, `wv: f32[H, HKV]`, `bq: f32[HQ]`, `bk: f32[HKV]`, `bv: f32[HKV]`
- **Outputs**: `q: f32[M, HQ]`, `k: f32[M, HKV]`, `v: f32[M, HKV]`
- **Params**: `eps: f32 = 1e-6`
- **Description**: Fused input RMSNorm followed by biased multi-head Q and GQA K/V projections (Qwen2 / Qwen2.5).

```kernel
h_norm = rmsnorm(x, in_norm_w, eps)
q = add(matmul(h_norm, wq), bq)
k = add(matmul(h_norm, wk), bk)
v = add(matmul(h_norm, wv), bv)
```

## Fused Kernel: llama_head_prefill_attn
- **Inputs**: `q_h: f32[M, D]`, `k_h: f32[M, D]`, `v_h: f32[M, D]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`
- **Outputs**: `out: f32[M, D]`, `k_rot: f32[M, D]`
- **Params**: `inv_sqrt_d: f32 = 0.125`
- **Description**: Fused single-head RoPE + causal scaled dot-product softmax + Attn@V prefill kernel.

```kernel
q_rot = rope(q_h, cos_t, sin_t)
k_rot = rope(k_h, cos_t, sin_t)
q_scaled = mul_scalar(q_rot, inv_sqrt_d)
scores = matmul(q_scaled, transpose(k_rot))
probs = causal_softmax(scores)
out = matmul(probs, v_h)
```

## Fused Kernel: llama_head_decode_attn
- **Inputs**: `q_h: f32[M, D]`, `k_h: f32[M, D]`, `v_h: f32[M, D]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`, `k_cache: f32[S, D]`, `v_cache: f32[S, D]`
- **Outputs**: `out: f32[M, D]`, `k_rot: f32[M, D]`
- **Params**: `inv_sqrt_d: f32 = 0.125`
- **Description**: Fused single-head RoPE + split-KV FlashAttention merge across cached keys/values `k_cache[S, D], v_cache[S, D]` and the current decode token.

```kernel
q_rot = rope(q_h, cos_t, sin_t)
k_rot = rope(k_h, cos_t, sin_t)
q_scaled = mul_scalar(q_rot, inv_sqrt_d)
s_past = matmul(q_scaled, transpose(k_cache))
m_past = max_reduce(s_past)
s_curr = matmul(q_scaled, transpose(k_rot))
m_curr = max_reduce(s_curr)
m_all = max(m_past, m_curr)
e_curr = exp(sub(s_curr, m_all))
l_curr = sum(e_curr)
e_past = exp(sub(s_past, m_all))
l_past = sum(e_past)
l_all = add(l_past, l_curr)
p_past = div(e_past, l_all)
ctx_past = matmul(p_past, v_cache)
p_curr = div(e_curr, l_all)
ctx_curr = matmul(p_curr, v_h)
out = add(ctx_past, ctx_curr)
```

## Fused Kernel: llama_batched_prefill_attn
- **Inputs**: `q_h: f32[H, M, D]`, `k_h: f32[HKV, M, D]`, `v_h: f32[HKV, M, D]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`
- **Outputs**: `out: f32[H, M, D]`, `k_rot: f32[HKV, M, D]`
- **Params**: `inv_sqrt_d: f32 = 0.125`
- **Axes**: `H (batch)`, `M (parallel)`, `D (vectorizable)`
- **Description**: Batched multi-head/GQA RoPE + causal scaled dot-product softmax + Attn@V prefill kernel executing all heads in one call.

```kernel
q_rot = rope(q_h, cos_t, sin_t)
k_rot = rope(k_h, cos_t, sin_t)
q_scaled = mul_scalar(q_rot, inv_sqrt_d)
scores = matmul(q_scaled, transpose(k_rot))
probs = causal_softmax(scores)
out = matmul(probs, v_h)
```

## Fused Kernel: llama_batched_decode_attn
- **Inputs**: `q_h: f32[H, M, D]`, `k_h: f32[HKV, M, D]`, `v_h: f32[HKV, M, D]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`, `k_cache: f32[HKV, S, D]`, `v_cache: f32[HKV, S, D]`
- **Outputs**: `out: f32[H, M, D]`, `k_rot: f32[HKV, M, D]`
- **Params**: `inv_sqrt_d: f32 = 0.125`
- **Axes**: `H (batch)`, `M (parallel)`, `D (vectorizable)`
- **Description**: Batched multi-head/GQA RoPE + split-KV FlashAttention merge across cached keys/values executing all heads in one call.

```kernel
q_rot = rope(q_h, cos_t, sin_t)
k_rot = rope(k_h, cos_t, sin_t)
q_scaled = mul_scalar(q_rot, inv_sqrt_d)
s_past = matmul(q_scaled, transpose(k_cache))
m_past = max_reduce(s_past)
s_curr = matmul(q_scaled, transpose(k_rot))
m_curr = max_reduce(s_curr)
m_all = max(m_past, m_curr)
e_curr = exp(sub(s_curr, m_all))
l_curr = sum(e_curr)
e_past = exp(sub(s_past, m_all))
l_past = sum(e_past)
l_all = add(l_past, l_curr)
p_past = div(e_past, l_all)
ctx_past = matmul(p_past, v_cache)
p_curr = div(e_curr, l_all)
ctx_curr = matmul(p_curr, v_h)
out = add(ctx_past, ctx_curr)
```

## Fused Kernel: llama_o_ffn_block
- **Inputs**: `attn_ctx: f32[M, HQ]`, `x: f32[M, H]`, `wo: f32[HQ, H]`, `post_attn_norm_w: f32[H]`, `w_gate: f32[H, F]`, `w_up: f32[H, F]`, `w_down: f32[F, H]`
- **Outputs**: `out: f32[M, H]`
- **Params**: `eps: f32 = 1e-5`
- **Description**: Fused O-projection + residual + post-attention RMSNorm + dual-matmul SwiGLU FFN + down-proj + residual.

```kernel
h_mid = add(matmul(attn_ctx, wo), x)
h_norm = rmsnorm(h_mid, post_attn_norm_w, eps)
gate = matmul(h_norm, w_gate)
up = matmul(h_norm, w_up)
sw = swiglu(gate, up)
out = add(matmul(sw, w_down), h_mid)
```

## Fused Kernel: llama_lm_head
- **Inputs**: `x: f32[M, H]`, `norm_w: f32[H]`, `lm_w_t: f32[H, V]`
- **Outputs**: `logits: f32[M, V]`
- **Params**: `eps: f32 = 1e-5`
- **Description**: Fused final RMSNorm + vocabulary projection LM head.

```kernel
h = rmsnorm(x, norm_w, eps)
logits = matmul(h, lm_w_t)
```

## Fused Kernel: llama_fused_prefill_layer
- **Inputs**: `x: f32[M, H]`, `in_norm_w: f32[H]`, `wq: f32[H, HQ]`, `wk: f32[H, HKV]`, `wv: f32[H, HKV]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`, `wo: f32[HQ, H]`, `post_norm_w: f32[H]`, `w_gate: f32[H, F]`, `w_up: f32[H, F]`, `w_down: f32[F, H]`
- **Outputs**: `out: f32[M, H]`, `k_rot_out: f32[HKV_H, M, D]`, `v_out: f32[HKV_H, M, D]`
- **Params**: `eps: f32 = 1e-5`, `inv_sqrt_d: f32 = 0.125`
- **Description**: Single-kernel complete causal Transformer prefill layer fusing RMSNorm, QKV projections, head split, GQA/MHA RoPE + causal attention, head merge, O-projection, post-norm, and SwiGLU FFN.

```kernel
h_norm = rmsnorm(x, in_norm_w, eps)
q = matmul(h_norm, wq)
k = matmul(h_norm, wk)
v = matmul(h_norm, wv)
q_h = split_heads(q, heads=NH, head_dim=D)
k_h = split_heads(k, heads=HKV_H, head_dim=D)
v_out = split_heads(v, heads=HKV_H, head_dim=D)
q_rot = rope(q_h, cos_t, sin_t)
k_rot_out = rope(k_h, cos_t, sin_t)
q_scaled = mul_scalar(q_rot, inv_sqrt_d)
scores = matmul(q_scaled, transpose(k_rot_out))
probs = causal_softmax(scores)
attn_h = matmul(probs, v_out)
attn_ctx = merge_heads(attn_h, out_dim=HQ)
h_mid = add(matmul(attn_ctx, wo), x)
h_ffn = rmsnorm(h_mid, post_norm_w, eps)
gate = matmul(h_ffn, w_gate)
up = matmul(h_ffn, w_up)
sw = swiglu(gate, up)
out = add(matmul(sw, w_down), h_mid)
```

## Fused Kernel: llama_fused_prefill_bias_layer
- **Inputs**: `x: f32[M, H]`, `in_norm_w: f32[H]`, `wq: f32[H, HQ]`, `wk: f32[H, HKV]`, `wv: f32[H, HKV]`, `bq: f32[HQ]`, `bk: f32[HKV]`, `bv: f32[HKV]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`, `wo: f32[HQ, H]`, `post_norm_w: f32[H]`, `w_gate: f32[H, F]`, `w_up: f32[H, F]`, `w_down: f32[F, H]`
- **Outputs**: `out: f32[M, H]`, `k_rot_out: f32[HKV_H, M, D]`, `v_out: f32[HKV_H, M, D]`
- **Params**: `eps: f32 = 1e-6`, `inv_sqrt_d: f32 = 0.125`
- **Description**: Single-kernel complete biased-QKV Transformer prefill layer (Qwen2 / Qwen2.5).

```kernel
h_norm = rmsnorm(x, in_norm_w, eps)
q = add(matmul(h_norm, wq), bq)
k = add(matmul(h_norm, wk), bk)
v = add(matmul(h_norm, wv), bv)
q_h = split_heads(q, heads=NH, head_dim=D)
k_h = split_heads(k, heads=HKV_H, head_dim=D)
v_out = split_heads(v, heads=HKV_H, head_dim=D)
q_rot = rope(q_h, cos_t, sin_t)
k_rot_out = rope(k_h, cos_t, sin_t)
q_scaled = mul_scalar(q_rot, inv_sqrt_d)
scores = matmul(q_scaled, transpose(k_rot_out))
probs = causal_softmax(scores)
attn_h = matmul(probs, v_out)
attn_ctx = merge_heads(attn_h, out_dim=HQ)
h_mid = add(matmul(attn_ctx, wo), x)
h_ffn = rmsnorm(h_mid, post_norm_w, eps)
gate = matmul(h_ffn, w_gate)
up = matmul(h_ffn, w_up)
sw = swiglu(gate, up)
out = add(matmul(sw, w_down), h_mid)
```

## Fused Kernel: llama_fused_decode_layer
- **Inputs**: `x: f32[M, H]`, `in_norm_w: f32[H]`, `wq: f32[H, HQ]`, `wk: f32[H, HKV]`, `wv: f32[H, HKV]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`, `k_cache: f32[HKV_H, S, D]`, `v_cache: f32[HKV_H, S, D]`, `wo: f32[HQ, H]`, `post_norm_w: f32[H]`, `w_gate: f32[H, F]`, `w_up: f32[H, F]`, `w_down: f32[F, H]`
- **Outputs**: `out: f32[M, H]`, `k_rot_out: f32[HKV_H, M, D]`, `v_out: f32[HKV_H, M, D]`
- **Params**: `eps: f32 = 1e-5`, `inv_sqrt_d: f32 = 0.125`
- **Description**: Single-kernel complete causal Transformer decode-step layer with GQA split-KV FlashAttention merge and SwiGLU FFN.

```kernel
h_norm = rmsnorm(x, in_norm_w, eps)
q = matmul(h_norm, wq)
k = matmul(h_norm, wk)
v = matmul(h_norm, wv)
q_h = split_heads(q, heads=NH, head_dim=D)
k_h = split_heads(k, heads=HKV_H, head_dim=D)
v_out = split_heads(v, heads=HKV_H, head_dim=D)
q_rot = rope(q_h, cos_t, sin_t)
k_rot_out = rope(k_h, cos_t, sin_t)
q_scaled = mul_scalar(q_rot, inv_sqrt_d)
s_past = matmul(q_scaled, transpose(k_cache))
m_past = max_reduce(s_past)
s_curr = matmul(q_scaled, transpose(k_rot_out))
m_curr = max_reduce(s_curr)
m_all = max(m_past, m_curr)
e_curr = exp(sub(s_curr, m_all))
l_curr = sum(e_curr)
e_past = exp(sub(s_past, m_all))
l_past = sum(e_past)
l_all = add(l_past, l_curr)
p_past = div(e_past, l_all)
ctx_past = matmul(p_past, v_cache)
p_curr = div(e_curr, l_all)
ctx_curr = matmul(p_curr, v_out)
attn_h = add(ctx_past, ctx_curr)
attn_ctx = merge_heads(attn_h, out_dim=HQ)
h_mid = add(matmul(attn_ctx, wo), x)
h_ffn = rmsnorm(h_mid, post_norm_w, eps)
gate = matmul(h_ffn, w_gate)
up = matmul(h_ffn, w_up)
sw = swiglu(gate, up)
out = add(matmul(sw, w_down), h_mid)
```

## Fused Kernel: llama_fused_decode_bias_layer
- **Inputs**: `x: f32[M, H]`, `in_norm_w: f32[H]`, `wq: f32[H, HQ]`, `wk: f32[H, HKV]`, `wv: f32[H, HKV]`, `bq: f32[HQ]`, `bk: f32[HKV]`, `bv: f32[HKV]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`, `k_cache: f32[HKV_H, S, D]`, `v_cache: f32[HKV_H, S, D]`, `wo: f32[HQ, H]`, `post_norm_w: f32[H]`, `w_gate: f32[H, F]`, `w_up: f32[H, F]`, `w_down: f32[F, H]`
- **Outputs**: `out: f32[M, H]`, `k_rot_out: f32[HKV_H, M, D]`, `v_out: f32[HKV_H, M, D]`
- **Params**: `eps: f32 = 1e-6`, `inv_sqrt_d: f32 = 0.125`
- **Description**: Single-kernel complete biased-QKV causal Transformer decode-step layer (Qwen2 / Qwen2.5).

```kernel
h_norm = rmsnorm(x, in_norm_w, eps)
q = add(matmul(h_norm, wq), bq)
k = add(matmul(h_norm, wk), bk)
v = add(matmul(h_norm, wv), bv)
q_h = split_heads(q, heads=NH, head_dim=D)
k_h = split_heads(k, heads=HKV_H, head_dim=D)
v_out = split_heads(v, heads=HKV_H, head_dim=D)
q_rot = rope(q_h, cos_t, sin_t)
k_rot_out = rope(k_h, cos_t, sin_t)
q_scaled = mul_scalar(q_rot, inv_sqrt_d)
s_past = matmul(q_scaled, transpose(k_cache))
m_past = max_reduce(s_past)
s_curr = matmul(q_scaled, transpose(k_rot_out))
m_curr = max_reduce(s_curr)
m_all = max(m_past, m_curr)
e_curr = exp(sub(s_curr, m_all))
l_curr = sum(e_curr)
e_past = exp(sub(s_past, m_all))
l_past = sum(e_past)
l_all = add(l_past, l_curr)
p_past = div(e_past, l_all)
ctx_past = matmul(p_past, v_cache)
p_curr = div(e_curr, l_all)
ctx_curr = matmul(p_curr, v_out)
attn_h = add(ctx_past, ctx_curr)
attn_ctx = merge_heads(attn_h, out_dim=HQ)
h_mid = add(matmul(attn_ctx, wo), x)
h_ffn = rmsnorm(h_mid, post_norm_w, eps)
gate = matmul(h_ffn, w_gate)
up = matmul(h_ffn, w_up)
sw = swiglu(gate, up)
out = add(matmul(sw, w_down), h_mid)
```
