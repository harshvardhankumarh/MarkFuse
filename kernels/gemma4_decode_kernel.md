# Single Fused Gemma 4 Prefill + Autoregressive Decode Kernels (KV Cache)

- **Imports**: `custom_ops.md`

## Fused Kernel: gemma4_prefill_kv_block
- **Inputs**: `x: f32[M, H]`, `in_norm_w: f32[H]`, `wq: f32[H, D]`, `wk: f32[H, D]`, `wv: f32[H, D]`, `q_norm_w: f32[D]`, `k_norm_w: f32[D]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`, `wo: f32[D, H]`, `post_attn_norm_w: f32[H]`, `pre_ffn_norm_w: f32[H]`, `w_gate: f32[H, F]`, `w_up: f32[H, F]`, `w_down: f32[F, H]`, `post_ffn_norm_w: f32[H]`
- **Outputs**: `out: f32[M, H]`, `k_rot: f32[M, D]`, `v: f32[M, D]`
- **Params**: `eps: f32 = 1e-6`, `inv_sqrt_d: f32 = 0.125`, `attn_cap: f32 = 50.0`
- **Description**: Single fused Gemma 4 prompt prefill kernel producing block output plus rotated K and V states for the KV cache.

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

## Fused Kernel: gemma4_decode_step
- **Inputs**: `x: f32[M, H]`, `in_norm_w: f32[H]`, `wq: f32[H, D]`, `wk: f32[H, D]`, `wv: f32[H, D]`, `q_norm_w: f32[D]`, `k_norm_w: f32[D]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`, `k_cache: f32[S, D]`, `v_cache: f32[S, D]`, `wo: f32[D, H]`, `post_attn_norm_w: f32[H]`, `pre_ffn_norm_w: f32[H]`, `w_gate: f32[H, F]`, `w_up: f32[H, F]`, `w_down: f32[F, H]`, `post_ffn_norm_w: f32[H]`
- **Outputs**: `out: f32[M, H]`, `k_rot: f32[M, D]`, `v: f32[M, D]`
- **Params**: `eps: f32 = 1e-6`, `inv_sqrt_d: f32 = 0.125`, `attn_cap: f32 = 50.0`
- **Description**: Single fused Gemma 4 decode-step kernel using split-KV FlashAttention merge over cached keys/values `k_cache[S, D], v_cache[S, D]` and the newly projected token `x[M, H]`.

```kernel
h_norm = rmsnorm_gemma(x, in_norm_w, eps)
q = matmul(h_norm, wq)
k = matmul(h_norm, wk)
v = matmul(h_norm, wv)
q_norm = rmsnorm_gemma(q, q_norm_w, eps)
k_norm = rmsnorm_gemma(k, k_norm_w, eps)
q_rot = rope(q_norm, cos_t, sin_t)
k_rot = rope(k_norm, cos_t, sin_t)
s_past = softcap(mul_scalar(matmul(q_rot, transpose(k_cache)), inv_sqrt_d), attn_cap)
m_past = max_reduce(s_past)
s_curr = softcap(mul_scalar(matmul(q_rot, transpose(k_rot)), inv_sqrt_d), attn_cap)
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
ctx_curr = matmul(p_curr, v)
attn_ctx = add(ctx_past, ctx_curr)
attn_proj = matmul(attn_ctx, wo)
h_mid = add(rmsnorm_gemma(attn_proj, post_attn_norm_w, eps), x)
h_ffn_in = rmsnorm_gemma(h_mid, pre_ffn_norm_w, eps)
gate = matmul(h_ffn_in, w_gate)
up = matmul(h_ffn_in, w_up)
geglu_h = geglu(gate, up)
ffn_down = matmul(geglu_h, w_down)
out = add(rmsnorm_gemma(ffn_down, post_ffn_norm_w, eps), h_mid)
```
