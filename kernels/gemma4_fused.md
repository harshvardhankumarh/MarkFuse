# Gemma 4 Deeply Fused Inference Kernels (SIMD + Dedicated Matmul Unit)

- **Imports**: `custom_ops.md`

## Fused Kernel: gemma4_rmsnorm_unit
- **Inputs**: `x: f32[M, N]`, `weight: f32[N]`
- **Outputs**: `out: f32[M, N]`
- **Params**: `eps: f32 = 1e-6`
- **Axes**: `M (parallel)`, `N (vectorizable)`
- **Description**: Gemma 4 pre-norm / final-norm RMSNorm with `(1 + weight)` scaling on SIMD.

```kernel
sq = mul(x, x)
mean_sq = mean(sq, axis=N)
inv_rms = rsqrt(add_scalar(mean_sq, eps))
scale = add_scalar(weight, 1.0)
out = mul(mul(x, inv_rms), scale)
```

## Fused Kernel: gemma4_qk_norm_rope
- **Inputs**: `x0: f32[M, D2]`, `x1: f32[M, D2]`, `w0: f32[D2]`, `w1: f32[D2]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`
- **Outputs**: `y0: f32[M, D2]`, `y1: f32[M, D2]`
- **Params**: `eps: f32 = 1e-6`, `head_dim: f32 = 64.0`
- **Axes**: `M (parallel)`, `D2 (vectorizable)`
- **Description**: Fuses Gemma 4 QK-Norm (`RMSNorm` with `1 + w` across full head dim) and RoPE / proportional p-RoPE rotation in one SIMD kernel.

```kernel
s0 = sum(mul(x0, x0), axis=D2)
s1 = sum(mul(x1, x1), axis=D2)
mean_sq = div_scalar(add(s0, s1), head_dim)
inv_rms = rsqrt(add_scalar(mean_sq, eps))
n0 = mul(mul(x0, inv_rms), add_scalar(w0, 1.0))
n1 = mul(mul(x1, inv_rms), add_scalar(w1, 1.0))
y0 = sub(mul(n0, cos_t), mul(n1, sin_t))
y1 = add(mul(n1, cos_t), mul(n0, sin_t))
```

## Fused Kernel: gemma4_proj_linear
- **Inputs**: `x: f32[M, K]`, `w: f32[K, N]`
- **Outputs**: `out: f32[M, N]`
- **Axes**: `M (parallel)`, `K (contract)`, `N (vectorizable)`
- **Description**: Gemma 4 linear projection (Q/K/V/Attn-V) dispatched to the dedicated matmul unit.

```kernel
out = matmul(x, w)
```

## Fused Kernel: gemma4_attn_score_softcap_softmax
- **Inputs**: `q: f32[M, D]`, `k_t: f32[D, S]`
- **Outputs**: `probs: f32[M, S]`
- **Params**: `inv_sqrt_d: f32 = 0.125`, `attn_cap: f32 = 50.0`
- **Axes**: `M (parallel)`, `D (contract)`, `S (vectorizable)`
- **Description**: Fully fused Gemma 4 attention weights: `Q @ K^T` on the dedicated matmul unit + scaling + `softcap` + numerically stable `softmax` on SIMD without materializing `[M, S]` score tensors in DRAM.

```kernel
raw = matmul(q, k_t)
scaled = mul_scalar(raw, inv_sqrt_d)
capped = softcap(scaled, attn_cap)
row_max = max_reduce(capped, axis=S)
ex = exp(sub(capped, row_max))
denom = sum(ex, axis=S)
probs = div(ex, denom)
```

## Fused Kernel: gemma4_proj_postnorm_residual
- **Inputs**: `x: f32[M, K]`, `w: f32[K, N]`, `norm_w: f32[N]`, `residual: f32[M, N]`
- **Outputs**: `out: f32[M, N]`
- **Params**: `eps: f32 = 1e-6`
- **Axes**: `M (parallel)`, `K (contract)`, `N (vectorizable)`
- **Description**: Fuses Gemma 4 O-projection or FFN down-projection (`matmul` on matmul unit) + post-norm `RMSNorm(1 + norm_w)` + residual skip connection (on SIMD) without intermediate DRAM traffic.

```kernel
proj = matmul(x, w)
sq = mul(proj, proj)
mean_sq = mean(sq, axis=N)
inv_rms = rsqrt(add_scalar(mean_sq, eps))
normed = mul(mul(proj, inv_rms), add_scalar(norm_w, 1.0))
out = add(normed, residual)
```

## Fused Kernel: gemma4_geglu_ffn
- **Inputs**: `x: f32[M, K]`, `w_gate: f32[K, N]`, `w_up: f32[K, N]`
- **Outputs**: `out: f32[M, N]`
- **Axes**: `M (parallel)`, `K (contract)`, `N (vectorizable)`
- **Description**: Dual-matmul fused Gemma 4 GeGLU projection (`x @ w_gate`, `x @ w_up` on matmul unit + `geglu` on SIMD).

```kernel
gate = matmul(x, w_gate)
up = matmul(x, w_up)
out = geglu(gate, up)
```

## Fused Kernel: gemma4_lmhead_softcap_softmax
- **Inputs**: `h: f32[M, K]`, `lm_head: f32[K, V]`
- **Outputs**: `probs: f32[M, V]`
- **Params**: `cap: f32 = 30.0`
- **Axes**: `M (parallel)`, `K (contract)`, `V (vectorizable)`
- **Description**: Fuses Gemma 4 LM-head projection (`matmul` on matmul unit) + final logit `softcap(30.0)` + `softmax` on SIMD in one fused kernel.

```kernel
logits = matmul(h, lm_head)
capped = softcap(logits, cap)
row_max = max_reduce(capped, axis=V)
ex = exp(sub(capped, row_max))
denom = sum(ex, axis=V)
probs = div(ex, denom)
```
