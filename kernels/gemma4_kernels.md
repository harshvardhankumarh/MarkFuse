# Gemma 4 Inference Fused Kernels (SIMD + Dedicated Matmul Unit)

- **Imports**: `custom_ops.md`

## Fused Kernel: gemma4_rmsnorm_unit
- **Inputs**: `x: f32[M, N]`, `weight: f32[N]`
- **Outputs**: `out: f32[M, N]`
- **Params**: `eps: f32 = 1e-6`
- **Axes**: `M (parallel)`, `N (vectorizable)`
- **Description**: Gemma 4 RMSNorm (and QK-Norm) with `(1 + weight)` scaling on SIMD.

```kernel
sq = mul(x, x)
mean_sq = mean(sq, axis=N)
inv_rms = rsqrt(add_scalar(mean_sq, eps))
scale = add_scalar(weight, 1.0)
out = mul(mul(x, inv_rms), scale)
```

## Fused Kernel: gemma4_rmsnorm_residual
- **Inputs**: `x: f32[M, N]`, `weight: f32[N]`, `residual: f32[M, N]`
- **Outputs**: `out: f32[M, N]`
- **Params**: `eps: f32 = 1e-6`
- **Axes**: `M (parallel)`, `N (vectorizable)`
- **Description**: Gemma 4 post-norm RMSNorm fused with residual skip connection on SIMD.

```kernel
sq = mul(x, x)
mean_sq = mean(sq, axis=N)
inv_rms = rsqrt(add_scalar(mean_sq, eps))
scale = add_scalar(weight, 1.0)
normed = mul(mul(x, inv_rms), scale)
out = add(normed, residual)
```

## Fused Kernel: gemma4_rope
- **Inputs**: `x0: f32[M, D2]`, `x1: f32[M, D2]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`
- **Outputs**: `y0: f32[M, D2]`, `y1: f32[M, D2]`
- **Axes**: `M (parallel)`, `D2 (vectorizable)`
- **Description**: Fused Gemma 4 RoPE / proportional p-RoPE rotation across half-head vectors on SIMD.

```kernel
y0 = sub(mul(x0, cos_t), mul(x1, sin_t))
y1 = add(mul(x1, cos_t), mul(x0, sin_t))
```

## Fused Kernel: gemma4_proj_linear
- **Inputs**: `x: f32[M, K]`, `w: f32[K, N]`
- **Outputs**: `out: f32[M, N]`
- **Axes**: `M (parallel)`, `K (contract)`, `N (vectorizable)`
- **Description**: Gemma 4 linear projection (Q/K/V/O/LM-head) dispatched to the dedicated matmul unit.

```kernel
out = matmul(x, w)
```

## Fused Kernel: gemma4_attn_score_softcap
- **Inputs**: `q: f32[M, D]`, `k_t: f32[D, S]`
- **Outputs**: `out: f32[M, S]`
- **Params**: `inv_sqrt_d: f32 = 0.0625`, `attn_cap: f32 = 50.0`
- **Axes**: `M (parallel)`, `D (contract)`, `S (vectorizable)`
- **Description**: Fused Gemma 4 attention score (`Q @ K^T` on matmul unit) + scaling + tanh soft-capping (on SIMD).

```kernel
raw = matmul(q, k_t)
scaled = mul_scalar(raw, inv_sqrt_d)
out = softcap(scaled, attn_cap)
```

## Fused Kernel: gemma4_softcap_softmax
- **Inputs**: `logits: f32[M, N]`
- **Outputs**: `probs: f32[M, N]`
- **Params**: `cap: f32 = 30.0`
- **Axes**: `M (parallel)`, `N (vectorizable)`
- **Description**: Fused Gemma 4 logit soft-capping (`cap * tanh(x / cap)`) + numerically stable softmax on SIMD without materializing intermediate capped logits.

```kernel
capped = softcap(logits, cap)
row_max = max_reduce(capped, axis=N)
ex = exp(sub(capped, row_max))
denom = sum(ex, axis=N)
probs = div(ex, denom)
```

## Fused Kernel: gemma4_geglu_ffn
- **Inputs**: `x: f32[M, K]`, `w_gate: f32[K, N]`, `w_up: f32[K, N]`
- **Outputs**: `out: f32[M, N]`
- **Axes**: `M (parallel)`, `K (contract)`, `N (vectorizable)`
- **Description**: Dual-matmul fused Gemma 4 GeGLU projection: executes `gate = x @ w_gate` and `up = x @ w_up` on the dedicated matmul unit and fuses `geglu(gate, up) -> gelu_tanh(gate) * up` on SIMD directly from accumulator tiles.

```kernel
gate = matmul(x, w_gate)
up = matmul(x, w_up)
out = geglu(gate, up)
```
