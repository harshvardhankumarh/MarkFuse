# Fused RMSNorm Kernel (Row-Wise Reduction + Elementwise)

## Fused Kernel: fused_rmsnorm
- **Inputs**: `x: f32[M, N]`, `weight: f32[N]`
- **Outputs**: `out: f32[M, N]`
- **Params**: `eps: f32 = 1e-5`
- **Axes**: `M (parallel)`, `N (vectorizable)`
- **Description**: Fused 2-pass row-wise RMSNorm across M parallel rows, 1 SIMD vector at a time.

```kernel
sq = mul(x, x)
mean_sq = mean(sq, axis=N)
inv_rms = rsqrt(add_scalar(mean_sq, eps))
normed = mul(x, inv_rms)
out = mul(normed, weight)
```
