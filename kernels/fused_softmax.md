# Fused Softmax Kernel (Multi-Pass Reduction + Elementwise)

## Fused Kernel: fused_softmax
- **Inputs**: `x: f32[M, N]`
- **Outputs**: `out: f32[M, N]`
- **Axes**: `M (parallel)`, `N (vectorizable)`
- **Description**: Numerically stable row-wise softmax compiled via 3-pass 1-SIMD-vector loops without materializing intermediate tensors.

```kernel
row_max = max_reduce(x, axis=N)
shifted = sub(x, row_max)
ex = exp(shifted)
denom = sum(ex, axis=N)
out = div(ex, denom)
```
