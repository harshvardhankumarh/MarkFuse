# Fused Matmul + Bias + SiLU Kernel (Dedicated Matmul Unit)

- **Imports**: `custom_ops.md`

## Fused Kernel: fused_matmul_bias_silu
- **Inputs**: `a: f32[M, K]`, `b: f32[K, N]`, `bias: f32[N]`
- **Outputs**: `out: f32[M, N]`
- **Axes**: `M (parallel)`, `K (contract)`, `N (vectorizable)`
- **Description**: Dispatches `matmul(a, b)` to the dedicated hardware matmul unit, then streams the accumulator tile 1 SIMD vector at a time through `add(bias)` and multi-level `silu` (`silu -> sigmoid`) without DRAM roundtrips.

```kernel
acc = matmul(a, b)
h = add(acc, bias)
out = silu(h)
```
