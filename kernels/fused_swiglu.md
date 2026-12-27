# Fused SwiGLU + Bias + Residual Kernel

- **Imports**: `custom_ops.md`

## Fused Kernel: fused_swiglu_residual
- **Inputs**: `gate: f32[N]`, `up: f32[N]`, `bias: f32[N]`, `residual: f32[N]`
- **Outputs**: `out: f32[N]`
- **Params**: `alpha: f32 = 1.0`
- **Axes**: `N (vectorizable)`
- **Description**: Fuses bias add, multi-level SwiGLU (`swiglu -> silu -> sigmoid`), scalar scaling, and residual add in a single 1-SIMD-vector-at-a-time pass.

```kernel
biased = add(gate, bias)
glu = swiglu(biased, up)
out = fma(glu, alpha, residual)
```
