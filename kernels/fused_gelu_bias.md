# Fused Bias + GELU + Residual Kernel

- **Imports**: `custom_ops.md`

## Fused Kernel: fused_gelu_bias_residual
- **Inputs**: `x: f32[N]`, `bias: f32[N]`, `residual: f32[N]`
- **Outputs**: `out: f32[N]`
- **Axes**: `N (vectorizable)`
- **Description**: Fuses bias addition, tanh-GELU activation, and residual skip connection in vector registers.

```kernel
h = add(x, bias)
g = gelu_tanh(h)
out = add(g, residual)
```
