# vLLM Drop-In Custom Ops Compiled from Markdown

- **Imports**: `custom_ops.md`

## Fused Kernel: vllm_rms_norm
- **Inputs**: `x: f32[M, N]`, `weight: f32[N]`
- **Outputs**: `out: f32[M, N]`
- **Params**: `eps: f32 = 1e-6`
- **Axes**: `M (parallel)`, `N (vectorizable)`
- **Description**: Drop-in replacement for vLLM `RMSNorm` (`forward_native` / `_custom_ops.rms_norm`).

```kernel
sq = mul(x, x)
mean_sq = mean(sq, axis=N)
inv_rms = rsqrt(add_scalar(mean_sq, eps))
out = mul(mul(x, inv_rms), weight)
```

## Fused Kernel: vllm_fused_add_rms_norm
- **Inputs**: `x: f32[M, N]`, `residual: f32[M, N]`, `weight: f32[N]`
- **Outputs**: `out: f32[M, N]`, `out_res: f32[M, N]`
- **Params**: `eps: f32 = 1e-6`
- **Axes**: `M (parallel)`, `N (vectorizable)`
- **Description**: Drop-in replacement for vLLM `fused_add_rms_norm`: fuses residual add + RMSNorm returning `(normed, updated_residual)`.

```kernel
out_res = add(x, residual)
sq = mul(out_res, out_res)
mean_sq = mean(sq, axis=N)
inv_rms = rsqrt(add_scalar(mean_sq, eps))
out = mul(mul(out_res, inv_rms), weight)
```

## Fused Kernel: vllm_silu_and_mul
- **Inputs**: `gate: f32[N]`, `up: f32[N]`
- **Outputs**: `out: f32[N]`
- **Axes**: `N (vectorizable)`
- **Description**: Drop-in replacement for vLLM `SiluAndMul` (`silu(gate) * up`).

```kernel
out = swiglu(gate, up)
```

## Fused Kernel: vllm_gelu_and_mul
- **Inputs**: `gate: f32[N]`, `up: f32[N]`
- **Outputs**: `out: f32[N]`
- **Axes**: `N (vectorizable)`
- **Description**: Drop-in replacement for vLLM `GeluAndMul` (`gelu_tanh(gate) * up`).

```kernel
out = geglu(gate, up)
```

## Fused Kernel: vllm_silu_and_mul_fused
- **Inputs**: `x: f32[M, D2]`
- **Outputs**: `out: f32[M, D]`
- **Description**: Zero-copy `[M, 2D]` drop-in for vLLM `SiluAndMul` (`swiglu(slice_lo(x), slice_hi(x))`).

```kernel
out = swiglu(slice_lo(x), slice_hi(x))
```

## Fused Kernel: vllm_gelu_and_mul_fused
- **Inputs**: `x: f32[M, D2]`
- **Outputs**: `out: f32[M, D]`
- **Description**: Zero-copy `[M, 2D]` drop-in for vLLM `GeluAndMul` (`geglu(slice_lo(x), slice_hi(x))`).

```kernel
out = geglu(slice_lo(x), slice_hi(x))
```

## Fused Kernel: vllm_rotary_embedding
- **Inputs**: `q: f32[M, D]`, `k: f32[M, D]`, `cos_t: f32[M, D2]`, `sin_t: f32[M, D2]`
- **Outputs**: `q_out: f32[M, D]`, `k_out: f32[M, D]`
- **Description**: Drop-in replacement for vLLM `RotaryEmbedding` NeoX-style half-dim rotation across Q and K in one kernel.

```kernel
q_out = rope(q, cos_t, sin_t)
k_out = rope(k, cos_t, sin_t)
```
