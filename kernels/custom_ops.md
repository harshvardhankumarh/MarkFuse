# Multi-Level Custom Ops Library

These reusable custom operations are composed hierarchically from Level-0 SIMD primitives
(`add`, `sub`, `mul`, `div`, `neg`, `exp`, `tanh`, `rsqrt`, `max`, etc.).

## Custom Op: sigmoid
- **Inputs**: `x`
- **Outputs**: `y`
- **Description**: Level-1 custom op implementing `1 / (1 + exp(-x))`

```kernel
e = exp(neg(x))
y = div(1.0, add(1.0, e))
```

## Custom Op: silu
- **Inputs**: `x`
- **Outputs**: `y`
- **Description**: Level-2 custom op composing `sigmoid` (`x * sigmoid(x)`)

```kernel
s = sigmoid(x)
y = mul(x, s)
```

## Custom Op: gelu_tanh
- **Inputs**: `x`
- **Outputs**: `y`
- **Description**: Level-1 custom op implementing tanh-approximated GELU

```kernel
x3 = mul(x, mul(x, x))
inner = mul(0.79788456, fma(0.044715, x3, x))
y = mul(0.5, mul(x, add(1.0, tanh(inner))))
```

## Custom Op: swiglu
- **Inputs**: `gate`, `up`
- **Outputs**: `out`
- **Description**: Level-3 custom op composing `silu` (`silu(gate) * up`)

```kernel
g = silu(gate)
out = mul(g, up)
```

## Custom Op: geglu
- **Inputs**: `gate`, `up`
- **Outputs**: `out`
- **Description**: Level-2 custom op composing `gelu_tanh` for Gemma 4 GeGLU FFN (`gelu_tanh(gate) * up`)

```kernel
g = gelu_tanh(gate)
out = mul(g, up)
```

## Custom Op: softcap
- **Inputs**: `x`, `cap`
- **Outputs**: `out`
- **Description**: Level-1 custom op for Gemma logit/attention soft-capping (`cap * tanh(x / cap)`)

```kernel
scaled = div(x, cap)
out = mul(tanh(scaled), cap)
```

## Custom Op: rmsnorm_gemma
- **Inputs**: `x`, `w`, `eps`
- **Outputs**: `y`
- **Description**: Level-1 custom op for Gemma 4 RMSNorm with `(1 + w)` scaling

```kernel
sq = mul(x, x)
mean_sq = mean(sq)
inv_rms = rsqrt(add(mean_sq, eps))
y = mul(mul(x, inv_rms), add(w, 1.0))
```

## Custom Op: rope
- **Inputs**: `x`, `cos_t`, `sin_t`
- **Outputs**: `y`
- **Description**: Level-1 custom op for RoPE / proportional p-RoPE rotation across half-head slices

```kernel
x0 = slice_lo(x)
x1 = slice_hi(x)
y0 = sub(mul(x0, cos_t), mul(x1, sin_t))
y1 = add(mul(x1, cos_t), mul(x0, sin_t))
y = concat(y0, y1)
```

## Custom Op: softmax
- **Inputs**: `x`
- **Outputs**: `probs`
- **Description**: Level-1 custom op for numerically stable row-wise softmax

```kernel
row_max = max_reduce(x)
ex = exp(sub(x, row_max))
denom = sum(ex)
probs = div(ex, denom)
```


