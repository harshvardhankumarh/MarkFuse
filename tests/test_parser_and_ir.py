"""Tests for Markdown DSL parsing and multi-level custom-op expansion into FusedGraphIR."""

from pathlib import Path
import pytest

from fused_kernel.ir import IRBuildError, build_fused_ir
from fused_kernel.md_parser import MarkdownParseError, parse_markdown_file

ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = ROOT / "kernels"


def test_parse_multi_level_custom_ops_and_expansion():
    mod = parse_markdown_file(KERNELS_DIR / "fused_swiglu.md")
    assert {"sigmoid", "silu", "gelu_tanh", "swiglu"} <= set(mod.custom_ops.keys())
    assert "fused_swiglu_residual" in mod.kernels

    ir = build_fused_ir(mod.kernels["fused_swiglu_residual"], mod.custom_ops)
    assert ir.name == "fused_swiglu_residual"
    assert not ir.has_reduction
    assert ir.max_live_vectors <= 8
    # Verify multi-level origin chain is preserved
    assert any("swiglu -> silu -> sigmoid" in trace for trace in ir.expansion_traces)
    # All ops lowered strictly to primitives
    op_names = [op.op for op in ir.ops]
    assert "exp" in op_names
    assert "fma" in op_names
    assert "swiglu" not in op_names


def test_parse_reduction_kernel_rmsnorm():
    mod = parse_markdown_file(KERNELS_DIR / "fused_rmsnorm.md")
    ir = build_fused_ir(mod.kernels["fused_rmsnorm"], mod.custom_ops)
    assert ir.has_reduction
    assert ir.rank == 2
    assert ir.parallel_axes == ("M",)
    assert ir.vector_axis == "N"


def test_cycle_detection_in_custom_ops(tmp_path: Path):
    md = tmp_path / "cycle.md"
    md.write_text(
        """
## Custom Op: op_a
- **Inputs**: `x`
- **Outputs**: `y`

```kernel
y = op_b(x)
```

## Custom Op: op_b
- **Inputs**: `x`
- **Outputs**: `y`

```kernel
y = op_a(x)
```

## Fused Kernel: bad_k
- **Inputs**: `x: f32[N]`
- **Outputs**: `y: f32[N]`

```kernel
y = op_a(x)
```
""",
        encoding="utf-8",
    )
    mod = parse_markdown_file(md)
    with pytest.raises(IRBuildError, match="cycle"):
        build_fused_ir(mod.kernels["bad_k"], mod.custom_ops)


def test_missing_import_raises(tmp_path: Path):
    md = tmp_path / "bad_imp.md"
    md.write_text("- **Imports**: `does_not_exist.md`\n", encoding="utf-8")
    with pytest.raises(MarkdownParseError, match="not found"):
        parse_markdown_file(md)


def test_supported_and_unsupported_dtypes(tmp_path: Path):
    bad_md = tmp_path / "bad_dtype.md"
    bad_md.write_text(
        """
## Fused Kernel: k_f64
- **Inputs**: `x: f64[N]`
- **Outputs**: `y: f64[N]`

```kernel
y = add(x, 1.0)
```
""",
        encoding="utf-8",
    )
    with pytest.raises(MarkdownParseError, match="Unsupported dtype"):
        parse_markdown_file(bad_md)

    int_float_op = tmp_path / "bad_int_op.md"
    int_float_op.write_text(
        """
## Fused Kernel: k_int_exp
- **Inputs**: `x: int32[N]`
- **Outputs**: `y: int32[N]`

```kernel
y = exp(x)
```
""",
        encoding="utf-8",
    )
    mod = parse_markdown_file(int_float_op)
    with pytest.raises(IRBuildError, match="float-only"):
        build_fused_ir(mod.kernels["k_int_exp"], mod.custom_ops)


def test_matmul_ir_and_shape_validation(tmp_path: Path):
    mod = parse_markdown_file(KERNELS_DIR / "fused_matmul_bias_silu.md")
    ir = build_fused_ir(mod.kernels["fused_matmul_bias_silu"], mod.custom_ops)
    assert ir.has_matmul
    assert ir.matmul_dims == ("M", "K", "N")
    assert any("silu -> sigmoid" in tr for tr in ir.expansion_traces)

    bad_mm = tmp_path / "bad_mm.md"
    bad_mm.write_text(
        """
## Fused Kernel: mm_mismatch
- **Inputs**: `a: f32[M, K]`, `b: f32[P, N]`
- **Outputs**: `out: f32[M, N]`

```kernel
out = matmul(a, b)
```
""",
        encoding="utf-8",
    )
    mod2 = parse_markdown_file(bad_mm)
    with pytest.raises(IRBuildError, match="contraction axis mismatch"):
        build_fused_ir(mod2.kernels["mm_mismatch"], mod2.custom_ops)


def test_hardware_unit_mark_and_bodyless_custom_op(tmp_path: Path):
    from fused_kernel.arch import load_arch_spec

    arch_m4 = load_arch_spec(ROOT / "configs" / "apple_m4_neon.json")
    md = tmp_path / "marked_hw_op.md"
    md.write_text(
        """
## Custom Op: my_hw_gelu
- **Inputs**: `x`
- **Outputs**: `y`
- **Hardware Unit**: `sfu_gelu_lut`

## Custom Op: my_flag_gelu
- **Inputs**: `x`
- **Outputs**: `y`
- **Hardware Unit**: true

## Fused Kernel: k_hw
- **Inputs**: `x: f32[N]`
- **Outputs**: `out: f32[N]`

```kernel
out = my_hw_gelu(x)
```
""",
        encoding="utf-8",
    )
    mod = parse_markdown_file(md)
    assert mod.custom_ops["my_hw_gelu"].is_hardware_unit
    assert mod.custom_ops["my_hw_gelu"].compute_unit == "sfu_gelu_lut"
    assert mod.custom_ops["my_hw_gelu"].body == ()
    assert mod.custom_ops["my_flag_gelu"].is_hardware_unit
    assert mod.custom_ops["my_flag_gelu"].compute_unit is None

    # Default builds with the marked hardware unit interface
    ir = build_fused_ir(
        mod.kernels["k_hw"],
        mod.custom_ops,
        compute_units=arch_m4.custom_compute_units,
    )
    assert ir.custom_compute_units == ("sfu_gelu_lut",)
    assert ir.ops[0].custom_unit == "sfu_gelu_lut"

    # Without fallback body, simd-only mode raises a clear error
    with pytest.raises(IRBuildError, match="no SIMD fallback"):
        build_fused_ir(mod.kernels["k_hw"], mod.custom_ops, use_custom_units=False)

    # Missing target unit for marked op raises IRBuildError
    md_missing = tmp_path / "missing_hw.md"
    md_missing.write_text(
        """
## Custom Op: bad_hw
- **Inputs**: `x`
- **Outputs**: `y`
- **Hardware Unit**: `nonexistent_unit`

## Fused Kernel: k_bad
- **Inputs**: `x: f32[N]`
- **Outputs**: `out: f32[N]`

```kernel
out = bad_hw(x)
```
""",
        encoding="utf-8",
    )
    mod_m = parse_markdown_file(md_missing)
    with pytest.raises(IRBuildError, match="not registered"):
        build_fused_ir(mod_m.kernels["k_bad"], mod_m.custom_ops, compute_units=arch_m4.custom_compute_units)



