"""SIMD-portable PyTorch-style primitive operations (Level 0)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

OpKind = Literal["unary", "binary", "ternary", "reduction", "matmul", "shape"]


@dataclass(frozen=True)
class PrimitiveSpec:
    """Metadata and scheduling cost model for a SIMD-portable primitive op."""

    name: str
    kind: OpKind
    arity: int
    compute_cycles: int
    is_reduction: bool = False
    uses_matmul_unit: bool = False
    canonical_name: str | None = None

    @property
    def canonical(self) -> str:
        return self.canonical_name or self.name


PRIMITIVES: dict[str, PrimitiveSpec] = {
    # Unary elementwise
    "neg": PrimitiveSpec("neg", "unary", 1, compute_cycles=1),
    "abs": PrimitiveSpec("abs", "unary", 1, compute_cycles=1),
    "exp": PrimitiveSpec("exp", "unary", 1, compute_cycles=12),
    "log": PrimitiveSpec("log", "unary", 1, compute_cycles=14),
    "sqrt": PrimitiveSpec("sqrt", "unary", 1, compute_cycles=8),
    "rsqrt": PrimitiveSpec("rsqrt", "unary", 1, compute_cycles=6),
    "tanh": PrimitiveSpec("tanh", "unary", 1, compute_cycles=16),
    "sin": PrimitiveSpec("sin", "unary", 1, compute_cycles=14),
    "cos": PrimitiveSpec("cos", "unary", 1, compute_cycles=14),
    "relu": PrimitiveSpec("relu", "unary", 1, compute_cycles=1),
    "causal_mask": PrimitiveSpec("causal_mask", "unary", 1, compute_cycles=1),
    # Binary elementwise (supports vector-vector and vector-scalar broadcast)
    "add": PrimitiveSpec("add", "binary", 2, compute_cycles=1),
    "sub": PrimitiveSpec("sub", "binary", 2, compute_cycles=1),
    "mul": PrimitiveSpec("mul", "binary", 2, compute_cycles=1),
    "div": PrimitiveSpec("div", "binary", 2, compute_cycles=6),
    "max": PrimitiveSpec("max", "binary", 2, compute_cycles=1),
    "min": PrimitiveSpec("min", "binary", 2, compute_cycles=1),
    # Explicit scalar-broadcast aliases for PyTorch-style naming
    "add_scalar": PrimitiveSpec("add_scalar", "binary", 2, compute_cycles=1, canonical_name="add"),
    "sub_scalar": PrimitiveSpec("sub_scalar", "binary", 2, compute_cycles=1, canonical_name="sub"),
    "mul_scalar": PrimitiveSpec("mul_scalar", "binary", 2, compute_cycles=1, canonical_name="mul"),
    "div_scalar": PrimitiveSpec("div_scalar", "binary", 2, compute_cycles=6, canonical_name="div"),
    # Ternary elementwise
    "fma": PrimitiveSpec("fma", "ternary", 3, compute_cycles=1),
    "clamp": PrimitiveSpec("clamp", "ternary", 3, compute_cycles=2),
    # Vector reductions along inner/specified axis
    "sum": PrimitiveSpec("sum", "reduction", 1, compute_cycles=2, is_reduction=True),
    "max_reduce": PrimitiveSpec("max_reduce", "reduction", 1, compute_cycles=2, is_reduction=True),
    "min_reduce": PrimitiveSpec("min_reduce", "reduction", 1, compute_cycles=2, is_reduction=True),
    "mean": PrimitiveSpec("mean", "reduction", 1, compute_cycles=3, is_reduction=True),
    # Dedicated Matmul Unit primitive
    "matmul": PrimitiveSpec("matmul", "matmul", 2, compute_cycles=1, uses_matmul_unit=True),
    # Tensor shape/view primitives for multi-stage fusion (RoPE, Attention K^T, Head Split/Merge)
    "transpose": PrimitiveSpec("transpose", "shape", 1, compute_cycles=1),
    "slice_lo": PrimitiveSpec("slice_lo", "shape", 1, compute_cycles=0),
    "slice_hi": PrimitiveSpec("slice_hi", "shape", 1, compute_cycles=0),
    "concat": PrimitiveSpec("concat", "shape", 2, compute_cycles=0),
    "split_heads": PrimitiveSpec("split_heads", "shape", 1, compute_cycles=0),
    "merge_heads": PrimitiveSpec("merge_heads", "shape", 1, compute_cycles=0),
}


def get_primitive(name: str) -> PrimitiveSpec | None:
    """Return PrimitiveSpec if name is a built-in primitive."""
    return PRIMITIVES.get(name)


def list_primitives() -> list[str]:
    """Return sorted list of canonical primitive names."""
    return sorted(PRIMITIVES.keys())
