"""Custom compute unit interface, safe expression evaluator, and declarative JSON unit."""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from dataclasses import dataclass
import math
from typing import Any, Callable

from .dtypes import get_dtype


@dataclass(frozen=True)
class MemoryRequirement:
    """Memory space, alignment, and processing granularity required by a compute unit."""

    bytes_required: int
    alignment_bytes: int = 16
    granularity_elements: int = 1

    def __post_init__(self) -> None:
        if self.bytes_required < 0:
            raise ValueError(f"bytes_required must be >= 0, got {self.bytes_required}")
        if self.alignment_bytes < 1:
            raise ValueError(f"alignment_bytes must be >= 1, got {self.alignment_bytes}")
        if self.granularity_elements < 1:
            raise ValueError(f"granularity_elements must be >= 1, got {self.granularity_elements}")

    @property
    def aligned_bytes(self) -> int:
        """Bytes rounded up to the unit's alignment boundary."""
        if self.bytes_required == 0:
            return 0
        return ((self.bytes_required + self.alignment_bytes - 1) // self.alignment_bytes) * self.alignment_bytes


@dataclass(frozen=True)
class ComputeUnitContext:
    """Scheduling context passed to custom compute unit memory/compute estimators."""

    dtype: str
    elem_bytes: int
    simd_lanes: int
    vector_bytes: int
    tile_vectors: int
    tile_elements: int
    n_elements: int
    num_cores: int
    active_threads: int
    m: int = 1
    n: int = 1
    k: int = 1

    def as_env(self) -> dict[str, float]:
        return {
            "elem_bytes": float(self.elem_bytes),
            "simd_lanes": float(self.simd_lanes),
            "vector_bytes": float(self.vector_bytes),
            "tile_vectors": float(self.tile_vectors),
            "tile_elements": float(self.tile_elements),
            "n_elements": float(self.n_elements),
            "num_cores": float(self.num_cores),
            "active_threads": float(self.active_threads),
            "m": float(self.m),
            "n": float(self.n),
            "k": float(self.k),
        }


_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "min": lambda *xs: float(min(xs)),
    "max": lambda *xs: float(max(xs)),
    "ceil": lambda x: float(math.ceil(x)),
    "floor": lambda x: float(math.floor(x)),
    "abs": lambda x: float(abs(x)),
    "sqrt": lambda x: float(math.sqrt(x)),
    "log2": lambda x: float(math.log2(x)),
    "align_up": lambda x, a: float(((int(math.ceil(x)) + int(a) - 1) // int(a)) * int(a)),
}

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: float(a // b),
    ast.Mod: lambda a, b: float(a % b),
    ast.Pow: lambda a, b: float(a**b),
}


def evaluate_compute_expr(expr: str, env: dict[str, float]) -> float:
    """Safely evaluate an arithmetic memory or compute-size expression."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression {expr!r}: {exc}") from exc

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"Unknown variable {node.id!r} in expression {expr!r}")
            return float(env[node.id])
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return val
            if isinstance(node.op, ast.USub):
                return -val
            raise ValueError(f"Unsupported unary op in {expr!r}")
        if isinstance(node, ast.BinOp):
            op_fn = _BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported binary op {type(node.op).__name__} in {expr!r}")
            return op_fn(_eval(node.left), _eval(node.right))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError(f"Unsupported function call in {expr!r}")
            if node.keywords:
                raise ValueError(f"Keyword arguments not supported in {expr!r}")
            args = [_eval(a) for a in node.args]
            return _SAFE_FUNCS[node.func.id](*args)
        raise ValueError(f"Unsupported syntax {type(node).__name__} in expression {expr!r}")

    return float(_eval(tree))


class CustomComputeUnitInterface(ABC):
    """Interface for target-specific custom compute units (SFUs, accelerators, custom engines)."""

    name: str
    ops: tuple[str, ...]
    supported_dtypes: tuple[str, ...]
    supports_dma_overlap: bool = True
    compute_size_expr_desc: str = ""
    c_source: str | None = None
    obj_path: str | None = None

    @property
    def interface_symbol(self) -> str:
        """C/MLIR interface symbol prefix called by the compiler (`<sym>_vec` / `<sym>_scalar`)."""
        return f"fk_unit_{self.name}"

    @abstractmethod
    def memory_requirement(self, ctx: ComputeUnitContext) -> MemoryRequirement:
        """Return scratchpad/buffer bytes, alignment, and element granularity required."""

    @abstractmethod
    def compute_size(self, ctx: ComputeUnitContext) -> float:
        """Return compute size (cycles for the scheduled tile/granularity in ctx)."""

    def supports_dtype(self, dtype: str) -> bool:
        return get_dtype(dtype).name in self.supported_dtypes


@dataclass(frozen=True)
class DeclarativeComputeUnit(CustomComputeUnitInterface):
    """Custom compute unit driven by declarative JSON fields (memory + compute_size_expr)."""

    name: str
    ops: tuple[str, ...]
    memory_bytes: int | None
    memory_expr: str | None
    alignment_bytes: int
    granularity_elements: int
    compute_size_expr: str
    supported_dtypes: tuple[str, ...] = ("f16", "f32", "int8", "int32", "int64")
    supports_dma_overlap: bool = True
    symbol_name: str | None = None
    c_source: str | None = None
    obj_path: str | None = None

    @property
    def interface_symbol(self) -> str:
        return self.symbol_name or f"fk_unit_{self.name}"

    def __post_init__(self) -> None:
        if self.memory_bytes is None and not self.memory_expr:
            raise ValueError(f"Custom compute unit {self.name!r} requires `memory_bytes` or `memory_expr`")
        if not self.compute_size_expr:
            raise ValueError(f"Custom compute unit {self.name!r} requires `compute_size_expr`")

    @property
    def compute_size_expr_desc(self) -> str:
        return self.compute_size_expr

    def memory_requirement(self, ctx: ComputeUnitContext) -> MemoryRequirement:
        env = ctx.as_env()
        env["granularity_elements"] = float(self.granularity_elements)
        env["alignment_bytes"] = float(self.alignment_bytes)
        if self.memory_expr:
            req_bytes = int(math.ceil(evaluate_compute_expr(self.memory_expr, env)))
        else:
            assert self.memory_bytes is not None
            req_bytes = int(self.memory_bytes)
        return MemoryRequirement(
            bytes_required=req_bytes,
            alignment_bytes=self.alignment_bytes,
            granularity_elements=self.granularity_elements,
        )

    def compute_size(self, ctx: ComputeUnitContext) -> float:
        mem = self.memory_requirement(ctx)
        env = ctx.as_env()
        env["granularity_elements"] = float(mem.granularity_elements)
        env["alignment_bytes"] = float(mem.alignment_bytes)
        env["memory_bytes"] = float(mem.aligned_bytes)
        return evaluate_compute_expr(self.compute_size_expr, env)


def parse_declarative_compute_unit(raw: dict[str, Any]) -> DeclarativeComputeUnit:
    """Parse a declarative custom compute unit entry from architecture JSON."""
    from .dtypes import normalize_dtype

    mem = raw.get("memory", {})
    raw_bytes = mem.get("bytes", raw.get("memory_bytes"))
    raw_expr = mem.get("expr", raw.get("memory_expr"))
    alignment = int(mem.get("alignment_bytes", raw.get("alignment_bytes", 16)))
    granularity = int(mem.get("granularity_elements", raw.get("granularity_elements", 1)))
    ops_raw = raw.get("ops", [raw["name"]])
    dtypes_raw = raw.get("supported_dtypes", ["f16", "f32", "int8", "int32", "int64"])

    return DeclarativeComputeUnit(
        name=str(raw["name"]),
        ops=tuple(str(o) for o in ops_raw),
        memory_bytes=int(raw_bytes) if raw_bytes is not None else None,
        memory_expr=str(raw_expr) if raw_expr is not None else None,
        alignment_bytes=alignment,
        granularity_elements=granularity,
        compute_size_expr=str(raw["compute_size_expr"]),
        supported_dtypes=tuple(normalize_dtype(d) for d in dtypes_raw),
        supports_dma_overlap=bool(raw.get("supports_dma_overlap", True)),
        symbol_name=str(raw["interface_symbol"]) if "interface_symbol" in raw else None,
        c_source=str(raw["c_source"]) if "c_source" in raw else None,
        obj_path=str(raw["obj_path"]) if "obj_path" in raw else None,
    )
