"""Multi-level op expansion, SSA FusedGraphIR, DCE, and liveness/register analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

from .compute_units import CustomComputeUnitInterface
from .dtypes import get_dtype
from .md_parser import (
    AssignmentStmt,
    CallExpr,
    ConstExpr,
    CustomOpDef,
    Expr,
    FusedKernelDef,
    ParamArg,
    TensorArg,
    VarExpr,
)
from .primitives import get_primitive

ValueKind = Literal["vector", "scalar"]


@dataclass(frozen=True)
class IRValue:
    """SSA value in the flattened FusedGraphIR."""

    name: str
    kind: ValueKind
    dims: tuple[str, ...]
    is_const: bool = False
    const_val: float | None = None
    is_input: bool = False
    is_param: bool = False


@dataclass(frozen=True)
class IROp:
    """Single primitive operation in the flattened FusedGraphIR."""

    op: str
    args: tuple[str, ...]
    out: str
    out_kind: ValueKind
    out_dims: tuple[str, ...]
    kwargs: dict[str, str] = field(default_factory=dict)
    origin_chain: tuple[str, ...] = ()
    custom_unit: str | None = None


StageKind = Literal[
    "row",
    "matmul",
    "matmul_reduction",
    "slice_concat",
    "transpose",
    "split_heads",
    "merge_heads",
]


@dataclass(frozen=True)
class StageIR:
    """Single fused execution stage within a FusedGraphIR."""

    stage_id: int
    kind: StageKind
    ops: list[IROp]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    dims: tuple[str, ...]
    matmul_dims: tuple[str, str, str] | None = None
    transposed_rhs: dict[str, str] = field(default_factory=dict)
    head_axis: str | None = None


@dataclass
class FusedGraphIR:
    """Expanded, DCE'd, register-analyzed IR for one fused kernel."""

    name: str
    inputs: tuple[TensorArg, ...]
    outputs: tuple[TensorArg, ...]
    params: tuple[ParamArg, ...]
    parallel_axes: tuple[str, ...]
    vector_axis: str
    values: dict[str, IRValue]
    ops: list[IROp]
    output_bindings: dict[str, str]
    max_live_vectors: int
    register_slots: dict[str, int]
    has_reduction: bool
    expansion_traces: list[str]
    has_matmul: bool = False
    matmul_dims: tuple[str, str, str] | None = None
    custom_compute_units: tuple[str, ...] = ()
    stages: list[StageIR] = field(default_factory=list)
    dim_aliases: dict[str, str] = field(default_factory=dict)
    primary_dims: tuple[str, ...] = ()
    batch_axis: str | None = None
    group_batch_axes: tuple[str, ...] = ()
    arg_batch_dims: dict[str, str | None] = field(default_factory=dict)
    inner_primary_dims: tuple[str, ...] = ()
    strided_args: tuple[str, ...] = ()

    @property
    def dtype(self) -> str:
        return self.inputs[0].dtype

    @property
    def rank(self) -> int:
        if self.has_matmul:
            return 2
        in0 = self.inputs[0]
        if self.arg_batch_dims.get(in0.name) is not None:
            return max(1, in0.rank - 1)
        return in0.rank


class IRBuildError(ValueError):
    """Raised when op expansion or type/shape inference fails."""


def _is_half_of(half_dim: str, full_dim: str) -> bool:
    return half_dim == f"{full_dim}/2"


def _has_mixed_head_ops(kernel: FusedKernelDef) -> bool:
    """Return True when kernel body bridges 2D and 3D head-batched tensors via split_heads/merge_heads."""
    def _scan(e: Expr) -> bool:
        if isinstance(e, CallExpr):
            if e.op in ("split_heads", "merge_heads"):
                return True
            return any(_scan(a) for a in e.args)
        return False

    return any(_scan(stmt.expr) for stmt in kernel.body)


def _broadcast_dims(
    a: tuple[str, ...],
    b: tuple[str, ...],
    dim_aliases: dict[str, str] | None = None,
) -> tuple[str, ...]:
    if not a:
        return b
    if not b:
        return a
    if a == b:
        return a
    if len(a) == len(b) == 2 and a[0] == b[0]:
        ca, cb = a[1], b[1]
        if ca.endswith("/2") and not cb.endswith("/2"):
            if dim_aliases is not None:
                dim_aliases[ca] = cb
            return (a[0], cb)
        if cb.endswith("/2") and not ca.endswith("/2"):
            if dim_aliases is not None:
                dim_aliases[cb] = ca
            return (a[0], ca)
    if len(a) == len(b) == 3 and a[0] == b[0] and a[1] == b[1]:
        ca, cb = a[2], b[2]
        if ca.endswith("/2") and not cb.endswith("/2"):
            if dim_aliases is not None:
                dim_aliases[ca] = cb
            return (a[0], a[1], cb)
        if cb.endswith("/2") and not ca.endswith("/2"):
            if dim_aliases is not None:
                dim_aliases[cb] = ca
            return (a[0], a[1], ca)
    # Allow [M] broadcast with [M, N] or [N] broadcast with [M, N]
    if len(a) == 1 and len(b) == 2 and (a[0] == b[0] or a[0] == b[1]):
        return b
    if len(b) == 1 and len(a) == 2 and (b[0] == a[0] or b[0] == a[1]):
        return a
    # Allow [H, M] scalar broadcast with [H, M, N], or [M, D2] broadcast with [H, M, D2]
    if len(a) == 2 and len(b) == 3:
        if a == b[:2] or a == b[1:]:
            return b
        if a[0] == b[1]:
            if b[2].endswith("/2") and not a[1].endswith("/2"):
                if dim_aliases is not None:
                    dim_aliases[b[2]] = a[1]
                return (b[0], b[1], a[1])
            if a[1].endswith("/2") and not b[2].endswith("/2"):
                if dim_aliases is not None:
                    dim_aliases[a[1]] = b[2]
                return b
    if len(b) == 2 and len(a) == 3:
        if b == a[:2] or b == a[1:]:
            return a
        if b[0] == a[1]:
            if a[2].endswith("/2") and not b[1].endswith("/2"):
                if dim_aliases is not None:
                    dim_aliases[a[2]] = b[1]
                return (a[0], a[1], b[1])
            if b[1].endswith("/2") and not a[2].endswith("/2"):
                if dim_aliases is not None:
                    dim_aliases[b[1]] = a[2]
                return a
    raise IRBuildError(f"Incompatible shapes for broadcast: {a} vs {b}")


class _IRBuilder:
    def __init__(
        self,
        kernel: FusedKernelDef,
        custom_ops: dict[str, CustomOpDef],
        compute_units: Sequence[CustomComputeUnitInterface] = (),
    ) -> None:
        self.kernel = kernel
        self.custom_ops = custom_ops
        self.unit_by_name: dict[str, CustomComputeUnitInterface] = {u.name: u for u in compute_units}
        self.unit_by_op: dict[str, CustomComputeUnitInterface] = {}
        for u in compute_units:
            for op_name in u.ops:
                self.unit_by_op[op_name] = u
        self.values: dict[str, IRValue] = {}
        self.ops: list[IROp] = []
        self.counter = 0
        self.expansion_traces: list[str] = []
        self.dim_aliases: dict[str, str] = {}

        # Detect optional leading batch/head axis across whole-kernel batched kernels
        mixed_head = _has_mixed_head_ops(kernel)
        rank3_args = [a for a in (*kernel.inputs, *kernel.outputs) if a.rank >= 3]
        if mixed_head:
            self.batch_axis = None
            self.group_batch_axes = ()
            self.arg_batch_dims = {arg.name: None for arg in (*kernel.inputs, *kernel.outputs)}
            self.arg_inner_dims = {arg.name: arg.dims for arg in (*kernel.inputs, *kernel.outputs)}
            self.strided_args = tuple(a.name for a in rank3_args)
        else:
            batch_set: set[str] = set(kernel.batch_axes)
            if rank3_args:
                batch_set.update(a.dims[0] for a in rank3_args)
            self.batch_axis = (
                kernel.batch_axes[0]
                if kernel.batch_axes
                else (rank3_args[0].dims[0] if rank3_args else None)
            )
            group_axes: list[str] = []
            for a in (*kernel.inputs, *kernel.outputs):
                if a.rank >= 3 and a.dims[0] in batch_set and a.dims[0] != self.batch_axis:
                    if a.dims[0] not in group_axes:
                        group_axes.append(a.dims[0])
            self.group_batch_axes = tuple(group_axes)
            self.arg_batch_dims = {}
            self.arg_inner_dims = {}
            self.strided_args = ()
            for arg in (*kernel.inputs, *kernel.outputs):
                if self.batch_axis is not None and arg.rank >= 3 and arg.dims[0] in batch_set:
                    self.arg_batch_dims[arg.name] = arg.dims[0]
                    self.arg_inner_dims[arg.name] = arg.dims[1:]
                else:
                    self.arg_batch_dims[arg.name] = None
                    self.arg_inner_dims[arg.name] = arg.dims

        kernel_dtype = get_dtype(kernel.inputs[0].dtype).name
        for arg in (*kernel.inputs, *kernel.outputs):
            if get_dtype(arg.dtype).name != kernel_dtype:
                raise IRBuildError(
                    f"Kernel {kernel.name!r} mixes dtypes ({kernel_dtype} vs {arg.dtype} on {arg.name})"
                )

        for inp in kernel.inputs:
            self.values[inp.name] = IRValue(
                name=inp.name,
                kind="vector",
                dims=self.arg_inner_dims[inp.name],
                is_input=True,
            )
        for p in kernel.params:
            self.values[p.name] = IRValue(
                name=p.name,
                kind="scalar",
                dims=(),
                is_param=True,
            )

    def _fresh(self, hint: str = "v") -> str:
        clean = "".join(c if c.isalnum() or c == "_" else "_" for c in hint)
        name = f"%{clean}_{self.counter}"
        self.counter += 1
        return name

    def _const(self, val: float) -> str:
        name = self._fresh("c")
        self.values[name] = IRValue(
            name=name,
            kind="scalar",
            dims=(),
            is_const=True,
            const_val=val,
        )
        return name

    def _eval_expr(
        self,
        expr: Expr,
        env: dict[str, str],
        origin_chain: tuple[str, ...],
        active_stack: tuple[str, ...],
        active_unit: str | None = None,
    ) -> tuple[str, ...]:
        if isinstance(expr, ConstExpr):
            return (self._const(expr.value),)
        if isinstance(expr, VarExpr):
            if expr.name not in env:
                raise IRBuildError(f"Undefined variable {expr.name!r} in {' -> '.join(origin_chain)}")
            return (env[expr.name],)
        if isinstance(expr, CallExpr):
            flat_args: list[str] = []
            for a in expr.args:
                res = self._eval_expr(a, env, origin_chain, active_stack, active_unit=active_unit)
                if len(res) != 1:
                    raise IRBuildError(f"Nested call in {expr.op} must return 1 value")
                flat_args.append(res[0])

            prim = get_primitive(expr.op)
            if prim is not None:
                if len(flat_args) != prim.arity:
                    raise IRBuildError(
                        f"Primitive {expr.op!r} expects {prim.arity} args, got {len(flat_args)}"
                    )
                out_name = self._fresh(prim.canonical)
                arg_vals = [self.values[a] for a in flat_args]

                if prim.is_reduction:
                    src = arg_vals[0]
                    if "axis" in expr.kwargs:
                        axis = expr.kwargs["axis"]
                        if axis not in src.dims:
                            raise IRBuildError(f"Invalid reduction axis {axis!r} for shape {src.dims}")
                        # Remove last matching occurrence of axis (so square [M, M] -> [M])
                        idx_drop = len(src.dims) - 1 - src.dims[::-1].index(axis)
                        out_dims = src.dims[:idx_drop] + src.dims[idx_drop + 1 :]
                    else:
                        out_dims = src.dims[:-1]
                    out_kind: ValueKind = "scalar"
                elif prim.uses_matmul_unit:
                    lhs, rhs = arg_vals
                    if len(lhs.dims) == 2 and len(rhs.dims) == 2:
                        if lhs.dims[1] != rhs.dims[0]:
                            raise IRBuildError(f"matmul contraction axis mismatch: {lhs.dims} vs {rhs.dims}")
                        out_dims = (lhs.dims[0], rhs.dims[1])
                    elif len(lhs.dims) == 3 and len(rhs.dims) == 3:
                        if lhs.dims[2] != rhs.dims[1]:
                            raise IRBuildError(f"batched matmul contraction axis mismatch: {lhs.dims} vs {rhs.dims}")
                        out_dims = (lhs.dims[0], lhs.dims[1], rhs.dims[2])
                    else:
                        raise IRBuildError(
                            f"matmul expects 2D [M, K]@[K, N] or 3D [H, M, K]@[H, K, N], got {lhs.dims} and {rhs.dims}"
                        )
                    out_kind = "vector"
                elif prim.name == "split_heads":
                    src = arg_vals[0]
                    if len(src.dims) != 2:
                        raise IRBuildError(f"split_heads expects 2D tensor [M, H*D], got {src.dims}")
                    if "heads" not in expr.kwargs:
                        raise IRBuildError("split_heads requires `heads=<dim>` keyword argument")
                    heads_dim = expr.kwargs["heads"]
                    head_dim = expr.kwargs.get("head_dim", "D")
                    out_dims = (heads_dim, src.dims[0], head_dim)
                    out_kind = "vector"
                elif prim.name == "merge_heads":
                    src = arg_vals[0]
                    if len(src.dims) != 3:
                        raise IRBuildError(f"merge_heads expects 3D tensor [H, M, D], got {src.dims}")
                    out_col = expr.kwargs.get("out_dim", "HQ")
                    out_dims = (src.dims[1], out_col)
                    out_kind = "vector"
                elif prim.name == "transpose":
                    src = arg_vals[0]
                    if len(src.dims) == 2:
                        out_dims = (src.dims[1], src.dims[0])
                    elif len(src.dims) == 3:
                        out_dims = (src.dims[0], src.dims[2], src.dims[1])
                    else:
                        raise IRBuildError(f"transpose expects 2D or 3D tensor, got {src.dims}")
                    out_kind = "vector"
                elif prim.name in ("slice_lo", "slice_hi"):
                    src = arg_vals[0]
                    if len(src.dims) == 2:
                        half_d = self.dim_aliases.get(f"{src.dims[1]}/2", f"{src.dims[1]}/2")
                        out_dims = (src.dims[0], half_d)
                    elif len(src.dims) == 3:
                        half_d = self.dim_aliases.get(f"{src.dims[2]}/2", f"{src.dims[2]}/2")
                        out_dims = (src.dims[0], src.dims[1], half_d)
                    else:
                        raise IRBuildError(f"{prim.name} expects 2D or 3D tensor, got {src.dims}")
                    out_kind = "vector"
                elif prim.name == "concat":
                    a_v, b_v = arg_vals
                    if len(a_v.dims) != len(b_v.dims) or len(a_v.dims) not in (2, 3) or a_v.dims[:-1] != b_v.dims[:-1]:
                        raise IRBuildError(f"concat expects matching leading dims on 2D/3D tensors, got {a_v.dims}, {b_v.dims}")
                    full_col = None
                    last_a = a_v.dims[-1]
                    for k_alias, v_alias in self.dim_aliases.items():
                        if k_alias.endswith("/2") and (v_alias == last_a or k_alias == last_a):
                            full_col = k_alias[:-2]
                            break
                    if full_col is None and last_a.endswith("/2"):
                        full_col = last_a[:-2]
                    if full_col is None:
                        raise IRBuildError(f"Cannot infer full concatenated column dim from {a_v.dims} and {b_v.dims}")
                    out_dims = (*a_v.dims[:-1], full_col)
                    out_kind = "vector"
                else:
                    dims: tuple[str, ...] = ()
                    out_kind = "scalar"
                    for av in arg_vals:
                        dims = _broadcast_dims(dims, av.dims, self.dim_aliases)
                        if av.kind == "vector":
                            out_kind = "vector"
                    out_dims = dims

                self.values[out_name] = IRValue(name=out_name, kind=out_kind, dims=out_dims)
                self.ops.append(
                    IROp(
                        op=prim.canonical,
                        args=tuple(flat_args),
                        out=out_name,
                        out_kind=out_kind,
                        out_dims=out_dims,
                        kwargs=dict(expr.kwargs),
                        origin_chain=origin_chain,
                        custom_unit=active_unit,
                    )
                )
                return (out_name,)

            # Default (`use_custom_units=True`) takes both:
            # - unmarked ops match `unit_by_op` if available, else expand via Markdown body to nominal SIMD
            # - marked custom hardware ops (`is_hardware_unit` / `compute_unit`) require a matching unit
            direct_unit = self.unit_by_op.get(expr.op)
            op_def = self.custom_ops.get(expr.op)
            if op_def is not None and op_def.is_hardware_unit and (self.unit_by_op or self.unit_by_name):
                if op_def.compute_unit is not None:
                    if op_def.compute_unit not in self.unit_by_name:
                        raise IRBuildError(
                            f"Custom Op {op_def.name!r} is marked for hardware unit {op_def.compute_unit!r}, "
                            f"which is not registered on the target architecture"
                        )
                    direct_unit = self.unit_by_name[op_def.compute_unit]
                else:
                    direct_unit = self.unit_by_op.get(op_def.name) or self.unit_by_name.get(op_def.name)
                    if direct_unit is None:
                        raise IRBuildError(
                            f"Custom Op {op_def.name!r} is marked as a hardware unit, "
                            f"but no compute unit handles {op_def.name!r}"
                        )
            elif op_def is not None and op_def.is_hardware_unit and not op_def.body:
                raise IRBuildError(
                    f"Custom Op {op_def.name!r} is a hardware-only unit with no SIMD fallback body"
                )

            if direct_unit is not None:
                if op_def is not None and len(flat_args) != len(op_def.inputs):
                    raise IRBuildError(
                        f"Custom op {op_def.name!r} expects {len(op_def.inputs)} inputs, got {len(flat_args)}"
                    )
                out_name = self._fresh(expr.op)
                arg_vals = [self.values[a] for a in flat_args]
                dims: tuple[str, ...] = ()
                out_kind: ValueKind = "scalar"
                for av in arg_vals:
                    dims = _broadcast_dims(dims, av.dims)
                    if av.kind == "vector":
                        out_kind = "vector"
                self.values[out_name] = IRValue(name=out_name, kind=out_kind, dims=dims)
                self.ops.append(
                    IROp(
                        op=expr.op,
                        args=tuple(flat_args),
                        out=out_name,
                        out_kind=out_kind,
                        out_dims=dims,
                        kwargs=dict(expr.kwargs),
                        origin_chain=(*origin_chain, expr.op),
                        custom_unit=direct_unit.name,
                    )
                )
                return (out_name,)

            if op_def is not None:
                if not op_def.body:
                    raise IRBuildError(
                        f"Custom Op {op_def.name!r} has no ```kernel body for nominal SIMD lowering"
                    )
                return self._expand_custom_op(
                    op_def,
                    flat_args,
                    origin_chain,
                    active_stack,
                    active_unit=active_unit,
                )

            raise IRBuildError(f"Unknown op {expr.op!r} in {' -> '.join(origin_chain)}")

        raise IRBuildError(f"Unsupported expression AST: {expr!r}")

    def _expand_custom_op(
        self,
        op_def: CustomOpDef,
        arg_names: list[str],
        origin_chain: tuple[str, ...],
        active_stack: tuple[str, ...],
        active_unit: str | None = None,
    ) -> tuple[str, ...]:
        if op_def.name in active_stack:
            cycle = " -> ".join([*active_stack, op_def.name])
            raise IRBuildError(f"Recursive custom op cycle detected: {cycle}")
        if len(arg_names) != len(op_def.inputs):
            raise IRBuildError(
                f"Custom op {op_def.name!r} expects {len(op_def.inputs)} inputs, got {len(arg_names)}"
            )
        new_chain = (*origin_chain, op_def.name)
        new_stack = (*active_stack, op_def.name)
        self.expansion_traces.append(" -> ".join(new_chain))

        local_env: dict[str, str] = {}
        for formal, actual in zip(op_def.inputs, arg_names):
            local_env[formal] = actual
        for p in op_def.params:
            local_env[p.name] = self._const(p.default)

        for stmt in op_def.body:
            res = self._eval_expr(stmt.expr, local_env, new_chain, new_stack, active_unit=active_unit)
            if len(res) != len(stmt.targets):
                raise IRBuildError(
                    f"Line {stmt.line_no}: target count {len(stmt.targets)} != result count {len(res)}"
                )
            for t, v in zip(stmt.targets, res):
                local_env[t] = v

        missing = [o for o in op_def.outputs if o not in local_env]
        if missing:
            raise IRBuildError(f"Custom op {op_def.name!r} did not assign output(s): {missing}")
        return tuple(local_env[o] for o in op_def.outputs)

    def build(self) -> FusedGraphIR:
        env: dict[str, str] = {name: name for name in self.values}
        root_chain = (self.kernel.name,)
        for stmt in self.kernel.body:
            res = self._eval_expr(stmt.expr, env, root_chain, (self.kernel.name,))
            if len(res) != len(stmt.targets):
                raise IRBuildError(
                    f"Line {stmt.line_no}: target count {len(stmt.targets)} != result count {len(res)}"
                )
            for t, v in zip(stmt.targets, res):
                env[t] = v

        output_bindings: dict[str, str] = {}
        for out in self.kernel.outputs:
            if out.name not in env:
                raise IRBuildError(f"Kernel {self.kernel.name!r} never assigns output {out.name!r}")
            bound_name = env[out.name]
            output_bindings[out.name] = bound_name
            target_dims = self.arg_inner_dims[out.name]
            b_dims = self.values[bound_name].dims
            if (
                len(b_dims) == len(target_dims)
                and len(b_dims) in (2, 3)
                and b_dims[:-1] == target_dims[:-1]
                and b_dims[-1].endswith("/2")
                and not target_dims[-1].endswith("/2")
            ):
                # Record declared output half-dim (e.g. D) as an alias of source_dim/2 (e.g. D2/2)
                self.dim_aliases[target_dims[-1]] = b_dims[-1]

        # Dead-code elimination
        needed = set(output_bindings.values())
        live_ops: list[IROp] = []
        for op in reversed(self.ops):
            if op.out in needed:
                live_ops.append(op)
                needed.update(op.args)
        live_ops.reverse()

        # Liveness analysis & virtual vector register slot allocation
        last_use: dict[str, int] = {}
        for idx, op in enumerate(live_ops):
            for a in op.args:
                last_use[a] = idx
        for out_val in output_bindings.values():
            last_use[out_val] = len(live_ops)

        free_slots: list[int] = []
        next_slot = 0
        slots: dict[str, int] = {}
        live_vecs: set[str] = set()
        max_live = 0

        # Inputs are live from start if vector
        for inp in self.kernel.inputs:
            if inp.name in last_use:
                slot = free_slots.pop(0) if free_slots else next_slot
                if slot == next_slot:
                    next_slot += 1
                slots[inp.name] = slot
                live_vecs.add(inp.name)
        max_live = max(max_live, len(live_vecs))

        for idx, op in enumerate(live_ops):
            if op.out_kind == "vector":
                slot = free_slots.pop(0) if free_slots else next_slot
                if slot == next_slot:
                    next_slot += 1
                slots[op.out] = slot
                live_vecs.add(op.out)
            max_live = max(max_live, len(live_vecs))

            # Release values whose last use is at this op
            for a in op.args:
                if a in live_vecs and last_use.get(a, -1) <= idx:
                    live_vecs.remove(a)
                    free_slots.append(slots[a])
                    free_slots.sort()

        has_reduction = any(op.op in ("sum", "max_reduce", "min_reduce", "mean") for op in live_ops)
        matmul_ops = [op for op in live_ops if op.op == "matmul"]
        has_matmul = len(matmul_ops) > 0
        matmul_dims: tuple[str, str, str] | None = None
        if has_matmul:
            for mm in matmul_ops:
                lhs_val = self.values[mm.args[0]]
                rhs_val = self.values[mm.args[1]]
                if len(lhs_val.dims) == 2 and len(rhs_val.dims) == 2:
                    dims_tuple = (lhs_val.dims[0], lhs_val.dims[1], rhs_val.dims[1])
                elif len(lhs_val.dims) == 3 and len(rhs_val.dims) == 3:
                    dims_tuple = (lhs_val.dims[1], lhs_val.dims[2], rhs_val.dims[2])
                else:
                    raise IRBuildError("matmul operands must be 2D or 3D tensors")
                if matmul_dims is None:
                    matmul_dims = dims_tuple
                elif matmul_dims != dims_tuple:
                    # Multiple matmuls with distinct shapes are handled by multi-stage partitioning
                    pass
        dtype_spec = get_dtype(self.kernel.inputs[0].dtype)
        if not dtype_spec.is_float:
            float_only = {"exp", "log", "sqrt", "rsqrt", "tanh", "sin", "cos"}
            bad = [op.op for op in live_ops if op.op in float_only]
            if bad:
                raise IRBuildError(
                    f"Kernel {self.kernel.name!r} with dtype {dtype_spec.name} cannot use float-only ops: {sorted(set(bad))}"
                )

        used_custom_units: list[str] = []
        for op in live_ops:
            if op.custom_unit and op.custom_unit not in used_custom_units:
                used_custom_units.append(op.custom_unit)

        stages = _partition_stages(live_ops, self.values, output_bindings)

        # Ordered unique symbolic dimensions from kernel inputs & outputs (plus split_heads axis names)
        derived_half_dims = {k for k, v in self.dim_aliases.items() if v.endswith("/2")}
        inner_primary_dims: list[str] = []
        for arg in (*self.kernel.inputs, *self.kernel.outputs):
            for d in self.arg_inner_dims[arg.name]:
                if not d.endswith("/2") and d not in derived_half_dims and d not in inner_primary_dims:
                    inner_primary_dims.append(d)
        for op in live_ops:
            if op.op == "split_heads":
                for d in op.out_dims:
                    if not d.endswith("/2") and d not in derived_half_dims and d not in inner_primary_dims:
                        inner_primary_dims.append(d)

        primary_dims: list[str] = []
        if self.batch_axis is not None:
            primary_dims.append(self.batch_axis)
            for gd in self.group_batch_axes:
                if gd not in primary_dims:
                    primary_dims.append(gd)
        for d in inner_primary_dims:
            if d not in primary_dims:
                primary_dims.append(d)

        return FusedGraphIR(
            name=self.kernel.name,
            inputs=self.kernel.inputs,
            outputs=self.kernel.outputs,
            params=self.kernel.params,
            parallel_axes=self.kernel.parallel_axes,
            vector_axis=self.kernel.vector_axis,
            values=self.values,
            ops=live_ops,
            output_bindings=output_bindings,
            max_live_vectors=max_live,
            register_slots=slots,
            has_reduction=has_reduction,
            expansion_traces=self.expansion_traces,
            has_matmul=has_matmul,
            matmul_dims=matmul_dims,
            custom_compute_units=tuple(used_custom_units),
            stages=stages,
            dim_aliases=self.dim_aliases,
            primary_dims=tuple(primary_dims),
            batch_axis=self.batch_axis,
            group_batch_axes=self.group_batch_axes,
            arg_batch_dims=self.arg_batch_dims,
            inner_primary_dims=tuple(inner_primary_dims),
            strided_args=self.strided_args,
        )


def _partition_stages(
    live_ops: list[IROp],
    values: dict[str, IRValue],
    output_bindings: dict[str, str],
) -> list[StageIR]:
    """Partition live_ops DAG into fused execution stages."""
    if not live_ops:
        return []

    output_vals = set(output_bindings.values())
    consumers: dict[str, list[IROp]] = {}
    for op in live_ops:
        for a in op.args:
            consumers.setdefault(a, []).append(op)

    # Identify transpose ops that only feed matmul rhs (folded as b_transposed)
    elided_transposes: dict[str, str] = {}
    for op in live_ops:
        if op.op == "transpose" and op.out not in output_vals:
            cons = consumers.get(op.out, [])
            if cons and all(c.op == "matmul" and len(c.args) == 2 and c.args[1] == op.out for c in cons):
                elided_transposes[op.out] = op.args[0]

    filtered_ops = [op for op in live_ops if op.out not in elided_transposes]

    # Precompute reduction op names
    _red_names = ("sum", "max_reduce", "min_reduce", "mean")

    def _collect_stage_outputs(st_ops: list[IROp], remaining_ops: list[IROp]) -> tuple[str, ...]:
        needed_later: set[str] = set(output_vals)
        for rop in remaining_ops:
            for a in rop.args:
                needed_later.add(elided_transposes.get(a, a))
        outs: list[str] = []
        for op in st_ops:
            if op.out in needed_later and op.out not in outs:
                outs.append(op.out)
        return tuple(outs)

    def _collect_stage_inputs(st_ops: list[IROp], transposed_rhs: dict[str, str]) -> tuple[str, ...]:
        produced = {op.out for op in st_ops}
        ins: list[str] = []
        for op in st_ops:
            for idx, a in enumerate(op.args):
                real_a = transposed_rhs[a] if (op.op == "matmul" and idx == 1 and a in transposed_rhs) else a
                if real_a in produced:
                    continue
                v = values[real_a]
                if v.is_const or v.is_param:
                    continue
                if real_a not in ins:
                    ins.append(real_a)
        return tuple(ins)

    def _op_head_axis(op: IROp) -> str | None:
        if len(op.out_dims) == 3:
            return op.out_dims[0]
        if len(op.out_dims) == 2 and op.out_kind == "scalar":
            return op.out_dims[0]
        return None

    def _op_inner_dims(op: IROp) -> tuple[str, ...]:
        if len(op.out_dims) == 3:
            return op.out_dims[1:]
        if len(op.out_dims) == 2 and op.out_kind == "scalar":
            return op.out_dims[1:]
        return op.out_dims

    stages: list[StageIR] = []
    i = 0
    n_ops = len(filtered_ops)
    while i < n_ops:
        op = filtered_ops[i]
        op_h = _op_head_axis(op)

        # 0) Structural head split/merge stages
        if op.op == "split_heads":
            i += 1
            stages.append(
                StageIR(
                    stage_id=len(stages),
                    kind="split_heads",
                    ops=[op],
                    inputs=(op.args[0],),
                    outputs=(op.out,),
                    dims=op.out_dims,
                    head_axis=op.out_dims[0],
                )
            )
            continue

        if op.op == "merge_heads":
            i += 1
            stages.append(
                StageIR(
                    stage_id=len(stages),
                    kind="merge_heads",
                    ops=[op],
                    inputs=(op.args[0],),
                    outputs=(op.out,),
                    dims=op.out_dims,
                    head_axis=None,
                )
            )
            continue

        # 1) Slice / Slice-Concat fused stage (e.g. RoPE or gated slice_lo/slice_hi)
        if op.op in ("slice_lo", "slice_hi"):
            st_ops: list[IROp] = []
            slice_src_dims = values[op.args[0]].dims
            slice_dims: tuple[str, ...] | None = None
            while i < n_ops:
                cur = filtered_ops[i]
                if _op_head_axis(cur) != op_h or cur.op in ("matmul", "transpose", "split_heads", "merge_heads") or cur.op in _red_names:
                    break
                if len(st_ops) > 0 and cur.op in ("slice_lo", "slice_hi") and values[cur.args[0]].dims != slice_src_dims:
                    break
                st_ops.append(cur)
                i += 1
                if cur.op == "concat":
                    slice_dims = _op_inner_dims(cur)
                    # Stop if next op isn't part of the same slice/concat pair
                    if i >= n_ops or filtered_ops[i].op != "concat":
                        break
            if slice_dims is None:
                slice_dims = slice_src_dims[1:] if len(slice_src_dims) == 3 else slice_src_dims
            tr: dict[str, str] = {}
            stages.append(
                StageIR(
                    stage_id=len(stages),
                    kind="slice_concat",
                    ops=st_ops,
                    inputs=_collect_stage_inputs(st_ops, tr),
                    outputs=_collect_stage_outputs(st_ops, filtered_ops[i:]),
                    dims=slice_dims,
                    head_axis=op_h,
                )
            )
            continue

        # 2) Standalone transpose stage
        if op.op == "transpose":
            st_ops = [op]
            i += 1
            stages.append(
                StageIR(
                    stage_id=len(stages),
                    kind="transpose",
                    ops=st_ops,
                    inputs=(op.args[0],),
                    outputs=(op.out,),
                    dims=_op_inner_dims(op),
                    head_axis=op_h,
                )
            )
            continue

        # 3) Matmul (+ fused epilogue or fused reduction + epilogue) stage
        if op.op == "matmul":
            lhs0 = values[op.args[0]]
            rhs0 = values[op.args[1]]
            l_in = lhs0.dims[1:] if len(lhs0.dims) == 3 else lhs0.dims
            r_in = rhs0.dims[1:] if len(rhs0.dims) == 3 else rhs0.dims
            mm_dims = (l_in[0], l_in[1], r_in[1])
            out_shape = (mm_dims[0], mm_dims[2])
            st_ops = []
            tr = {}
            produced: set[str] = set()
            while i < n_ops:
                cur = filtered_ops[i]
                if cur.op != "matmul" or _op_head_axis(cur) != op_h:
                    break
                cl = values[cur.args[0]]
                cr = values[cur.args[1]]
                cl_in = cl.dims[1:] if len(cl.dims) == 3 else cl.dims
                cr_in = cr.dims[1:] if len(cr.dims) == 3 else cr.dims
                cur_mm_dims = (cl_in[0], cl_in[1], cr_in[1])
                if cur_mm_dims != mm_dims or cur.args[0] in produced or cur.args[1] in produced:
                    break
                if cur.args[1] in elided_transposes:
                    tr[cur.args[1]] = elided_transposes[cur.args[1]]
                st_ops.append(cur)
                produced.add(cur.out)
                i += 1

            # Absorb downstream elementwise and/or reduction ops on the same out_shape.
            # Note: 1D column-broadcast ops (e.g. `add(norm_w, 1.0)` with shape `(N,)`) stay in the stage.
            # When >1 matmul share the stage (e.g. Q/K/V or gate/up), only fuse pure elementwise epilogues (e.g. geglu).
            stage_has_red = False
            allow_red = len(st_ops) == 1
            seen_post_red_vec = False
            while i < n_ops:
                cur = filtered_ops[i]
                if _op_head_axis(cur) != op_h or cur.op in ("matmul", "transpose", "slice_lo", "slice_hi", "concat", "split_heads", "merge_heads"):
                    break
                if cur.op in _red_names and not allow_red:
                    break
                if not allow_red:
                    # Do not absorb an op like `mul(q, q)` if its only consumer is a reduction op
                    cur_cons = consumers.get(cur.out, [])
                    if cur_cons and any(c.op in _red_names for c in cur_cons):
                        break
                cur_in = _op_inner_dims(cur)
                if cur.out_kind == "vector" and cur_in != out_shape:
                    if not (len(cur_in) == 1 and cur_in[0] == out_shape[1]):
                        break
                is_col_helper = len(cur_in) == 1 and cur_in[0] == out_shape[1]
                if cur.op in _red_names:
                    if stage_has_red and not any(a in produced for a in cur.args):
                        break
                    stage_has_red = True
                elif seen_post_red_vec:
                    if not any(a in produced for a in cur.args) and not is_col_helper:
                        break
                if stage_has_red and cur.out_kind == "vector" and cur_in == out_shape:
                    seen_post_red_vec = True
                st_ops.append(cur)
                produced.add(cur.out)
                i += 1
                if stage_has_red and cur.out in output_vals:
                    if i < n_ops and filtered_ops[i].op in _red_names:
                        break

            kind: StageKind = "matmul_reduction" if stage_has_red else "matmul"
            stages.append(
                StageIR(
                    stage_id=len(stages),
                    kind=kind,
                    ops=st_ops,
                    inputs=_collect_stage_inputs(st_ops, tr),
                    outputs=_collect_stage_outputs(st_ops, filtered_ops[i:]),
                    dims=out_shape,
                    matmul_dims=mm_dims,
                    transposed_rhs=tr,
                    head_axis=op_h,
                )
            )
            continue

        # 4) Row / Elementwise (+ optional Reduction) stage
        st_ops = []
        produced = set()
        op_in = _op_inner_dims(op)
        stage_is_1d_row_scalar = (
            op.out_kind == "scalar" and op.op not in _red_names and len(op_in) == 1
        )
        stage_shape: tuple[str, ...] = (
            op_in if (op.out_kind == "vector" or stage_is_1d_row_scalar) else ()
        )
        seen_post_red_vec = False
        stage_reds: set[str] = set()
        while i < n_ops:
            cur = filtered_ops[i]
            if _op_head_axis(cur) != op_h or cur.op in ("matmul", "transpose", "slice_lo", "slice_hi", "concat", "split_heads", "merge_heads"):
                break
            cur_in = _op_inner_dims(cur)
            if stage_is_1d_row_scalar:
                if cur.out_kind != "scalar" or cur.op in _red_names or cur_in != stage_shape:
                    break
            if cur.out_kind == "vector":
                if not stage_shape or (len(stage_shape) == 1 and len(cur_in) == 2 and stage_shape[0] == cur_in[1]):
                    stage_shape = cur_in
                elif cur_in != stage_shape:
                    # Allow 1D column-broadcast ops like `add(w, 1.0)` inside a 2D (M, N) stage
                    if not (len(stage_shape) == 2 and len(cur_in) == 1 and cur_in[0] == stage_shape[1]):
                        break

            # Once post-reduction vector ops have begun, a new op that doesn't use the stage's reduction
            # starts a new stage (e.g. q_norm followed by k_norm)
            if seen_post_red_vec:
                uses_stage_red = any(a in produced for a in cur.args)
                is_col_helper = len(stage_shape) == 2 and len(cur_in) == 1 and cur_in[0] == stage_shape[1]
                if cur.op in _red_names:
                    if not uses_stage_red:
                        break
                elif not uses_stage_red and not is_col_helper:
                    break

            st_ops.append(cur)
            produced.add(cur.out)
            if cur.op in _red_names:
                stage_reds.add(cur.out)
            elif stage_reds and cur.out_kind == "vector" and cur_in == stage_shape:
                seen_post_red_vec = True
            i += 1

        stages.append(
            StageIR(
                stage_id=len(stages),
                kind="row",
                ops=st_ops,
                inputs=_collect_stage_inputs(st_ops, {}),
                outputs=_collect_stage_outputs(st_ops, filtered_ops[i:]),
                dims=stage_shape,
                head_axis=op_h,
            )
        )

    return stages


def build_fused_ir(
    kernel: FusedKernelDef,
    custom_ops: dict[str, CustomOpDef],
    compute_units: Sequence[CustomComputeUnitInterface] = (),
    use_custom_units: bool = True,
) -> FusedGraphIR:
    """Expand multi-level custom ops and construct an optimized FusedGraphIR."""
    units = compute_units if use_custom_units else ()
    return _IRBuilder(kernel, custom_ops, compute_units=units).build()
