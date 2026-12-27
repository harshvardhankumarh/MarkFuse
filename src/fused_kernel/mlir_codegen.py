"""MLIR code generator targeting 1-SIMD-vector-at-a-time loops with prefetch overlap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .compute_units import CustomComputeUnitInterface
from .dtypes import get_dtype
from .ir import FusedGraphIR, IROp, StageIR
from .scheduler import KernelSchedule


@dataclass(frozen=True)
class _PassPlan:
    reduction_op: IROp | None
    ops: list[IROp]
    target_vals: tuple[str, ...]


def _collect_slice(
    root_vals: Sequence[str],
    op_by_out: dict[str, IROp],
    available_scalars: set[str],
) -> list[IROp]:
    """Return topological list of ops needed to compute root_vals, stopping at inputs/available_scalars."""
    visited: set[str] = set()
    ordered: list[IROp] = []

    def dfs(val: str) -> None:
        if val in visited or val in available_scalars:
            return
        op = op_by_out.get(val)
        if op is None:
            return
        visited.add(val)
        for a in op.args:
            dfs(a)
        ordered.append(op)

    for rv in root_vals:
        dfs(rv)
    return ordered


def get_matmul_epilogue_slot_shapes(
    ir: FusedGraphIR, schedule: KernelSchedule
) -> list[tuple[str, str]]:
    """Return [(M_dim, N_dim), ...] epilogue scratch shapes when hardware matmul unit runs multi-stage matmul."""
    if not (schedule.is_multi_stage and schedule.uses_matmul_unit and ir.dtype in ("f32", "f16")):
        return []
    slot_shapes: list[tuple[str, str]] = []
    for st in ir.stages:
        if st.head_axis is not None:
            continue
        if st.kind not in ("matmul", "matmul_reduction") or st.matmul_dims is None:
            continue
        m_dim_s, _, n_dim_s = st.matmul_dims
        mm_ops = [op for op in st.ops if op.op == "matmul"]
        has_epilogue = (st.kind == "matmul_reduction") or any(op.op != "matmul" for op in st.ops)
        if not has_epilogue:
            continue
        for mm_op in mm_ops:
            if mm_op.out not in st.outputs and mm_op.out not in schedule.tensor_to_pool:
                slot_shapes.append((m_dim_s, n_dim_s))
    return slot_shapes


def _plan_passes(ir: FusedGraphIR) -> list[_PassPlan]:
    """Split IR into reduction pass(es) and a final fused elementwise pass."""
    op_by_out = {op.out: op for op in ir.ops}
    available_scalars: set[str] = {
        name for name, v in ir.values.items() if v.is_const or v.is_param
    }
    # Inputs with 1D outer-only dims (e.g. [M] on [M, N] kernel) are row scalars
    if ir.rank == 2:
        outer_axis = ir.matmul_dims[0] if ir.matmul_dims else ir.inputs[0].dims[0]
        for inp in ir.inputs:
            if inp.dims == (outer_axis,):
                available_scalars.add(inp.name)
    # Treat matmul outputs as already-materialized (in accum tiles or row L1 scratchpad)
    for op in ir.ops:
        if op.op == "matmul":
            available_scalars.add(op.out)

    passes: list[_PassPlan] = []
    for op in ir.ops:
        if op.op in ("sum", "max_reduce", "min_reduce", "mean"):
            # Compute any pure-scalar prerequisites before this reduction
            slice_ops = _collect_slice(op.args, op_by_out, available_scalars)
            passes.append(
                _PassPlan(
                    reduction_op=op,
                    ops=slice_ops,
                    target_vals=op.args,
                )
            )
            available_scalars.add(op.out)
        elif op.out_kind == "scalar":
            # Scalar op whose dependencies are all available scalars -> evaluated inline between passes
            if all(a in available_scalars for a in op.args):
                available_scalars.add(op.out)

    out_roots = [ir.output_bindings[o.name] for o in ir.outputs]
    final_ops = _collect_slice(out_roots, op_by_out, available_scalars)
    passes.append(
        _PassPlan(
            reduction_op=None,
            ops=final_ops,
            target_vals=tuple(out_roots),
        )
    )
    return passes


class _MLIREmitter:
    def __init__(
        self,
        ir: FusedGraphIR,
        schedule: KernelSchedule,
        custom_units: Sequence[CustomComputeUnitInterface] = (),
    ) -> None:
        self.ir = ir
        self.sched = schedule
        self.custom_units = {u.name: u for u in custom_units}
        self.cu_plans = {cu.name: cu for cu in schedule.custom_unit_plans}
        self.cu_ptrs: dict[str, str] = {}
        self.cu_decls: dict[tuple[str, int, bool], str] = {}
        self.cu_lanes_i64: dict[int, str] = {}
        self.dt = get_dtype(ir.dtype)
        self.mlir_ty = self.dt.mlir_type
        self.is_float = self.dt.is_float
        self.W = schedule.simd_lanes
        self.vec_ty = f"vector<{self.W}x{self.mlir_ty}>"
        self.lines: list[str] = []
        self.indent = 0
        self.tmp_id = 0
        self.scalar_consts: dict[tuple[float | int, str], str] = {}
        self.vec_consts: dict[tuple[float | int, str], str] = {}
        self.func_const_lines: list[str] = []
        self.helper_decls: dict[str, str] = {}

    def _emit(self, line: str) -> None:
        self.lines.append(("  " * self.indent) + line)

    def _fresh(self, prefix: str = "t") -> str:
        name = f"%{prefix}_{self.tmp_id}"
        self.tmp_id += 1
        return name

    def _format_const(self, val: float | int) -> str:
        if not self.is_float:
            return str(int(val))
        fval = float(val)
        if float(int(fval)) == fval:
            return f"{fval:.1f}"
        return f"{fval:.8g}" if ("." in repr(fval) or "e" in repr(fval).lower()) else f"{fval}.0"

    def _get_scalar_const(self, val: float | int, env: dict[str, str]) -> str:
        val_key: float | int = int(val) if not self.is_float else float(val)
        key = (val_key, self.mlir_ty)
        if key not in self.scalar_consts:
            cname = self._fresh("sc")
            self.func_const_lines.append(
                f"    {cname} = arith.constant {self._format_const(val_key)} : {self.mlir_ty}"
            )
            self.scalar_consts[key] = cname
        return self.scalar_consts[key]

    def _get_vec_zero(self) -> str:
        return self._get_vec_const(0 if not self.is_float else 0.0)

    def _get_vec_const(self, val: float | int) -> str:
        val_key: float | int = int(val) if not self.is_float else float(val)
        key = (val_key, self.vec_ty)
        if key not in self.vec_consts:
            cname = self._fresh("vc")
            self.func_const_lines.append(
                f"    {cname} = arith.constant dense<{self._format_const(val_key)}> : {self.vec_ty}"
            )
            self.vec_consts[key] = cname
        return self.vec_consts[key]

    def _resolve_scalar(self, ir_name: str, scalar_env: dict[str, str]) -> str:
        if ir_name in scalar_env:
            return scalar_env[ir_name]
        v = self.ir.values[ir_name]
        if v.is_const:
            assert v.const_val is not None
            return self._get_scalar_const(v.const_val, scalar_env)
        raise KeyError(f"Scalar value {ir_name!r} not in scalar_env")

    def _resolve_vec(self, ir_name: str, vec_env: dict[str, str], scalar_env: dict[str, str]) -> str:
        if ir_name in vec_env:
            return vec_env[ir_name]
        v = self.ir.values[ir_name]
        if v.is_const:
            assert v.const_val is not None
            return self._get_vec_const(v.const_val)
        if ir_name in scalar_env:
            s = scalar_env[ir_name]
            sp = self._fresh("bcast")
            self._emit(f"{sp} = vector.broadcast {s} : {self.mlir_ty} to {self.vec_ty}")
            vec_env[ir_name] = sp
            return sp
        raise KeyError(f"Vector value {ir_name!r} not resolved")

    def _get_cu_scratch_ptr(self, unit_name: str) -> str:
        if unit_name in self.cu_ptrs:
            return self.cu_ptrs[unit_name]
        plan = self.cu_plans[unit_name]
        ptr = self._fresh(f"cu_ptr_{unit_name}")
        if plan.aligned_bytes <= 0:
            self.func_const_lines.append(f"    {ptr} = llvm.mlir.zero : !llvm.ptr")
        else:
            buf = self._fresh(f"cu_buf_{unit_name}")
            idx = self._fresh(f"cu_idx_{unit_name}")
            i64 = self._fresh(f"cu_i64_{unit_name}")
            self.func_const_lines.append(
                f"    {buf} = memref.alloca() {{alignment = {plan.alignment_bytes} : i64}} : memref<{plan.aligned_bytes}xi8>"
            )
            self.func_const_lines.append(
                f"    {idx} = memref.extract_aligned_pointer_as_index {buf} : memref<{plan.aligned_bytes}xi8> -> index"
            )
            self.func_const_lines.append(f"    {i64} = arith.index_cast {idx} : index to i64")
            self.func_const_lines.append(f"    {ptr} = llvm.inttoptr {i64} : i64 to !llvm.ptr")
        self.cu_ptrs[unit_name] = ptr
        return ptr

    def _get_i64_const(self, val: int) -> str:
        if val not in self.cu_lanes_i64:
            cname = self._fresh(f"c{val}_i64")
            self.func_const_lines.append(f"    {cname} = arith.constant {val} : i64")
            self.cu_lanes_i64[val] = cname
        return self.cu_lanes_i64[val]

    def _alloc_dma_pingpong(self, chunk_elems: int, prefix: str = "dma") -> tuple[str, str]:
        """Allocate a ping-pong (2 * chunk) L1 scratchpad buffer cast to memref<?xT> + 2-slot DMA tag."""
        raw = self._fresh(f"{prefix}_raw")
        casted = self._fresh(f"{prefix}_buf")
        tag = self._fresh(f"{prefix}_tag")
        total = 2 * chunk_elems
        mem_ty = self.dt.mlir_type
        self.func_const_lines.extend([
            f"    {raw} = memref.alloca() : memref<{total}x{mem_ty}>",
            f"    {casted} = memref.cast {raw} : memref<{total}x{mem_ty}> to memref<?x{mem_ty}>",
            f"    {tag} = memref.alloca() : memref<2xi32>",
        ])
        return casted, tag

    def _emit_dma_start(
        self, src: str, soff: str, dst: str, doff: str, cnt: str, tag: str, toff: str
    ) -> None:
        mty = f"memref<?x{self.dt.mlir_type}>"
        self._emit(
            f"memref.dma_start {src}[{soff}], {dst}[{doff}], {cnt}, {tag}[{toff}] : {mty}, {mty}, memref<2xi32>"
        )

    def _emit_dma_wait(self, tag: str, toff: str, cnt: str) -> None:
        self._emit(f"memref.dma_wait {tag}[{toff}], {cnt} : memref<2xi32>")

    def _memref_to_ptr(self, memref_ssa: str, elem_off_ssa: str | None = None) -> str:
        """Extract raw aligned element pointer from a 1D memref<?xT> as !llvm.ptr (with optional element offset)."""
        idx = self._fresh("mptr_idx")
        self._emit(f"{idx} = memref.extract_aligned_pointer_as_index {memref_ssa} : memref<?x{self.mlir_ty}> -> index")
        if elem_off_ssa is not None:
            c_bytes = self._fresh("mptr_eb")
            boff = self._fresh("mptr_boff")
            sum_idx = self._fresh("mptr_sum")
            self._emit(f"{c_bytes} = arith.constant {self.dt.bytes} : index")
            self._emit(f"{boff} = arith.muli {elem_off_ssa}, {c_bytes} : index")
            self._emit(f"{sum_idx} = arith.addi {idx}, {boff} : index")
            idx = sum_idx
        i64 = self._fresh("mptr_i64")
        ptr = self._fresh("mptr")
        self._emit(f"{i64} = arith.index_cast {idx} : index to i64")
        self._emit(f"{ptr} = llvm.inttoptr {i64} : i64 to !llvm.ptr")
        return ptr

    def _add_opt_off(self, idx_var: str, base_off: str | None) -> str:
        if base_off is None:
            return idx_var
        res = self._fresh("boff_idx")
        self._emit(f"{res} = arith.addi {idx_var}, {base_off} : index")
        return res

    def _emit_thread_range(
        self, total_ssa: str, tid_ssa: str, nworkers_ssa: str, c0: str, c1: str
    ) -> tuple[str, str]:
        """Balanced [start, end) work partition across workers for any total >= 0."""
        q = self._fresh("tq")
        rem = self._fresh("trem")
        lt = self._fresh("tlt")
        off_lt = self._fresh("toff_lt")
        base = self._fresh("tbase")
        start = self._fresh("ts")
        inc = self._fresh("tinc")
        cnt = self._fresh("tcnt")
        end = self._fresh("te")
        self._emit(f"{q} = arith.divui {total_ssa}, {nworkers_ssa} : index")
        self._emit(f"{rem} = arith.remui {total_ssa}, {nworkers_ssa} : index")
        self._emit(f"{lt} = arith.cmpi ult, {tid_ssa}, {rem} : index")
        self._emit(f"{off_lt} = arith.select {lt}, {tid_ssa}, {rem} : index")
        self._emit(f"{base} = arith.muli {tid_ssa}, {q} : index")
        self._emit(f"{start} = arith.addi {base}, {off_lt} : index")
        self._emit(f"{inc} = arith.select {lt}, {c1}, {c0} : index")
        self._emit(f"{cnt} = arith.addi {q}, {inc} : index")
        self._emit(f"{end} = arith.addi {start}, {cnt} : index")
        return start, end

    def _emit_vec_thread_range(
        self, total_ssa: str, tid_ssa: str, nworkers_ssa: str, c0: str, c1: str, cW: str
    ) -> tuple[str, str]:
        """SIMD-vector-aligned [col_start, col_end) partition assigning scalar tail to last worker."""
        n_vecs = self._fresh("nv")
        self._emit(f"{n_vecs} = arith.divui {total_ssa}, {cW} : index")
        vs, ve = self._emit_thread_range(n_vecs, tid_ssa, nworkers_ssa, c0, c1)
        cs = self._fresh("vcs")
        ce_vec = self._fresh("vce_v")
        last_tid = self._fresh("ltid")
        is_last = self._fresh("is_last")
        ce = self._fresh("vce")
        self._emit(f"{cs} = arith.muli {vs}, {cW} : index")
        self._emit(f"{ce_vec} = arith.muli {ve}, {cW} : index")
        self._emit(f"{last_tid} = arith.subi {nworkers_ssa}, {c1} : index")
        self._emit(f"{is_last} = arith.cmpi eq, {tid_ssa}, {last_tid} : index")
        self._emit(f"{ce} = arith.select {is_last}, {total_ssa}, {ce_vec} : index")
        return cs, ce

    def _emit_primitive(
        self,
        op: IROp,
        args: list[str],
        is_vec: bool,
        row_var: str | None = None,
        col_var: str | None = None,
    ) -> str:
        ty = self.vec_ty if is_vec else self.mlir_ty
        out = self._fresh(op.op)
        name = op.op
        if op.custom_unit:
            plan = self.cu_plans[op.custom_unit]
            sym = f"{plan.interface_symbol}_{'vec' if is_vec else 'scalar'}"
            ptr = self._get_cu_scratch_ptr(op.custom_unit)
            n_i64 = self._get_i64_const(self.W if is_vec else 1)
            arg_tys = [ty] * len(args) + ["!llvm.ptr", "i64"]
            decl_key = (sym, len(args), is_vec)
            if decl_key not in self.cu_decls:
                self.cu_decls[decl_key] = f"  func.func private @{sym}({', '.join(arg_tys)}) -> {ty}"
            call_args = [*args, ptr, n_i64]
            self._emit(
                f"{out} = func.call @{sym}({', '.join(call_args)}) : ({', '.join(arg_tys)}) -> {ty}"
            )
            return out
        if self.is_float:
            if name == "neg":
                self._emit(f"{out} = arith.negf {args[0]} : {ty}")
            elif name == "abs":
                self._emit(f"{out} = math.absf {args[0]} : {ty}")
            elif name in ("exp", "log", "sqrt", "rsqrt", "tanh", "sin", "cos"):
                if self.mlir_ty == "f16":
                    src_f32 = self._fresh(f"{name}_src32")
                    res_f32 = self._fresh(f"{name}_res32")
                    ty32 = f"vector<{self.W}xf32>" if is_vec else "f32"
                    self._emit(f"{src_f32} = arith.extf {args[0]} : {ty} to {ty32}")
                    self._emit(f"{res_f32} = math.{name} {src_f32} : {ty32}")
                    self._emit(f"{out} = arith.truncf {res_f32} : {ty32} to {ty}")
                else:
                    self._emit(f"{out} = math.{name} {args[0]} : {ty}")
            elif name == "relu":
                zero = self._get_vec_zero() if is_vec else self._get_scalar_const(0.0, {})
                self._emit(f"{out} = arith.maximumf {args[0]}, {zero} : {ty}")
            elif name == "causal_mask":
                assert row_var is not None and col_var is not None, "causal_mask requires 2D row/col loop indices"
                neg_inf_val = -65504.0 if self.mlir_ty == "f16" else -1.0e9
                neg_inf_s = self._get_scalar_const(neg_inf_val, {})
                if is_vec:
                    neg_inf_v = self._get_vec_const(neg_inf_val)
                    r_i32 = self._fresh("cm_ri")
                    c_i32 = self._fresh("cm_ci")
                    rv = self._fresh("cm_rv")
                    cv_base = self._fresh("cm_cvb")
                    step_lit = ", ".join(str(k) for k in range(self.W))
                    step_v = self._fresh("cm_step")
                    cv = self._fresh("cm_cv")
                    mask = self._fresh("cm_mask")
                    self._emit(f"{r_i32} = arith.index_cast {row_var} : index to i32")
                    self._emit(f"{c_i32} = arith.index_cast {col_var} : index to i32")
                    self._emit(f"{rv} = vector.broadcast {r_i32} : i32 to vector<{self.W}xi32>")
                    self._emit(f"{cv_base} = vector.broadcast {c_i32} : i32 to vector<{self.W}xi32>")
                    self._emit(f"{step_v} = arith.constant dense<[{step_lit}]> : vector<{self.W}xi32>")
                    self._emit(f"{cv} = arith.addi {cv_base}, {step_v} : vector<{self.W}xi32>")
                    self._emit(f"{mask} = arith.cmpi sgt, {cv}, {rv} : vector<{self.W}xi32>")
                    self._emit(f"{out} = arith.select {mask}, {neg_inf_v}, {args[0]} : vector<{self.W}xi1>, {ty}")
                else:
                    mask_s = self._fresh("cm_ms")
                    self._emit(f"{mask_s} = arith.cmpi ugt, {col_var}, {row_var} : index")
                    self._emit(f"{out} = arith.select {mask_s}, {neg_inf_s}, {args[0]} : {ty}")
            elif name == "add":
                self._emit(f"{out} = arith.addf {args[0]}, {args[1]} : {ty}")
            elif name == "sub":
                self._emit(f"{out} = arith.subf {args[0]}, {args[1]} : {ty}")
            elif name == "mul":
                self._emit(f"{out} = arith.mulf {args[0]}, {args[1]} : {ty}")
            elif name == "div":
                self._emit(f"{out} = arith.divf {args[0]}, {args[1]} : {ty}")
            elif name == "max":
                self._emit(f"{out} = arith.maximumf {args[0]}, {args[1]} : {ty}")
            elif name == "min":
                self._emit(f"{out} = arith.minimumf {args[0]}, {args[1]} : {ty}")
            elif name == "fma":
                self._emit(f"{out} = math.fma {args[0]}, {args[1]}, {args[2]} : {ty}")
            elif name == "clamp":
                t = self._fresh("clamp_lo")
                self._emit(f"{t} = arith.maximumf {args[0]}, {args[1]} : {ty}")
                self._emit(f"{out} = arith.minimumf {t}, {args[2]} : {ty}")
            else:
                raise ValueError(f"Unsupported op in MLIR codegen: {name}")
        else:
            if name == "neg":
                zero = self._get_vec_zero() if is_vec else self._get_scalar_const(0, {})
                self._emit(f"{out} = arith.subi {zero}, {args[0]} : {ty}")
            elif name == "abs":
                self._emit(f"{out} = math.absi {args[0]} : {ty}")
            elif name == "relu":
                zero = self._get_vec_zero() if is_vec else self._get_scalar_const(0, {})
                self._emit(f"{out} = arith.maxsi {args[0]}, {zero} : {ty}")
            elif name == "add":
                self._emit(f"{out} = arith.addi {args[0]}, {args[1]} : {ty}")
            elif name == "sub":
                self._emit(f"{out} = arith.subi {args[0]}, {args[1]} : {ty}")
            elif name == "mul":
                self._emit(f"{out} = arith.muli {args[0]}, {args[1]} : {ty}")
            elif name == "div":
                self._emit(f"{out} = arith.divsi {args[0]}, {args[1]} : {ty}")
            elif name == "max":
                self._emit(f"{out} = arith.maxsi {args[0]}, {args[1]} : {ty}")
            elif name == "min":
                self._emit(f"{out} = arith.minsi {args[0]}, {args[1]} : {ty}")
            elif name == "fma":
                t = self._fresh("mul")
                self._emit(f"{t} = arith.muli {args[0]}, {args[1]} : {ty}")
                self._emit(f"{out} = arith.addi {t}, {args[2]} : {ty}")
            elif name == "clamp":
                t = self._fresh("clamp_lo")
                self._emit(f"{t} = arith.maxsi {args[0]}, {args[1]} : {ty}")
                self._emit(f"{out} = arith.minsi {t}, {args[2]} : {ty}")
            else:
                raise ValueError(f"Unsupported integer op in MLIR codegen ({self.dt.name}): {name}")
        return out

    def _emit_loads_and_ops(
        self,
        ops: list[IROp],
        target_vals: Sequence[str],
        idx_var: str,
        row_off_var: str | None,
        row_var: str | None,
        scalar_env: dict[str, str],
        is_vec: bool,
        prefetch_idx: str | None = None,
        preloaded: dict[str, str] | None = None,
        memref_overrides: dict[str, tuple[str, int]] | None = None,
        col_base_var: str | None = None,
        mem_base_offs: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Load needed inputs (and optionally prefetch ahead) and evaluate ops in registers."""
        local_env: dict[str, str] = dict(preloaded) if preloaded else {}
        needed_inputs: list[str] = []
        seen: set[str] = set(local_env.keys())
        input_names = {inp.name for inp in self.ir.inputs}
        override_names = set(memref_overrides.keys()) if memref_overrides else set()

        def scan(v: str) -> None:
            if v in seen:
                return
            seen.add(v)
            if v in input_names or v in override_names:
                needed_inputs.append(v)

        for op in ops:
            for a in op.args:
                scan(a)
        for tv in target_vals:
            scan(tv)

        inp_map = {inp.name: inp for inp in self.ir.inputs}
        outer_dim = self.ir.matmul_dims[0] if self.ir.matmul_dims else self.ir.inputs[0].dims[0]
        for name in needed_inputs:
            if name in scalar_env:
                continue
            if memref_overrides and name in memref_overrides:
                memref_ssa, val_rank = memref_overrides[name]
                val_dims = self.ir.values[name].dims
                if val_rank == 1 and val_dims == (outer_dim,) and not self.sched.is_multi_stage:
                    # 1D outer-axis scalar already loaded per row into scalar_env
                    continue
            else:
                inp = inp_map[name]
                if self.ir.rank == 2 and inp.dims == (outer_dim,) and not self.sched.is_multi_stage:
                    continue
                memref_ssa = f"%{name}"
                val_rank = len(inp.dims)

            if val_rank == 2 and row_off_var is not None:
                elem_idx = self._fresh("idx")
                self._emit(f"{elem_idx} = arith.addi {row_off_var}, {idx_var} : index")
            else:
                elem_idx = idx_var
            base_off = mem_base_offs.get(name) if mem_base_offs else None
            elem_idx = self._add_opt_off(elem_idx, base_off)

            mem_ty = self.dt.mlir_type
            if is_vec and prefetch_idx is not None:
                if val_rank == 2 and row_off_var is not None:
                    pf_elem = self._fresh("pf_idx")
                    self._emit(f"{pf_elem} = arith.addi {row_off_var}, {prefetch_idx} : index")
                else:
                    pf_elem = prefetch_idx
                pf_elem = self._add_opt_off(pf_elem, base_off)
                self._emit(f"memref.prefetch {memref_ssa}[{pf_elem}], read, locality<3>, data : memref<?x{mem_ty}>")

            loaded = self._fresh(f"ld_{name.lstrip('%')}")
            if is_vec:
                mem_vec_ty = f"vector<{self.W}x{mem_ty}>"
                self._emit(f"{loaded} = vector.load {memref_ssa}[{elem_idx}] : memref<?x{mem_ty}>, {mem_vec_ty}")
                if mem_ty != self.mlir_ty:
                    ext_v = self._fresh(f"ext_{name.lstrip('%')}")
                    self._emit(f"{ext_v} = arith.extf {loaded} : {mem_vec_ty} to {self.vec_ty}")
                    loaded = ext_v
            else:
                self._emit(f"{loaded} = memref.load {memref_ssa}[{elem_idx}] : memref<?x{mem_ty}>")
                if mem_ty != self.mlir_ty:
                    ext_s = self._fresh(f"ext_{name.lstrip('%')}")
                    self._emit(f"{ext_s} = arith.extf {loaded} : {mem_ty} to {self.mlir_ty}")
                    loaded = ext_s
            local_env[name] = loaded

        if col_base_var is not None:
            global_col = self._fresh("gcol")
            self._emit(f"{global_col} = arith.addi {col_base_var}, {idx_var} : index")
        else:
            global_col = idx_var

        for op in ops:
            if is_vec:
                resolved = [self._resolve_vec(a, local_env, scalar_env) for a in op.args]
                local_env[op.out] = self._emit_primitive(
                    op, resolved, is_vec=True, row_var=row_var, col_var=global_col
                )
            else:
                resolved = [self._resolve_scalar(a, {**scalar_env, **local_env}) for a in op.args]
                local_env[op.out] = self._emit_primitive(
                    op, resolved, is_vec=False, row_var=row_var, col_var=global_col
                )
        return local_env

    def _emit_vector_and_tail_elementwise(
        self,
        pass_plan: _PassPlan,
        loop_start: str,
        loop_end: str,
        row_off_var: str | None,
        row_var: str | None,
        scalar_env: dict[str, str],
        c1: str,
        cW: str,
        memref_overrides: dict[str, tuple[str, int]] | None = None,
        out_memrefs: Sequence[tuple[str, int]] | None = None,
        mem_base_offs: dict[str, str] | None = None,
        out_base_offs: Sequence[str | None] | None = None,
    ) -> None:
        total = self._fresh("total")
        self._emit(f"{total} = arith.subi {loop_end}, {loop_start} : index")
        c0 = self._fresh("ec0")
        self._emit(f"{c0} = arith.constant 0 : index")

        # Collect DRAM/workspace vector inputs needed by this slice (skipping row-scalars)
        needed_vec_inps: list[tuple[str, str, int]] = []
        seen_inps: set[str] = set()
        input_names = {inp.name for inp in self.ir.inputs}
        override_names = set(memref_overrides.keys()) if memref_overrides else set()
        inp_map = {inp.name: inp for inp in self.ir.inputs}
        outer_dim = self.ir.matmul_dims[0] if self.ir.matmul_dims else self.ir.inputs[0].dims[0]

        def collect_inp(v: str) -> None:
            if v in seen_inps or v in scalar_env:
                return
            seen_inps.add(v)
            if v not in input_names and v not in override_names:
                return
            if memref_overrides and v in memref_overrides:
                m_ssa, v_rank = memref_overrides[v]
                v_dims = self.ir.values[v].dims
                if v_rank == 1 and v_dims == (outer_dim,) and not self.sched.is_multi_stage:
                    return
            else:
                inp = inp_map[v]
                if self.ir.rank == 2 and inp.dims == (outer_dim,) and not self.sched.is_multi_stage:
                    return
                m_ssa, v_rank = f"%{v}", len(inp.dims)
            needed_vec_inps.append((v, m_ssa, v_rank))

        for op in pass_plan.ops:
            for a in op.args:
                collect_inp(a)
        for tv in pass_plan.target_vals:
            collect_inp(tv)

        if self.sched.double_buffered and needed_vec_inps:
            dma_chunk = min(max(self.W, self.sched.tile_elements), 256)
            dma_chunk -= dma_chunk % self.W
            dma_chunk = max(self.W, dma_chunk)
            cChunk = self._fresh("cChunk")
            self._emit(f"{cChunk} = arith.constant {dma_chunk} : index")
            has_work = self._fresh("has_w")
            self._emit(f"{has_work} = arith.cmpi ugt, {total}, {c0} : index")
            self._emit(f"scf.if {has_work} {{")
            self.indent += 1

            in_slots: list[tuple[str, str, str, str, int]] = []
            for vname, m_ssa, v_rank in needed_vec_inps:
                pbuf, ptag = self._alloc_dma_pingpong(dma_chunk, prefix=f"di_{vname.lstrip('%')}")
                in_slots.append((vname, pbuf, ptag, m_ssa, v_rank))

            targets = out_memrefs if out_memrefs is not None else [(f"%{o.name}", len(o.dims)) for o in self.ir.outputs]
            out_slots: list[tuple[str, str, str, int]] = []
            for idx, (omem, orank) in enumerate(targets):
                pbuf, ptag = self._alloc_dma_pingpong(dma_chunk, prefix=f"do_{idx}")
                out_slots.append((pbuf, ptag, omem, orank))

            # Prologue: async DMA prefetch tile 0 into ping-pong slot 0
            p0_lt = self._fresh("p0_lt")
            p0_cnt = self._fresh("p0_cnt")
            self._emit(f"{p0_lt} = arith.cmpi ult, {total}, {cChunk} : index")
            self._emit(f"{p0_cnt} = arith.select {p0_lt}, {total}, {cChunk} : index")
            for vn, pbuf, ptag, m_ssa, v_rank in in_slots:
                if v_rank == 2 and row_off_var is not None:
                    soff0 = self._fresh("ds0")
                    self._emit(f"{soff0} = arith.addi {row_off_var}, {loop_start} : index")
                else:
                    soff0 = loop_start
                soff0 = self._add_opt_off(soff0, mem_base_offs.get(vn) if mem_base_offs else None)
                self._emit_dma_start(m_ssa, soff0, pbuf, c0, p0_cnt, ptag, c0)

            two_chunk = self._fresh("two_chk")
            drain_thresh = self._fresh("dth")
            c2_idx = self._fresh("dc2")
            self._emit(f"{c2_idx} = arith.constant 2 : index")
            self._emit(f"{two_chunk} = arith.muli {cChunk}, {c2_idx} : index")
            self._emit(f"{drain_thresh} = arith.addi {loop_start}, {two_chunk} : index")

            t0 = self._fresh("dt0")
            slot = self._fresh("slot")
            final_slot = self._fresh("fslot")
            self._emit(
                f"{final_slot} = scf.for {t0} = {loop_start} to {loop_end} step {cChunk} iter_args({slot} = {c0}) -> (index) {{"
            )
            self.indent += 1
            t_rem = self._fresh("drem")
            t_lt = self._fresh("dlt")
            cur_cnt = self._fresh("dcnt")
            self._emit(f"{t_rem} = arith.subi {loop_end}, {t0} : index")
            self._emit(f"{t_lt} = arith.cmpi ult, {t_rem}, {cChunk} : index")
            self._emit(f"{cur_cnt} = arith.select {t_lt}, {t_rem}, {cChunk} : index")

            cur_slot_off = self._fresh("csoff")
            next_slot = self._fresh("nslot")
            next_slot_off = self._fresh("nsoff")
            self._emit(f"{cur_slot_off} = arith.muli {slot}, {cChunk} : index")
            self._emit(f"{next_slot} = arith.subi {c1}, {slot} : index")
            self._emit(f"{next_slot_off} = arith.muli {next_slot}, {cChunk} : index")

            # Overlap DMA load of tile (t+1) into alternate slot while waiting/computing current slot
            next_t0 = self._fresh("nt0")
            has_next = self._fresh("hnxt")
            self._emit(f"{next_t0} = arith.addi {t0}, {cChunk} : index")
            self._emit(f"{has_next} = arith.cmpi ult, {next_t0}, {loop_end} : index")
            self._emit(f"scf.if {has_next} {{")
            self.indent += 1
            n_rem = self._fresh("dnrem")
            n_lt = self._fresh("dnlt")
            n_cnt = self._fresh("dncnt")
            self._emit(f"{n_rem} = arith.subi {loop_end}, {next_t0} : index")
            self._emit(f"{n_lt} = arith.cmpi ult, {n_rem}, {cChunk} : index")
            self._emit(f"{n_cnt} = arith.select {n_lt}, {n_rem}, {cChunk} : index")
            for vn, pbuf, ptag, m_ssa, v_rank in in_slots:
                if v_rank == 2 and row_off_var is not None:
                    n_soff = self._fresh("nsoff_g")
                    self._emit(f"{n_soff} = arith.addi {row_off_var}, {next_t0} : index")
                else:
                    n_soff = next_t0
                n_soff = self._add_opt_off(n_soff, mem_base_offs.get(vn) if mem_base_offs else None)
                self._emit_dma_start(m_ssa, n_soff, pbuf, next_slot_off, n_cnt, ptag, next_slot)
            self.indent -= 1
            self._emit("}")

            # Wait for previous writeback on `slot` (2 tiles prior) before overwriting out_slot
            if out_slots:
                has_prev2 = self._fresh("hp2")
                self._emit(f"{has_prev2} = arith.cmpi uge, {t0}, {drain_thresh} : index")
                self._emit(f"scf.if {has_prev2} {{")
                self.indent += 1
                for _pbuf, ptag, _omem, _orank in out_slots:
                    self._emit_dma_wait(ptag, slot, cChunk)
                self.indent -= 1
                self._emit("}")

            # Wait for current input tile arrival in `slot`
            for _vn, _pbuf, ptag, _m_ssa, _v_rank in in_slots:
                self._emit_dma_wait(ptag, slot, cur_cnt)

            # Inner 1-SIMD-vector-at-a-time compute on active L1 scratchpad slot
            dma_in_over: dict[str, tuple[str, int]] = dict(memref_overrides) if memref_overrides else {}
            for vn, pbuf, _ptag, _m_ssa, _vr in in_slots:
                dma_in_over[vn] = (pbuf, 2)
            dma_out_mems: list[tuple[str, int]] = [(pbuf, 2) for pbuf, _, _, _ in out_slots]

            l_rem = self._fresh("lrem")
            l_vec_end = self._fresh("lve")
            self._emit(f"{l_rem} = arith.remui {cur_cnt}, {cW} : index")
            self._emit(f"{l_vec_end} = arith.subi {cur_cnt}, {l_rem} : index")

            iv_dma = self._fresh("dv")
            self._emit(f"scf.for {iv_dma} = {c0} to {l_vec_end} step {cW} {{")
            self.indent += 1
            env_dv = self._emit_loads_and_ops(
                pass_plan.ops,
                pass_plan.target_vals,
                iv_dma,
                cur_slot_off,
                row_var,
                scalar_env,
                is_vec=True,
                prefetch_idx=None,
                memref_overrides=dma_in_over,
                col_base_var=t0,
            )
            self._emit_stores(
                pass_plan.target_vals, env_dv, scalar_env, iv_dma, cur_slot_off,
                is_vec=True, out_memrefs=dma_out_mems,
            )
            self.indent -= 1
            self._emit("}")

            ivt_dma = self._fresh("dtail")
            self._emit(f"scf.for {ivt_dma} = {l_vec_end} to {cur_cnt} step {c1} {{")
            self.indent += 1
            env_dt = self._emit_loads_and_ops(
                pass_plan.ops,
                pass_plan.target_vals,
                ivt_dma,
                cur_slot_off,
                row_var,
                scalar_env,
                is_vec=False,
                prefetch_idx=None,
                memref_overrides=dma_in_over,
                col_base_var=t0,
            )
            self._emit_stores(
                pass_plan.target_vals, env_dt, scalar_env, ivt_dma, cur_slot_off,
                is_vec=False, out_memrefs=dma_out_mems,
            )
            self.indent -= 1
            self._emit("}")

            # Async DMA store writeback of current tile to DRAM
            for out_idx_s, (pbuf, ptag, omem, orank) in enumerate(out_slots):
                if orank == 2 and row_off_var is not None:
                    d_off = self._fresh("doff")
                    self._emit(f"{d_off} = arith.addi {row_off_var}, {t0} : index")
                else:
                    d_off = t0
                if out_base_offs and out_idx_s < len(out_base_offs):
                    d_off = self._add_opt_off(d_off, out_base_offs[out_idx_s])
                self._emit_dma_start(pbuf, cur_slot_off, omem, d_off, cur_cnt, ptag, slot)

            self._emit(f"scf.yield {next_slot} : index")
            self.indent -= 1
            self._emit("}")

            # Epilogue: wait for remaining in-flight DMA stores
            if out_slots:
                last_used = self._fresh("lused")
                last_rem = self._fresh("lrem_e")
                last_zero = self._fresh("lz_e")
                last_cnt = self._fresh("lcnt_e")
                self._emit(f"{last_used} = arith.subi {c1}, {final_slot} : index")
                self._emit(f"{last_rem} = arith.remui {total}, {cChunk} : index")
                self._emit(f"{last_zero} = arith.cmpi eq, {last_rem}, {c0} : index")
                self._emit(f"{last_cnt} = arith.select {last_zero}, {cChunk}, {last_rem} : index")
                for _pbuf, ptag, _omem, _orank in out_slots:
                    self._emit_dma_wait(ptag, last_used, last_cnt)
                has_two_tiles = self._fresh("htwo")
                self._emit(f"{has_two_tiles} = arith.cmpi ugt, {total}, {cChunk} : index")
                self._emit(f"scf.if {has_two_tiles} {{")
                self.indent += 1
                for _pbuf, ptag, _omem, _orank in out_slots:
                    self._emit_dma_wait(ptag, final_slot, cChunk)
                self.indent -= 1
                self._emit("}")

            self.indent -= 1
            self._emit("}")
            return

        rem = self._fresh("rem")
        vec_end = self._fresh("vec_end")
        self._emit(f"{rem} = arith.remui {total}, {cW} : index")
        self._emit(f"{vec_end} = arith.subi {loop_end}, {rem} : index")

        pf_dist_elems = self.sched.prefetch_distance_vectors * self.W
        if pf_dist_elems > 0:
            pf_c = self._fresh("pf_dist")
            self._emit(f"{pf_c} = arith.constant {pf_dist_elems} : index")
            raw_lim = self._fresh("raw_lim")
            self._emit(f"{raw_lim} = arith.subi {vec_end}, {pf_c} : index")
            has_pf = self._fresh("has_pf")
            self._emit(f"{has_pf} = arith.cmpi uge, {total}, {pf_c} : index")
            pf_lim = self._fresh("pf_lim")
            self._emit(f"{pf_lim} = arith.select {has_pf}, {raw_lim}, {loop_start} : index")

            iv1 = self._fresh("v")
            self._emit(f"scf.for {iv1} = {loop_start} to {pf_lim} step {cW} {{")
            self.indent += 1
            pf_idx = self._fresh("pf")
            self._emit(f"{pf_idx} = arith.addi {iv1}, {pf_c} : index")
            env1 = self._emit_loads_and_ops(
                pass_plan.ops,
                pass_plan.target_vals,
                iv1,
                row_off_var,
                row_var,
                scalar_env,
                is_vec=True,
                prefetch_idx=pf_idx,
                memref_overrides=memref_overrides,
                mem_base_offs=mem_base_offs,
            )
            self._emit_stores(pass_plan.target_vals, env1, scalar_env, iv1, row_off_var, is_vec=True, out_memrefs=out_memrefs, out_base_offs=out_base_offs)
            self.indent -= 1
            self._emit("}")
            epilogue_start = pf_lim
        else:
            epilogue_start = loop_start

        iv2 = self._fresh("v_ep")
        self._emit(f"scf.for {iv2} = {epilogue_start} to {vec_end} step {cW} {{")
        self.indent += 1
        env2 = self._emit_loads_and_ops(
            pass_plan.ops,
            pass_plan.target_vals,
            iv2,
            row_off_var,
            row_var,
            scalar_env,
            is_vec=True,
            prefetch_idx=None,
            memref_overrides=memref_overrides,
            mem_base_offs=mem_base_offs,
        )
        self._emit_stores(pass_plan.target_vals, env2, scalar_env, iv2, row_off_var, is_vec=True, out_memrefs=out_memrefs, out_base_offs=out_base_offs)
        self.indent -= 1
        self._emit("}")

        ivt = self._fresh("tail")
        self._emit(f"scf.for {ivt} = {vec_end} to {loop_end} step {c1} {{")
        self.indent += 1
        envt = self._emit_loads_and_ops(
            pass_plan.ops,
            pass_plan.target_vals,
            ivt,
            row_off_var,
            row_var,
            scalar_env,
            is_vec=False,
            prefetch_idx=None,
            memref_overrides=memref_overrides,
            mem_base_offs=mem_base_offs,
        )
        self._emit_stores(pass_plan.target_vals, envt, scalar_env, ivt, row_off_var, is_vec=False, out_memrefs=out_memrefs, out_base_offs=out_base_offs)
        self.indent -= 1
        self._emit("}")

    def _emit_stores(
        self,
        target_vals: Sequence[str],
        local_env: dict[str, str],
        scalar_env: dict[str, str],
        idx_var: str,
        row_off_var: str | None,
        is_vec: bool,
        out_memrefs: Sequence[tuple[str, int]] | None = None,
        out_base_offs: Sequence[str | None] | None = None,
    ) -> None:
        targets = out_memrefs if out_memrefs is not None else [(f"%{o.name}", len(o.dims)) for o in self.ir.outputs]
        mem_ty = self.dt.mlir_type
        mem_vec_ty = f"vector<{self.W}x{mem_ty}>"
        for idx_o, ((memref_ssa, out_rank), val_name) in enumerate(zip(targets, target_vals)):
            if out_rank == 2 and row_off_var is not None:
                elem_idx = self._fresh("out_idx")
                self._emit(f"{elem_idx} = arith.addi {row_off_var}, {idx_var} : index")
            else:
                elem_idx = idx_var
            if out_base_offs and idx_o < len(out_base_offs):
                elem_idx = self._add_opt_off(elem_idx, out_base_offs[idx_o])
            if is_vec:
                val = self._resolve_vec(val_name, local_env, scalar_env)
                if mem_ty != self.mlir_ty:
                    tr_v = self._fresh("tr_v")
                    self._emit(f"{tr_v} = arith.truncf {val} : {self.vec_ty} to {mem_vec_ty}")
                    val = tr_v
                self._emit(f"vector.store {val}, {memref_ssa}[{elem_idx}] : memref<?x{mem_ty}>, {mem_vec_ty}")
            else:
                val = self._resolve_scalar(val_name, {**scalar_env, **local_env})
                if mem_ty != self.mlir_ty:
                    tr_s = self._fresh("tr_s")
                    self._emit(f"{tr_s} = arith.truncf {val} : {self.mlir_ty} to {mem_ty}")
                    val = tr_s
                self._emit(f"memref.store {val}, {memref_ssa}[{elem_idx}] : memref<?x{mem_ty}>")

    def _emit_reduction_pass(
        self,
        pass_plan: _PassPlan,
        loop_start: str,
        loop_end: str,
        row_off_var: str | None,
        row_var: str | None,
        scalar_env: dict[str, str],
        c1: str,
        cW: str,
        memref_overrides: dict[str, tuple[str, int]] | None = None,
        mem_base_offs: dict[str, str] | None = None,
    ) -> str:
        red = pass_plan.reduction_op
        assert red is not None
        kind = red.op
        promote_f32 = (self.mlir_ty == "f16" and kind in ("sum", "mean"))
        orig_mlir_ty, orig_vec_ty = self.mlir_ty, self.vec_ty
        active_scalar_env = scalar_env
        if promote_f32:
            self.mlir_ty = "f32"
            self.vec_ty = f"vector<{self.W}xf32>"
            active_scalar_env = {}
            for sk, ssa in scalar_env.items():
                ext_sk = self._fresh(f"ext_{sk.lstrip('%')}")
                self._emit(f"{ext_sk} = arith.extf {ssa} : f16 to f32")
                active_scalar_env[sk] = ext_sk
        try:
            if kind in ("sum", "mean"):
                init_val = self._get_scalar_const(0.0 if self.is_float else 0, active_scalar_env)
                vec_red_kind = "add"
                combine_op = "arith.addf" if self.is_float else "arith.addi"
            elif kind == "max_reduce":
                init_val = self._fresh("ninf")
                self._emit(f"{init_val} = arith.constant {self.dt.neg_inf_literal} : {self.mlir_ty}")
                vec_red_kind = "maxnumf" if self.is_float else "maxsi"
                combine_op = "arith.maximumf" if self.is_float else "arith.maxsi"
            elif kind == "min_reduce":
                init_val = self._fresh("pinf")
                self._emit(f"{init_val} = arith.constant {self.dt.pos_inf_literal} : {self.mlir_ty}")
                vec_red_kind = "minnumf" if self.is_float else "minsi"
                combine_op = "arith.minimumf" if self.is_float else "arith.minsi"
            else:
                raise ValueError(f"Unsupported reduction op {kind!r}")

            total = self._fresh("rtot")
            rem = self._fresh("rrem")
            vec_end = self._fresh("rvec_end")
            self._emit(f"{total} = arith.subi {loop_end}, {loop_start} : index")
            self._emit(f"{rem} = arith.remui {total}, {cW} : index")
            self._emit(f"{vec_end} = arith.subi {loop_end}, {rem} : index")

            pf_dist_elems = self.sched.prefetch_distance_vectors * self.W
            pf_c = self._fresh("rpf") if pf_dist_elems > 0 else None
            if pf_c is not None:
                self._emit(f"{pf_c} = arith.constant {pf_dist_elems} : index")

            iv = self._fresh("rv")
            acc = self._fresh("racc")
            red_vec_res = self._fresh("rvec_res")
            self._emit(f"{red_vec_res} = scf.for {iv} = {loop_start} to {vec_end} step {cW} iter_args({acc} = {init_val}) -> ({self.mlir_ty}) {{")
            self.indent += 1
            if pf_c is not None:
                # Clamp prefetch index < vec_end via guarded scf.if? Better: minui with last valid
                pf_raw = self._fresh("pf_raw")
                self._emit(f"{pf_raw} = arith.addi {iv}, {pf_c} : index")
                inb = self._fresh("inb")
                self._emit(f"{inb} = arith.cmpi ult, {pf_raw}, {vec_end} : index")
                pf_clamped = self._fresh("pf_cl")
                self._emit(f"{pf_clamped} = arith.select {inb}, {pf_raw}, {iv} : index")
            else:
                pf_clamped = None

            env_v = self._emit_loads_and_ops(
                pass_plan.ops,
                pass_plan.target_vals,
                iv,
                row_off_var,
                row_var,
                active_scalar_env,
                is_vec=True,
                prefetch_idx=pf_clamped,
                memref_overrides=memref_overrides,
                mem_base_offs=mem_base_offs,
            )
            src_vec = self._resolve_vec(red.args[0], env_v, active_scalar_env)
            vr = self._fresh("vred")
            self._emit(f"{vr} = vector.reduction <{vec_red_kind}>, {src_vec} : {self.vec_ty} into {self.mlir_ty}")
            nxt = self._fresh("rnext")
            self._emit(f"{nxt} = {combine_op} {acc}, {vr} : {self.mlir_ty}")
            self._emit(f"scf.yield {nxt} : {self.mlir_ty}")
            self.indent -= 1
            self._emit("}")

            # Scalar tail reduction
            ivt = self._fresh("rtail")
            acct = self._fresh("racct")
            red_final = self._fresh("rfinal")
            self._emit(f"{red_final} = scf.for {ivt} = {vec_end} to {loop_end} step {c1} iter_args({acct} = {red_vec_res}) -> ({self.mlir_ty}) {{")
            self.indent += 1
            env_t = self._emit_loads_and_ops(
                pass_plan.ops,
                pass_plan.target_vals,
                ivt,
                row_off_var,
                row_var,
                active_scalar_env,
                is_vec=False,
                prefetch_idx=None,
                memref_overrides=memref_overrides,
                mem_base_offs=mem_base_offs,
            )
            src_s = self._resolve_scalar(red.args[0], {**active_scalar_env, **env_t})
            nxtt = self._fresh("rnextt")
            self._emit(f"{nxtt} = {combine_op} {acct}, {src_s} : {self.mlir_ty}")
            self._emit(f"scf.yield {nxtt} : {self.mlir_ty}")
            self.indent -= 1
            self._emit("}")

            if kind == "mean":
                mean_val = self._fresh("mean")
                if self.is_float:
                    n_i64 = self._fresh("n_i64")
                    n_fp = self._fresh(f"n_{self.mlir_ty}")
                    self._emit(f"{n_i64} = arith.index_cast {total} : index to i64")
                    self._emit(f"{n_fp} = arith.sitofp {n_i64} : i64 to {self.mlir_ty}")
                    self._emit(f"{mean_val} = arith.divf {red_final}, {n_fp} : {self.mlir_ty}")
                else:
                    n_int = self._fresh(f"n_{self.mlir_ty}")
                    self._emit(f"{n_int} = arith.index_cast {total} : index to {self.mlir_ty}")
                    self._emit(f"{mean_val} = arith.divsi {red_final}, {n_int} : {self.mlir_ty}")
                res_val = mean_val
            else:
                res_val = red_final
            if promote_f32:
                trunc_val = self._fresh("rtrunc")
                self._emit(f"{trunc_val} = arith.truncf {res_val} : f32 to f16")
                return trunc_val
            return res_val
        finally:
            self.mlir_ty = orig_mlir_ty
            self.vec_ty = orig_vec_ty

    def _emit_matmul_with_reduction(
        self,
        passes: list[_PassPlan],
        base_scalar_env: dict[str, str],
        emit_ready_scalar_ops,
        c0: str,
        c1: str,
        cW: str,
        mem_base_offs: dict[str, str] | None = None,
        out_base_offs: Sequence[str | None] | None = None,
    ) -> None:
        """Emit row-wise matmul into L1 row scratchpad followed by fused reduction & elementwise passes."""
        assert self.sched.matmul_tile is not None
        assert self.ir.matmul_dims is not None
        _, tn, tk = self.sched.matmul_tile
        mm_ops = [op for op in self.ir.ops if op.op == "matmul"]
        m_dim = self.ir.matmul_dims[0]

        cTN = self._fresh("cTN")
        cTK = self._fresh("cTK")
        self._emit(f"{cTN} = arith.constant {tn} : index")
        self._emit(f"{cTK} = arith.constant {tk} : index")

        row_bufs: list[str] = []
        acc_rows: list[str] = []
        memref_overrides: dict[str, str] = {}
        for idx, mm_op in enumerate(mm_ops):
            rb = self._fresh(f"mm_rowbuf_{idx}")
            ab = self._fresh(f"mm_accrow_{idx}")
            self._emit(f"{rb} = memref.alloc(%N) : memref<?x{self.mlir_ty}>")
            self._emit(f"{ab} = memref.alloca() : memref<{tn}x{self.mlir_ty}>")
            row_bufs.append(rb)
            acc_rows.append(ab)
            memref_overrides[mm_op.out] = rb

        vzero = self._get_vec_zero()

        r_iv = self._fresh("row")
        self._emit(f"scf.for {r_iv} = %row_start to %row_end step {c1} {{")
        self.indent += 1
        row_off = self._fresh("row_off")
        a_row_off = self._fresh("a_row_off")
        self._emit(f"{row_off} = arith.muli {r_iv}, %N : index")
        self._emit(f"{a_row_off} = arith.muli {r_iv}, %K : index")

        # Stage 1: Row matmul tiled along N (by TN) and K (by TK) -> row_bufs
        n0 = self._fresh("n0")
        self._emit(f"scf.for {n0} = {c0} to %N step {cTN} {{")
        self.indent += 1
        n_rem = self._fresh("n_rem")
        n_lt = self._fresh("n_lt")
        n_lim = self._fresh("n_lim")
        n_vec_rem = self._fresh("n_vrem")
        n_vec_lim = self._fresh("n_vlim")
        self._emit(f"{n_rem} = arith.subi %N, {n0} : index")
        self._emit(f"{n_lt} = arith.cmpi ult, {n_rem}, {cTN} : index")
        self._emit(f"{n_lim} = arith.select {n_lt}, {n_rem}, {cTN} : index")
        self._emit(f"{n_vec_rem} = arith.remui {n_lim}, {cW} : index")
        self._emit(f"{n_vec_lim} = arith.subi {n_lim}, {n_vec_rem} : index")

        zi = self._fresh("zi")
        self._emit(f"scf.for {zi} = {c0} to {cTN} step {cW} {{")
        self.indent += 1
        for ab in acc_rows:
            self._emit(f"vector.store {vzero}, {ab}[{zi}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
        self.indent -= 1
        self._emit("}")

        k0 = self._fresh("k0")
        self._emit(f"scf.for {k0} = {c0} to %K step {cTK} {{")
        self.indent += 1
        k_rem = self._fresh("k_rem")
        k_lt = self._fresh("k_lt")
        k_lim = self._fresh("k_lim")
        self._emit(f"{k_rem} = arith.subi %K, {k0} : index")
        self._emit(f"{k_lt} = arith.cmpi ult, {k_rem}, {cTK} : index")
        self._emit(f"{k_lim} = arith.select {k_lt}, {k_rem}, {cTK} : index")

        k_off = self._fresh("koff")
        self._emit(f"scf.for {k_off} = {c0} to {k_lim} step {c1} {{")
        self.indent += 1
        k_idx = self._fresh("k")
        a_idx = self._fresh("a_idx")
        b_ro = self._fresh("b_ro")
        b_base = self._fresh("b_base")
        self._emit(f"{k_idx} = arith.addi {k0}, {k_off} : index")
        self._emit(f"{a_idx} = arith.addi {a_row_off}, {k_idx} : index")
        self._emit(f"{b_ro} = arith.muli {k_idx}, %N : index")
        self._emit(f"{b_base} = arith.addi {b_ro}, {n0} : index")

        jv = self._fresh("jv")
        self._emit(f"scf.for {jv} = {c0} to {n_vec_lim} step {cW} {{")
        self.indent += 1
        b_iv = self._fresh("b_iv")
        self._emit(f"{b_iv} = arith.addi {b_base}, {jv} : index")
        for mm_op, ab in zip(mm_ops, acc_rows):
            a_name, b_name = mm_op.args[0], mm_op.args[1]
            sa = self._fresh("sa")
            va = self._fresh("va")
            vb = self._fresh("vb")
            vc = self._fresh("vc")
            vn = self._fresh("vn")
            self._emit(f"{sa} = memref.load %{a_name}[{a_idx}] : memref<?x{self.mlir_ty}>")
            self._emit(f"{va} = vector.broadcast {sa} : {self.mlir_ty} to {self.vec_ty}")
            self._emit(f"{vb} = vector.load %{b_name}[{b_iv}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
            self._emit(f"{vc} = vector.load {ab}[{jv}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
            if self.is_float:
                self._emit(f"{vn} = math.fma {va}, {vb}, {vc} : {self.vec_ty}")
            else:
                vp = self._fresh("vp")
                self._emit(f"{vp} = arith.muli {va}, {vb} : {self.vec_ty}")
                self._emit(f"{vn} = arith.addi {vp}, {vc} : {self.vec_ty}")
            self._emit(f"vector.store {vn}, {ab}[{jv}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
        self.indent -= 1
        self._emit("}")

        jt = self._fresh("jt")
        self._emit(f"scf.for {jt} = {n_vec_lim} to {n_lim} step {c1} {{")
        self.indent += 1
        b_is = self._fresh("b_is")
        self._emit(f"{b_is} = arith.addi {b_base}, {jt} : index")
        for mm_op, ab in zip(mm_ops, acc_rows):
            a_name, b_name = mm_op.args[0], mm_op.args[1]
            sa = self._fresh("sas")
            sb = self._fresh("sbs")
            sc = self._fresh("scs")
            sn = self._fresh("sns")
            self._emit(f"{sa} = memref.load %{a_name}[{a_idx}] : memref<?x{self.mlir_ty}>")
            self._emit(f"{sb} = memref.load %{b_name}[{b_is}] : memref<?x{self.mlir_ty}>")
            self._emit(f"{sc} = memref.load {ab}[{jt}] : memref<{tn}x{self.mlir_ty}>")
            if self.is_float:
                self._emit(f"{sn} = math.fma {sa}, {sb}, {sc} : {self.mlir_ty}")
            else:
                sp = self._fresh("sp")
                self._emit(f"{sp} = arith.muli {sa}, {sb} : {self.mlir_ty}")
                self._emit(f"{sn} = arith.addi {sp}, {sc} : {self.mlir_ty}")
            self._emit(f"memref.store {sn}, {ab}[{jt}] : memref<{tn}x{self.mlir_ty}>")
        self.indent -= 1
        self._emit("}")

        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")

        # Flush acc_rows[0..n_lim) into row_bufs[n0..n0+n_lim)
        fjv = self._fresh("fjv")
        self._emit(f"scf.for {fjv} = {c0} to {n_vec_lim} step {cW} {{")
        self.indent += 1
        out_col = self._fresh("fc_v")
        self._emit(f"{out_col} = arith.addi {n0}, {fjv} : index")
        for ab, rb in zip(acc_rows, row_bufs):
            fv = self._fresh("fv")
            self._emit(f"{fv} = vector.load {ab}[{fjv}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
            self._emit(f"vector.store {fv}, {rb}[{out_col}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
        self.indent -= 1
        self._emit("}")

        fjt = self._fresh("fjt")
        self._emit(f"scf.for {fjt} = {n_vec_lim} to {n_lim} step {c1} {{")
        self.indent += 1
        out_col_s = self._fresh("fc_s")
        self._emit(f"{out_col_s} = arith.addi {n0}, {fjt} : index")
        for ab, rb in zip(acc_rows, row_bufs):
            fs = self._fresh("fs")
            self._emit(f"{fs} = memref.load {ab}[{fjt}] : memref<{tn}x{self.mlir_ty}>")
            self._emit(f"memref.store {fs}, {rb}[{out_col_s}] : memref<?x{self.mlir_ty}>")
        self.indent -= 1
        self._emit("}")

        self.indent -= 1
        self._emit("}")

        # Stage 2: Reduction passes + Final fused elementwise pass over row_bufs
        scalar_env = dict(base_scalar_env)
        for inp in self.ir.inputs:
            if inp.dims == (m_dim,):
                rv = self._fresh(f"row_{inp.name}")
                self._emit(f"{rv} = memref.load %{inp.name}[{r_iv}] : memref<?x{self.mlir_ty}>")
                scalar_env[inp.name] = rv
        emit_ready_scalar_ops(scalar_env)
        for p_plan in passes:
            if p_plan.reduction_op is not None:
                res = self._emit_reduction_pass(
                    p_plan, c0, "%N", row_off, r_iv, scalar_env, c1, cW, memref_overrides=memref_overrides
                )
                scalar_env[p_plan.reduction_op.out] = res
                emit_ready_scalar_ops(scalar_env)
            else:
                self._emit_vector_and_tail_elementwise(
                    p_plan, c0, "%N", row_off, r_iv, scalar_env, c1, cW, memref_overrides=memref_overrides
                )

        self.indent -= 1
        self._emit("}")

        for rb in row_bufs:
            self._emit(f"memref.dealloc {rb} : memref<?x{self.mlir_ty}>")

    def _emit_matmul_and_epilogue(
        self,
        base_scalar_env: dict[str, str],
        c0: str,
        c1: str,
        cW: str,
        mem_base_offs: dict[str, str] | None = None,
        out_base_offs: Sequence[str | None] | None = None,
    ) -> None:
        """Emit dedicated matmul-unit (or nominal SIMD) tiled K-loop + fused 1-SIMD-vector epilogue."""
        assert self.sched.matmul_tile is not None
        assert self.ir.matmul_dims is not None
        tm, tn, tk = self.sched.matmul_tile
        tile_elems = tm * tn
        mm_ops = [op for op in self.ir.ops if op.op == "matmul"]
        mm_outs = {op.out for op in mm_ops}
        m_dim = self.ir.matmul_dims[0]

        op_by_out = {op.out: op for op in self.ir.ops}
        out_roots = [self.ir.output_bindings[o.name] for o in self.ir.outputs]
        epilogue_ops = _collect_slice(out_roots, op_by_out, mm_outs)

        cTM = self._fresh("cTM")
        cTN = self._fresh("cTN")
        cTK = self._fresh("cTK")
        cTile = self._fresh("cTile")
        self._emit(f"{cTM} = arith.constant {tm} : index")
        self._emit(f"{cTN} = arith.constant {tn} : index")
        self._emit(f"{cTK} = arith.constant {tk} : index")
        self._emit(f"{cTile} = arith.constant {tile_elems} : index")

        acc_bufs: list[str] = []
        self._emit(
            f"// Matmul engine `{self.sched.matmul_unit_name}` tile={tm}x{tn}x{tk} (num_matmuls={len(mm_ops)})"
        )
        for idx in range(len(mm_ops)):
            buf = self._fresh(f"mm_accum_{idx}")
            self._emit(f"{buf} = memref.alloca() : memref<{tile_elems}x{self.mlir_ty}>")
            acc_bufs.append(buf)
        vzero = self._get_vec_zero()

        m0 = self._fresh("m0")
        self._emit(f"scf.for {m0} = %row_start to %row_end step {cTM} {{")
        self.indent += 1
        m_rem = self._fresh("m_rem")
        m_lt = self._fresh("m_lt")
        m_lim = self._fresh("m_lim")
        self._emit(f"{m_rem} = arith.subi %row_end, {m0} : index")
        self._emit(f"{m_lt} = arith.cmpi ult, {m_rem}, {cTM} : index")
        self._emit(f"{m_lim} = arith.select {m_lt}, {m_rem}, {cTM} : index")

        n0 = self._fresh("n0")
        self._emit(f"scf.for {n0} = {c0} to %N step {cTN} {{")
        self.indent += 1
        n_rem = self._fresh("n_rem")
        n_lt = self._fresh("n_lt")
        n_lim = self._fresh("n_lim")
        n_vec_rem = self._fresh("n_vrem")
        n_vec_lim = self._fresh("n_vlim")
        self._emit(f"{n_rem} = arith.subi %N, {n0} : index")
        self._emit(f"{n_lt} = arith.cmpi ult, {n_rem}, {cTN} : index")
        self._emit(f"{n_lim} = arith.select {n_lt}, {n_rem}, {cTN} : index")
        self._emit(f"{n_vec_rem} = arith.remui {n_lim}, {cW} : index")
        self._emit(f"{n_vec_lim} = arith.subi {n_lim}, {n_vec_rem} : index")

        zi = self._fresh("zi")
        self._emit(f"scf.for {zi} = {c0} to {cTile} step {cW} {{")
        self.indent += 1
        for buf in acc_bufs:
            self._emit(f"vector.store {vzero}, {buf}[{zi}] : memref<{tile_elems}x{self.mlir_ty}>, {self.vec_ty}")
        self.indent -= 1
        self._emit("}")

        k0 = self._fresh("k0")
        self._emit(f"scf.for {k0} = {c0} to %K step {cTK} {{")
        self.indent += 1
        k_rem = self._fresh("k_rem")
        k_lt = self._fresh("k_lt")
        k_lim = self._fresh("k_lim")
        self._emit(f"{k_rem} = arith.subi %K, {k0} : index")
        self._emit(f"{k_lt} = arith.cmpi ult, {k_rem}, {cTK} : index")
        self._emit(f"{k_lim} = arith.select {k_lt}, {k_rem}, {cTK} : index")

        k_next = self._fresh("k_next")
        has_next_k = self._fresh("has_nk")
        self._emit(f"{k_next} = arith.addi {k0}, {cTK} : index")
        self._emit(f"{has_next_k} = arith.cmpi ult, {k_next}, %K : index")
        self._emit(f"scf.if {has_next_k} {{")
        self.indent += 1
        pf_seen: set[tuple[str, str]] = set()
        for mm_op in mm_ops:
            a_name, b_name = mm_op.args[0], mm_op.args[1]
            if ("A", a_name) not in pf_seen:
                pf_seen.add(("A", a_name))
                pf_a_row = self._fresh("pfa_r")
                pf_a_idx = self._fresh("pfa_i")
                self._emit(f"{pf_a_row} = arith.muli {m0}, %K : index")
                self._emit(f"{pf_a_idx} = arith.addi {pf_a_row}, {k_next} : index")
                self._emit(f"memref.prefetch %{a_name}[{pf_a_idx}], read, locality<3>, data : memref<?x{self.mlir_ty}>")
            if ("B", b_name) not in pf_seen:
                pf_seen.add(("B", b_name))
                pf_b_row = self._fresh("pfb_r")
                pf_b_idx = self._fresh("pfb_i")
                self._emit(f"{pf_b_row} = arith.muli {k_next}, %N : index")
                self._emit(f"{pf_b_idx} = arith.addi {pf_b_row}, {n0} : index")
                self._emit(f"memref.prefetch %{b_name}[{pf_b_idx}], read, locality<3>, data : memref<?x{self.mlir_ty}>")
        self.indent -= 1
        self._emit("}")

        k_off = self._fresh("koff")
        self._emit(f"scf.for {k_off} = {c0} to {k_lim} step {c1} {{")
        self.indent += 1
        k_idx = self._fresh("k")
        b_row_off = self._fresh("b_ro")
        b_base = self._fresh("b_base")
        self._emit(f"{k_idx} = arith.addi {k0}, {k_off} : index")
        self._emit(f"{b_row_off} = arith.muli {k_idx}, %N : index")
        self._emit(f"{b_base} = arith.addi {b_row_off}, {n0} : index")

        jv = self._fresh("jv")
        self._emit(f"scf.for {jv} = {c0} to {n_vec_lim} step {cW} {{")
        self.indent += 1
        b_idx_v = self._fresh("b_iv")
        self._emit(f"{b_idx_v} = arith.addi {b_base}, {jv} : index")
        vb_by_name: dict[str, str] = {}
        for mm_op in mm_ops:
            b_name = mm_op.args[1]
            if b_name not in vb_by_name:
                vb = self._fresh(f"vb_{b_name}")
                self._emit(f"{vb} = vector.load %{b_name}[{b_idx_v}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                vb_by_name[b_name] = vb
        mi_v = self._fresh("miv")
        self._emit(f"scf.for {mi_v} = {c0} to {m_lim} step {c1} {{")
        self.indent += 1
        gr_v = self._fresh("grv")
        a_ro_v = self._fresh("arov")
        a_idx_v = self._fresh("aiv")
        c_ro_v = self._fresh("crov")
        c_idx_v = self._fresh("civ")
        self._emit(f"{gr_v} = arith.addi {m0}, {mi_v} : index")
        self._emit(f"{a_ro_v} = arith.muli {gr_v}, %K : index")
        self._emit(f"{a_idx_v} = arith.addi {a_ro_v}, {k_idx} : index")
        self._emit(f"{c_ro_v} = arith.muli {mi_v}, {cTN} : index")
        self._emit(f"{c_idx_v} = arith.addi {c_ro_v}, {jv} : index")
        va_by_name: dict[str, str] = {}
        for mm_op, acc_buf in zip(mm_ops, acc_bufs):
            a_name, b_name = mm_op.args[0], mm_op.args[1]
            if a_name not in va_by_name:
                sa_v = self._fresh(f"sav_{a_name}")
                va_v = self._fresh(f"vav_{a_name}")
                self._emit(f"{sa_v} = memref.load %{a_name}[{a_idx_v}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{va_v} = vector.broadcast {sa_v} : {self.mlir_ty} to {self.vec_ty}")
                va_by_name[a_name] = va_v
            vc_v = self._fresh("vcv")
            vnew_v = self._fresh("vnewv")
            self._emit(f"{vc_v} = vector.load {acc_buf}[{c_idx_v}] : memref<{tile_elems}x{self.mlir_ty}>, {self.vec_ty}")
            if self.is_float:
                self._emit(f"{vnew_v} = math.fma {va_by_name[a_name]}, {vb_by_name[b_name]}, {vc_v} : {self.vec_ty}")
            else:
                vprod = self._fresh("vp")
                self._emit(f"{vprod} = arith.muli {va_by_name[a_name]}, {vb_by_name[b_name]} : {self.vec_ty}")
                self._emit(f"{vnew_v} = arith.addi {vprod}, {vc_v} : {self.vec_ty}")
            self._emit(f"vector.store {vnew_v}, {acc_buf}[{c_idx_v}] : memref<{tile_elems}x{self.mlir_ty}>, {self.vec_ty}")
        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")

        jt = self._fresh("jt")
        self._emit(f"scf.for {jt} = {n_vec_lim} to {n_lim} step {c1} {{")
        self.indent += 1
        b_idx_s = self._fresh("b_is")
        self._emit(f"{b_idx_s} = arith.addi {b_base}, {jt} : index")
        sb_by_name: dict[str, str] = {}
        for mm_op in mm_ops:
            b_name = mm_op.args[1]
            if b_name not in sb_by_name:
                sb = self._fresh(f"sb_{b_name}")
                self._emit(f"{sb} = memref.load %{b_name}[{b_idx_s}] : memref<?x{self.mlir_ty}>")
                sb_by_name[b_name] = sb
        mi_s = self._fresh("mis")
        self._emit(f"scf.for {mi_s} = {c0} to {m_lim} step {c1} {{")
        self.indent += 1
        gr_s = self._fresh("grs")
        a_ro_s = self._fresh("aros")
        a_idx_s = self._fresh("ais")
        c_ro_s = self._fresh("cros")
        c_idx_s = self._fresh("cis")
        self._emit(f"{gr_s} = arith.addi {m0}, {mi_s} : index")
        self._emit(f"{a_ro_s} = arith.muli {gr_s}, %K : index")
        self._emit(f"{a_idx_s} = arith.addi {a_ro_s}, {k_idx} : index")
        self._emit(f"{c_ro_s} = arith.muli {mi_s}, {cTN} : index")
        self._emit(f"{c_idx_s} = arith.addi {c_ro_s}, {jt} : index")
        sa_by_name: dict[str, str] = {}
        for mm_op, acc_buf in zip(mm_ops, acc_bufs):
            a_name, b_name = mm_op.args[0], mm_op.args[1]
            if a_name not in sa_by_name:
                sa_s = self._fresh(f"sas_{a_name}")
                self._emit(f"{sa_s} = memref.load %{a_name}[{a_idx_s}] : memref<?x{self.mlir_ty}>")
                sa_by_name[a_name] = sa_s
            sc_s = self._fresh("scs")
            snew_s = self._fresh("snews")
            self._emit(f"{sc_s} = memref.load {acc_buf}[{c_idx_s}] : memref<{tile_elems}x{self.mlir_ty}>")
            if self.is_float:
                self._emit(f"{snew_s} = math.fma {sa_by_name[a_name]}, {sb_by_name[b_name]}, {sc_s} : {self.mlir_ty}")
            else:
                sprod = self._fresh("sp")
                self._emit(f"{sprod} = arith.muli {sa_by_name[a_name]}, {sb_by_name[b_name]} : {self.mlir_ty}")
                self._emit(f"{snew_s} = arith.addi {sprod}, {sc_s} : {self.mlir_ty}")
            self._emit(f"memref.store {snew_s}, {acc_buf}[{c_idx_s}] : memref<{tile_elems}x{self.mlir_ty}>")
        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")

        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")

        # Fused 1-SIMD-vector-at-a-time epilogue streaming from acc_bufs -> out[M, N]
        emi = self._fresh("emi")
        self._emit(f"scf.for {emi} = {c0} to {m_lim} step {c1} {{")
        self.indent += 1
        global_r = self._fresh("egr")
        out_ro = self._fresh("eor")
        acc_ro = self._fresh("ear")
        self._emit(f"{global_r} = arith.addi {m0}, {emi} : index")
        self._emit(f"{out_ro} = arith.muli {global_r}, %N : index")
        self._emit(f"{acc_ro} = arith.muli {emi}, {cTN} : index")

        scalar_env = dict(base_scalar_env)
        for inp in self.ir.inputs:
            if inp.dims == (m_dim,):
                rv = self._fresh(f"row_{inp.name}")
                self._emit(f"{rv} = memref.load %{inp.name}[{global_r}] : memref<?x{self.mlir_ty}>")
                scalar_env[inp.name] = rv

        ejv = self._fresh("ejv")
        self._emit(f"scf.for {ejv} = {c0} to {n_vec_lim} step {cW} {{")
        self.indent += 1
        acc_idx_v = self._fresh("eacc_v")
        col_v = self._fresh("ecol_v")
        self._emit(f"{acc_idx_v} = arith.addi {acc_ro}, {ejv} : index")
        preloaded_v: dict[str, str] = {}
        for idx, (mm_op, acc_buf) in enumerate(zip(mm_ops, acc_bufs)):
            mm_vec = self._fresh(f"mm_v_{idx}")
            self._emit(f"{mm_vec} = vector.load {acc_buf}[{acc_idx_v}] : memref<{tile_elems}x{self.mlir_ty}>, {self.vec_ty}")
            preloaded_v[mm_op.out] = mm_vec
        self._emit(f"{col_v} = arith.addi {n0}, {ejv} : index")
        env_ev = self._emit_loads_and_ops(
            epilogue_ops,
            out_roots,
            col_v,
            out_ro,
            global_r,
            scalar_env,
            is_vec=True,
            prefetch_idx=None,
            preloaded=preloaded_v,
        )
        self._emit_stores(out_roots, env_ev, scalar_env, col_v, out_ro, is_vec=True)
        self.indent -= 1
        self._emit("}")

        ejt = self._fresh("ejt")
        self._emit(f"scf.for {ejt} = {n_vec_lim} to {n_lim} step {c1} {{")
        self.indent += 1
        acc_idx_s = self._fresh("eacc_s")
        col_s = self._fresh("ecol_s")
        self._emit(f"{acc_idx_s} = arith.addi {acc_ro}, {ejt} : index")
        preloaded_s: dict[str, str] = {}
        for idx, (mm_op, acc_buf) in enumerate(zip(mm_ops, acc_bufs)):
            mm_s = self._fresh(f"mm_s_{idx}")
            self._emit(f"{mm_s} = memref.load {acc_buf}[{acc_idx_s}] : memref<{tile_elems}x{self.mlir_ty}>")
            preloaded_s[mm_op.out] = mm_s
        self._emit(f"{col_s} = arith.addi {n0}, {ejt} : index")
        env_es = self._emit_loads_and_ops(
            epilogue_ops,
            out_roots,
            col_s,
            out_ro,
            global_r,
            scalar_env,
            is_vec=False,
            prefetch_idx=None,
            preloaded=preloaded_s,
        )
        self._emit_stores(out_roots, env_es, scalar_env, col_s, out_ro, is_vec=False)
        self.indent -= 1
        self._emit("}")

        self.indent -= 1
        self._emit("}")

        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")

    def _emit_multi_stage_kernel(
        self,
        base_scalar_env: dict[str, str],
        c0: str,
        c1: str,
        cW: str,
        mem_base_offs: dict[str, str] | None = None,
        out_base_offs: Sequence[str | None] | None = None,
    ) -> None:
        """Emit a single fused MLIR function executing all stages via pooled workspace buffers."""
        ir = self.ir
        sched = self.sched
        c2 = self._fresh("c2")
        self._emit(f"{c2} = arith.constant 2 : index")

        mlir_dims = ir.inner_primary_dims or ir.primary_dims
        dim_ssa_cache: dict[str, str] = {d: f"%dim_{d}" for d in mlir_dims}

        def get_dim(d: str) -> str:
            if d in dim_ssa_cache:
                return dim_ssa_cache[d]
            if d in ir.dim_aliases:
                res = get_dim(ir.dim_aliases[d])
                dim_ssa_cache[d] = res
                return res
            if d.endswith("/2"):
                base = get_dim(d[:-2])
                res = self._fresh(f"half_{d[:-2]}")
                self._emit(f"{res} = arith.divui {base}, {c2} : index")
                dim_ssa_cache[d] = res
                return res
            raise ValueError(f"Unresolved symbolic dimension {d!r} in multi-stage kernel {ir.name!r}")

        def shape_elems_ssa(dims: tuple[str, ...]) -> str:
            cur = get_dim(dims[0])
            for d in dims[1:]:
                nxt = get_dim(d)
                prod = self._fresh("sz")
                self._emit(f"{prod} = arith.muli {cur}, {nxt} : index")
                cur = prod
            return cur

        elem_bytes_map = {"f16": 2, "f32": 4, "i8": 1, "i32": 4, "i64": 8}
        elem_bytes = elem_bytes_map.get(ir.dtype, 4)
        pool_memrefs: dict[int, str] = {}
        sp_budget = sched.per_thread_scratchpad_bytes or (sched.scratchpad_capacity_bytes // max(1, sched.active_threads))
        sp_alloc_used = 0
        for wp in sched.workspace_pools:
            pid = wp.pool_id
            ext_pool = f"%pool_{pid}"
            sp_elems = max(1, wp.estimated_bytes // elem_bytes)
            eff_shapes = tuple(sd[1:] if (wp.per_head and len(sd) >= 2) else sd for sd in wp.shape_dims)
            if wp.tier == "scratchpad" and sp_alloc_used + sp_elems * elem_bytes <= sp_budget:
                sp_alloc_used += sp_elems * elem_bytes
                # Compute runtime element count across pool's symbolic shapes
                req_elems = shape_elems_ssa(eff_shapes[0])
                for sd in eff_shapes[1:]:
                    alt_elems = shape_elems_ssa(sd)
                    nxt_max = self._fresh(f"pmax_{pid}")
                    self._emit(f"{nxt_max} = arith.maxui {req_elems}, {alt_elems} : index")
                    req_elems = nxt_max
                sp_slab = self._fresh(f"sp_slab_{pid}")
                sp_cast = self._fresh(f"sp_cast_{pid}")
                sp_cap_c = self._fresh(f"sp_cap_{pid}")
                fits_l1 = self._fresh(f"sp_fit_{pid}")
                eff_pool = self._fresh(f"eff_pool_{pid}")
                self._emit(f"// Pool {pid}: promoted to on-chip {sched.scratchpad_name} ({sp_elems * elem_bytes} B)")
                self._emit(f"{sp_slab} = memref.alloca() {{alignment = 64}} : memref<{sp_elems}x{self.mlir_ty}>")
                self._emit(f"{sp_cast} = memref.cast {sp_slab} : memref<{sp_elems}x{self.mlir_ty}> to memref<?x{self.mlir_ty}>")
                self._emit(f"{sp_cap_c} = arith.constant {sp_elems} : index")
                self._emit(f"{fits_l1} = arith.cmpi ule, {req_elems}, {sp_cap_c} : index")
                if wp.per_head:
                    use_sp = fits_l1
                else:
                    is_single_w = self._fresh(f"sp_1w_{pid}")
                    use_sp = self._fresh(f"sp_use_{pid}")
                    self._emit(f"{is_single_w} = arith.cmpi eq, %num_workers, {c1} : index")
                    self._emit(f"{use_sp} = arith.andi {is_single_w}, {fits_l1} : i1")
                self._emit(f"{eff_pool} = arith.select {use_sp}, {sp_cast}, {ext_pool} : memref<?x{self.mlir_ty}>")
                pool_memrefs[pid] = eff_pool
            else:
                pool_memrefs[pid] = ext_pool

        val_to_memref: dict[str, str] = {inp.name: f"%{inp.name}" for inp in ir.inputs}
        val_stride_ssa: dict[str, str] = {}
        strided_set = set(ir.strided_args)
        for inp in ir.inputs:
            if inp.name in strided_set:
                val_stride_ssa[inp.name] = f"%stride_{inp.name}"
        for out_arg in ir.outputs:
            bound = ir.output_bindings[out_arg.name]
            val_to_memref[bound] = f"%{out_arg.name}"
            if out_arg.name in strided_set:
                val_stride_ssa[bound] = f"%stride_{out_arg.name}"
        for t_name, pid in sched.tensor_to_pool.items():
            val_to_memref[t_name] = pool_memrefs[pid]

        temp_allocs: list[str] = []
        mm_ep_idx = 0
        self.helper_decls["_fk_sync_barrier"] = "  func.func private @_fk_sync_barrier(!llvm.ptr) -> ()"

        def _is_row_scalar_val(vname: str, m_dim_name: str, head_ax: str | None) -> bool:
            v = ir.values.get(vname)
            if v is None:
                return False
            if v.dims == (m_dim_name,):
                return True
            return bool(head_ax is not None and v.dims == (head_ax, m_dim_name))

        def _inner_rank(vname: str, head_ax: str | None) -> int:
            v = ir.values.get(vname)
            if v is None:
                return 2
            if head_ax is not None and len(v.dims) >= 2 and len(v.dims) in (2, 3):
                # Strip leading head axis for inner loop offset calculations
                if len(v.dims) == 3:
                    return 2
                if v.dims[0] == head_ax:
                    return 1
            return len(v.dims)

        def emit_stage_passes(
            st_ops: list[IROp],
            st_outputs: tuple[str, ...],
            m_start: str,
            m_end: str,
            col_start: str,
            col_end: str,
            n_ssa: str,
            m_dim_name: str,
            is_2d_stage: bool,
            mem_over: dict[str, tuple[str, int]],
            out_mems: list[tuple[str, int]],
            head_ax: str | None = None,
            mem_base_offs: dict[str, str] | None = None,
        ) -> None:
            op_by_out = {op.out: op for op in st_ops}
            avail: set[str] = {name for name, v in ir.values.items() if v.is_const or v.is_param}
            avail.update(mem_over.keys())
            if is_2d_stage:
                for inp_name in mem_over:
                    if _is_row_scalar_val(inp_name, m_dim_name, head_ax):
                        avail.add(inp_name)

            sub_passes: list[_PassPlan] = []
            for op in st_ops:
                if op.op in ("sum", "max_reduce", "min_reduce", "mean"):
                    sl = _collect_slice(op.args, op_by_out, avail)
                    sub_passes.append(_PassPlan(reduction_op=op, ops=sl, target_vals=op.args))
                    avail.add(op.out)
                elif is_2d_stage and op.out_kind == "scalar" and all(a in avail for a in op.args):
                    avail.add(op.out)
            vec_targets = [o for o in st_outputs if not (is_2d_stage and _is_row_scalar_val(o, m_dim_name, head_ax))]
            vec_out_mems = [
                om for o, om in zip(st_outputs, out_mems)
                if not (is_2d_stage and _is_row_scalar_val(o, m_dim_name, head_ax))
            ]
            vec_out_offs = (
                [mem_base_offs.get(o) if mem_base_offs else None for o in st_outputs if not (is_2d_stage and _is_row_scalar_val(o, m_dim_name, head_ax))]
                if mem_base_offs is not None
                else None
            )
            scalar_targets = [
                (o, om) for o, om in zip(st_outputs, out_mems)
                if is_2d_stage and _is_row_scalar_val(o, m_dim_name, head_ax)
            ]
            if vec_targets:
                final_sl = _collect_slice(vec_targets, op_by_out, avail)
                sub_passes.append(_PassPlan(reduction_op=None, ops=final_sl, target_vals=tuple(vec_targets)))

            r_iv = self._fresh("r")
            self._emit(f"scf.for {r_iv} = {m_start} to {m_end} step {c1} {{")
            self.indent += 1
            row_off = self._fresh("ro")
            self._emit(f"{row_off} = arith.muli {r_iv}, {n_ssa} : index")
            self._emit_stage_row_tail(
                st_ops, sub_passes, r_iv, row_off, m_dim_name, col_start, col_end,
                base_scalar_env, mem_over, vec_out_mems, c0, c1, cW,
                is_2d_stage=is_2d_stage, scalar_targets=scalar_targets,
                head_ax=head_ax, mem_base_offs=mem_base_offs, out_base_offs=vec_out_offs,
            )
            self.indent -= 1
            self._emit("}")

        stage_order = sched.stage_order or tuple(st.stage_id for st in ir.stages)
        ordered_stages = [ir.stages[sid] for sid in stage_order]
        if len(ordered_stages) > 1:
            self._emit(f"// Consumer-first stage schedule order: {list(stage_order)}")
        def emit_one_stage(
            st: StageIR,
            exec_idx: int,
            eff_tid: str,
            eff_nw: str,
            head_base: dict[str, str] | None = None,
            head_mm_ep_pool: dict[int, list[str]] | None = None,
        ) -> None:
            nonlocal mm_ep_idx
            self._emit(f"// --- Stage {st.stage_id} (exec #{exec_idx}): {st.kind} -> {st.outputs} ---")
            h_ax = st.head_axis
            out_mems = [(val_to_memref[o], _inner_rank(o, h_ax)) for o in st.outputs]
            mem_over = {v: (val_to_memref[v], _inner_rank(v, h_ax)) for v in st.inputs if v in val_to_memref}

            if st.kind == "split_heads":
                src_name = st.inputs[0]
                dst_name = st.outputs[0]
                src_m = val_to_memref[src_name]
                dst_m = val_to_memref[dst_name]
                sh_h, sh_m, sh_d = st.dims
                H_ssa = get_dim(sh_h)
                M_ssa = get_dim(sh_m)
                D_ssa = get_dim(sh_d)
                HD_ssa = self._fresh("sh_hd")
                MD_ssa = self._fresh("sh_md")
                self._emit(f"{HD_ssa} = arith.muli {H_ssa}, {D_ssa} : index")
                self._emit(f"{MD_ssa} = arith.muli {M_ssa}, {D_ssa} : index")
                dst_stride = val_stride_ssa.get(dst_name, MD_ssa)
                rem_d = self._fresh("sh_rem")
                ve_d = self._fresh("sh_ve")
                self._emit(f"{rem_d} = arith.remui {D_ssa}, {cW} : index")
                self._emit(f"{ve_d} = arith.subi {D_ssa}, {rem_d} : index")
                hs, he = self._emit_thread_range(H_ssa, eff_tid, eff_nw, c0, c1)
                hv = self._fresh("sh_h")
                self._emit(f"scf.for {hv} = {hs} to {he} step {c1} {{")
                self.indent += 1
                h_src_off = self._fresh("sh_hso")
                h_dst_off = self._fresh("sh_hdo")
                self._emit(f"{h_src_off} = arith.muli {hv}, {D_ssa} : index")
                self._emit(f"{h_dst_off} = arith.muli {hv}, {dst_stride} : index")
                mv = self._fresh("sh_m")
                self._emit(f"scf.for {mv} = {c0} to {M_ssa} step {c1} {{")
                self.indent += 1
                s_mo = self._fresh("sh_smo")
                s_bo = self._fresh("sh_sbo")
                d_mo = self._fresh("sh_dmo")
                d_bo = self._fresh("sh_dbo")
                self._emit(f"{s_mo} = arith.muli {mv}, {HD_ssa} : index")
                self._emit(f"{s_bo} = arith.addi {s_mo}, {h_src_off} : index")
                self._emit(f"{d_mo} = arith.muli {mv}, {D_ssa} : index")
                self._emit(f"{d_bo} = arith.addi {h_dst_off}, {d_mo} : index")
                jv = self._fresh("sh_jv")
                self._emit(f"scf.for {jv} = {c0} to {ve_d} step {cW} {{")
                self.indent += 1
                si, di, lv = self._fresh("sh_si"), self._fresh("sh_di"), self._fresh("sh_lv")
                self._emit(f"{si} = arith.addi {s_bo}, {jv} : index")
                self._emit(f"{di} = arith.addi {d_bo}, {jv} : index")
                self._emit(f"{lv} = vector.load {src_m}[{si}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                self._emit(f"vector.store {lv}, {dst_m}[{di}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                self.indent -= 1
                self._emit("}")
                jt = self._fresh("sh_jt")
                self._emit(f"scf.for {jt} = {ve_d} to {D_ssa} step {c1} {{")
                self.indent += 1
                si, di, ls = self._fresh("sh_sit"), self._fresh("sh_dit"), self._fresh("sh_ls")
                self._emit(f"{si} = arith.addi {s_bo}, {jt} : index")
                self._emit(f"{di} = arith.addi {d_bo}, {jt} : index")
                self._emit(f"{ls} = memref.load {src_m}[{si}] : memref<?x{self.mlir_ty}>")
                self._emit(f"memref.store {ls}, {dst_m}[{di}] : memref<?x{self.mlir_ty}>")
                self.indent -= 1
                self._emit("}")
                self.indent -= 1
                self._emit("}")
                self.indent -= 1
                self._emit("}")
                return

            if st.kind == "merge_heads":
                src_name = st.inputs[0]
                dst_name = st.outputs[0]
                src_m = val_to_memref[src_name]
                dst_m = val_to_memref[dst_name]
                mh_h, mh_m, mh_d = ir.values[src_name].dims
                H_ssa = get_dim(mh_h)
                M_ssa = get_dim(mh_m)
                D_ssa = get_dim(mh_d)
                HD_ssa = self._fresh("mh_hd")
                MD_ssa = self._fresh("mh_md")
                self._emit(f"{HD_ssa} = arith.muli {H_ssa}, {D_ssa} : index")
                self._emit(f"{MD_ssa} = arith.muli {M_ssa}, {D_ssa} : index")
                src_stride = val_stride_ssa.get(src_name, MD_ssa)
                rem_d = self._fresh("mh_rem")
                ve_d = self._fresh("mh_ve")
                self._emit(f"{rem_d} = arith.remui {D_ssa}, {cW} : index")
                self._emit(f"{ve_d} = arith.subi {D_ssa}, {rem_d} : index")
                hs, he = self._emit_thread_range(H_ssa, eff_tid, eff_nw, c0, c1)
                hv = self._fresh("mh_h")
                self._emit(f"scf.for {hv} = {hs} to {he} step {c1} {{")
                self.indent += 1
                h_src_off = self._fresh("mh_hso")
                h_dst_off = self._fresh("mh_hdo")
                self._emit(f"{h_src_off} = arith.muli {hv}, {src_stride} : index")
                self._emit(f"{h_dst_off} = arith.muli {hv}, {D_ssa} : index")
                mv = self._fresh("mh_m")
                self._emit(f"scf.for {mv} = {c0} to {M_ssa} step {c1} {{")
                self.indent += 1
                s_mo = self._fresh("mh_smo")
                s_bo = self._fresh("mh_sbo")
                d_mo = self._fresh("mh_dmo")
                d_bo = self._fresh("mh_dbo")
                self._emit(f"{s_mo} = arith.muli {mv}, {D_ssa} : index")
                self._emit(f"{s_bo} = arith.addi {h_src_off}, {s_mo} : index")
                self._emit(f"{d_mo} = arith.muli {mv}, {HD_ssa} : index")
                self._emit(f"{d_bo} = arith.addi {d_mo}, {h_dst_off} : index")
                jv = self._fresh("mh_jv")
                self._emit(f"scf.for {jv} = {c0} to {ve_d} step {cW} {{")
                self.indent += 1
                si, di, lv = self._fresh("mh_si"), self._fresh("mh_di"), self._fresh("mh_lv")
                self._emit(f"{si} = arith.addi {s_bo}, {jv} : index")
                self._emit(f"{di} = arith.addi {d_bo}, {jv} : index")
                self._emit(f"{lv} = vector.load {src_m}[{si}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                self._emit(f"vector.store {lv}, {dst_m}[{di}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                self.indent -= 1
                self._emit("}")
                jt = self._fresh("mh_jt")
                self._emit(f"scf.for {jt} = {ve_d} to {D_ssa} step {c1} {{")
                self.indent += 1
                si, di, ls = self._fresh("mh_sit"), self._fresh("mh_dit"), self._fresh("mh_ls")
                self._emit(f"{si} = arith.addi {s_bo}, {jt} : index")
                self._emit(f"{di} = arith.addi {d_bo}, {jt} : index")
                self._emit(f"{ls} = memref.load {src_m}[{si}] : memref<?x{self.mlir_ty}>")
                self._emit(f"memref.store {ls}, {dst_m}[{di}] : memref<?x{self.mlir_ty}>")
                self.indent -= 1
                self._emit("}")
                self.indent -= 1
                self._emit("}")
                self.indent -= 1
                self._emit("}")
                return

            if st.kind == "row":
                is_2d = len(st.dims) == 2
                m_ssa = get_dim(st.dims[0]) if is_2d else c1
                n_ssa = get_dim(st.dims[-1])
                has_red = any(op.op in ("sum", "max_reduce", "min_reduce", "mean") for op in st.ops)
                if h_ax is not None:
                    # Inside a head loop, one thread executes all inner rows/cols sequentially without barriers
                    emit_stage_passes(
                        st.ops, st.outputs, c0, m_ssa, c0, n_ssa, n_ssa, st.dims[0], is_2d, mem_over, out_mems,
                        head_ax=h_ax, mem_base_offs=head_base,
                    )
                elif is_2d and not has_red:
                    m_ge_w = self._fresh("mgew")
                    self._emit(f"{m_ge_w} = arith.cmpi uge, {m_ssa}, {eff_nw} : index")
                    self._emit(f"scf.if {m_ge_w} {{")
                    self.indent += 1
                    rs, re = self._emit_thread_range(m_ssa, eff_tid, eff_nw, c0, c1)
                    emit_stage_passes(st.ops, st.outputs, rs, re, c0, n_ssa, n_ssa, st.dims[0], True, mem_over, out_mems)
                    self.indent -= 1
                    self._emit("} else {")
                    self.indent += 1
                    cs, ce = self._emit_vec_thread_range(n_ssa, eff_tid, eff_nw, c0, c1, cW)
                    emit_stage_passes(st.ops, st.outputs, c0, m_ssa, cs, ce, n_ssa, st.dims[0], True, mem_over, out_mems)
                    self.indent -= 1
                    self._emit("}")
                elif is_2d:
                    rs, re = self._emit_thread_range(m_ssa, eff_tid, eff_nw, c0, c1)
                    emit_stage_passes(st.ops, st.outputs, rs, re, c0, n_ssa, n_ssa, st.dims[0], True, mem_over, out_mems)
                else:
                    cs, ce = self._emit_vec_thread_range(n_ssa, eff_tid, eff_nw, c0, c1, cW)
                    emit_stage_passes(st.ops, st.outputs, c0, c1, cs, ce, n_ssa, st.dims[0], False, mem_over, out_mems)

            elif st.kind == "slice_concat":
                m_ssa = get_dim(st.dims[0])
                d_ssa = get_dim(st.dims[1])
                d2_ssa = get_dim(f"{st.dims[1]}/2")
                lo_ops = [op for op in st.ops if op.op == "slice_lo"]
                hi_ops = [op for op in st.ops if op.op == "slice_hi"]
                concat_ops = [op for op in st.ops if op.op == "concat"]
                elem_ops = [op for op in st.ops if op.op not in ("slice_lo", "slice_hi", "concat")]

                def emit_slice_concat_region(rs: str, re: str, js: str, je: str) -> None:
                    tot_j = self._fresh("sc_tj")
                    rem_j = self._fresh("rem_d2")
                    ve_j = self._fresh("ve_d2")
                    self._emit(f"{tot_j} = arith.subi {je}, {js} : index")
                    self._emit(f"{rem_j} = arith.remui {tot_j}, {cW} : index")
                    self._emit(f"{ve_j} = arith.subi {je}, {rem_j} : index")

                    r_iv = self._fresh("sc_r")
                    self._emit(f"scf.for {r_iv} = {rs} to {re} step {c1} {{")
                    self.indent += 1
                    row_d = self._fresh("rd")
                    row_d2 = self._fresh("rd2")
                    self._emit(f"{row_d} = arith.muli {r_iv}, {d_ssa} : index")
                    self._emit(f"{row_d2} = arith.muli {r_iv}, {d2_ssa} : index")

                    def emit_slice_loop(loop_s: str, loop_e: str, step_var: str, is_v: bool) -> None:
                        jv = self._fresh("sj")
                        self._emit(f"scf.for {jv} = {loop_s} to {loop_e} step {step_var} {{")
                        self.indent += 1
                        l_env: dict[str, str] = {}
                        idx_lo = self._fresh("ilo")
                        idx_hi = self._fresh("ihi")
                        idx_half = self._fresh("ihalf")
                        self._emit(f"{idx_lo} = arith.addi {row_d}, {jv} : index")
                        self._emit(f"{idx_hi} = arith.addi {idx_lo}, {d2_ssa} : index")
                        self._emit(f"{idx_half} = arith.addi {row_d2}, {jv} : index")
                        for lop in lo_ops:
                            src_m = val_to_memref[lop.args[0]]
                            s_off = self._add_opt_off(idx_lo, head_base.get(lop.args[0]) if head_base else None)
                            ld = self._fresh("slo")
                            if is_v:
                                self._emit(f"{ld} = vector.load {src_m}[{s_off}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                            else:
                                self._emit(f"{ld} = memref.load {src_m}[{s_off}] : memref<?x{self.mlir_ty}>")
                            l_env[lop.out] = ld
                        for hop in hi_ops:
                            src_m = val_to_memref[hop.args[0]]
                            s_off = self._add_opt_off(idx_hi, head_base.get(hop.args[0]) if head_base else None)
                            ld = self._fresh("shi")
                            if is_v:
                                self._emit(f"{ld} = vector.load {src_m}[{s_off}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                            else:
                                self._emit(f"{ld} = memref.load {src_m}[{s_off}] : memref<?x{self.mlir_ty}>")
                            l_env[hop.out] = ld
                        slice_srcs = {op.args[0] for op in (*lo_ops, *hi_ops)}
                        for inp_n in st.inputs:
                            if inp_n in slice_srcs or inp_n in l_env:
                                continue
                            src_m = val_to_memref[inp_n]
                            s_off = self._add_opt_off(idx_half, head_base.get(inp_n) if head_base else None)
                            ld = self._fresh("sh")
                            if is_v:
                                self._emit(f"{ld} = vector.load {src_m}[{s_off}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                            else:
                                self._emit(f"{ld} = memref.load {src_m}[{s_off}] : memref<?x{self.mlir_ty}>")
                            l_env[inp_n] = ld
                        for eop in elem_ops:
                            if is_v:
                                res = [self._resolve_vec(a, l_env, base_scalar_env) for a in eop.args]
                                l_env[eop.out] = self._emit_primitive(eop, res, is_vec=True)
                            else:
                                res = [self._resolve_scalar(a, {**base_scalar_env, **l_env}) for a in eop.args]
                                l_env[eop.out] = self._emit_primitive(eop, res, is_vec=False)
                        if concat_ops:
                            for cop in concat_ops:
                                om = val_to_memref[cop.out]
                                obo = head_base.get(cop.out) if head_base else None
                                o_lo = self._add_opt_off(idx_lo, obo)
                                o_hi = self._add_opt_off(idx_hi, obo)
                                if is_v:
                                    v0 = self._resolve_vec(cop.args[0], l_env, base_scalar_env)
                                    v1 = self._resolve_vec(cop.args[1], l_env, base_scalar_env)
                                    self._emit(f"vector.store {v0}, {om}[{o_lo}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                                    self._emit(f"vector.store {v1}, {om}[{o_hi}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                                else:
                                    s0 = self._resolve_scalar(cop.args[0], {**base_scalar_env, **l_env})
                                    s1 = self._resolve_scalar(cop.args[1], {**base_scalar_env, **l_env})
                                    self._emit(f"memref.store {s0}, {om}[{o_lo}] : memref<?x{self.mlir_ty}>")
                                    self._emit(f"memref.store {s1}, {om}[{o_hi}] : memref<?x{self.mlir_ty}>")
                        else:
                            for out_val, (om, _orank) in zip(st.outputs, out_mems):
                                o_half = self._add_opt_off(idx_half, head_base.get(out_val) if head_base else None)
                                if is_v:
                                    vout = self._resolve_vec(out_val, l_env, base_scalar_env)
                                    self._emit(f"vector.store {vout}, {om}[{o_half}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                                else:
                                    sout = self._resolve_scalar(out_val, {**base_scalar_env, **l_env})
                                    self._emit(f"memref.store {sout}, {om}[{o_half}] : memref<?x{self.mlir_ty}>")
                        self.indent -= 1
                        self._emit("}")

                    emit_slice_loop(js, ve_j, cW, is_v=True)
                    emit_slice_loop(ve_j, je, c1, is_v=False)
                    self.indent -= 1
                    self._emit("}")

                if h_ax is not None:
                    emit_slice_concat_region(c0, m_ssa, c0, d2_ssa)
                else:
                    m_ge_w = self._fresh("scm_gew")
                    self._emit(f"{m_ge_w} = arith.cmpi uge, {m_ssa}, {eff_nw} : index")
                    self._emit(f"scf.if {m_ge_w} {{")
                    self.indent += 1
                    rs, re = self._emit_thread_range(m_ssa, eff_tid, eff_nw, c0, c1)
                    emit_slice_concat_region(rs, re, c0, d2_ssa)
                    self.indent -= 1
                    self._emit("} else {")
                    self.indent += 1
                    js, je = self._emit_vec_thread_range(d2_ssa, eff_tid, eff_nw, c0, c1, cW)
                    emit_slice_concat_region(c0, m_ssa, js, je)
                    self.indent -= 1
                    self._emit("}")

            elif st.kind == "transpose":
                tr_op = st.ops[0]
                src_m = val_to_memref[tr_op.args[0]]
                dst_m = val_to_memref[tr_op.out]
                r_ssa = get_dim(st.dims[1])
                c_ssa = get_dim(st.dims[0])
                rs, re = (c0, r_ssa) if h_ax is not None else self._emit_thread_range(r_ssa, eff_tid, eff_nw, c0, c1)
                ri = self._fresh("tr_r")
                ci = self._fresh("tr_c")
                self._emit(f"scf.for {ri} = {rs} to {re} step {c1} {{")
                self.indent += 1
                self._emit(f"scf.for {ci} = {c0} to {c_ssa} step {c1} {{")
                self.indent += 1
                s_off = self._fresh("tso")
                s_idx = self._fresh("tsi")
                d_off = self._fresh("tdo")
                d_idx = self._fresh("tdi")
                val = self._fresh("tv")
                self._emit(f"{s_off} = arith.muli {ri}, {c_ssa} : index")
                self._emit(f"{s_idx} = arith.addi {s_off}, {ci} : index")
                s_idx_off = self._add_opt_off(s_idx, head_base.get(tr_op.args[0]) if head_base else None)
                self._emit(f"{val} = memref.load {src_m}[{s_idx_off}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{d_off} = arith.muli {ci}, {r_ssa} : index")
                self._emit(f"{d_idx} = arith.addi {d_off}, {ri} : index")
                d_idx_off = self._add_opt_off(d_idx, head_base.get(tr_op.out) if head_base else None)
                self._emit(f"memref.store {val}, {dst_m}[{d_idx_off}] : memref<?x{self.mlir_ty}>")
                self.indent -= 1
                self._emit("}")
                self.indent -= 1
                self._emit("}")

            elif st.kind in ("matmul", "matmul_reduction"):
                assert st.matmul_dims is not None
                m_dim_s, k_dim_s, n_dim_s = st.matmul_dims
                m_ssa = get_dim(m_dim_s)
                k_ssa = get_dim(k_dim_s)
                n_ssa = get_dim(n_dim_s)
                mm_ops = [op for op in st.ops if op.op == "matmul"]

                if sched.uses_matmul_unit and ir.dtype in ("f32", "f16"):
                    mm_fn = "_fk_matmul_unit_f32" if ir.dtype == "f32" else "_fk_matmul_unit_f16"
                    self.helper_decls[mm_fn] = (
                        f"  func.func private @{mm_fn}(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()"
                    )
                    has_epilogue = (st.kind == "matmul_reduction") or any(op.op != "matmul" for op in st.ops)
                    mm_dsts: list[str] = []
                    mm_dst_offs: list[str | None] = []
                    st_mem_over = dict(mem_over)
                    st_base = dict(head_base) if head_base else {}
                    local_ep_list = head_mm_ep_pool.get(st.stage_id, []) if head_mm_ep_pool else []
                    local_ep_i = 0
                    for mm_op in mm_ops:
                        if has_epilogue and mm_op.out not in st.outputs and mm_op.out not in sched.tensor_to_pool:
                            if h_ax is not None:
                                mm_dst = local_ep_list[local_ep_i]
                                local_ep_i += 1
                            else:
                                mm_dst = f"%mm_ep_{mm_ep_idx}"
                                mm_ep_idx += 1
                            mm_off = None
                        else:
                            mm_dst = val_to_memref[mm_op.out]
                            mm_off = st_base.get(mm_op.out)
                        mm_dsts.append(mm_dst)
                        mm_dst_offs.append(mm_off)
                        if has_epilogue:
                            st_mem_over[mm_op.out] = (mm_dst, 2)
                            if mm_off is None:
                                st_base.pop(mm_op.out, None)
                            else:
                                st_base[mm_op.out] = mm_off

                    def _emit_mm_calls() -> None:
                        m_i64 = self._fresh("mm_m64")
                        k_i64 = self._fresh("mm_k64")
                        n_i64 = self._fresh("mm_n64")
                        self._emit(f"{m_i64} = arith.index_cast {m_ssa} : index to i64")
                        self._emit(f"{k_i64} = arith.index_cast {k_ssa} : index to i64")
                        self._emit(f"{n_i64} = arith.index_cast {n_ssa} : index to i64")
                        for mm_op, mm_dst, mm_dst_off in zip(mm_ops, mm_dsts, mm_dst_offs):
                            a_mem = val_to_memref[mm_op.args[0]]
                            is_b_trans = mm_op.args[1] in st.transposed_rhs
                            b_name = st.transposed_rhs[mm_op.args[1]] if is_b_trans else mm_op.args[1]
                            b_mem = val_to_memref[b_name]
                            a_ptr = self._memref_to_ptr(a_mem, head_base.get(mm_op.args[0]) if head_base else None)
                            b_ptr = self._memref_to_ptr(b_mem, head_base.get(b_name) if head_base else None)
                            c_ptr = self._memref_to_ptr(mm_dst, mm_dst_off)
                            btr_i64 = self._get_i64_const(1 if is_b_trans else 0)
                            self._emit(
                                f"func.call @{mm_fn}({a_ptr}, {b_ptr}, {c_ptr}, {m_i64}, {k_i64}, {n_i64}, {btr_i64}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()"
                            )

                    if h_ax is not None:
                        _emit_mm_calls()
                    else:
                        is_w0 = self._fresh("is_w0")
                        self._emit(f"{is_w0} = arith.cmpi eq, {eff_tid}, {c0} : index")
                        self._emit(f"scf.if {is_w0} {{")
                        self.indent += 1
                        _emit_mm_calls()
                        self.indent -= 1
                        self._emit("}")

                    if has_epilogue:
                        if h_ax is None:
                            self._emit("func.call @_fk_sync_barrier(%barrier_ptr) : (!llvm.ptr) -> ()")
                        ep_ops = [op for op in st.ops if op.op != "matmul"]
                        if h_ax is not None:
                            emit_stage_passes(
                                ep_ops, st.outputs, c0, m_ssa, c0, n_ssa, n_ssa, m_dim_s, True,
                                st_mem_over, out_mems, head_ax=h_ax, mem_base_offs=st_base or None,
                            )
                        elif st.kind == "matmul_reduction":
                            rs, re = self._emit_thread_range(m_ssa, eff_tid, eff_nw, c0, c1)
                            emit_stage_passes(
                                ep_ops, st.outputs, rs, re, c0, n_ssa, n_ssa, m_dim_s, True, st_mem_over, out_mems
                            )
                        else:
                            mm_gew = self._fresh("mm_gew")
                            self._emit(f"{mm_gew} = arith.cmpi uge, {m_ssa}, {eff_nw} : index")
                            self._emit(f"scf.if {mm_gew} {{")
                            self.indent += 1
                            ms, me = self._emit_thread_range(m_ssa, eff_tid, eff_nw, c0, c1)
                            emit_stage_passes(
                                ep_ops, st.outputs, ms, me, c0, n_ssa, n_ssa, m_dim_s, True, st_mem_over, out_mems
                            )
                            self.indent -= 1
                            self._emit("} else {")
                            self.indent += 1
                            ns, ne = self._emit_vec_thread_range(n_ssa, eff_tid, eff_nw, c0, c1, cW)
                            emit_stage_passes(
                                ep_ops, st.outputs, c0, m_ssa, ns, ne, n_ssa, m_dim_s, True, st_mem_over, out_mems
                            )
                            self.indent -= 1
                            self._emit("}")
                else:
                    tn = sched.matmul_tile[1] if sched.matmul_tile else self.W * 2
                    tk = sched.matmul_tile[2] if sched.matmul_tile else 8

                    if st.kind == "matmul_reduction":
                        row_bufs: list[str] = []
                        acc_rows: list[str] = []
                        st_mem_over = dict(mem_over)
                        st_base = dict(head_base) if head_base else {}
                        for idx, mm_op in enumerate(mm_ops):
                            rb = self._fresh(f"st{st.stage_id}_rb_{idx}")
                            ab = self._fresh(f"st{st.stage_id}_ab_{idx}")
                            self._emit(f"{rb} = memref.alloc({n_ssa}) : memref<?x{self.mlir_ty}>")
                            self._emit(f"{ab} = memref.alloca() : memref<{tn}x{self.mlir_ty}>")
                            row_bufs.append(rb)
                            acc_rows.append(ab)
                            st_mem_over[mm_op.out] = (rb, 1)
                            st_base.pop(mm_op.out, None)

                        op_by_out = {op.out: op for op in st.ops}
                        avail: set[str] = {name for name, v in ir.values.items() if v.is_const or v.is_param}
                        avail.update(st_mem_over.keys())
                        for inp_name in st_mem_over:
                            if _is_row_scalar_val(inp_name, m_dim_s, h_ax):
                                avail.add(inp_name)
                        sub_passes: list[_PassPlan] = []
                        for sop in st.ops:
                            if sop.op == "matmul":
                                continue
                            if sop.op in ("sum", "max_reduce", "min_reduce", "mean"):
                                sl = _collect_slice(sop.args, op_by_out, avail)
                                sub_passes.append(_PassPlan(reduction_op=sop, ops=sl, target_vals=sop.args))
                                avail.add(sop.out)
                            elif sop.out_kind == "scalar" and all(a in avail for a in sop.args):
                                avail.add(sop.out)
                        vec_targets = [o for o in st.outputs if not _is_row_scalar_val(o, m_dim_s, h_ax)]
                        vec_out_mems = [om for o, om in zip(st.outputs, out_mems) if not _is_row_scalar_val(o, m_dim_s, h_ax)]
                        vec_out_offs = (
                            [st_base.get(o) for o in st.outputs if not _is_row_scalar_val(o, m_dim_s, h_ax)]
                            if head_base is not None
                            else None
                        )
                        scalar_targets = [(o, om) for o, om in zip(st.outputs, out_mems) if _is_row_scalar_val(o, m_dim_s, h_ax)]
                        if vec_targets:
                            sub_passes.append(
                                _PassPlan(reduction_op=None, ops=_collect_slice(vec_targets, op_by_out, avail), target_vals=tuple(vec_targets))
                            )

                        ms, me = (c0, m_ssa) if h_ax is not None else self._emit_thread_range(m_ssa, eff_tid, eff_nw, c0, c1)
                        self._emit_row_matmul_into_bufs(
                            mm_ops, st.transposed_rhs, val_to_memref, row_bufs, acc_rows,
                            ms, me, k_ssa, c0, n_ssa, n_ssa, tn, tk, c0, c1, cW,
                            post_row_fn=lambda r_iv, row_off: self._emit_stage_row_tail(
                                st.ops, sub_passes, r_iv, row_off, m_dim_s, c0, n_ssa,
                                base_scalar_env, st_mem_over, vec_out_mems, c0, c1, cW,
                                is_2d_stage=True, scalar_targets=scalar_targets,
                                head_ax=h_ax, mem_base_offs=st_base or None, out_base_offs=vec_out_offs,
                            ),
                            mem_base_offs=head_base,
                        )
                        for rb in row_bufs:
                            self._emit(f"memref.dealloc {rb} : memref<?x{self.mlir_ty}>")
                    else:
                        def emit_mm_slice(ms: str, me: str, ns: str, ne: str) -> None:
                            if not st.transposed_rhs:
                                self._emit_stage_matmul_epilogue(
                                    st.ops, mm_ops, st.outputs, val_to_memref, out_mems,
                                    ms, me, k_ssa, ns, ne, n_ssa, m_dim_s, base_scalar_env, c0, c1, cW,
                                    mem_base_offs=head_base,
                                    out_base_offs=([head_base.get(o) for o in st.outputs] if head_base else None),
                                )
                            else:
                                row_bufs = []
                                acc_rows = []
                                st_mem_over = dict(mem_over)
                                st_base = dict(head_base) if head_base else {}
                                for idx, mm_op in enumerate(mm_ops):
                                    rb = self._fresh(f"st{st.stage_id}_rb_{idx}")
                                    ab = self._fresh(f"st{st.stage_id}_ab_{idx}")
                                    self._emit(f"{rb} = memref.alloc({n_ssa}) : memref<?x{self.mlir_ty}>")
                                    self._emit(f"{ab} = memref.alloca() : memref<{tn}x{self.mlir_ty}>")
                                    row_bufs.append(rb)
                                    acc_rows.append(ab)
                                    st_mem_over[mm_op.out] = (rb, 1)
                                    st_base.pop(mm_op.out, None)
                                op_by_out = {op.out: op for op in st.ops}
                                avail = {name for name, v in ir.values.items() if v.is_const or v.is_param} | set(st_mem_over.keys())
                                ep_plan = _PassPlan(
                                    reduction_op=None,
                                    ops=_collect_slice(st.outputs, op_by_out, avail),
                                    target_vals=st.outputs,
                                )
                                self._emit_row_matmul_into_bufs(
                                    mm_ops, st.transposed_rhs, val_to_memref, row_bufs, acc_rows,
                                    ms, me, k_ssa, ns, ne, n_ssa, tn, tk, c0, c1, cW,
                                    post_row_fn=lambda r_iv, row_off: self._emit_stage_row_tail(
                                        st.ops, [ep_plan], r_iv, row_off, m_dim_s, ns, ne,
                                        base_scalar_env, st_mem_over, out_mems, c0, c1, cW,
                                        head_ax=h_ax, mem_base_offs=st_base or None,
                                        out_base_offs=([head_base.get(o) for o in st.outputs] if head_base else None),
                                    ),
                                    mem_base_offs=head_base,
                                )
                                for rb in row_bufs:
                                    self._emit(f"memref.dealloc {rb} : memref<?x{self.mlir_ty}>")

                        if h_ax is not None:
                            emit_mm_slice(c0, m_ssa, c0, n_ssa)
                        else:
                            mm_gew = self._fresh("mm_gew")
                            self._emit(f"{mm_gew} = arith.cmpi uge, {m_ssa}, {eff_nw} : index")
                            self._emit(f"scf.if {mm_gew} {{")
                            self.indent += 1
                            ms, me = self._emit_thread_range(m_ssa, eff_tid, eff_nw, c0, c1)
                            emit_mm_slice(ms, me, c0, n_ssa)
                            self.indent -= 1
                            self._emit("} else {")
                            self.indent += 1
                            ns, ne = self._emit_vec_thread_range(n_ssa, eff_tid, eff_nw, c0, c1, cW)
                            emit_mm_slice(c0, m_ssa, ns, ne)
                            self.indent -= 1
                            self._emit("}")

        exec_idx = 0
        n_ord = len(ordered_stages)
        while exec_idx < n_ord:
            st = ordered_stages[exec_idx]
            if st.head_axis is not None and st.kind != "split_heads":
                h_ax = st.head_axis
                grp_end = exec_idx + 1
                while grp_end < n_ord:
                    nx = ordered_stages[grp_end]
                    if nx.head_axis == h_ax and nx.kind != "split_heads":
                        grp_end += 1
                    else:
                        break
                grp_stages = ordered_stages[exec_idx:grp_end]

                # Allocate thread-private matmul epilogue buffers outside the head loop
                head_mm_ep_pool: dict[int, list[str]] = {}
                if sched.uses_matmul_unit and ir.dtype in ("f32", "f16"):
                    for gst in grp_stages:
                        if gst.kind not in ("matmul", "matmul_reduction") or gst.matmul_dims is None:
                            continue
                        gm, _, gn = gst.matmul_dims
                        g_mm_ops = [op for op in gst.ops if op.op == "matmul"]
                        g_ep = (gst.kind == "matmul_reduction") or any(op.op != "matmul" for op in gst.ops)
                        if not g_ep:
                            continue
                        bufs_for_st: list[str] = []
                        for gop in g_mm_ops:
                            if gop.out not in gst.outputs and gop.out not in sched.tensor_to_pool:
                                gsz = shape_elems_ssa((gm, gn))
                                gb = self._fresh(f"hmm_ep_{gst.stage_id}")
                                self._emit(f"{gb} = memref.alloc({gsz}) : memref<?x{self.mlir_ty}>")
                                temp_allocs.append(gb)
                                bufs_for_st.append(gb)
                        if bufs_for_st:
                            head_mm_ep_pool[gst.stage_id] = bufs_for_st

                H_ssa = get_dim(h_ax)
                hs, he = self._emit_thread_range(H_ssa, "%tid", "%num_workers", c0, c1)
                hv = self._fresh(f"h_{h_ax}")
                self._emit(f"// === Head-batched region (axis={h_ax}, stages={[s.stage_id for s in grp_stages]}) ===")
                self._emit(f"scf.for {hv} = {hs} to {he} step {c1} {{")
                self.indent += 1

                # Compute per-value head offsets for non-per_head rank-3/rank-2 tensors
                grp_vals: list[str] = []
                seen_gv: set[str] = set()
                for gst in grp_stages:
                    for vname in (*gst.inputs, *gst.outputs, *(gst.transposed_rhs.values())):
                        if vname not in seen_gv:
                            seen_gv.add(vname)
                            grp_vals.append(vname)
                    for gop in gst.ops:
                        for vname in (*gop.args, gop.out):
                            if vname not in seen_gv:
                                seen_gv.add(vname)
                                grp_vals.append(vname)

                head_base: dict[str, str] = {}
                gqa_idx_cache: dict[str, str] = {}
                stride_cache: dict[tuple[str, tuple[str, ...]], str] = {}

                for vname in grp_vals:
                    iv = ir.values.get(vname)
                    if iv is None or len(iv.dims) < 2:
                        continue
                    if len(iv.dims) == 2 and iv.dims[0] != h_ax:
                        continue
                    pid_v = sched.tensor_to_pool.get(vname)
                    if pid_v is not None and sched.workspace_pools[pid_v].per_head:
                        continue
                    vh = iv.dims[0]
                    inner_d = iv.dims[1:]
                    if vh == h_ax:
                        h_idx = hv
                    else:
                        if vh not in gqa_idx_cache:
                            grp_f = self._fresh(f"gqa_{vh}")
                            q_idx = self._fresh(f"gqah_{vh}")
                            vh_ssa = get_dim(vh)
                            self._emit(f"{grp_f} = arith.divui {H_ssa}, {vh_ssa} : index")
                            self._emit(f"{q_idx} = arith.divui {hv}, {grp_f} : index")
                            gqa_idx_cache[vh] = q_idx
                        h_idx = gqa_idx_cache[vh]
                    if vname in val_stride_ssa:
                        h_stride = val_stride_ssa[vname]
                    else:
                        sc_key = (vname if vname in val_stride_ssa else "", inner_d)
                        if sc_key not in stride_cache:
                            stride_cache[sc_key] = shape_elems_ssa(inner_d)
                        h_stride = stride_cache[sc_key]
                    hoff = self._fresh(f"hoff_{vname.lstrip('%')}")
                    self._emit(f"{hoff} = arith.muli {h_idx}, {h_stride} : index")
                    head_base[vname] = hoff

                for g_i, gst in enumerate(grp_stages):
                    emit_one_stage(gst, exec_idx + g_i, c0, c1, head_base=head_base, head_mm_ep_pool=head_mm_ep_pool)

                self.indent -= 1
                self._emit("}")
                if grp_end < n_ord:
                    self._emit("func.call @_fk_sync_barrier(%barrier_ptr) : (!llvm.ptr) -> ()")
                exec_idx = grp_end
            else:
                emit_one_stage(st, exec_idx, "%tid", "%num_workers")
                if exec_idx + 1 < n_ord:
                    self._emit("func.call @_fk_sync_barrier(%barrier_ptr) : (!llvm.ptr) -> ()")
                exec_idx += 1

        for ta in temp_allocs:
            self._emit(f"memref.dealloc {ta} : memref<?x{self.mlir_ty}>")

    def _emit_stage_row_tail(
        self,
        st_ops: list[IROp],
        sub_passes: list[_PassPlan],
        r_iv: str,
        row_off: str,
        m_dim_s: str,
        col_start: str,
        col_end: str,
        base_scalar_env: dict[str, str],
        st_mem_over: dict[str, tuple[str, int]],
        out_mems: list[tuple[str, int]],
        c0: str,
        c1: str,
        cW: str,
        is_2d_stage: bool = True,
        scalar_targets: Sequence[tuple[str, tuple[str, int]]] = (),
        head_ax: str | None = None,
        mem_base_offs: dict[str, str] | None = None,
        out_base_offs: Sequence[str | None] | None = None,
    ) -> None:
        promote_f32 = (
            self.mlir_ty == "f16"
            and any(
                sp.reduction_op is not None and sp.reduction_op.op in ("sum", "mean")
                for sp in sub_passes
            )
        )
        orig_mlir_ty, orig_vec_ty = self.mlir_ty, self.vec_ty
        if promote_f32:
            self.mlir_ty = "f32"
            self.vec_ty = f"vector<{self.W}xf32>"
            s_env = {}
            for sk, ssa in base_scalar_env.items():
                ext_sk = self._fresh(f"ext_{sk.lstrip('%')}")
                self._emit(f"{ext_sk} = arith.extf {ssa} : f16 to f32")
                s_env[sk] = ext_sk
        else:
            s_env = dict(base_scalar_env)
        try:
            mem_ty = self.dt.mlir_type
            if is_2d_stage:
                for inp_name, (mem_ssa, val_rank) in st_mem_over.items():
                    v = self.ir.values.get(inp_name)
                    if v is not None and val_rank == 1 and (
                        v.dims == (m_dim_s,) or (head_ax is not None and v.dims == (head_ax, m_dim_s))
                    ):
                        r_idx = self._add_opt_off(r_iv, mem_base_offs.get(inp_name) if mem_base_offs else None)
                        rv = self._fresh(f"r_{inp_name.lstrip('%')}")
                        self._emit(f"{rv} = memref.load {mem_ssa}[{r_idx}] : memref<?x{mem_ty}>")
                        if mem_ty != self.mlir_ty:
                            erv = self._fresh(f"ext_{inp_name.lstrip('%')}")
                            self._emit(f"{erv} = arith.extf {rv} : {mem_ty} to {self.mlir_ty}")
                            rv = erv
                        s_env[inp_name] = rv
            emitted_sc: set[str] = set()

            def emit_sc() -> None:
                if not is_2d_stage:
                    return
                for sop in st_ops:
                    if sop.out in emitted_sc or sop.out in s_env or sop.op == "matmul":
                        continue
                    if sop.out_kind == "scalar" and sop.op not in ("sum", "max_reduce", "min_reduce", "mean"):
                        if all((a in s_env or self.ir.values[a].is_const) for a in sop.args):
                            res = [self._resolve_scalar(a, s_env) for a in sop.args]
                            s_env[sop.out] = self._emit_primitive(sop, res, is_vec=False)
                            emitted_sc.add(sop.out)

            emit_sc()
            for sp in sub_passes:
                if sp.reduction_op is not None:
                    r_res = self._emit_reduction_pass(
                        sp, col_start, col_end, row_off, r_iv, s_env, c1, cW,
                        memref_overrides=st_mem_over, mem_base_offs=mem_base_offs,
                    )
                    s_env[sp.reduction_op.out] = r_res
                    emit_sc()
                else:
                    self._emit_vector_and_tail_elementwise(
                        sp, col_start, col_end, row_off, r_iv, s_env, c1, cW,
                        memref_overrides=st_mem_over, out_memrefs=out_mems,
                        mem_base_offs=mem_base_offs, out_base_offs=out_base_offs,
                    )
            for s_out, (omem, _) in scalar_targets:
                sv = self._resolve_scalar(s_out, s_env)
                if mem_ty != self.mlir_ty:
                    tr_s = self._fresh("trs")
                    self._emit(f"{tr_s} = arith.truncf {sv} : {self.mlir_ty} to {mem_ty}")
                    sv = tr_s
                s_idx = self._add_opt_off(r_iv, mem_base_offs.get(s_out) if mem_base_offs else None)
                self._emit(f"memref.store {sv}, {omem}[{s_idx}] : memref<?x{mem_ty}>")
        finally:
            self.mlir_ty = orig_mlir_ty
            self.vec_ty = orig_vec_ty

    def _emit_row_matmul_into_bufs(
        self,
        mm_ops: list[IROp],
        transposed_rhs: dict[str, str],
        val_to_memref: dict[str, str],
        row_bufs: list[str],
        acc_rows: list[str],
        m_start: str,
        m_end: str,
        k_ssa: str,
        n_start: str,
        n_end: str,
        n_ssa: str,
        tn: int,
        tk: int,
        c0: str,
        c1: str,
        cW: str,
        post_row_fn,
        mem_base_offs: dict[str, str] | None = None,
    ) -> None:
        vzero = self._get_vec_zero()
        cTN = self._fresh("cTN")
        cTK = self._fresh("cTK")
        self._emit(f"{cTN} = arith.constant {tn} : index")
        self._emit(f"{cTK} = arith.constant {tk} : index")

        k_rem = self._fresh("k_vrem")
        k_vec_end = self._fresh("k_vend")
        self._emit(f"{k_rem} = arith.remui {k_ssa}, {cW} : index")
        self._emit(f"{k_vec_end} = arith.subi {k_ssa}, {k_rem} : index")

        r_iv = self._fresh("mm_r")
        self._emit(f"scf.for {r_iv} = {m_start} to {m_end} step {c1} {{")
        self.indent += 1
        row_off = self._fresh("mm_ro")
        a_ro = self._fresh("mm_aro")
        self._emit(f"{row_off} = arith.muli {r_iv}, {n_ssa} : index")
        self._emit(f"{a_ro} = arith.muli {r_iv}, {k_ssa} : index")

        normal_mm = [(op, rb, ab) for op, rb, ab in zip(mm_ops, row_bufs, acc_rows) if op.args[1] not in transposed_rhs]
        trans_mm = [(op, rb, ab) for op, rb, ab in zip(mm_ops, row_bufs, acc_rows) if op.args[1] in transposed_rhs]

        if normal_mm:
            dma_a_slots: dict[str, tuple[str, str]] = {}
            if self.sched.double_buffered:
                for mm_op, _, _ in normal_mm:
                    an = mm_op.args[0]
                    if an not in dma_a_slots:
                        dma_a_slots[an] = self._alloc_dma_pingpong(tk, prefix=f"rmma_{an.lstrip('%')}")

            n0 = self._fresh("n0")
            self._emit(f"scf.for {n0} = {n_start} to {n_end} step {cTN} {{")
            self.indent += 1
            n_rem = self._fresh("nr")
            n_lt = self._fresh("nlt")
            n_lim = self._fresh("nlim")
            n_vrem = self._fresh("nvrem")
            n_vlim = self._fresh("nvlim")
            self._emit(f"{n_rem} = arith.subi {n_end}, {n0} : index")
            self._emit(f"{n_lt} = arith.cmpi ult, {n_rem}, {cTN} : index")
            self._emit(f"{n_lim} = arith.select {n_lt}, {n_rem}, {cTN} : index")
            self._emit(f"{n_vrem} = arith.remui {n_lim}, {cW} : index")
            self._emit(f"{n_vlim} = arith.subi {n_lim}, {n_vrem} : index")

            zi = self._fresh("zi")
            self._emit(f"scf.for {zi} = {c0} to {cTN} step {cW} {{")
            self.indent += 1
            for _, _, ab in normal_mm:
                self._emit(f"vector.store {vzero}, {ab}[{zi}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
            self.indent -= 1
            self._emit("}")

            if dma_a_slots:
                has_k0 = self._fresh("hk0")
                self._emit(f"{has_k0} = arith.cmpi ugt, {k_ssa}, {c0} : index")
                self._emit(f"scf.if {has_k0} {{")
                self.indent += 1
                k0_lt = self._fresh("k0lt")
                k0_lim = self._fresh("k0lim")
                self._emit(f"{k0_lt} = arith.cmpi ult, {k_ssa}, {cTK} : index")
                self._emit(f"{k0_lim} = arith.select {k0_lt}, {k_ssa}, {cTK} : index")
                for an, (pa, ta) in dma_a_slots.items():
                    self._emit_dma_start(val_to_memref[an], self._add_opt_off(a_ro, mem_base_offs.get(an) if mem_base_offs else None), pa, c0, k0_lim, ta, c0)
                self.indent -= 1
                self._emit("}")

            k0 = self._fresh("k0")
            kslot = self._fresh("kslot")
            if dma_a_slots:
                kres_slot = self._fresh("kres_s")
                self._emit(f"{kres_slot} = scf.for {k0} = {c0} to {k_ssa} step {cTK} iter_args({kslot} = {c0}) -> (index) {{")
            else:
                self._emit(f"scf.for {k0} = {c0} to {k_ssa} step {cTK} {{")
            self.indent += 1
            k_rm = self._fresh("krm")
            k_lt = self._fresh("klt")
            k_lm = self._fresh("klm")
            self._emit(f"{k_rm} = arith.subi {k_ssa}, {k0} : index")
            self._emit(f"{k_lt} = arith.cmpi ult, {k_rm}, {cTK} : index")
            self._emit(f"{k_lm} = arith.select {k_lt}, {k_rm}, {cTK} : index")

            if dma_a_slots:
                k_next = self._fresh("knxt")
                has_nk = self._fresh("hnk")
                kslot_next = self._fresh("ksn")
                kslot_off = self._fresh("kso")
                knxt_off = self._fresh("kno")
                self._emit(f"{kslot_off} = arith.muli {kslot}, {cTK} : index")
                self._emit(f"{kslot_next} = arith.subi {c1}, {kslot} : index")
                self._emit(f"{knxt_off} = arith.muli {kslot_next}, {cTK} : index")
                self._emit(f"{k_next} = arith.addi {k0}, {cTK} : index")
                self._emit(f"{has_nk} = arith.cmpi ult, {k_next}, {k_ssa} : index")
                self._emit(f"scf.if {has_nk} {{")
                self.indent += 1
                nk_rm = self._fresh("nkrm")
                nk_lt = self._fresh("nklt")
                nk_lm = self._fresh("nklm")
                self._emit(f"{nk_rm} = arith.subi {k_ssa}, {k_next} : index")
                self._emit(f"{nk_lt} = arith.cmpi ult, {nk_rm}, {cTK} : index")
                self._emit(f"{nk_lm} = arith.select {nk_lt}, {nk_rm}, {cTK} : index")
                na_idx = self._fresh("nai")
                self._emit(f"{na_idx} = arith.addi {a_ro}, {k_next} : index")
                for an, (pa, ta) in dma_a_slots.items():
                    self._emit_dma_start(val_to_memref[an], self._add_opt_off(na_idx, mem_base_offs.get(an) if mem_base_offs else None), pa, knxt_off, nk_lm, ta, kslot_next)
                self.indent -= 1
                self._emit("}")
                for _an, (_pa, ta) in dma_a_slots.items():
                    self._emit_dma_wait(ta, kslot, k_lm)

            k_off = self._fresh("koff")
            self._emit(f"scf.for {k_off} = {c0} to {k_lm} step {c1} {{")
            self.indent += 1
            k_idx = self._fresh("k")
            b_ro = self._fresh("bro")
            b_base = self._fresh("bb")
            self._emit(f"{k_idx} = arith.addi {k0}, {k_off} : index")
            if dma_a_slots:
                a_idx = self._fresh("aloc")
                self._emit(f"{a_idx} = arith.addi {kslot_off}, {k_off} : index")
            else:
                a_idx = self._fresh("ai")
                self._emit(f"{a_idx} = arith.addi {a_ro}, {k_idx} : index")
            self._emit(f"{b_ro} = arith.muli {k_idx}, {n_ssa} : index")
            self._emit(f"{b_base} = arith.addi {b_ro}, {n0} : index")

            jv = self._fresh("jv")
            self._emit(f"scf.for {jv} = {c0} to {n_vlim} step {cW} {{")
            self.indent += 1
            b_iv = self._fresh("biv")
            self._emit(f"{b_iv} = arith.addi {b_base}, {jv} : index")
            for mm_op, _, ab in normal_mm:
                an = mm_op.args[0]
                am = dma_a_slots[an][0] if an in dma_a_slots else val_to_memref[an]
                bm = val_to_memref[mm_op.args[1]]
                a_ld_idx = a_idx if an in dma_a_slots else self._add_opt_off(a_idx, mem_base_offs.get(an) if mem_base_offs else None)
                b_ld_idx = self._add_opt_off(b_iv, mem_base_offs.get(mm_op.args[1]) if mem_base_offs else None)
                sa, va, vb, vc, vn = self._fresh("sa"), self._fresh("va"), self._fresh("vb"), self._fresh("vc"), self._fresh("vn")
                self._emit(f"{sa} = memref.load {am}[{a_ld_idx}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{va} = vector.broadcast {sa} : {self.mlir_ty} to {self.vec_ty}")
                self._emit(f"{vb} = vector.load {bm}[{b_ld_idx}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                self._emit(f"{vc} = vector.load {ab}[{jv}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
                if self.is_float:
                    self._emit(f"{vn} = math.fma {va}, {vb}, {vc} : {self.vec_ty}")
                else:
                    vp = self._fresh("vp")
                    self._emit(f"{vp} = arith.muli {va}, {vb} : {self.vec_ty}")
                    self._emit(f"{vn} = arith.addi {vp}, {vc} : {self.vec_ty}")
                self._emit(f"vector.store {vn}, {ab}[{jv}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
            self.indent -= 1
            self._emit("}")

            jt = self._fresh("jt")
            self._emit(f"scf.for {jt} = {n_vlim} to {n_lim} step {c1} {{")
            self.indent += 1
            b_is = self._fresh("bis")
            self._emit(f"{b_is} = arith.addi {b_base}, {jt} : index")
            for mm_op, _, ab in normal_mm:
                an = mm_op.args[0]
                am = dma_a_slots[an][0] if an in dma_a_slots else val_to_memref[an]
                bm = val_to_memref[mm_op.args[1]]
                a_ld_idx = a_idx if an in dma_a_slots else self._add_opt_off(a_idx, mem_base_offs.get(an) if mem_base_offs else None)
                b_ld_idx = self._add_opt_off(b_is, mem_base_offs.get(mm_op.args[1]) if mem_base_offs else None)
                sa, sb, sc, sn = self._fresh("sas"), self._fresh("sbs"), self._fresh("scs"), self._fresh("sns")
                self._emit(f"{sa} = memref.load {am}[{a_ld_idx}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{sb} = memref.load {bm}[{b_ld_idx}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{sc} = memref.load {ab}[{jt}] : memref<{tn}x{self.mlir_ty}>")
                if self.is_float:
                    self._emit(f"{sn} = math.fma {sa}, {sb}, {sc} : {self.mlir_ty}")
                else:
                    sp = self._fresh("sp")
                    self._emit(f"{sp} = arith.muli {sa}, {sb} : {self.mlir_ty}")
                    self._emit(f"{sn} = arith.addi {sp}, {sc} : {self.mlir_ty}")
                self._emit(f"memref.store {sn}, {ab}[{jt}] : memref<{tn}x{self.mlir_ty}>")
            self.indent -= 1
            self._emit("}")

            self.indent -= 1
            self._emit("}")
            if dma_a_slots:
                self._emit(f"scf.yield {kslot_next} : index")
            self.indent -= 1
            self._emit("}")

            fjv = self._fresh("fjv")
            self._emit(f"scf.for {fjv} = {c0} to {n_vlim} step {cW} {{")
            self.indent += 1
            oc = self._fresh("ocv")
            self._emit(f"{oc} = arith.addi {n0}, {fjv} : index")
            for _, rb, ab in normal_mm:
                fv = self._fresh("fv")
                self._emit(f"{fv} = vector.load {ab}[{fjv}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
                self._emit(f"vector.store {fv}, {rb}[{oc}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
            self.indent -= 1
            self._emit("}")

            fjt = self._fresh("fjt")
            self._emit(f"scf.for {fjt} = {n_vlim} to {n_lim} step {c1} {{")
            self.indent += 1
            ocs = self._fresh("ocs")
            self._emit(f"{ocs} = arith.addi {n0}, {fjt} : index")
            for _, rb, ab in normal_mm:
                fs = self._fresh("fs")
                self._emit(f"{fs} = memref.load {ab}[{fjt}] : memref<{tn}x{self.mlir_ty}>")
                self._emit(f"memref.store {fs}, {rb}[{ocs}] : memref<?x{self.mlir_ty}>")
            self.indent -= 1
            self._emit("}")

            self.indent -= 1
            self._emit("}")

        if trans_mm:
            nj = self._fresh("nj")
            self._emit(f"scf.for {nj} = {n_start} to {n_end} step {c1} {{")
            self.indent += 1
            b_row_off = self._fresh("tb_ro")
            self._emit(f"{b_row_off} = arith.muli {nj}, {k_ssa} : index")
            for mm_op, rb, _ in trans_mm:
                an = mm_op.args[0]
                bn = transposed_rhs[mm_op.args[1]]
                am = val_to_memref[an]
                bm = val_to_memref[bn]
                a_ro_t = self._add_opt_off(a_ro, mem_base_offs.get(an) if mem_base_offs else None)
                b_ro_t = self._add_opt_off(b_row_off, mem_base_offs.get(bn) if mem_base_offs else None)
                kv = self._fresh("tkv")
                vacc = self._fresh("tvacc")
                vres = self._fresh("tvres")
                self._emit(f"{vres} = scf.for {kv} = {c0} to {k_vec_end} step {cW} iter_args({vacc} = {vzero}) -> ({self.vec_ty}) {{")
                self.indent += 1
                ai, bi = self._fresh("tai"), self._fresh("tbi")
                va, vb, vn = self._fresh("tva"), self._fresh("tvb"), self._fresh("tvn")
                self._emit(f"{ai} = arith.addi {a_ro_t}, {kv} : index")
                self._emit(f"{bi} = arith.addi {b_ro_t}, {kv} : index")
                self._emit(f"{va} = vector.load {am}[{ai}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                self._emit(f"{vb} = vector.load {bm}[{bi}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                if self.is_float:
                    self._emit(f"{vn} = math.fma {va}, {vb}, {vacc} : {self.vec_ty}")
                else:
                    vp = self._fresh("tvp")
                    self._emit(f"{vp} = arith.muli {va}, {vb} : {self.vec_ty}")
                    self._emit(f"{vn} = arith.addi {vp}, {vacc} : {self.vec_ty}")
                self._emit(f"scf.yield {vn} : {self.vec_ty}")
                self.indent -= 1
                self._emit("}")
                sred = self._fresh("tsred")
                self._emit(f"{sred} = vector.reduction <add>, {vres} : {self.vec_ty} into {self.mlir_ty}")

                kt = self._fresh("tkt")
                sacc = self._fresh("tsacc")
                sfin = self._fresh("tsfin")
                self._emit(f"{sfin} = scf.for {kt} = {k_vec_end} to {k_ssa} step {c1} iter_args({sacc} = {sred}) -> ({self.mlir_ty}) {{")
                self.indent += 1
                ais, bis = self._fresh("tais"), self._fresh("tbis")
                sa, sb, sn = self._fresh("tsa"), self._fresh("tsb"), self._fresh("tsn")
                self._emit(f"{ais} = arith.addi {a_ro}, {kt} : index")
                self._emit(f"{bis} = arith.addi {b_row_off}, {kt} : index")
                self._emit(f"{sa} = memref.load {am}[{ais}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{sb} = memref.load {bm}[{bis}] : memref<?x{self.mlir_ty}>")
                if self.is_float:
                    self._emit(f"{sn} = math.fma {sa}, {sb}, {sacc} : {self.mlir_ty}")
                else:
                    sp = self._fresh("tsp")
                    self._emit(f"{sp} = arith.muli {sa}, {sb} : {self.mlir_ty}")
                    self._emit(f"{sn} = arith.addi {sp}, {sacc} : {self.mlir_ty}")
                self._emit(f"scf.yield {sn} : {self.mlir_ty}")
                self.indent -= 1
                self._emit("}")
                self._emit(f"memref.store {sfin}, {rb}[{nj}] : memref<?x{self.mlir_ty}>")
            self.indent -= 1
            self._emit("}")

        post_row_fn(r_iv, row_off)
        self.indent -= 1
        self._emit("}")

    def _emit_stage_matmul_epilogue(
        self,
        st_ops: list[IROp],
        mm_ops: list[IROp],
        st_outputs: tuple[str, ...],
        val_to_memref: dict[str, str],
        out_mems: list[tuple[str, int]],
        m_start: str,
        m_end: str,
        k_ssa: str,
        n_start: str,
        n_end: str,
        n_ssa: str,
        m_dim: str,
        base_scalar_env: dict[str, str],
        c0: str,
        c1: str,
        cW: str,
        mem_base_offs: dict[str, str] | None = None,
        out_base_offs: Sequence[str | None] | None = None,
    ) -> None:
        """Emit tiled matmul (+ fused 1-SIMD-vector epilogue) for a stage inside multi-stage kernel."""
        tm, tn, tk = self.sched.matmul_tile or (8, self.W * 2, 8)
        tile_elems = tm * tn
        mm_outs = {op.out for op in mm_ops}
        op_by_out = {op.out: op for op in st_ops}
        epilogue_ops = _collect_slice(st_outputs, op_by_out, mm_outs)

        cTM = self._fresh("cTM")
        cTN = self._fresh("cTN")
        cTK = self._fresh("cTK")
        cTile = self._fresh("cTile")
        self._emit(f"{cTM} = arith.constant {tm} : index")
        self._emit(f"{cTN} = arith.constant {tn} : index")
        self._emit(f"{cTK} = arith.constant {tk} : index")
        self._emit(f"{cTile} = arith.constant {tile_elems} : index")

        acc_bufs = [self._fresh(f"smm_acc_{i}") for i in range(len(mm_ops))]
        for buf in acc_bufs:
            self._emit(f"{buf} = memref.alloca() : memref<{tile_elems}x{self.mlir_ty}>")
        vzero = self._get_vec_zero()

        m0 = self._fresh("m0")
        self._emit(f"scf.for {m0} = {m_start} to {m_end} step {cTM} {{")
        self.indent += 1
        m_rem = self._fresh("m_rem")
        m_lt = self._fresh("m_lt")
        m_lim = self._fresh("m_lim")
        self._emit(f"{m_rem} = arith.subi {m_end}, {m0} : index")
        self._emit(f"{m_lt} = arith.cmpi ult, {m_rem}, {cTM} : index")
        self._emit(f"{m_lim} = arith.select {m_lt}, {m_rem}, {cTM} : index")

        n0 = self._fresh("n0")
        self._emit(f"scf.for {n0} = {n_start} to {n_end} step {cTN} {{")
        self.indent += 1
        n_rem = self._fresh("n_rem")
        n_lt = self._fresh("n_lt")
        n_lim = self._fresh("n_lim")
        n_vrem = self._fresh("nvrem")
        n_vlim = self._fresh("nvlim")
        self._emit(f"{n_rem} = arith.subi {n_end}, {n0} : index")
        self._emit(f"{n_lt} = arith.cmpi ult, {n_rem}, {cTN} : index")
        self._emit(f"{n_lim} = arith.select {n_lt}, {n_rem}, {cTN} : index")
        self._emit(f"{n_vrem} = arith.remui {n_lim}, {cW} : index")
        self._emit(f"{n_vlim} = arith.subi {n_lim}, {n_vrem} : index")

        zi = self._fresh("zi")
        self._emit(f"scf.for {zi} = {c0} to {cTile} step {cW} {{")
        self.indent += 1
        for buf in acc_bufs:
            self._emit(f"vector.store {vzero}, {buf}[{zi}] : memref<{tile_elems}x{self.mlir_ty}>, {self.vec_ty}")
        self.indent -= 1
        self._emit("}")

        k0 = self._fresh("k0")
        self._emit(f"scf.for {k0} = {c0} to {k_ssa} step {cTK} {{")
        self.indent += 1
        k_rem = self._fresh("k_rem")
        k_lt = self._fresh("k_lt")
        k_lim = self._fresh("k_lim")
        self._emit(f"{k_rem} = arith.subi {k_ssa}, {k0} : index")
        self._emit(f"{k_lt} = arith.cmpi ult, {k_rem}, {cTK} : index")
        self._emit(f"{k_lim} = arith.select {k_lt}, {k_rem}, {cTK} : index")

        k_off = self._fresh("koff")
        self._emit(f"scf.for {k_off} = {c0} to {k_lim} step {c1} {{")
        self.indent += 1
        k_idx = self._fresh("k")
        b_ro = self._fresh("bro")
        b_base = self._fresh("bb")
        self._emit(f"{k_idx} = arith.addi {k0}, {k_off} : index")
        self._emit(f"{b_ro} = arith.muli {k_idx}, {n_ssa} : index")
        self._emit(f"{b_base} = arith.addi {b_ro}, {n0} : index")

        jv = self._fresh("jv")
        self._emit(f"scf.for {jv} = {c0} to {n_vlim} step {cW} {{")
        self.indent += 1
        b_iv = self._fresh("biv")
        self._emit(f"{b_iv} = arith.addi {b_base}, {jv} : index")
        vb_map: dict[str, str] = {}
        for mm_op in mm_ops:
            bn = mm_op.args[1]
            if bn not in vb_map:
                vb = self._fresh("vb")
                b_ld = self._add_opt_off(b_iv, mem_base_offs.get(bn) if mem_base_offs else None)
                self._emit(f"{vb} = vector.load {val_to_memref[bn]}[{b_ld}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                vb_map[bn] = vb
        mi = self._fresh("mi")
        self._emit(f"scf.for {mi} = {c0} to {m_lim} step {c1} {{")
        self.indent += 1
        gr, aro, aidx, cro, cidx = self._fresh("gr"), self._fresh("aro"), self._fresh("aidx"), self._fresh("cro"), self._fresh("cidx")
        self._emit(f"{gr} = arith.addi {m0}, {mi} : index")
        self._emit(f"{aro} = arith.muli {gr}, {k_ssa} : index")
        self._emit(f"{aidx} = arith.addi {aro}, {k_idx} : index")
        self._emit(f"{cro} = arith.muli {mi}, {cTN} : index")
        self._emit(f"{cidx} = arith.addi {cro}, {jv} : index")
        va_map: dict[str, str] = {}
        for mm_op, buf in zip(mm_ops, acc_bufs):
            an, bn = mm_op.args[0], mm_op.args[1]
            if an not in va_map:
                sa, va = self._fresh("sa"), self._fresh("va")
                a_ld = self._add_opt_off(aidx, mem_base_offs.get(an) if mem_base_offs else None)
                self._emit(f"{sa} = memref.load {val_to_memref[an]}[{a_ld}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{va} = vector.broadcast {sa} : {self.mlir_ty} to {self.vec_ty}")
                va_map[an] = va
            vc, vn = self._fresh("vc"), self._fresh("vn")
            self._emit(f"{vc} = vector.load {buf}[{cidx}] : memref<{tile_elems}x{self.mlir_ty}>, {self.vec_ty}")
            if self.is_float:
                self._emit(f"{vn} = math.fma {va_map[an]}, {vb_map[bn]}, {vc} : {self.vec_ty}")
            else:
                vp = self._fresh("vp")
                self._emit(f"{vp} = arith.muli {va_map[an]}, {vb_map[bn]} : {self.vec_ty}")
                self._emit(f"{vn} = arith.addi {vp}, {vc} : {self.vec_ty}")
            self._emit(f"vector.store {vn}, {buf}[{cidx}] : memref<{tile_elems}x{self.mlir_ty}>, {self.vec_ty}")
        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")

        jt = self._fresh("jt")
        self._emit(f"scf.for {jt} = {n_vlim} to {n_lim} step {c1} {{")
        self.indent += 1
        bis = self._fresh("bis")
        self._emit(f"{bis} = arith.addi {b_base}, {jt} : index")
        sb_map: dict[str, str] = {}
        for mm_op in mm_ops:
            bn = mm_op.args[1]
            if bn not in sb_map:
                sb = self._fresh("sb")
                b_ld = self._add_opt_off(bis, mem_base_offs.get(bn) if mem_base_offs else None)
                self._emit(f"{sb} = memref.load {val_to_memref[bn]}[{b_ld}] : memref<?x{self.mlir_ty}>")
                sb_map[bn] = sb
        mis = self._fresh("mis")
        self._emit(f"scf.for {mis} = {c0} to {m_lim} step {c1} {{")
        self.indent += 1
        grs, aros, aidxs, cros, cidxs = self._fresh("grs"), self._fresh("aros"), self._fresh("aidxs"), self._fresh("cros"), self._fresh("cidxs")
        self._emit(f"{grs} = arith.addi {m0}, {mis} : index")
        self._emit(f"{aros} = arith.muli {grs}, {k_ssa} : index")
        self._emit(f"{aidxs} = arith.addi {aros}, {k_idx} : index")
        self._emit(f"{cros} = arith.muli {mis}, {cTN} : index")
        self._emit(f"{cidxs} = arith.addi {cros}, {jt} : index")
        sa_map: dict[str, str] = {}
        for mm_op, buf in zip(mm_ops, acc_bufs):
            an, bn = mm_op.args[0], mm_op.args[1]
            if an not in sa_map:
                sa = self._fresh("sas")
                a_ld = self._add_opt_off(aidxs, mem_base_offs.get(an) if mem_base_offs else None)
                self._emit(f"{sa} = memref.load {val_to_memref[an]}[{a_ld}] : memref<?x{self.mlir_ty}>")
                sa_map[an] = sa
            sc, sn = self._fresh("scs"), self._fresh("sns")
            self._emit(f"{sc} = memref.load {buf}[{cidxs}] : memref<{tile_elems}x{self.mlir_ty}>")
            if self.is_float:
                self._emit(f"{sn} = math.fma {sa_map[an]}, {sb_map[bn]}, {sc} : {self.mlir_ty}")
            else:
                sp = self._fresh("sp")
                self._emit(f"{sp} = arith.muli {sa_map[an]}, {sb_map[bn]} : {self.mlir_ty}")
                self._emit(f"{sn} = arith.addi {sp}, {sc} : {self.mlir_ty}")
            self._emit(f"memref.store {sn}, {buf}[{cidxs}] : memref<{tile_elems}x{self.mlir_ty}>")
        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")

        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")

        emi = self._fresh("emi")
        self._emit(f"scf.for {emi} = {c0} to {m_lim} step {c1} {{")
        self.indent += 1
        gr_e, out_ro, acc_ro = self._fresh("gre"), self._fresh("oro"), self._fresh("accro")
        self._emit(f"{gr_e} = arith.addi {m0}, {emi} : index")
        self._emit(f"{out_ro} = arith.muli {gr_e}, {n_ssa} : index")
        self._emit(f"{acc_ro} = arith.muli {emi}, {cTN} : index")
        s_env = dict(base_scalar_env)
        for inp in self.ir.inputs:
            if inp.dims == (m_dim,):
                rv = self._fresh(f"r_{inp.name}")
                self._emit(f"{rv} = memref.load %{inp.name}[{gr_e}] : memref<?x{self.mlir_ty}>")
                s_env[inp.name] = rv

        ejv = self._fresh("ejv")
        self._emit(f"scf.for {ejv} = {c0} to {n_vlim} step {cW} {{")
        self.indent += 1
        aiv, cv = self._fresh("eav"), self._fresh("ecv")
        self._emit(f"{aiv} = arith.addi {acc_ro}, {ejv} : index")
        pre_v: dict[str, str] = {}
        for idx, (mm_op, buf) in enumerate(zip(mm_ops, acc_bufs)):
            mv = self._fresh(f"mv_{idx}")
            self._emit(f"{mv} = vector.load {buf}[{aiv}] : memref<{tile_elems}x{self.mlir_ty}>, {self.vec_ty}")
            pre_v[mm_op.out] = mv
        self._emit(f"{cv} = arith.addi {n0}, {ejv} : index")
        ev = self._emit_loads_and_ops(
            epilogue_ops, st_outputs, cv, out_ro, gr_e, s_env, is_vec=True,
            preloaded=pre_v, memref_overrides={k: (v, len(self.ir.values[k].dims)) for k, v in val_to_memref.items() if k not in mm_outs},
            mem_base_offs=mem_base_offs,
        )
        self._emit_stores(st_outputs, ev, s_env, cv, out_ro, is_vec=True, out_memrefs=out_mems, out_base_offs=out_base_offs)
        self.indent -= 1
        self._emit("}")

        ejt = self._fresh("ejt")
        self._emit(f"scf.for {ejt} = {n_vlim} to {n_lim} step {c1} {{")
        self.indent += 1
        ais, cs = self._fresh("eas"), self._fresh("ecs")
        self._emit(f"{ais} = arith.addi {acc_ro}, {ejt} : index")
        pre_s: dict[str, str] = {}
        for idx, (mm_op, buf) in enumerate(zip(mm_ops, acc_bufs)):
            ms = self._fresh(f"ms_{idx}")
            self._emit(f"{ms} = memref.load {buf}[{ais}] : memref<{tile_elems}x{self.mlir_ty}>")
            pre_s[mm_op.out] = ms
        self._emit(f"{cs} = arith.addi {n0}, {ejt} : index")
        es = self._emit_loads_and_ops(
            epilogue_ops, st_outputs, cs, out_ro, gr_e, s_env, is_vec=False,
            preloaded=pre_s, memref_overrides={k: (v, len(self.ir.values[k].dims)) for k, v in val_to_memref.items() if k not in mm_outs},
            mem_base_offs=mem_base_offs,
        )
        self._emit_stores(st_outputs, es, s_env, cs, out_ro, is_vec=False, out_memrefs=out_mems, out_base_offs=out_base_offs)
        self.indent -= 1
        self._emit("}")

        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")

    def emit(self) -> str:
        ir = self.ir
        passes = _plan_passes(ir)

        args_sig: list[str] = []
        for inp in ir.inputs:
            args_sig.append(f"%{inp.name}: memref<?x{self.mlir_ty}>")
        for out in ir.outputs:
            args_sig.append(f"%{out.name}: memref<?x{self.mlir_ty}>")
        for p in ir.params:
            args_sig.append(f"%{p.name}: {self.mlir_ty}")
        if self.sched.is_multi_stage:
            mlir_dims = ir.inner_primary_dims or ir.primary_dims
            for d in mlir_dims:
                args_sig.append(f"%dim_{d}: index")
            for sarg in ir.strided_args:
                args_sig.append(f"%stride_{sarg}: index")
            for wp in self.sched.workspace_pools:
                args_sig.append(f"%pool_{wp.pool_id}: memref<?x{self.mlir_ty}>")
            for e_idx, _ in enumerate(get_matmul_epilogue_slot_shapes(ir, self.sched)):
                args_sig.append(f"%mm_ep_{e_idx}: memref<?x{self.mlir_ty}>")
            args_sig.extend(["%tid: index", "%num_workers: index", "%barrier_ptr: !llvm.ptr"])
        elif ir.has_matmul:
            args_sig.extend(["%row_start: index", "%row_end: index", "%N: index", "%K: index"])
        elif ir.rank == 1:
            args_sig.extend(["%start: index", "%end: index"])
        elif ir.rank == 2:
            args_sig.extend(["%row_start: index", "%row_end: index", "%N: index"])
        else:
            raise ValueError(f"Unsupported kernel rank {ir.rank}; expected 1 or 2")

        self._emit(f"// Auto-generated by FusedKernelFramework for target {self.sched.arch_name}")
        self._emit(f"// SIMD vector width: {self.W} x {ir.dtype}, prefetch_distance={self.sched.prefetch_distance_vectors} vec(s)")
        self._emit("module {")
        self.indent += 1
        decl_insert_idx = len(self.lines)
        self._emit(f"func.func @{ir.name}({', '.join(args_sig)}) attributes {{llvm.emit_c_interface}} {{")
        self.indent += 1

        c0 = self._fresh("c0")
        c1 = self._fresh("c1")
        cW = self._fresh("cW")
        self._emit(f"{c0} = arith.constant 0 : index")
        self._emit(f"{c1} = arith.constant 1 : index")
        self._emit(f"{cW} = arith.constant {self.W} : index")
        const_insert_idx = len(self.lines)

        base_scalar_env: dict[str, str] = {p.name: f"%{p.name}" for p in ir.params}

        # Scalar-only ops between passes are emitted right when their inputs are ready
        emitted_scalars: set[str] = set()

        def emit_ready_scalar_ops(s_env: dict[str, str]) -> None:
            for op in ir.ops:
                if op.out in emitted_scalars or op.out in s_env:
                    continue
                if op.out_kind == "scalar" and op.op not in ("sum", "max_reduce", "min_reduce", "mean"):
                    if all(
                        (a in s_env or self.ir.values[a].is_const)
                        for a in op.args
                    ):
                        resolved = [self._resolve_scalar(a, s_env) for a in op.args]
                        s_env[op.out] = self._emit_primitive(op, resolved, is_vec=False)
                        emitted_scalars.add(op.out)

        if self.sched.is_multi_stage:
            scalar_env = dict(base_scalar_env)
            emit_ready_scalar_ops(scalar_env)
            self._emit_multi_stage_kernel(scalar_env, c0, c1, cW)
        elif ir.has_matmul and ir.has_reduction:
            scalar_env = dict(base_scalar_env)
            emit_ready_scalar_ops(scalar_env)
            assert ir.matmul_dims is not None
            m_dim_s, _, _ = ir.matmul_dims
            mm_ops = [op for op in ir.ops if op.op == "matmul"]
            tn = self.sched.matmul_tile[1] if self.sched.matmul_tile else self.W * 2
            tk = self.sched.matmul_tile[2] if self.sched.matmul_tile else 8
            val_to_mem = {inp.name: (f"%{inp.name}", len(inp.dims)) for inp in ir.inputs}
            out_mems = [(f"%{o.name}", len(o.dims)) for o in ir.outputs]
            row_bufs = []
            acc_rows = []
            st_mem_over = dict(val_to_mem)
            for idx, mm_op in enumerate(mm_ops):
                rb = self._fresh(f"rb_{idx}")
                ab = self._fresh(f"ab_{idx}")
                self._emit(f"{rb} = memref.alloc(%N) : memref<?x{self.mlir_ty}>")
                self._emit(f"{ab} = memref.alloca() : memref<{tn}x{self.mlir_ty}>")
                row_bufs.append(rb)
                acc_rows.append(ab)
                st_mem_over[mm_op.out] = (rb, 1)
            vzero = self._get_vec_zero()
            cTN = self._fresh("cTN")
            cTK = self._fresh("cTK")
            self._emit(f"{cTN} = arith.constant {tn} : index")
            self._emit(f"{cTK} = arith.constant {tk} : index")
            r_iv = self._fresh("r")
            self._emit(f"scf.for {r_iv} = %row_start to %row_end step {c1} {{")
            self.indent += 1
            row_off = self._fresh("ro")
            a_ro = self._fresh("aro")
            self._emit(f"{row_off} = arith.muli {r_iv}, %N : index")
            self._emit(f"{a_ro} = arith.muli {r_iv}, %K : index")
            n0 = self._fresh("n0")
            self._emit(f"scf.for {n0} = {c0} to %N step {cTN} {{")
            self.indent += 1
            n_rem, n_lt, n_lim, n_vrem, n_vlim = self._fresh("nr"), self._fresh("nlt"), self._fresh("nlim"), self._fresh("nvrem"), self._fresh("nvlim")
            self._emit(f"{n_rem} = arith.subi %N, {n0} : index")
            self._emit(f"{n_lt} = arith.cmpi ult, {n_rem}, {cTN} : index")
            self._emit(f"{n_lim} = arith.select {n_lt}, {n_rem}, {cTN} : index")
            self._emit(f"{n_vrem} = arith.remui {n_lim}, {cW} : index")
            self._emit(f"{n_vlim} = arith.subi {n_lim}, {n_vrem} : index")
            zi = self._fresh("zi")
            self._emit(f"scf.for {zi} = {c0} to {cTN} step {cW} {{")
            self.indent += 1
            for ab in acc_rows:
                self._emit(f"vector.store {vzero}, {ab}[{zi}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
            self.indent -= 1
            self._emit("}")
            k0 = self._fresh("k0")
            self._emit(f"scf.for {k0} = {c0} to %K step {cTK} {{")
            self.indent += 1
            k_rm, k_lt, k_lm = self._fresh("krm"), self._fresh("klt"), self._fresh("klm")
            self._emit(f"{k_rm} = arith.subi %K, {k0} : index")
            self._emit(f"{k_lt} = arith.cmpi ult, {k_rm}, {cTK} : index")
            self._emit(f"{k_lm} = arith.select {k_lt}, {k_rm}, {cTK} : index")
            k_off = self._fresh("koff")
            self._emit(f"scf.for {k_off} = {c0} to {k_lm} step {c1} {{")
            self.indent += 1
            k_idx, a_idx, b_ro, b_base = self._fresh("k"), self._fresh("ai"), self._fresh("bro"), self._fresh("bb")
            self._emit(f"{k_idx} = arith.addi {k0}, {k_off} : index")
            self._emit(f"{a_idx} = arith.addi {a_ro}, {k_idx} : index")
            self._emit(f"{b_ro} = arith.muli {k_idx}, %N : index")
            self._emit(f"{b_base} = arith.addi {b_ro}, {n0} : index")
            jv = self._fresh("jv")
            self._emit(f"scf.for {jv} = {c0} to {n_vlim} step {cW} {{")
            self.indent += 1
            b_iv = self._fresh("biv")
            self._emit(f"{b_iv} = arith.addi {b_base}, {jv} : index")
            for mm_op, ab in zip(mm_ops, acc_rows):
                am, bm = f"%{mm_op.args[0]}", f"%{mm_op.args[1]}"
                sa, va, vb, vc, vn = self._fresh("sa"), self._fresh("va"), self._fresh("vb"), self._fresh("vc"), self._fresh("vn")
                self._emit(f"{sa} = memref.load {am}[{a_idx}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{va} = vector.broadcast {sa} : {self.mlir_ty} to {self.vec_ty}")
                self._emit(f"{vb} = vector.load {bm}[{b_iv}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
                self._emit(f"{vc} = vector.load {ab}[{jv}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
                if self.is_float:
                    self._emit(f"{vn} = math.fma {va}, {vb}, {vc} : {self.vec_ty}")
                else:
                    vp = self._fresh("vp")
                    self._emit(f"{vp} = arith.muli {va}, {vb} : {self.vec_ty}")
                    self._emit(f"{vn} = arith.addi {vp}, {vc} : {self.vec_ty}")
                self._emit(f"vector.store {vn}, {ab}[{jv}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
            self.indent -= 1
            self._emit("}")
            jt = self._fresh("jt")
            self._emit(f"scf.for {jt} = {n_vlim} to {n_lim} step {c1} {{")
            self.indent += 1
            b_is = self._fresh("bis")
            self._emit(f"{b_is} = arith.addi {b_base}, {jt} : index")
            for mm_op, ab in zip(mm_ops, acc_rows):
                am, bm = f"%{mm_op.args[0]}", f"%{mm_op.args[1]}"
                sa, sb, sc, sn = self._fresh("sas"), self._fresh("sbs"), self._fresh("scs"), self._fresh("sns")
                self._emit(f"{sa} = memref.load {am}[{a_idx}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{sb} = memref.load {bm}[{b_is}] : memref<?x{self.mlir_ty}>")
                self._emit(f"{sc} = memref.load {ab}[{jt}] : memref<{tn}x{self.mlir_ty}>")
                if self.is_float:
                    self._emit(f"{sn} = math.fma {sa}, {sb}, {sc} : {self.mlir_ty}")
                else:
                    sp = self._fresh("sp")
                    self._emit(f"{sp} = arith.muli {sa}, {sb} : {self.mlir_ty}")
                    self._emit(f"{sn} = arith.addi {sp}, {sc} : {self.mlir_ty}")
                self._emit(f"memref.store {sn}, {ab}[{jt}] : memref<{tn}x{self.mlir_ty}>")
            self.indent -= 1
            self._emit("}")
            self.indent -= 1
            self._emit("}")
            self.indent -= 1
            self._emit("}")
            fjv = self._fresh("fjv")
            self._emit(f"scf.for {fjv} = {c0} to {n_vlim} step {cW} {{")
            self.indent += 1
            oc = self._fresh("ocv")
            self._emit(f"{oc} = arith.addi {n0}, {fjv} : index")
            for rb, ab in zip(row_bufs, acc_rows):
                fv = self._fresh("fv")
                self._emit(f"{fv} = vector.load {ab}[{fjv}] : memref<{tn}x{self.mlir_ty}>, {self.vec_ty}")
                self._emit(f"vector.store {fv}, {rb}[{oc}] : memref<?x{self.mlir_ty}>, {self.vec_ty}")
            self.indent -= 1
            self._emit("}")
            fjt = self._fresh("fjt")
            self._emit(f"scf.for {fjt} = {n_vlim} to {n_lim} step {c1} {{")
            self.indent += 1
            ocs = self._fresh("ocs")
            self._emit(f"{ocs} = arith.addi {n0}, {fjt} : index")
            for rb, ab in zip(row_bufs, acc_rows):
                fs = self._fresh("fs")
                self._emit(f"{fs} = memref.load {ab}[{fjt}] : memref<{tn}x{self.mlir_ty}>")
                self._emit(f"memref.store {fs}, {rb}[{ocs}] : memref<?x{self.mlir_ty}>")
            self.indent -= 1
            self._emit("}")
            self.indent -= 1
            self._emit("}")
            self._emit_stage_row_tail(
                ir.ops, passes, r_iv, row_off, m_dim_s, c0, "%N",
                base_scalar_env, st_mem_over, out_mems, c0, c1, cW,
            )
            self.indent -= 1
            self._emit("}")
            for rb in row_bufs:
                self._emit(f"memref.dealloc {rb} : memref<?x{self.mlir_ty}>")
        elif ir.has_matmul:
            scalar_env = dict(base_scalar_env)
            emit_ready_scalar_ops(scalar_env)
            self._emit_matmul_and_epilogue(scalar_env, c0, c1, cW)
        elif ir.rank == 1:
            scalar_env = dict(base_scalar_env)
            emit_ready_scalar_ops(scalar_env)
            for p_plan in passes:
                if p_plan.reduction_op is not None:
                    res = self._emit_reduction_pass(
                        p_plan, "%start", "%end", None, None, scalar_env, c1, cW
                    )
                    scalar_env[p_plan.reduction_op.out] = res
                    emit_ready_scalar_ops(scalar_env)
                else:
                    self._emit_vector_and_tail_elementwise(
                        p_plan, "%start", "%end", None, None, scalar_env, c1, cW
                    )
        else:
            # 2D kernel: outer loop over rows [%row_start, %row_end)
            r_iv = self._fresh("row")
            self._emit(f"scf.for {r_iv} = %row_start to %row_end step {c1} {{")
            self.indent += 1
            row_off = self._fresh("row_off")
            self._emit(f"{row_off} = arith.muli {r_iv}, %N : index")
            scalar_env = dict(base_scalar_env)
            outer_axis = ir.inputs[0].dims[0]
            for inp in ir.inputs:
                if inp.dims == (outer_axis,):
                    rv = self._fresh(f"row_{inp.name}")
                    self._emit(f"{rv} = memref.load %{inp.name}[{r_iv}] : memref<?x{self.mlir_ty}>")
                    scalar_env[inp.name] = rv
            emit_ready_scalar_ops(scalar_env)
            for p_plan in passes:
                if p_plan.reduction_op is not None:
                    res = self._emit_reduction_pass(
                        p_plan, c0, "%N", row_off, r_iv, scalar_env, c1, cW
                    )
                    scalar_env[p_plan.reduction_op.out] = res
                    emit_ready_scalar_ops(scalar_env)
                else:
                    self._emit_vector_and_tail_elementwise(
                        p_plan, c0, "%N", row_off, r_iv, scalar_env, c1, cW
                    )
            self.indent -= 1
            self._emit("}")

        self._emit("return")
        self.indent -= 1
        self._emit("}")
        self.indent -= 1
        self._emit("}")
        if self.func_const_lines:
            self.lines[const_insert_idx:const_insert_idx] = self.func_const_lines
        all_decls = [*self.helper_decls.values(), *self.cu_decls.values()]
        if all_decls:
            self.lines[decl_insert_idx:decl_insert_idx] = all_decls
        return "\n".join(self.lines) + "\n"


def emit_mlir(
    ir: FusedGraphIR,
    schedule: KernelSchedule,
    custom_units: Sequence[CustomComputeUnitInterface] = (),
) -> str:
    """Generate vectorized MLIR source for a FusedGraphIR and KernelSchedule."""
    return _MLIREmitter(ir, schedule, custom_units=custom_units).emit()
