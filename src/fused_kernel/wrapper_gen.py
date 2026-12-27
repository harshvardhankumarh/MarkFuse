"""C/C++ (pthread multi-core) and Python (NumPy + PyTorch) wrapper generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform
import subprocess
from typing import Sequence

from .compute_units import CustomComputeUnitInterface
from .dtypes import get_dtype
from .ir import FusedGraphIR
from .llvm_backend import BackendCompileError
from .mlir_codegen import get_matmul_epilogue_slot_shapes
from .scheduler import KernelSchedule


@dataclass(frozen=True)
class WrapperArtifacts:
    header_path: Path
    cpp_path: Path
    dylib_path: Path
    python_path: Path


def _find_macos_sdk() -> str | None:
    if platform.system() != "Darwin":
        return None
    proc = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True)
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    fallback = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
    return str(fallback) if fallback.exists() else None


def generate_wrappers_and_link(
    ir: FusedGraphIR,
    schedule: KernelSchedule,
    obj_path: Path,
    out_dir: Path,
    custom_units: Sequence[CustomComputeUnitInterface] = (),
) -> WrapperArtifacts:
    """Emit C/C++ wrapper + pthread multi-core dispatcher, link shared library, and emit Python wrapper."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name = ir.name
    dt = get_dtype(ir.dtype)
    header_path = out_dir / f"{name}.h"
    cpp_path = out_dir / f"{name}_wrapper.cpp"
    is_macos = platform.system() == "Darwin"
    lib_ext = ".dylib" if is_macos else ".so"
    dylib_path = out_dir / f"lib{name}{lib_ext}"
    python_path = out_dir / f"{name}_py.py"

    is_batched = bool(schedule.is_multi_stage and ir.batch_axis is not None)
    has_strided = bool(schedule.is_multi_stage and (is_batched or ir.strided_args))
    mlir_dims = ir.inner_primary_dims or ir.primary_dims
    batched_inputs = [inp for inp in ir.inputs if ir.arg_batch_dims.get(inp.name) is not None]
    batched_outputs = [out for out in ir.outputs if ir.arg_batch_dims.get(out.name) is not None]
    strided_inputs = [inp for inp in ir.inputs if inp.name in ir.strided_args]
    strided_outputs = [out for out in ir.outputs if out.name in ir.strided_args]

    c_params: list[str] = []
    for inp in ir.inputs:
        c_params.append(f"{dt.c_ptr_in} {inp.name}")
    for out in ir.outputs:
        c_params.append(f"{dt.c_ptr_out} {out.name}")
    for p in ir.params:
        c_params.append(f"{dt.c_param_type} {p.name}")
    if schedule.is_multi_stage:
        for d in ir.primary_dims:
            c_params.append(f"int64_t dim_{d}")
    elif ir.has_matmul:
        c_params.extend(["int64_t m", "int64_t n", "int64_t k"])
    elif ir.rank == 1:
        c_params.append("int64_t n")
    else:
        c_params.extend(["int64_t m", "int64_t n"])

    c_sig = ", ".join(c_params)
    strided_c_params = list(c_params)
    if is_batched:
        for inp in batched_inputs:
            strided_c_params.append(f"int64_t stride_{inp.name}")
        for out in batched_outputs:
            strided_c_params.append(f"int64_t stride_{out.name}")
    elif ir.strided_args:
        for inp in strided_inputs:
            strided_c_params.append(f"int64_t stride_{inp.name}")
        for out in strided_outputs:
            strided_c_params.append(f"int64_t stride_{out.name}")
    strided_c_sig = ", ".join(strided_c_params)

    # Header
    cpp_vec_params: list[str] = []
    cpp_call_args: list[str] = []
    for inp in ir.inputs:
        cpp_vec_params.append(f"const std::vector<{dt.cpp_elem_type}>& {inp.name}")
        cpp_call_args.append(f"{inp.name}.data()")
    for out in ir.outputs:
        cpp_vec_params.append(f"std::vector<{dt.cpp_elem_type}>& {out.name}")
        cpp_call_args.append(f"{out.name}.data()")
    if schedule.is_multi_stage:
        for d in ir.primary_dims:
            cpp_vec_params.append(f"int64_t dim_{d}")
    elif ir.has_matmul:
        cpp_vec_params.extend(["int64_t m", "int64_t n", "int64_t k"])
    elif ir.rank == 2:
        cpp_vec_params.extend(["int64_t m", "int64_t n"])
    for p in ir.params:
        cpp_vec_params.append(f"{dt.c_param_type} {p.name} = {p.default}{dt.cpp_default_suffix}")
        cpp_call_args.append(p.name)
    if schedule.is_multi_stage:
        for d in ir.primary_dims:
            cpp_call_args.append(f"dim_{d}")
    elif ir.has_matmul:
        cpp_call_args.extend(["m", "n", "k"])
    elif ir.rank == 1:
        cpp_vec_params.append("int64_t n = -1")
        cpp_call_args.append(f"n >= 0 ? n : static_cast<int64_t>({ir.inputs[0].name}.size())")
    else:
        cpp_call_args.extend(["m", "n"])

    strided_decl = f"\nvoid {name}_strided_c({strided_c_sig});" if has_strided else ""
    header_src = f"""// Auto-generated C/C++ wrapper header for fused kernel `{name}` (dtype={dt.name})
#pragma once
#include <stdint.h>

#ifdef __cplusplus
#include <vector>
extern "C" {{
#endif

void {name}_c({c_sig});{strided_decl}

#ifdef __cplusplus
}}

inline void {name}({", ".join(cpp_vec_params)}) {{
    {name}_c({", ".join(cpp_call_args)});
}}
#endif
"""
    header_path.write_text(header_src, encoding="utf-8")

    # C++ pthread dispatcher calling _mlir_ciface_<name>
    mm_ep_shapes = get_matmul_epilogue_slot_shapes(ir, schedule)
    use_amx_matmul_runtime = bool(
        schedule.is_multi_stage
        and schedule.uses_matmul_unit
        and dt.name in ("f32", "f16")
        and any(st.kind in ("matmul", "matmul_reduction") for st in ir.stages)
    )
    memref_struct = f"MemRef1D_{dt.mlir_type}"
    ciface_params: list[str] = []
    for inp in ir.inputs:
        ciface_params.append(f"{memref_struct}* {inp.name}")
    for out in ir.outputs:
        ciface_params.append(f"{memref_struct}* {out.name}")
    for p in ir.params:
        ciface_params.append(f"{dt.cpp_elem_type} {p.name}")
    if schedule.is_multi_stage:
        for d in mlir_dims:
            ciface_params.append(f"int64_t dim_{d}")
        for sarg in ir.strided_args:
            ciface_params.append(f"int64_t stride_{sarg}")
        for wp in schedule.workspace_pools:
            ciface_params.append(f"{memref_struct}* pool_{wp.pool_id}")
        for e_idx, _ in enumerate(mm_ep_shapes):
            ciface_params.append(f"{memref_struct}* mm_ep_{e_idx}")
        ciface_params.extend(["int64_t tid", "int64_t num_workers", "void* barrier_ptr"])
    elif ir.has_matmul:
        ciface_params.extend(["int64_t row_start", "int64_t row_end", "int64_t n", "int64_t k"])
    elif ir.rank == 1:
        ciface_params.extend(["int64_t start", "int64_t end"])
    else:
        ciface_params.extend(["int64_t row_start", "int64_t row_end", "int64_t n"])

    def _ms_dim_term(d: str, prefix: str) -> str:
        d = ir.dim_aliases.get(d, d)
        if d.endswith("/2"):
            return f"({prefix}dim_{d[:-2]} / 2)"
        return f"{prefix}dim_{d}"

    def _ms_sz_expr(dims: tuple[str, ...], prefix: str) -> str:
        return " * ".join(_ms_dim_term(d, prefix) for d in dims)

    # Compute element sizes for MemRef descriptors
    memref_inits: list[str] = []
    ciface_call_args: list[str] = []
    if is_batched:
        dummy_allocs: list[str] = []
        batch_body_lines: list[str] = []
        batch_call_args: list[str] = []
        for out in batched_outputs:
            ob = ir.arg_batch_dims[out.name]
            if ob != ir.batch_axis:
                inner_sz = _ms_sz_expr(out.dims[1:], "task->")
                dummy_allocs.append(f"    static thread_local std::vector<{dt.cpp_elem_type}> dummy_{out.name};")
                dummy_allocs.append(f"    const int64_t dsz_{out.name} = std::max<int64_t>(1, {inner_sz});")
                dummy_allocs.append(f"    if (static_cast<int64_t>(dummy_{out.name}.size()) < dsz_{out.name}) dummy_{out.name}.resize(dsz_{out.name});")
        for wp in schedule.workspace_pools:
            pid = wp.pool_id
            dummy_allocs.append(f"    static thread_local std::vector<{dt.cpp_elem_type}> w_arena_{pid};")
            dummy_allocs.append(f"    if (static_cast<int64_t>(w_arena_{pid}.size()) < task->pool_sz_{pid}) w_arena_{pid}.resize(task->pool_sz_{pid});")
        for e_idx, _ in enumerate(mm_ep_shapes):
            dummy_allocs.append(f"    static thread_local std::vector<{dt.cpp_elem_type}> w_ep_arena_{e_idx};")
            dummy_allocs.append(f"    if (static_cast<int64_t>(w_ep_arena_{e_idx}.size()) < task->mm_ep_sz_{e_idx}) w_ep_arena_{e_idx}.resize(task->mm_ep_sz_{e_idx});")

        for inp in ir.inputs:
            ib = ir.arg_batch_dims.get(inp.name)
            inner_dims = inp.dims[1:] if ib is not None else inp.dims
            sz_expr = _ms_sz_expr(inner_dims, "task->")
            if ib is None:
                ptr_expr = f"const_cast<{dt.cpp_elem_type}*>(static_cast<const {dt.cpp_elem_type}*>(task->{inp.name}))"
            elif ib == ir.batch_axis:
                ptr_expr = f"const_cast<{dt.cpp_elem_type}*>(static_cast<const {dt.cpp_elem_type}*>(task->{inp.name} + b * task->stride_{inp.name}))"
            else:
                batch_body_lines.append(
                    f"        const int64_t grp_{inp.name} = std::max<int64_t>(1, task->dim_{ir.batch_axis} / std::max<int64_t>(1, task->dim_{ib}));"
                )
                ptr_expr = f"const_cast<{dt.cpp_elem_type}*>(static_cast<const {dt.cpp_elem_type}*>(task->{inp.name} + (b / grp_{inp.name}) * task->stride_{inp.name}))"
            batch_body_lines.append(f"        const int64_t isz_{inp.name} = {sz_expr};")
            batch_body_lines.append(f"        {dt.cpp_elem_type}* ip_{inp.name} = {ptr_expr};")
            batch_body_lines.append(f"        {memref_struct} m_{inp.name}{{ip_{inp.name}, ip_{inp.name}, 0, {{isz_{inp.name}}}, {{1}}}};")
            batch_call_args.append(f"&m_{inp.name}")

        for out in ir.outputs:
            ob = ir.arg_batch_dims.get(out.name)
            inner_dims = out.dims[1:] if ob is not None else out.dims
            sz_expr = _ms_sz_expr(inner_dims, "task->")
            if ob is None:
                ptr_expr = f"static_cast<{dt.cpp_elem_type}*>(task->{out.name})"
            elif ob == ir.batch_axis:
                ptr_expr = f"static_cast<{dt.cpp_elem_type}*>(task->{out.name} + b * task->stride_{out.name})"
            else:
                batch_body_lines.append(
                    f"        const int64_t grp_{out.name} = std::max<int64_t>(1, task->dim_{ir.batch_axis} / std::max<int64_t>(1, task->dim_{ob}));"
                )
                ptr_expr = f"((b % grp_{out.name} == 0) ? (static_cast<{dt.cpp_elem_type}*>(task->{out.name}) + (b / grp_{out.name}) * task->stride_{out.name}) : dummy_{out.name}.data())"
            batch_body_lines.append(f"        const int64_t osz_{out.name} = {sz_expr};")
            batch_body_lines.append(f"        {dt.cpp_elem_type}* op_{out.name} = {ptr_expr};")
            batch_body_lines.append(f"        {memref_struct} m_{out.name}{{op_{out.name}, op_{out.name}, 0, {{osz_{out.name}}}, {{1}}}};")
            batch_call_args.append(f"&m_{out.name}")

        for p in ir.params:
            if dt.name == "f16":
                batch_call_args.append(f"static_cast<_Float16>(task->{p.name})")
            else:
                batch_call_args.append(f"task->{p.name}")
        for d in mlir_dims:
            batch_call_args.append(f"task->dim_{d}")
        for wp in schedule.workspace_pools:
            pid = wp.pool_id
            batch_body_lines.append(
                f"        {memref_struct} m_pool_{pid}{{w_arena_{pid}.data(), w_arena_{pid}.data(), 0, {{task->pool_sz_{pid}}}, {{1}}}};"
            )
            batch_call_args.append(f"&m_pool_{pid}")
        for e_idx, _ in enumerate(mm_ep_shapes):
            batch_body_lines.append(
                f"        {memref_struct} m_ep_{e_idx}{{w_ep_arena_{e_idx}.data(), w_ep_arena_{e_idx}.data(), 0, {{task->mm_ep_sz_{e_idx}}}, {{1}}}};"
            )
            batch_call_args.append(f"&m_ep_{e_idx}")
        batch_call_args.extend(["0", "1", "nullptr"])
    else:
        for inp in ir.inputs:
            if schedule.is_multi_stage and inp.name in ir.strided_args:
                sz_expr = f"task->dim_{inp.dims[0]} * task->stride_{inp.name}"
            elif schedule.is_multi_stage:
                sz_expr = _ms_sz_expr(inp.dims, "task->")
            elif ir.has_matmul and ir.matmul_dims is not None:
                m_d, k_d, n_d = ir.matmul_dims
                if inp.dims == (m_d, k_d):
                    sz_expr = "task->m * task->k"
                elif inp.dims == (k_d, n_d):
                    sz_expr = "task->k * task->n"
                elif inp.dims == (m_d, n_d):
                    sz_expr = "task->m * task->n"
                elif inp.dims == (m_d,):
                    sz_expr = "task->m"
                else:
                    sz_expr = "task->n"
            elif ir.rank == 1:
                sz_expr = "task->total_n"
            elif len(inp.dims) == 2:
                sz_expr = "task->m * task->n"
            elif inp.dims == (ir.inputs[0].dims[0],):
                sz_expr = "task->m"
            else:
                sz_expr = "task->n"
            memref_inits.append(
                f"    {memref_struct} m_{inp.name}{{const_cast<{dt.cpp_elem_type}*>(static_cast<const {dt.cpp_elem_type}*>(task->{inp.name})), const_cast<{dt.cpp_elem_type}*>(static_cast<const {dt.cpp_elem_type}*>(task->{inp.name})), 0, {{{sz_expr}}}, {{1}}}};"
            )
            ciface_call_args.append(f"&m_{inp.name}")
        for out in ir.outputs:
            if schedule.is_multi_stage and out.name in ir.strided_args:
                sz_expr = f"task->dim_{out.dims[0]} * task->stride_{out.name}"
            elif schedule.is_multi_stage:
                sz_expr = _ms_sz_expr(out.dims, "task->")
            else:
                sz_expr = "task->total_n" if ir.rank == 1 else "task->m * task->n"
            memref_inits.append(
                f"    {memref_struct} m_{out.name}{{static_cast<{dt.cpp_elem_type}*>(task->{out.name}), static_cast<{dt.cpp_elem_type}*>(task->{out.name}), 0, {{{sz_expr}}}, {{1}}}};"
            )
            ciface_call_args.append(f"&m_{out.name}")
        for p in ir.params:
            if dt.name == "f16":
                ciface_call_args.append(f"static_cast<_Float16>(task->{p.name})")
            else:
                ciface_call_args.append(f"task->{p.name}")
        if schedule.is_multi_stage:
            for d in mlir_dims:
                ciface_call_args.append(f"task->dim_{d}")
            for sarg in ir.strided_args:
                ciface_call_args.append(f"task->stride_{sarg}")
            for wp in schedule.workspace_pools:
                pid = wp.pool_id
                if wp.per_head:
                    memref_inits.append(f"    static thread_local std::vector<{dt.cpp_elem_type}> w_pool_{pid};")
                    memref_inits.append(f"    if (static_cast<int64_t>(w_pool_{pid}.size()) < task->pool_sz_{pid}) w_pool_{pid}.resize(task->pool_sz_{pid});")
                    memref_inits.append(
                        f"    {memref_struct} m_pool_{pid}{{w_pool_{pid}.data(), w_pool_{pid}.data(), 0, {{task->pool_sz_{pid}}}, {{1}}}};"
                    )
                else:
                    memref_inits.append(
                        f"    {memref_struct} m_pool_{pid}{{task->pool_{pid}, task->pool_{pid}, 0, {{task->pool_sz_{pid}}}, {{1}}}};"
                    )
                ciface_call_args.append(f"&m_pool_{pid}")
            for e_idx, _ in enumerate(mm_ep_shapes):
                memref_inits.append(
                    f"    {memref_struct} m_ep_{e_idx}{{task->mm_ep_{e_idx}, task->mm_ep_{e_idx}, 0, {{task->mm_ep_sz_{e_idx}}}, {{1}}}};"
                )
                ciface_call_args.append(f"&m_ep_{e_idx}")
            ciface_call_args.extend(["task->tid", "task->num_workers", "task->barrier_ptr"])
        elif ir.has_matmul:
            ciface_call_args.extend(["task->start", "task->end", "task->n", "task->k"])
        elif ir.rank == 1:
            ciface_call_args.extend(["task->start", "task->end"])
        else:
            ciface_call_args.extend(["task->start", "task->end", "task->n"])

    task_fields: list[str] = []
    for inp in ir.inputs:
        task_fields.append(f"    {dt.c_ptr_in} {inp.name};")
    for out in ir.outputs:
        task_fields.append(f"    {dt.c_ptr_out} {out.name};")
    for p in ir.params:
        task_fields.append(f"    {dt.c_param_type} {p.name};")
    if is_batched:
        for d in ir.primary_dims:
            task_fields.append(f"    int64_t dim_{d};")
        for inp in batched_inputs:
            task_fields.append(f"    int64_t stride_{inp.name};")
        for out in batched_outputs:
            task_fields.append(f"    int64_t stride_{out.name};")
        for wp in schedule.workspace_pools:
            task_fields.append(f"    int64_t pool_sz_{wp.pool_id};")
        for e_idx, _ in enumerate(mm_ep_shapes):
            task_fields.append(f"    int64_t mm_ep_sz_{e_idx};")
    elif schedule.is_multi_stage:
        for d in ir.primary_dims:
            task_fields.append(f"    int64_t dim_{d};")
        for sarg in ir.strided_args:
            task_fields.append(f"    int64_t stride_{sarg};")
        for wp in schedule.workspace_pools:
            task_fields.append(f"    {dt.cpp_elem_type}* pool_{wp.pool_id};")
            task_fields.append(f"    int64_t pool_sz_{wp.pool_id};")
        for e_idx, _ in enumerate(mm_ep_shapes):
            task_fields.append(f"    {dt.cpp_elem_type}* mm_ep_{e_idx};")
            task_fields.append(f"    int64_t mm_ep_sz_{e_idx};")
        task_fields.extend(["    int64_t tid;", "    int64_t num_workers;", "    void* barrier_ptr;"])
    elif ir.has_matmul:
        task_fields.extend(["    int64_t m;", "    int64_t n;", "    int64_t k;"])
    elif ir.rank == 1:
        task_fields.append("    int64_t total_n;")
    else:
        task_fields.extend(["    int64_t m;", "    int64_t n;"])
    task_fields.extend(["    int64_t start;", "    int64_t end;"])

    field_assigns: list[str] = []
    for inp in ir.inputs:
        field_assigns.append(f"        t.{inp.name} = {inp.name};")
    for out in ir.outputs:
        field_assigns.append(f"        t.{out.name} = {out.name};")
    for p in ir.params:
        field_assigns.append(f"        t.{p.name} = {p.name};")
    amx_header_block = (
        "#ifdef __APPLE__\n#include <Accelerate/Accelerate.h>\n#include <arm_neon.h>\n#include <dispatch/dispatch.h>\n#endif\n"
        if use_amx_matmul_runtime
        else ""
    )
    if use_amx_matmul_runtime and dt.name == "f32":
        amx_runtime_block = """
extern "C" void _fk_matmul_unit_f32(
    const float* A, const float* B, float* C,
    int64_t M, int64_t K, int64_t N, int64_t b_trans
) {
    if (M <= 0 || K <= 0 || N <= 0) return;
#ifdef __APPLE__
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        b_trans ? CblasTrans : CblasNoTrans,
        static_cast<int>(M),
        static_cast<int>(N),
        static_cast<int>(K),
        1.0f,
        A,
        static_cast<int>(K),
        B,
        static_cast<int>(b_trans ? K : N),
        0.0f,
        C,
        static_cast<int>(N)
    );
#else
    for (int64_t m = 0; m < M; ++m) {
        const float* a_row = A + m * K;
        float* c_row = C + m * N;
        if (b_trans) {
            for (int64_t n = 0; n < N; ++n) {
                const float* b_row = B + n * K;
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) acc += a_row[k] * b_row[k];
                c_row[n] = acc;
            }
        } else {
            std::fill(c_row, c_row + N, 0.0f);
            for (int64_t k = 0; k < K; ++k) {
                const float ak = a_row[k];
                const float* b_row = B + k * N;
                for (int64_t n = 0; n < N; ++n) c_row[n] += ak * b_row[n];
            }
        }
    }
#endif
}
"""
    elif use_amx_matmul_runtime and dt.name == "f16":
        amx_runtime_block = """
extern "C" void _fk_matmul_unit_f16(
    const _Float16* A, const _Float16* B, _Float16* C,
    int64_t M, int64_t K, int64_t N, int64_t b_trans
) {
    if (M <= 0 || K <= 0 || N <= 0) return;
#ifdef __APPLE__
    if (M >= 16) {
        BNNSNDArrayDescriptor da{}, db{}, dc{};
        da.layout = BNNSDataLayoutRowMajorMatrix;
        da.size[0] = static_cast<size_t>(K);
        da.size[1] = static_cast<size_t>(M);
        da.stride[0] = 1;
        da.stride[1] = static_cast<size_t>(K);
        da.data = const_cast<_Float16*>(A);
        da.data_type = BNNSDataTypeFloat16;

        db.layout = BNNSDataLayoutRowMajorMatrix;
        db.size[0] = static_cast<size_t>(b_trans ? K : N);
        db.size[1] = static_cast<size_t>(b_trans ? N : K);
        db.stride[0] = 1;
        db.stride[1] = static_cast<size_t>(b_trans ? K : N);
        db.data = const_cast<_Float16*>(B);
        db.data_type = BNNSDataTypeFloat16;

        dc.layout = BNNSDataLayoutRowMajorMatrix;
        dc.size[0] = static_cast<size_t>(N);
        dc.size[1] = static_cast<size_t>(M);
        dc.stride[0] = 1;
        dc.stride[1] = static_cast<size_t>(N);
        dc.data = C;
        dc.data_type = BNNSDataTypeFloat16;

        const ssize_t wsz = BNNSMatMulWorkspaceSize(false, b_trans != 0, 1.0f, &da, &db, &dc, nullptr);
        if (wsz >= 0) {
            thread_local std::vector<uint8_t> ws;
            if (static_cast<ssize_t>(ws.size()) < wsz) ws.resize(static_cast<size_t>(wsz) + 64);
            if (BNNSMatMul(false, b_trans != 0, 1.0f, &da, &db, &dc, ws.data(), nullptr) == 0) {
                return;
            }
        }
    }
    const __fp16* A16 = reinterpret_cast<const __fp16*>(A);
    const __fp16* B16 = reinterpret_cast<const __fp16*>(B);
    __fp16* C16 = reinterpret_cast<__fp16*>(C);
    const int64_t nthreads = (K * N >= 131072 && N >= 64) ? std::min<int64_t>(8, std::max<int64_t>(1, N / 64)) : 1;
    auto run_cols = [&](int64_t c0, int64_t c1) {
        if (b_trans) {
            for (int64_t m = 0; m < M; ++m) {
                const __fp16* a_row = A16 + m * K;
                __fp16* c_row = C16 + m * N;
                for (int64_t n = c0; n < c1; ++n) {
                    const __fp16* b_row = B16 + n * K;
                    float32x4_t acc0 = vdupq_n_f32(0.0f);
                    float32x4_t acc1 = vdupq_n_f32(0.0f);
                    int64_t k = 0;
                    for (; k + 8 <= K; k += 8) {
                        float16x8_t av = vld1q_f16(a_row + k);
                        float16x8_t bv = vld1q_f16(b_row + k);
                        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(av)), vcvt_f32_f16(vget_low_f16(bv)));
                        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(av)), vcvt_f32_f16(vget_high_f16(bv)));
                    }
                    float acc = vaddvq_f32(vaddq_f32(acc0, acc1));
                    for (; k < K; ++k) acc += static_cast<float>(a_row[k]) * static_cast<float>(b_row[k]);
                    c_row[n] = static_cast<__fp16>(acc);
                }
            }
        } else if (M <= 4) {
            const int64_t len = c1 - c0;
            for (int64_t m = 0; m < M; ++m) {
                const __fp16* a_row = A16 + m * K;
                __fp16* c_row = C16 + m * N + c0;
                int64_t j = 0;
                for (; j + 32 <= len; j += 32) {
                    float32x4_t r0 = vdupq_n_f32(0.0f), r1 = vdupq_n_f32(0.0f), r2 = vdupq_n_f32(0.0f), r3 = vdupq_n_f32(0.0f);
                    float32x4_t r4 = vdupq_n_f32(0.0f), r5 = vdupq_n_f32(0.0f), r6 = vdupq_n_f32(0.0f), r7 = vdupq_n_f32(0.0f);
                    for (int64_t k = 0; k < K; ++k) {
                        float32x4_t ak = vdupq_n_f32(static_cast<float>(a_row[k]));
                        const __fp16* bp = B16 + k * N + c0 + j;
                        float16x8_t b0 = vld1q_f16(bp);
                        float16x8_t b1 = vld1q_f16(bp + 8);
                        float16x8_t b2 = vld1q_f16(bp + 16);
                        float16x8_t b3 = vld1q_f16(bp + 24);
                        r0 = vfmaq_f32(r0, ak, vcvt_f32_f16(vget_low_f16(b0)));
                        r1 = vfmaq_f32(r1, ak, vcvt_f32_f16(vget_high_f16(b0)));
                        r2 = vfmaq_f32(r2, ak, vcvt_f32_f16(vget_low_f16(b1)));
                        r3 = vfmaq_f32(r3, ak, vcvt_f32_f16(vget_high_f16(b1)));
                        r4 = vfmaq_f32(r4, ak, vcvt_f32_f16(vget_low_f16(b2)));
                        r5 = vfmaq_f32(r5, ak, vcvt_f32_f16(vget_high_f16(b2)));
                        r6 = vfmaq_f32(r6, ak, vcvt_f32_f16(vget_low_f16(b3)));
                        r7 = vfmaq_f32(r7, ak, vcvt_f32_f16(vget_high_f16(b3)));
                    }
                    vst1q_f16(c_row + j,      vcombine_f16(vcvt_f16_f32(r0), vcvt_f16_f32(r1)));
                    vst1q_f16(c_row + j + 8,  vcombine_f16(vcvt_f16_f32(r2), vcvt_f16_f32(r3)));
                    vst1q_f16(c_row + j + 16, vcombine_f16(vcvt_f16_f32(r4), vcvt_f16_f32(r5)));
                    vst1q_f16(c_row + j + 24, vcombine_f16(vcvt_f16_f32(r6), vcvt_f16_f32(r7)));
                }
                for (; j + 8 <= len; j += 8) {
                    float32x4_t r0 = vdupq_n_f32(0.0f), r1 = vdupq_n_f32(0.0f);
                    for (int64_t k = 0; k < K; ++k) {
                        float32x4_t ak = vdupq_n_f32(static_cast<float>(a_row[k]));
                        float16x8_t b0 = vld1q_f16(B16 + k * N + c0 + j);
                        r0 = vfmaq_f32(r0, ak, vcvt_f32_f16(vget_low_f16(b0)));
                        r1 = vfmaq_f32(r1, ak, vcvt_f32_f16(vget_high_f16(b0)));
                    }
                    vst1q_f16(c_row + j, vcombine_f16(vcvt_f16_f32(r0), vcvt_f16_f32(r1)));
                }
                for (; j < len; ++j) {
                    float s = 0.0f;
                    for (int64_t k = 0; k < K; ++k) s += static_cast<float>(a_row[k]) * static_cast<float>(B16[k * N + c0 + j]);
                    c_row[j] = static_cast<__fp16>(s);
                }
            }
        } else {
            const int64_t len = c1 - c0;
            thread_local std::vector<float> acc;
            const size_t need = static_cast<size_t>(M * len);
            if (acc.size() < need) acc.resize(need);
            std::fill(acc.begin(), acc.begin() + need, 0.0f);
            for (int64_t k = 0; k < K; ++k) {
                const __fp16* b_row = B16 + k * N + c0;
                for (int64_t m = 0; m < M; ++m) {
                    const float ak_s = static_cast<float>(A16[m * K + k]);
                    float32x4_t ak = vdupq_n_f32(ak_s);
                    float* cm = acc.data() + m * len;
                    int64_t j = 0;
                    for (; j + 8 <= len; j += 8) {
                        float16x8_t bv = vld1q_f16(b_row + j);
                        vst1q_f32(cm + j, vfmaq_f32(vld1q_f32(cm + j), ak, vcvt_f32_f16(vget_low_f16(bv))));
                        vst1q_f32(cm + j + 4, vfmaq_f32(vld1q_f32(cm + j + 4), ak, vcvt_f32_f16(vget_high_f16(bv))));
                    }
                    for (; j < len; ++j) cm[j] += ak_s * static_cast<float>(b_row[j]);
                }
            }
            for (int64_t m = 0; m < M; ++m) {
                const float* cm = acc.data() + m * len;
                __fp16* c_row = C16 + m * N + c0;
                for (int64_t j = 0; j < len; ++j) c_row[j] = static_cast<__fp16>(cm[j]);
            }
        }
    };
    if (nthreads <= 1) {
        run_cols(0, N);
        return;
    }
    dispatch_apply(static_cast<size_t>(nthreads), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        int64_t c0 = ((N * static_cast<int64_t>(tid)) / nthreads + 7) & ~7LL;
        int64_t c1 = (tid == static_cast<size_t>(nthreads - 1)) ? N : (((N * (static_cast<int64_t>(tid) + 1)) / nthreads + 7) & ~7LL);
        if (c0 < c1) run_cols(c0, c1);
    });
    return;
#else
    for (int64_t m = 0; m < M; ++m) {
        const _Float16* a_row = A + m * K;
        _Float16* c_row = C + m * N;
        if (b_trans) {
            for (int64_t n = 0; n < N; ++n) {
                const _Float16* b_row = B + n * K;
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) acc += static_cast<float>(a_row[k]) * static_cast<float>(b_row[k]);
                c_row[n] = static_cast<_Float16>(acc);
            }
        } else {
            for (int64_t n = 0; n < N; ++n) c_row[n] = static_cast<_Float16>(0.0f);
            for (int64_t k = 0; k < K; ++k) {
                const float ak = static_cast<float>(a_row[k]);
                const _Float16* b_row = B + k * N;
                for (int64_t n = 0; n < N; ++n) c_row[n] = static_cast<_Float16>(static_cast<float>(c_row[n]) + ak * static_cast<float>(b_row[n]));
            }
        }
    }
#endif
}
"""
    else:
        amx_runtime_block = ""

    if is_batched:
        for d in ir.primary_dims:
            field_assigns.append(f"        t.dim_{d} = dim_{d};")
        for inp in batched_inputs:
            field_assigns.append(f"        t.stride_{inp.name} = stride_{inp.name};")
        for out in batched_outputs:
            field_assigns.append(f"        t.stride_{out.name} = stride_{out.name};")
        pool_sz_decls: list[str] = []
        for wp in schedule.workspace_pools:
            pid = wp.pool_id
            shape_exprs = [_ms_sz_expr(sd, "") for sd in wp.shape_dims]
            sz_calc = shape_exprs[0] if len(shape_exprs) == 1 else f"std::max({{{', '.join(shape_exprs)}}})"
            pool_sz_decls.append(f"    const int64_t psz_{pid} = std::max<int64_t>(1, {sz_calc});")
            field_assigns.append(f"        t.pool_sz_{pid} = psz_{pid};")
        for e_idx, (em_d, en_d) in enumerate(mm_ep_shapes):
            ep_sz_calc = _ms_sz_expr((em_d, en_d), "")
            pool_sz_decls.append(f"    const int64_t ep_sz_{e_idx} = std::max<int64_t>(1, {ep_sz_calc});")
            field_assigns.append(f"        t.mm_ep_sz_{e_idx} = ep_sz_{e_idx};")
        dense_c_args = [inp.name for inp in ir.inputs] + [out.name for out in ir.outputs] + [p.name for p in ir.params]
        dense_c_args.extend(f"dim_{d}" for d in ir.primary_dims)
        for inp in batched_inputs:
            dense_c_args.append(_ms_sz_expr(inp.dims[1:], ""))
        for out in batched_outputs:
            dense_c_args.append(_ms_sz_expr(out.dims[1:], ""))

        dispatch_body = f"""
extern "C" void {name}_strided_c({strided_c_sig}) {{
    const int64_t total_batch = dim_{ir.batch_axis};
    if (total_batch <= 0) return;
    constexpr int kNumThreads = {schedule.active_threads};
    const int num_workers = (kNumThreads > 1 && total_batch >= 2)
        ? static_cast<int>(std::min<int64_t>(kNumThreads, total_batch))
        : 1;
{chr(10).join(pool_sz_decls)}
    if (num_workers <= 1) {{
        KernelTask t;
{chr(10).join(field_assigns)}
        t.start = 0;
        t.end = total_batch;
        run_worker(&t);
        return;
    }}
    std::vector<KernelTask> tasks(num_workers);
    const int64_t base_q = total_batch / num_workers;
    const int64_t rem = total_batch % num_workers;
    int64_t cur = 0;
    for (int i = 0; i < num_workers; ++i) {{
        KernelTask& t = tasks[i];
{chr(10).join(field_assigns)}
        const int64_t cnt = base_q + (i < rem ? 1 : 0);
        t.start = cur;
        t.end = cur + cnt;
        cur += cnt;
    }}
    FkWorkerPool::instance().run(tasks.data(), num_workers);
}}

extern "C" void {name}_c({c_sig}) {{
    {name}_strided_c({", ".join(dense_c_args)});
}}"""
        worker_guard = ""
    elif schedule.is_multi_stage:
        for d in ir.primary_dims:
            field_assigns.append(f"        t.dim_{d} = dim_{d};")
        for sarg in ir.strided_args:
            field_assigns.append(f"        t.stride_{sarg} = stride_{sarg};")
        pool_allocs: list[str] = []
        pool_assigns: list[str] = []
        for wp in schedule.workspace_pools:
            pid = wp.pool_id
            eff_sd = tuple(sd[1:] if (wp.per_head and len(sd) >= 2) else sd for sd in wp.shape_dims)
            shape_exprs = [_ms_sz_expr(sd, "") for sd in eff_sd]
            if len(shape_exprs) == 1:
                sz_calc = shape_exprs[0]
            else:
                sz_calc = f"std::max({{{', '.join(shape_exprs)}}})"
            pool_allocs.append(f"    const int64_t psz_{pid} = std::max<int64_t>(1, {sz_calc});")
            if wp.per_head:
                pool_assigns.append(f"        t.pool_{pid} = nullptr;")
            else:
                pool_allocs.append(f"    static thread_local std::vector<{dt.cpp_elem_type}> arena_{pid};")
                pool_allocs.append(f"    if (static_cast<int64_t>(arena_{pid}.size()) < psz_{pid}) arena_{pid}.resize(psz_{pid});")
                pool_assigns.append(f"        t.pool_{pid} = arena_{pid}.data();")
            pool_assigns.append(f"        t.pool_sz_{pid} = psz_{pid};")
        for e_idx, (em_d, en_d) in enumerate(mm_ep_shapes):
            ep_sz_calc = _ms_sz_expr((em_d, en_d), "")
            pool_allocs.append(f"    const int64_t ep_sz_{e_idx} = std::max<int64_t>(1, {ep_sz_calc});")
            pool_allocs.append(f"    static thread_local std::vector<{dt.cpp_elem_type}> ep_arena_{e_idx};")
            pool_allocs.append(f"    if (static_cast<int64_t>(ep_arena_{e_idx}.size()) < ep_sz_{e_idx}) ep_arena_{e_idx}.resize(ep_sz_{e_idx});")
            pool_assigns.append(f"        t.mm_ep_{e_idx} = ep_arena_{e_idx}.data();")
            pool_assigns.append(f"        t.mm_ep_sz_{e_idx} = ep_sz_{e_idx};")
        dim_list = [f"dim_{d}" for d in ir.primary_dims]
        max_dim_expr = f"std::max({{{', '.join(dim_list)}}})" if len(dim_list) > 1 else (dim_list[0] if dim_list else "1")
        row_dim_expr = f"dim_{ir.primary_dims[0]}" if ir.primary_dims else "1"
        total_elems_expr = _ms_sz_expr(ir.inputs[0].dims, "")
        min_ms_work = max(65536, schedule.simd_lanes * schedule.active_threads * 1024)
        # Keep M < kNumThreads (e.g. M=1 decode) single-worker when matmul unit runs in C++/Accelerate
        # so spinning pool workers do not contend with Accelerate threads or pay redundant barrier cost.
        mt_cond = (
            f"(kNumThreads > 1 && {row_dim_expr} >= kNumThreads)"
            if (ir.has_matmul and use_amx_matmul_runtime)
            else (
                "(kNumThreads > 1 && max_dim >= kNumThreads * 4)"
                if ir.has_matmul
                else f"(kNumThreads > 1 && total_elems >= {min_ms_work} && max_dim >= kNumThreads * 4)"
            )
        )
        c_fn_decl_name = f"{name}_strided_c" if ir.strided_args else f"{name}_c"
        c_fn_decl_sig = strided_c_sig if ir.strided_args else c_sig
        dense_strided_bridge = ""
        if ir.strided_args:
            dense_s_args = [inp.name for inp in ir.inputs] + [out.name for out in ir.outputs] + [p.name for p in ir.params]
            dense_s_args.extend(f"dim_{d}" for d in ir.primary_dims)
            for inp in strided_inputs:
                dense_s_args.append(_ms_sz_expr(inp.dims[1:], ""))
            for out in strided_outputs:
                dense_s_args.append(_ms_sz_expr(out.dims[1:], ""))
            dense_strided_bridge = f"\nextern \"C\" void {name}_c({c_sig}) {{\n    {name}_strided_c({', '.join(dense_s_args)});\n}}"
        dispatch_body = f"""
extern "C" void {c_fn_decl_name}({c_fn_decl_sig}) {{
    constexpr int kNumThreads = {schedule.active_threads};
    const int64_t max_dim = {max_dim_expr};
    const int64_t total_elems = {total_elems_expr};
    const int num_workers = {mt_cond} ? kNumThreads : 1;

{chr(10).join(pool_allocs)}
    if (num_workers <= 1) {{
        KernelTask t;
{chr(10).join(field_assigns)}
{chr(10).join(pool_assigns)}
        t.tid = 0;
        t.num_workers = 1;
        t.barrier_ptr = nullptr;
        t.start = 0;
        t.end = 1;
        run_worker(&t);
        return;
    }}
    FkBarrier barrier{{0, 0, num_workers}};
    std::vector<KernelTask> tasks(num_workers);
    for (int i = 0; i < num_workers; ++i) {{
        KernelTask& t = tasks[i];
{chr(10).join(field_assigns)}
{chr(10).join(pool_assigns)}
        t.tid = i;
        t.num_workers = num_workers;
        t.barrier_ptr = &barrier;
        t.start = 0;
        t.end = 1;
    }}
    FkWorkerPool::instance().run(tasks.data(), num_workers);
}}{dense_strided_bridge}"""
        worker_guard = ""
    else:
        if ir.has_matmul:
            field_assigns.extend(["        t.m = m;", "        t.n = n;", "        t.k = k;"])
        elif ir.rank == 1:
            field_assigns.append("        t.total_n = n;")
        else:
            field_assigns.extend(["        t.m = m;", "        t.n = n;"])

        total_work_expr = "n" if ir.rank == 1 else "m"
        if ir.has_matmul and schedule.matmul_tile is not None:
            align_unit = schedule.matmul_tile[0]
            min_work_for_mt = schedule.matmul_tile[0] * 2
        else:
            align_unit = schedule.simd_lanes if ir.rank == 1 else 1
            min_work_for_mt = max(65536, schedule.simd_lanes * schedule.active_threads * 1024) if ir.rank == 1 else schedule.active_threads * 2

        dispatch_body = f"""
extern "C" void {name}_c({c_sig}) {{
    const int64_t total_work = {total_work_expr};
    if (total_work <= 0) return;

    constexpr int kNumThreads = {schedule.active_threads};
    constexpr int64_t kAlign = {align_unit};
    constexpr int64_t kMinParallelWork = {min_work_for_mt};

    if (kNumThreads <= 1 || total_work < kMinParallelWork) {{
        KernelTask t;
{chr(10).join(field_assigns)}
        t.start = 0;
        t.end = total_work;
        run_worker(&t);
        return;
    }}

    int num_workers = static_cast<int>(std::min<int64_t>(kNumThreads, total_work));
    std::vector<KernelTask> tasks(num_workers);

    int64_t chunk = (total_work + num_workers - 1) / num_workers;
    if (kAlign > 1) {{
        chunk = ((chunk + kAlign - 1) / kAlign) * kAlign;
    }}

    for (int i = 0; i < num_workers; ++i) {{
        KernelTask& t = tasks[i];
{chr(10).join(field_assigns)}
        t.start = std::min<int64_t>(total_work, i * chunk);
        t.end = (i == num_workers - 1) ? total_work : std::min<int64_t>(total_work, (i + 1) * chunk);
    }}

    FkWorkerPool::instance().run(tasks.data(), num_workers);
}}"""
        worker_guard = "    if (task->start >= task->end) return nullptr;\n"

    if is_batched:
        run_worker_body = (
            "void* run_worker(void* arg) {\n"
            "    auto* task = static_cast<KernelTask*>(arg);\n"
            + ("\n".join(dummy_allocs) + "\n" if dummy_allocs else "")
            + "    for (int64_t b = task->start; b < task->end; ++b) {\n"
            + "\n".join(batch_body_lines)
            + f"\n        _mlir_ciface_{name}({', '.join(batch_call_args)});\n"
            + "    }\n"
            + "    return nullptr;\n"
            + "}\n"
        )
    else:
        run_worker_body = (
            "void* run_worker(void* arg) {\n"
            "    auto* task = static_cast<KernelTask*>(arg);\n"
            + worker_guard
            + "\n".join(memref_inits)
            + f"\n    _mlir_ciface_{name}({', '.join(ciface_call_args)});\n"
            + "    return nullptr;\n"
            + "}\n"
        )
    cpp_src = f"""// Auto-generated multi-threaded C/C++ wrapper for `{name}` (dtype={dt.name})
// Target: {schedule.arch_name} | threads={schedule.active_threads} ({schedule.num_cores} cores, {schedule.cores_per_thread} core/thread)
#include "{name}.h"
{amx_header_block}#include <algorithm>
#include <atomic>
#include <pthread.h>
#include <utility>
#include <vector>

struct {memref_struct} {{
    {dt.cpp_elem_type}* allocated;
    {dt.cpp_elem_type}* aligned;
    int64_t offset;
    int64_t sizes[1];
    int64_t strides[1];
}};

extern "C" void _mlir_ciface_{name}({", ".join(ciface_params)});
{amx_runtime_block}
namespace {{
struct FkBarrier {{
    std::atomic<int> arrived{{0}};
    std::atomic<int> gen{{0}};
    int nworkers{{1}};
}};
}} // namespace

extern "C" void _fk_sync_barrier(void* bp) {{
    auto* b = static_cast<FkBarrier*>(bp);
    if (!b || b->nworkers <= 1) return;
    const int g = b->gen.load(std::memory_order_acquire);
    if (b->arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == b->nworkers) {{
        b->arrived.store(0, std::memory_order_release);
        b->gen.fetch_add(1, std::memory_order_release);
    }} else {{
        while (b->gen.load(std::memory_order_acquire) == g) {{
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }}
    }}
}}

namespace {{
struct KernelTask {{
{chr(10).join(task_fields)}
}};

{run_worker_body}
class FkWorkerPool {{
public:
    static FkWorkerPool& instance() {{
        static FkWorkerPool pool;
        return pool;
    }}

    void run(KernelTask* tasks, int nworkers) {{
        if (nworkers <= 1) {{
            run_worker(&tasks[0]);
            return;
        }}
        ensure_started(nworkers - 1);
        tasks_.store(tasks, std::memory_order_release);
        active_.store(nworkers, std::memory_order_release);
        done_.store(0, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_acq_rel);

        pthread_mutex_lock(&mu_);
        pthread_cond_broadcast(&cv_);
        pthread_mutex_unlock(&mu_);

        run_worker(&tasks[0]);
        const int target_done = nworkers - 1;
        while (done_.load(std::memory_order_acquire) < target_done) {{
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }}
    }}

private:
    FkWorkerPool() = default;
    ~FkWorkerPool() {{
        stop_.store(true, std::memory_order_release);
        pthread_mutex_lock(&mu_);
        gen_.fetch_add(1, std::memory_order_acq_rel);
        pthread_cond_broadcast(&cv_);
        pthread_mutex_unlock(&mu_);
        for (pthread_t th : threads_) pthread_join(th, nullptr);
    }}

    void ensure_started(int needed) {{
        if (static_cast<int>(threads_.size()) >= needed) return;
        pthread_mutex_lock(&init_mu_);
        while (static_cast<int>(threads_.size()) < needed) {{
            int tid = static_cast<int>(threads_.size()) + 1;
            pthread_t th;
            auto* ctx = new std::pair<FkWorkerPool*, int>(this, tid);
            pthread_create(&th, nullptr, &FkWorkerPool::worker_entry, ctx);
            threads_.push_back(th);
        }}
        pthread_mutex_unlock(&init_mu_);
    }}

    static void* worker_entry(void* p) {{
        auto* ctx = static_cast<std::pair<FkWorkerPool*, int>*>(p);
        FkWorkerPool* self = ctx->first;
        int tid = ctx->second;
        delete ctx;
        uint64_t seen_gen = 0;
        for (;;) {{
            uint64_t g = self->gen_.load(std::memory_order_acquire);
            if (g == seen_gen) {{
                for (int spin = 0; spin < 2048; ++spin) {{
                    g = self->gen_.load(std::memory_order_acquire);
                    if (g != seen_gen) break;
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#endif
                }}
                if (g == seen_gen) {{
                    pthread_mutex_lock(&self->mu_);
                    while ((g = self->gen_.load(std::memory_order_acquire)) == seen_gen && !self->stop_.load(std::memory_order_acquire)) {{
                        pthread_cond_wait(&self->cv_, &self->mu_);
                    }}
                    pthread_mutex_unlock(&self->mu_);
                }}
            }}
            if (self->stop_.load(std::memory_order_acquire)) return nullptr;
            seen_gen = g;
            if (tid < self->active_.load(std::memory_order_acquire)) {{
                KernelTask* tasks = self->tasks_.load(std::memory_order_acquire);
                run_worker(&tasks[tid]);
                self->done_.fetch_add(1, std::memory_order_release);
            }}
        }}
    }}

    pthread_mutex_t mu_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t init_mu_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t cv_ = PTHREAD_COND_INITIALIZER;
    std::vector<pthread_t> threads_;
    std::atomic<KernelTask*> tasks_{{nullptr}};
    std::atomic<int> active_{{0}};
    std::atomic<int> done_{{0}};
    std::atomic<uint64_t> gen_{{0}};
    std::atomic<bool> stop_{{false}};
}};
}} // namespace
{dispatch_body}
"""
    cpp_path.write_text(cpp_src, encoding="utf-8")

    # Link shared library (including custom compute unit implementations or external interface symbols)
    unit_by_name = {u.name: u for u in custom_units}
    extra_link_inputs: list[str] = []
    extra_link_flags: list[str] = []
    for cu_plan in schedule.custom_unit_plans:
        unit = unit_by_name.get(cu_plan.name)
        if unit is not None and unit.c_source:
            cu_cpp = out_dir / f"{cu_plan.name}_unit.cpp"
            cu_cpp.write_text(unit.c_source, encoding="utf-8")
            extra_link_inputs.append(str(cu_cpp))
        elif unit is not None and unit.obj_path:
            extra_link_inputs.append(str(unit.obj_path))
        elif is_macos:
            extra_link_flags.extend(
                [
                    f"-Wl,-U,_{cu_plan.interface_symbol}_vec",
                    f"-Wl,-U,_{cu_plan.interface_symbol}_scalar",
                ]
            )
        else:
            extra_link_flags.append("-Wl,--allow-shlib-undefined")

    if is_macos and (use_amx_matmul_runtime or dt.is_float):
        extra_link_flags.extend(["-DACCELERATE_NEW_LAPACK", "-Wno-deprecated-declarations", "-framework", "Accelerate"])

    sdk = _find_macos_sdk()
    link_cmd = ["clang++", "-O3", "-std=c++17", "-shared", "-fPIC"]
    if is_macos and dt.name == "f16" and platform.machine() == "arm64":
        link_cmd.append("-march=armv8.4-a+fp16")
    if sdk:
        link_cmd.extend(["-isysroot", sdk])
    link_cmd.extend([str(cpp_path), *extra_link_inputs, str(obj_path), *extra_link_flags, "-lm", "-lpthread", "-o", str(dylib_path)])
    proc = subprocess.run(link_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise BackendCompileError(
            f"clang++ shared link failed (exit {proc.returncode}):\nCMD: {' '.join(link_cmd)}\nSTDERR:\n{proc.stderr}"
        )

    # Python wrapper supporting NumPy & PyTorch
    argtypes_list: list[str] = []
    for _ in ir.inputs:
        argtypes_list.append("ctypes.c_void_p")
    for _ in ir.outputs:
        argtypes_list.append("ctypes.c_void_p")
    for _ in ir.params:
        argtypes_list.append(dt.ctypes_param)
    if schedule.is_multi_stage:
        for _ in ir.primary_dims:
            argtypes_list.append("ctypes.c_int64")
        if is_batched:
            for _ in batched_inputs:
                argtypes_list.append("ctypes.c_int64")
            for _ in batched_outputs:
                argtypes_list.append("ctypes.c_int64")
        elif ir.strided_args:
            for _ in strided_inputs:
                argtypes_list.append("ctypes.c_int64")
            for _ in strided_outputs:
                argtypes_list.append("ctypes.c_int64")
    elif ir.has_matmul:
        argtypes_list.extend(["ctypes.c_int64", "ctypes.c_int64", "ctypes.c_int64"])
    elif ir.rank == 1:
        argtypes_list.append("ctypes.c_int64")
    else:
        argtypes_list.extend(["ctypes.c_int64", "ctypes.c_int64"])

    py_type_ann = "float" if dt.is_float else "int"
    py_params: list[str] = [inp.name for inp in ir.inputs]
    py_params.extend([f"{out.name}=None" for out in ir.outputs])
    py_params.extend([f"{p.name}: {py_type_ann} = {p.default}" for p in ir.params])

    def _py_dim_term(d: str) -> str:
        d = ir.dim_aliases.get(d, d)
        if d.endswith("/2"):
            return f"(dim_{d[:-2]} // 2)"
        return f"dim_{d}"

    first_in = ir.inputs[0].name
    prep_ptrs = ""
    if schedule.is_multi_stage:
        dim_extracts: list[str] = []
        known_dims: set[str] = set()
        # 1) Direct extraction from inputs
        for d in ir.primary_dims:
            found = False
            for inp in ir.inputs:
                for ax_idx, ax_name in enumerate(inp.dims):
                    if ax_name == d:
                        dim_extracts.append(f"dim_{d} = int({inp.name}.shape[{ax_idx}])")
                        known_dims.add(d)
                        found = True
                        break
                if found:
                    break
        # 2) Infer any remaining dims from output/half-alias/split_heads relations
        split_rels = [
            (op.out_dims, ir.values[op.args[0]].dims)
            for op in ir.ops
            if op.op == "split_heads" and len(op.out_dims) == 3 and len(ir.values[op.args[0]].dims) == 2
        ]
        for _ in range(3):
            for d in ir.primary_dims:
                if d in known_dims:
                    continue
                half_d = ir.dim_aliases.get(f"{d}/2", f"{d}/2")
                if half_d in known_dims:
                    dim_extracts.append(f"dim_{d} = dim_{half_d} * 2")
                    known_dims.add(d)
                    continue
                for (sh_h, _sh_m, sh_d), (_in_m, in_full) in split_rels:
                    if d == sh_h and in_full in known_dims and sh_d in known_dims:
                        dim_extracts.append(f"dim_{d} = dim_{in_full} // dim_{sh_d}")
                        known_dims.add(d)
                        break
                    if d == sh_d and in_full in known_dims and sh_h in known_dims:
                        dim_extracts.append(f"dim_{d} = dim_{in_full} // dim_{sh_h}")
                        known_dims.add(d)
                        break
        shape_check = "\n    ".join(dim_extracts)
        alloc_out = "\n".join(
            f"    if {out.name} is None:\n        {out.name} = _alloc_like({first_in}, ({', '.join(_py_dim_term(d) for d in out.dims)},))"
            for out in ir.outputs
        )
        if is_batched or ir.strided_args:
            b_set = {inp.name for inp in (batched_inputs if is_batched else strided_inputs)}
            bo_set = {out.name for out in (batched_outputs if is_batched else strided_outputs)}
            s_in_list = batched_inputs if is_batched else strided_inputs
            s_out_list = batched_outputs if is_batched else strided_outputs
            prep_lines: list[str] = []
            c_call_args: list[str] = []
            for inp in ir.inputs:
                if inp.name in b_set:
                    prep_lines.append(f"    _p_{inp.name}, _s_{inp.name}, _r_{inp.name} = _as_inner_ptr({inp.name})")
                    c_call_args.append(f"_p_{inp.name}")
                else:
                    c_call_args.append(f"_as_ptr({inp.name})")
            for out in ir.outputs:
                if out.name in bo_set:
                    prep_lines.append(f"    _p_{out.name}, _s_{out.name}, _r_{out.name} = _as_inner_ptr({out.name})")
                    c_call_args.append(f"_p_{out.name}")
                else:
                    c_call_args.append(f"_as_ptr({out.name})")
            prep_ptrs = "\n" + "\n".join(prep_lines)
            c_call_args.extend(f"{dt.ctypes_param}({p.name})" for p in ir.params)
            c_call_args.extend(f"ctypes.c_int64(dim_{d})" for d in ir.primary_dims)
            c_call_args.extend(f"ctypes.c_int64(_s_{inp.name})" for inp in s_in_list)
            c_call_args.extend(f"ctypes.c_int64(_s_{out.name})" for out in s_out_list)
        else:
            c_call_args = [f"_as_ptr({inp.name})" for inp in ir.inputs]
            c_call_args.extend(f"_as_ptr({out.name})" for out in ir.outputs)
            c_call_args.extend(f"{dt.ctypes_param}({p.name})" for p in ir.params)
            c_call_args.extend(f"ctypes.c_int64(dim_{d})" for d in ir.primary_dims)
    elif ir.has_matmul:
        mm_op = next(op for op in ir.ops if op.op == "matmul")
        lhs_name, rhs_name = mm_op.args[0], mm_op.args[1]
        shape_check = f"m, k = int({lhs_name}.shape[0]), int({lhs_name}.shape[1])\n    n = int({rhs_name}.shape[1])"
        alloc_out = "\n".join(
            f"    if {out.name} is None:\n        {out.name} = _alloc_like({first_in}, (m, n))"
            for out in ir.outputs
        )
        c_call_args = [f"_as_ptr({inp.name})" for inp in ir.inputs]
        c_call_args.extend(f"_as_ptr({out.name})" for out in ir.outputs)
        c_call_args.extend(f"{dt.ctypes_param}({p.name})" for p in ir.params)
        c_call_args.extend(["ctypes.c_int64(m)", "ctypes.c_int64(n)", "ctypes.c_int64(k)"])
    elif ir.rank == 1:
        shape_check = f"n = int({first_in}.shape[0])"
        alloc_out = "\n".join(
            f"    if {out.name} is None:\n        {out.name} = _alloc_like({first_in}, (n,))"
            for out in ir.outputs
        )
        c_call_args = [f"_as_ptr({inp.name})" for inp in ir.inputs]
        c_call_args.extend(f"_as_ptr({out.name})" for out in ir.outputs)
        c_call_args.extend(f"{dt.ctypes_param}({p.name})" for p in ir.params)
        c_call_args.append("ctypes.c_int64(n)")
    else:
        shape_check = f"m, n = int({first_in}.shape[0]), int({first_in}.shape[1])"
        alloc_out = "\n".join(
            f"    if {out.name} is None:\n        {out.name} = _alloc_like({first_in}, (m, n))"
            for out in ir.outputs
        )
        c_call_args = [f"_as_ptr({inp.name})" for inp in ir.inputs]
        c_call_args.extend(f"_as_ptr({out.name})" for out in ir.outputs)
        c_call_args.extend(f"{dt.ctypes_param}({p.name})" for p in ir.params)
        c_call_args.extend(["ctypes.c_int64(m)", "ctypes.c_int64(n)"])

    ret_expr = ir.outputs[0].name if len(ir.outputs) == 1 else f"({', '.join(o.name for o in ir.outputs)})"
    c_fn_sym = f"{name}_strided_c" if has_strided else f"{name}_c"

    py_src = f'''"""Auto-generated Python (NumPy + PyTorch) wrapper for fused kernel `{name}` (dtype={dt.name})."""

from __future__ import annotations

import ctypes
from pathlib import Path
import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "{dylib_path.name}"
_LIB = ctypes.CDLL(str(_LIB_PATH))
_FN = _LIB.{c_fn_sym}
_FN.argtypes = [{", ".join(argtypes_list)}]
_FN.restype = None


def _is_torch_tensor(x) -> bool:
    return type(x).__module__.startswith("torch")


def _as_ptr(x):
    if _is_torch_tensor(x):
        import torch
        if x.dtype != {dt.torch_dtype}:
            raise TypeError(f"Expected PyTorch tensor with dtype {dt.torch_dtype}, got {{x.dtype}}")
        if not x.is_contiguous():
            raise ValueError("PyTorch tensor must be contiguous")
        return ctypes.c_void_p(x.data_ptr())
    arr = np.ascontiguousarray(x, dtype={dt.numpy_dtype})
    return ctypes.c_void_p(arr.ctypes.data)


def _as_inner_ptr(x):
    if _is_torch_tensor(x):
        import torch
        if x.dtype != {dt.torch_dtype}:
            raise TypeError(f"Expected PyTorch tensor with dtype {dt.torch_dtype}, got {{x.dtype}}")
        if x.ndim >= 2:
            inner_ok = (x.stride(-1) == 1) and (x.ndim < 3 or x.stride(-2) == x.shape[-1])
            if not inner_ok:
                x = x.contiguous()
            return ctypes.c_void_p(x.data_ptr()), int(x.stride(0)), x
        xc = x.contiguous()
        return ctypes.c_void_p(xc.data_ptr()), 1, xc
    arr = np.ascontiguousarray(x, dtype={dt.numpy_dtype})
    outer_stride = int(arr.strides[0] // arr.itemsize) if arr.ndim >= 2 else 1
    return ctypes.c_void_p(arr.ctypes.data), outer_stride, arr


def _alloc_like(ref, shape):
    if _is_torch_tensor(ref):
        import torch
        return torch.empty(shape, dtype={dt.torch_dtype}, device=ref.device)
    return np.empty(shape, dtype={dt.numpy_dtype})


def {name}({", ".join(py_params)}):
    """Execute compiled ARM64 NEON fused kernel `{name}` on NumPy arrays or CPU PyTorch tensors."""
    {shape_check}
{alloc_out}{prep_ptrs}
    _FN({", ".join(c_call_args)})
    return {ret_expr}
'''
    python_path.write_text(py_src, encoding="utf-8")

    return WrapperArtifacts(
        header_path=header_path,
        cpp_path=cpp_path,
        dylib_path=dylib_path,
        python_path=python_path,
    )
