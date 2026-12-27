"""Extensible memory planner, scheduler, and custom hardware heuristics interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import importlib
import math
from typing import Any, Literal, Sequence

from .arch import ArchSpec
from .compute_units import ComputeUnitContext, CustomComputeUnitInterface
from .dtypes import get_dtype
from .ir import FusedGraphIR, IROp
from .primitives import PRIMITIVES

DispatchMode = Literal["auto", "simd", "special_units"]


@dataclass(frozen=True)
class CustomUnitPlan:
    """Planned memory reservation and compute-size evaluation for a custom compute unit."""

    name: str
    interface_symbol: str
    ops: tuple[str, ...]
    memory_bytes: int
    aligned_bytes: int
    alignment_bytes: int
    granularity_elements: int
    scratchpad_offset_bytes: int
    compute_size_cycles: float
    compute_size_expr: str


@dataclass(frozen=True)
class WorkspacePoolPlan:
    """Pooled intermediate buffer shared across non-overlapping execution stages."""

    pool_id: int
    assigned_tensors: tuple[str, ...]
    shape_dims: tuple[tuple[str, ...], ...]
    tier: Literal["scratchpad", "ddr"] = "ddr"
    estimated_bytes: int = 0
    scratchpad_offset_bytes: int = 0
    per_head: bool = False
    head_axis: str | None = None


@dataclass(frozen=True)
class StageSchedulePlan:
    """Execution plan for one stage inside a single fused kernel."""

    stage_id: int
    kind: str
    engine: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    dims: tuple[str, ...]
    matmul_tile: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class ScheduleStep:
    """Single scheduled operation in the DMA/compute overlap pipeline."""

    stage: str          # "prologue", "steady_state", "epilogue"
    kind: str           # "dma_load", "compute_vec", "dma_store"
    vector_expr: str    # e.g. "v + 2", "v", "v - 1"
    buffer_slot: str    # e.g. "slot[(v + 2) % 2]"
    cycles: float
    detail: str


@dataclass
class MemoryPlan:
    """Output of a MemoryPlanner consumed by KernelScheduler and MLIR/wrapper codegen."""

    scratchpad_name: str
    scratchpad_capacity_bytes: int
    per_thread_scratchpad_bytes: int
    double_buffered: bool
    tile_vectors: int
    tile_elements: int
    scratchpad_used_bytes: int
    max_live_vectors: int
    num_vector_registers: int
    register_spills: int
    uses_matmul_unit: bool = False
    matmul_unit_name: str | None = None
    matmul_tile: tuple[int, int, int] | None = None
    matmul_accumulator_bytes: int = 0
    custom_unit_plans: tuple[CustomUnitPlan, ...] = ()
    custom_unit_total_cycles: float = 0.0
    is_multi_stage: bool = False
    stage_order: tuple[int, ...] = ()
    workspace_pools: tuple[WorkspacePoolPlan, ...] = ()
    tensor_to_pool: dict[str, int] = field(default_factory=dict)
    unpooled_workspace_count: int = 0
    pooled_workspace_count: int = 0
    scratchpad_pool_count: int = 0
    ddr_pool_count: int = 0
    ddr_bytes_avoided: int = 0
    planner_name: str = "GreedyPoolMemoryPlanner"
    notes: list[str] = field(default_factory=list)


@dataclass
class KernelSchedule:
    """Complete memory and compute schedule for a FusedGraphIR on an ArchSpec."""

    kernel_name: str
    arch_name: str
    dtype: str
    simd_lanes: int
    vector_bytes: int
    active_threads: int
    cores_per_thread: int
    num_cores: int
    # Memory plan
    scratchpad_name: str
    scratchpad_capacity_bytes: int
    double_buffered: bool
    tile_vectors: int
    tile_elements: int
    scratchpad_used_bytes: int
    max_live_vectors: int
    num_vector_registers: int
    register_spills: int
    # Pipelining & overlap plan
    prefetch_distance_vectors: int
    passes: int
    compute_cycles_per_vec: float
    dma_cycles_per_vec: float
    steady_state_cycles_per_vec: float
    overlap_ratio: float
    # End-to-end estimate at reference_elements
    reference_elements: int
    unfused_cycles: float
    fused_serial_cycles: float
    fused_overlapped_cycles: float
    speedup_vs_unfused: float
    speedup_vs_serial: float
    uses_matmul_unit: bool = False
    matmul_unit_name: str | None = None
    matmul_tile: tuple[int, int, int] | None = None
    matmul_accumulator_bytes: int = 0
    dispatch_mode: DispatchMode = "auto"
    custom_unit_plans: tuple[CustomUnitPlan, ...] = ()
    is_multi_stage: bool = False
    per_thread_scratchpad_bytes: int = 0
    stage_order: tuple[int, ...] = ()
    stage_plans: tuple[StageSchedulePlan, ...] = ()
    workspace_pools: tuple[WorkspacePoolPlan, ...] = ()
    tensor_to_pool: dict[str, int] = field(default_factory=dict)
    unpooled_workspace_count: int = 0
    pooled_workspace_count: int = 0
    scratchpad_pool_count: int = 0
    ddr_pool_count: int = 0
    ddr_bytes_avoided: int = 0
    planner_name: str = "GreedyPoolMemoryPlanner"
    scheduler_name: str = "OverlapVectorScheduler"
    heuristics_name: str = "DefaultHardwareHeuristics"
    pipeline_steps: list[ScheduleStep] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def render_report(self) -> str:
        """Render a human-readable Markdown/ASCII scheduling report."""
        lines = [
            f"=== Schedule Report: {self.kernel_name} @ {self.arch_name} ===",
            f"Plugins          : heuristics={self.heuristics_name}, memory={self.planner_name}, scheduler={self.scheduler_name}",
            f"Compute Topology : {self.num_cores} cores, {self.cores_per_thread} core(s)/thread -> {self.active_threads} worker thread(s)",
            f"SIMD Granularity : 1 vector = {self.simd_lanes} x {self.dtype} ({self.vector_bytes} bytes/vec)",
            f"Register Plan    : {self.max_live_vectors}/{self.num_vector_registers} vector regs live (spills={self.register_spills})",
            f"Scratchpad Plan  : {self.scratchpad_name} ({self.scratchpad_used_bytes}/{self.scratchpad_capacity_bytes} B, "
            f"double_buffer={self.double_buffered}, tile={self.tile_vectors} vecs = {self.tile_elements} elems)",
        ]
        if self.matmul_tile is not None:
            tm, tn, tk = self.matmul_tile
            if self.uses_matmul_unit:
                lines.append(
                    f"Matmul Unit      : {self.matmul_unit_name} (tile={tm}x{tn}x{tk}, accum={self.matmul_accumulator_bytes} B)"
                )
            else:
                lines.append(
                    f"Matmul Mode      : nominal_simd (tile={tm}x{tn}x{tk}, accum={self.matmul_accumulator_bytes} B)"
                )
        for cu in self.custom_unit_plans:
            lines.append(
                f"Custom Unit      : {cu.name} -> call @{cu.interface_symbol} "
                f"(mem={cu.aligned_bytes} B @ offset {cu.scratchpad_offset_bytes} B "
                f"[raw={cu.memory_bytes} B, align={cu.alignment_bytes} B, gran={cu.granularity_elements} elems], "
                f"compute_size={cu.compute_size_cycles:.2f} cyc [{cu.compute_size_expr}])"
            )
        if self.is_multi_stage:
            lines.append(
                f"Workspace Plan   : {self.unpooled_workspace_count} intermediate tensor(s) -> "
                f"{self.pooled_workspace_count} reused pool(s) "
                f"({self.scratchpad_pool_count} on-chip {self.scratchpad_name}, {self.ddr_pool_count} DDR; "
                f"~{self.ddr_bytes_avoided / 1024.0:.1f} KB DDR traffic avoided)"
            )
            for wp in self.workspace_pools:
                shapes = ", ".join("x".join(s) for s in wp.shape_dims)
                ph_tag = f", per_head={wp.head_axis}" if wp.per_head else ""
                lines.append(f"  pool_{wp.pool_id} [{wp.tier}{ph_tag}] ({shapes}): {', '.join(wp.assigned_tensors)}")
            lines.append("Fused Stages (consumer-first order):")
            for sp in self.stage_plans:
                tile_s = f" tile={sp.matmul_tile}" if sp.matmul_tile else ""
                lines.append(
                    f"  [stage {sp.stage_id:2d}] {sp.kind:16s} engine={sp.engine:18s} "
                    f"shape={'x'.join(sp.dims)}{tile_s} -> {', '.join(sp.outputs)}"
                )
        lines.extend([
            f"DMA/Compute Pipe : {self.passes} pass(es), prefetch_distance={self.prefetch_distance_vectors} vec(s)",
            f"Per-Vector Cost  : compute={self.compute_cycles_per_vec:.2f} cyc, dma={self.dma_cycles_per_vec:.2f} cyc, "
            f"overlapped={self.steady_state_cycles_per_vec:.2f} cyc (overlap={self.overlap_ratio * 100:.1f}%)",
            f"Est. End-to-End  : N={self.reference_elements} -> unfused={self.unfused_cycles:.0f} cyc | "
            f"fused_serial={self.fused_serial_cycles:.0f} cyc | fused_overlapped={self.fused_overlapped_cycles:.0f} cyc",
            f"Estimated Speedup: {self.speedup_vs_unfused:.2f}x vs unfused, {self.speedup_vs_serial:.2f}x vs non-overlapped",
            "",
            "DMA/Compute Overlap Pipeline (steady-state):",
        ])
        for st in self.pipeline_steps:
            lines.append(f"  [{st.stage:12s}] {st.kind:11s} vec({st.vector_expr:5s}) {st.buffer_slot:16s} ~{st.cycles:5.1f} cyc | {st.detail}")
        if self.notes:
            lines.append("")
            lines.append("Notes:")
            for n in self.notes:
                lines.append(f"  - {n}")
        return "\n".join(lines)


class HardwareHeuristics(ABC):
    """Pluggable hardware-specific heuristics interface for memory planning & scheduling."""

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def should_double_buffer(self, ir: FusedGraphIR, arch: ArchSpec) -> bool: ...

    @abstractmethod
    def scratchpad_budget_bytes(self, arch: ArchSpec, active_threads: int) -> int: ...

    @abstractmethod
    def choose_tile_vectors(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        elem_bytes: int,
        buffers: int,
        per_thread_scratch_cap: int,
        active_custom_units: Sequence[CustomComputeUnitInterface],
        reference_elements: int,
    ) -> int: ...

    @abstractmethod
    def choose_matmul_tile(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        mode: DispatchMode,
        elem_bytes: int,
        buffers: int,
        per_thread_scratch_cap: int,
    ) -> tuple[bool, str | None, tuple[int, int, int] | None, int]: ...

    @abstractmethod
    def estimate_op_latency(self, op: IROp, arch: ArchSpec) -> float: ...

    @abstractmethod
    def estimate_compute_cycles_per_vec(
        self,
        ir: FusedGraphIR,
        simd_ops: list[IROp],
        arch: ArchSpec,
        memory_plan: MemoryPlan,
    ) -> float: ...

    @abstractmethod
    def estimate_dma_cycles_per_vec(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        memory_plan: MemoryPlan,
        passes: int,
    ) -> float: ...

    @abstractmethod
    def choose_prefetch_distance(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        memory_plan: MemoryPlan,
        compute_cyc_vec: float,
    ) -> int: ...

    def preferred_pool_strategy(self, ir: FusedGraphIR, arch: ArchSpec) -> str:
        """Return workspace pooling strategy name (`exact_shape_first`, `first_fit`, `no_reuse`)."""
        return "exact_shape_first"


class DefaultHardwareHeuristics(HardwareHeuristics):
    """Default hardware heuristics configurable directly via JSON `heuristics` or subclassing."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = dict(config or {})

    def should_double_buffer(self, ir: FusedGraphIR, arch: ArchSpec) -> bool:
        if "double_buffer" in self.config:
            return bool(self.config["double_buffer"])
        return arch.scratchpad_level.double_buffer

    def preferred_pool_strategy(self, ir: FusedGraphIR, arch: ArchSpec) -> str:
        return str(self.config.get("pool_strategy", "exact_shape_first"))

    def scratchpad_budget_bytes(self, arch: ArchSpec, active_threads: int) -> int:
        scratch = arch.scratchpad_level
        if scratch.scope == "core":
            raw = scratch.capacity_bytes // max(1, arch.compute.cores_per_thread)
        elif scratch.scope == "cluster":
            raw = scratch.capacity_bytes // max(1, active_threads)
        else:
            raw = scratch.capacity_bytes
        frac = float(self.config.get("scratchpad_budget_fraction", 1.0))
        return max(1, int(raw * frac))

    def choose_tile_vectors(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        elem_bytes: int,
        buffers: int,
        per_thread_scratch_cap: int,
        active_custom_units: Sequence[CustomComputeUnitInterface],
        reference_elements: int,
    ) -> int:
        simd_lanes = arch.simd.lanes_for_dtype(ir.dtype)
        vector_bytes = arch.simd.vector_bytes
        stream_count = max(1, len(ir.inputs) + len(ir.outputs))
        bytes_per_vec_tile = buffers * stream_count * vector_bytes
        max_fit_vecs = max(1, per_thread_scratch_cap // max(1, bytes_per_vec_tile))
        max_tile_cfg = int(self.config.get("max_tile_vectors", 256))
        policy = str(self.config.get("tile_policy", "power_of_two"))

        if policy == "fixed" and "fixed_tile_vectors" in self.config:
            candidates = [min(max_fit_vecs, max(1, int(self.config["fixed_tile_vectors"])))]
        elif policy == "max_fit":
            candidates = [min(max_fit_vecs, max_tile_cfg)]
        else:
            candidates = [c for c in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1) if c <= max_tile_cfg]
            if not candidates:
                candidates = [1]

        for candidate in candidates:
            if candidate > max_fit_vecs:
                continue
            cand_elems = candidate * simd_lanes
            cand_ctx = ComputeUnitContext(
                dtype=ir.dtype,
                elem_bytes=elem_bytes,
                simd_lanes=simd_lanes,
                vector_bytes=vector_bytes,
                tile_vectors=candidate,
                tile_elements=cand_elems,
                n_elements=reference_elements,
                num_cores=arch.compute.num_cores,
                active_threads=arch.compute.active_threads,
            )
            cu_bytes = 0
            gran_ok = True
            for cu in active_custom_units:
                mreq = cu.memory_requirement(cand_ctx)
                cu_bytes += mreq.aligned_bytes
                if cand_elems % mreq.granularity_elements != 0 and mreq.granularity_elements > cand_elems:
                    gran_ok = False
            if gran_ok and (candidate * bytes_per_vec_tile + cu_bytes) <= per_thread_scratch_cap:
                return candidate
        return 1

    def choose_matmul_tile(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        mode: DispatchMode,
        elem_bytes: int,
        buffers: int,
        per_thread_scratch_cap: int,
    ) -> tuple[bool, str | None, tuple[int, int, int] | None, int]:
        if not ir.has_matmul:
            return False, None, None, 0

        simd_lanes = arch.simd.lanes_for_dtype(ir.dtype)
        num_matmuls = max(1, sum(1 for op in ir.ops if op.op == "matmul"))
        mm_cfg = None if mode == "simd" else arch.matmul_unit
        if mm_cfg is not None:
            if ir.dtype not in mm_cfg.supported_dtypes:
                if mode == "special_units":
                    raise ValueError(
                        f"Matmul unit {mm_cfg.name!r} on {arch.name!r} does not support dtype {ir.dtype!r} "
                        f"(supported: {mm_cfg.supported_dtypes})"
                    )
                mm_cfg = None
        elif mode == "special_units":
            raise ValueError(f"Kernel {ir.name!r} uses `matmul`, but target {arch.name!r} defines no `matmul_unit`")

        fixed_mm = self.config.get("fixed_matmul_tile")
        if fixed_mm is not None and len(fixed_mm) == 3:
            tm, tn, tk = int(fixed_mm[0]), int(fixed_mm[1]), int(fixed_mm[2])
            uses_unit = mm_cfg is not None
            unit_name = mm_cfg.name if mm_cfg is not None else "nominal_simd"
            return uses_unit, unit_name, (tm, tn, tk), num_matmuls * tm * tn * elem_bytes

        if mm_cfg is not None:
            uses_unit = True
            unit_name = mm_cfg.name
            tn = max(simd_lanes, (mm_cfg.tile_n // simd_lanes) * simd_lanes)
            tm = mm_cfg.tile_m
            tk = mm_cfg.tile_k
            while tm > 1 and (num_matmuls * tm * tn * elem_bytes) > mm_cfg.accumulator_bytes:
                tm = max(1, tm // 2)
            while tk > 1 and (buffers * (tm * tk + num_matmuls * tk * tn) * elem_bytes) > per_thread_scratch_cap:
                tk = max(1, tk // 2)
        else:
            uses_unit = False
            unit_name = "nominal_simd"
            tm, tn, tk = 8, simd_lanes * 2, 8

        return uses_unit, unit_name, (tm, tn, tk), num_matmuls * tm * tn * elem_bytes

    def estimate_op_latency(self, op: IROp, arch: ArchSpec) -> float:
        overrides = self.config.get("op_latencies", {})
        if op.op in overrides:
            return float(overrides[op.op])
        spec = PRIMITIVES.get(op.op)
        return float(spec.compute_cycles) if spec is not None else 1.0

    def estimate_compute_cycles_per_vec(
        self,
        ir: FusedGraphIR,
        simd_ops: list[IROp],
        arch: ArchSpec,
        memory_plan: MemoryPlan,
    ) -> float:
        alu_pipes = arch.simd.alu_pipes
        if not simd_ops:
            compute_cyc_vec = 1.0
        else:
            depth: dict[str, float] = {}
            total_work = 0.0
            for op in simd_ops:
                lat = self.estimate_op_latency(op, arch)
                total_work += lat
                arg_depths = [depth.get(a, 0.0) for a in op.args]
                depth[op.out] = (max(arg_depths) if arg_depths else 0.0) + lat
            critical_path = max(depth.values(), default=1.0)
            throughput_bound = total_work / max(1, alu_pipes)
            cp_weight = float(self.config.get("critical_path_weight", 0.5))
            compute_cyc_vec = max(critical_path * cp_weight + throughput_bound * (1.0 - cp_weight), throughput_bound)

        if memory_plan.custom_unit_total_cycles > 0.0:
            compute_cyc_vec += memory_plan.custom_unit_total_cycles / max(1, memory_plan.tile_vectors)

        if ir.has_matmul and memory_plan.matmul_tile is not None:
            simd_lanes = arch.simd.lanes_for_dtype(ir.dtype)
            num_matmuls = max(1, sum(1 for op in ir.ops if op.op == "matmul"))
            tm, tn, tk = memory_plan.matmul_tile
            vecs_in_tile = max(1.0, tm * (tn / simd_lanes))
            if memory_plan.uses_matmul_unit and arch.matmul_unit is not None:
                mm_cyc_per_ktile = num_matmuls * (tm * tn * tk) / max(1, arch.matmul_unit.macs_per_cycle)
            else:
                macs_per_cycle_simd = max(1, arch.simd.alu_pipes * simd_lanes)
                mm_cyc_per_ktile = num_matmuls * (tm * tn * tk) / macs_per_cycle_simd
            compute_cyc_vec += mm_cyc_per_ktile / vecs_in_tile

        return compute_cyc_vec

    def estimate_dma_cycles_per_vec(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        memory_plan: MemoryPlan,
        passes: int,
    ) -> float:
        dram = arch.dram_level
        scratch = arch.scratchpad_level
        vector_bytes = arch.simd.vector_bytes
        active_threads = arch.compute.active_threads
        dram_bytes_per_cycle_total = dram.bandwidth_gbps / max(0.1, arch.compute.clock_ghz)
        dram_bytes_per_cycle_thread = max(0.5, dram_bytes_per_cycle_total / active_threads)
        fused_dram_bytes_vec = (len(ir.inputs) * passes + len(ir.outputs)) * vector_bytes
        amortized_latency = (dram.latency_cycles / max(1, memory_plan.tile_vectors)) / max(1, scratch.dma_channels)
        return (fused_dram_bytes_vec / dram_bytes_per_cycle_thread) + amortized_latency

    def choose_prefetch_distance(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        memory_plan: MemoryPlan,
        compute_cyc_vec: float,
    ) -> int:
        if not memory_plan.double_buffered:
            return 0
        max_pf = int(self.config.get("max_prefetch_distance", 8))
        pf_divisor = float(self.config.get("prefetch_compute_divisor", 4.0))
        raw_dist = math.ceil(arch.dram_level.latency_cycles / max(1.0, compute_cyc_vec * pf_divisor))
        return max(1, min(max_pf, memory_plan.tile_vectors, raw_dist))


class MemoryPlanner(ABC):
    """Pluggable memory hierarchy and multi-stage workspace planner."""

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def plan_memory(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        heuristics: HardwareHeuristics,
        custom_units: Sequence[CustomComputeUnitInterface] = (),
        reference_elements: int = 16384,
        mode: DispatchMode = "auto",
    ) -> MemoryPlan: ...


def order_stages_consumer_first(ir: FusedGraphIR) -> tuple[int, ...]:
    """Order multi-stage DAG nodes consumer-first to maximize scratchpad reuse and shrink live spans."""
    num_stages = len(ir.stages)
    if num_stages <= 1:
        return tuple(range(num_stages))

    output_vals = set(ir.output_bindings.values())
    val_producer: dict[str, int] = {}
    stage_op_outs: dict[int, set[str]] = {}
    for st in ir.stages:
        outs = set(st.outputs)
        for op in st.ops:
            outs.add(op.out)
        stage_op_outs[st.stage_id] = outs
        for v in outs:
            val_producer.setdefault(v, st.stage_id)

    deps: dict[int, set[int]] = {st.stage_id: set() for st in ir.stages}
    users: dict[int, set[int]] = {st.stage_id: set() for st in ir.stages}
    interm_consumers: dict[str, set[int]] = {}

    for st in ir.stages:
        used_vals: set[str] = set(st.inputs)
        for op in st.ops:
            used_vals.update(op.args)
        for v in used_vals:
            if v in stage_op_outs[st.stage_id]:
                continue
            prod = val_producer.get(v)
            if prod is not None and prod != st.stage_id:
                deps[st.stage_id].add(prod)
                users[prod].add(st.stage_id)
                if v not in output_vals:
                    interm_consumers.setdefault(v, set()).add(st.stage_id)

    in_deg = {sid: len(d) for sid, d in deps.items()}
    ready: list[int] = [sid for sid, deg in in_deg.items() if deg == 0]
    order: list[int] = []
    live_interms: set[str] = set()
    remaining_consumers: dict[str, set[int]] = {v: set(cs) for v, cs in interm_consumers.items()}
    prev_sid: int | None = None

    while ready:
        prev_outs = stage_op_outs.get(prev_sid, set()) if prev_sid is not None else set()
        prev_head = ir.stages[prev_sid].head_axis if prev_sid is not None else None

        def _priority(sid: int) -> tuple[int, int, int, int, int]:
            st = ir.stages[sid]
            used_vals = set(st.inputs) | {a for op in st.ops for a in op.args}
            same_head = 1 if (prev_head is not None and st.head_axis == prev_head) else 0
            retire_cnt = sum(
                1 for v in used_vals
                if v in live_interms and sid in remaining_consumers.get(v, set()) and len(remaining_consumers[v]) == 1
            )
            cont_prev = 1 if (prev_sid is not None and bool(used_vals & prev_outs)) else 0
            new_interms = sum(1 for v in st.outputs if v not in output_vals and v in remaining_consumers)
            return (same_head, retire_cnt, cont_prev, -new_interms, -sid)

        chosen = max(ready, key=_priority)
        ready.remove(chosen)
        order.append(chosen)

        st_chosen = ir.stages[chosen]
        used_vals = set(st_chosen.inputs) | {a for op in st_chosen.ops for a in op.args}
        for v in used_vals:
            if v in remaining_consumers and chosen in remaining_consumers[v]:
                remaining_consumers[v].discard(chosen)
                if not remaining_consumers[v]:
                    live_interms.discard(v)
        for v in st_chosen.outputs:
            if v not in output_vals and remaining_consumers.get(v):
                live_interms.add(v)

        for nxt in users[chosen]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
        prev_sid = chosen

    if len(order) != num_stages:
        return tuple(st.stage_id for st in ir.stages)
    return tuple(order)


def _estimate_pool_bytes(
    ir: FusedGraphIR,
    shape_dims: tuple[tuple[str, ...], ...],
    elem_bytes: int,
    dim_hints: dict[str, int] | None = None,
    per_head: bool = False,
) -> int:
    """Estimate maximum byte footprint of a workspace pool using symbolic dim bounds."""
    hints: dict[str, int] = dict(dim_hints) if dim_hints else {}
    has_past_cache = "S" in ir.primary_dims
    defaults = {
        "M": 1 if has_past_cache else 64,
        "P": 64,
        "S": 128,
        "D": 128,
        "H": 1024,
        "F": 4096,
        "HQ": 1024,
        "HKV": 256,
        "NH": 16,
        "HKV_H": 4,
        "V": 8192,
    }

    def _resolve_d(d: str, depth: int = 0) -> int:
        if d in hints:
            return max(1, hints[d])
        if d in defaults:
            return defaults[d]
        if depth < 8 and d in ir.dim_aliases:
            return _resolve_d(ir.dim_aliases[d], depth + 1)
        if d.endswith("/2"):
            return max(1, _resolve_d(d[:-2], depth + 1) // 2)
        return 64

    max_elems = 0
    for sd in shape_dims:
        eff_sd = sd[1:] if (per_head and len(sd) >= 2) else sd
        elems = 1
        for d in eff_sd:
            elems *= _resolve_d(d)
        max_elems = max(max_elems, elems)
    return max(elem_bytes, max_elems * elem_bytes)


class GreedyPoolMemoryPlanner(MemoryPlanner):
    """Default memory planner with scratchpad tiling, consumer-first liveness reuse, and scratchpad promotion."""

    def __init__(self, pool_strategy: str | None = None, consumer_first: bool = True) -> None:
        self._pool_strategy_override = pool_strategy
        self._consumer_first = consumer_first

    def assign_workspace_pools(
        self,
        ir: FusedGraphIR,
        strategy: str,
        stage_order: tuple[int, ...] | None = None,
        per_thread_scratchpad_bytes: int = 0,
        elem_bytes: int = 4,
        dim_hints: dict[str, int] | None = None,
    ) -> tuple[tuple[WorkspacePoolPlan, ...], dict[str, int], int]:
        """Partition non-output cross-stage intermediates into reused workspace pools."""
        output_vals = set(ir.output_bindings.values())
        if stage_order is None:
            stage_order = (
                order_stages_consumer_first(ir) if self._consumer_first else tuple(st.stage_id for st in ir.stages)
            )
        ordered_stages = [ir.stages[sid] for sid in stage_order]

        first_pos: dict[str, int] = {}
        last_pos: dict[str, int] = {}
        for pos, st in enumerate(ordered_stages):
            for out_v in st.outputs:
                if out_v not in output_vals and out_v not in first_pos:
                    first_pos[out_v] = pos
            for in_v in st.inputs:
                if in_v in first_pos:
                    last_pos[in_v] = pos

        def _is_per_head(v: str) -> tuple[bool, str | None]:
            f_pos = first_pos[v]
            l_pos = last_pos.get(v, f_pos)
            v_dims = ir.values[v].dims
            if len(v_dims) < 2:
                return False, None
            prod_st = ordered_stages[f_pos]
            if prod_st.head_axis is None or prod_st.kind == "split_heads":
                return False, None
            h_ax = prod_st.head_axis
            if v_dims[0] != h_ax:
                return False, None
            for p in range(f_pos, l_pos + 1):
                st_p = ordered_stages[p]
                if st_p.head_axis != h_ax or st_p.kind == "split_heads":
                    return False, None
            return True, h_ax

        inter_vals = sorted(first_pos.keys(), key=lambda v: (first_pos[v], last_pos.get(v, first_pos[v])))
        unpooled_count = len(inter_vals)
        pools_meta: list[dict[str, Any]] = []
        tensor_to_pool: dict[str, int] = {}

        for v in inter_vals:
            f_pos = first_pos[v]
            l_pos = last_pos.get(v, f_pos)
            v_dims = ir.values[v].dims
            v_per_head, v_head_ax = _is_per_head(v)
            chosen_idx: int | None = None

            if strategy == "exact_shape_first":
                best_end = -1
                for pid, pm in enumerate(pools_meta):
                    if (
                        pm["end_pos"] < f_pos
                        and pm["per_head"] == v_per_head
                        and pm["head_axis"] == v_head_ax
                        and v_dims in pm["shapes"]
                        and pm["end_pos"] > best_end
                    ):
                        chosen_idx = pid
                        best_end = pm["end_pos"]
                if chosen_idx is None:
                    best_end = -1
                    for pid, pm in enumerate(pools_meta):
                        if (
                            pm["end_pos"] < f_pos
                            and pm["per_head"] == v_per_head
                            and pm["head_axis"] == v_head_ax
                            and pm["end_pos"] > best_end
                        ):
                            chosen_idx = pid
                            best_end = pm["end_pos"]
            elif strategy == "first_fit":
                for pid, pm in enumerate(pools_meta):
                    if pm["end_pos"] < f_pos and pm["per_head"] == v_per_head and pm["head_axis"] == v_head_ax:
                        chosen_idx = pid
                        break
            elif strategy == "no_reuse":
                chosen_idx = None
            else:
                raise ValueError(f"Unsupported workspace pool strategy {strategy!r}")

            if chosen_idx is None:
                chosen_idx = len(pools_meta)
                pools_meta.append({
                    "end_pos": l_pos,
                    "tensors": [v],
                    "shapes": [v_dims],
                    "per_head": v_per_head,
                    "head_axis": v_head_ax,
                })
            else:
                pools_meta[chosen_idx]["end_pos"] = l_pos
                pools_meta[chosen_idx]["tensors"].append(v)
                if v_dims not in pools_meta[chosen_idx]["shapes"]:
                    pools_meta[chosen_idx]["shapes"].append(v_dims)
            tensor_to_pool[v] = chosen_idx

        pool_bytes = [
            _estimate_pool_bytes(ir, tuple(pm["shapes"]), elem_bytes, dim_hints=dim_hints, per_head=pm["per_head"])
            for pm in pools_meta
        ]
        # Promote small/reused pools into on-chip scratchpad up to per_thread_scratchpad_bytes
        tiers: list[Literal["scratchpad", "ddr"]] = ["ddr"] * len(pools_meta)
        offsets = [0] * len(pools_meta)
        if per_thread_scratchpad_bytes > 0 and strategy != "no_reuse":
            sp_used = 0
            for pid in sorted(range(len(pools_meta)), key=lambda p: (pool_bytes[p], -len(pools_meta[p]["tensors"]))):
                aligned_offset = ((sp_used + 63) // 64) * 64
                if aligned_offset + pool_bytes[pid] <= per_thread_scratchpad_bytes:
                    tiers[pid] = "scratchpad"
                    offsets[pid] = aligned_offset
                    sp_used = aligned_offset + pool_bytes[pid]

        pools = tuple(
            WorkspacePoolPlan(
                pool_id=pid,
                assigned_tensors=tuple(pm["tensors"]),
                shape_dims=tuple(pm["shapes"]),
                tier=tiers[pid],
                estimated_bytes=pool_bytes[pid],
                scratchpad_offset_bytes=offsets[pid],
                per_head=pm["per_head"],
                head_axis=pm["head_axis"],
            )
            for pid, pm in enumerate(pools_meta)
        )
        return pools, tensor_to_pool, unpooled_count

    def plan_memory(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        heuristics: HardwareHeuristics,
        custom_units: Sequence[CustomComputeUnitInterface] = (),
        reference_elements: int = 16384,
        mode: DispatchMode = "auto",
    ) -> MemoryPlan:
        simd_lanes = arch.simd.lanes_for_dtype(ir.dtype)
        elem_bytes = get_dtype(ir.dtype).bytes
        vector_bytes = arch.simd.vector_bytes
        active_threads = arch.compute.active_threads
        scratch = arch.scratchpad_level

        unit_registry: dict[str, CustomComputeUnitInterface] = (
            {} if mode == "simd" else {u.name: u for u in arch.custom_compute_units}
        )
        if mode != "simd":
            for u in custom_units:
                unit_registry[u.name] = u

        active_custom_units: list[CustomComputeUnitInterface] = []
        for u_name in ir.custom_compute_units:
            if u_name not in unit_registry:
                raise ValueError(f"Custom compute unit {u_name!r} required by {ir.name!r} is not present on {arch.name!r}")
            unit = unit_registry[u_name]
            if not unit.supports_dtype(ir.dtype):
                raise ValueError(
                    f"Custom compute unit {unit.name!r} on {arch.name!r} does not support dtype {ir.dtype!r} "
                    f"(supported: {unit.supported_dtypes})"
                )
            active_custom_units.append(unit)

        double_buffered = heuristics.should_double_buffer(ir, arch)
        buffers = 2 if double_buffered else 1
        per_thread_scratch_cap = heuristics.scratchpad_budget_bytes(arch, active_threads)

        tile_vectors = heuristics.choose_tile_vectors(
            ir, arch, elem_bytes, buffers, per_thread_scratch_cap, active_custom_units, reference_elements
        )
        tile_elements = tile_vectors * simd_lanes
        stream_count = max(1, len(ir.inputs) + len(ir.outputs))
        scratchpad_used_bytes = tile_vectors * buffers * stream_count * vector_bytes

        cu_ctx = ComputeUnitContext(
            dtype=ir.dtype,
            elem_bytes=elem_bytes,
            simd_lanes=simd_lanes,
            vector_bytes=vector_bytes,
            tile_vectors=tile_vectors,
            tile_elements=tile_elements,
            n_elements=reference_elements,
            num_cores=arch.compute.num_cores,
            active_threads=active_threads,
        )
        custom_unit_plans: list[CustomUnitPlan] = []
        custom_unit_total_cycles = 0.0
        for cu in active_custom_units:
            mreq = cu.memory_requirement(cu_ctx)
            offset = ((scratchpad_used_bytes + mreq.alignment_bytes - 1) // mreq.alignment_bytes) * mreq.alignment_bytes
            total_with_unit = offset + mreq.aligned_bytes
            if total_with_unit > per_thread_scratch_cap:
                raise ValueError(
                    f"Custom compute unit {cu.name!r} requires {mreq.aligned_bytes} B (aligned to {mreq.alignment_bytes} B), "
                    f"exceeding {scratch.name} per-thread budget {per_thread_scratch_cap} B"
                )
            scratchpad_used_bytes = total_with_unit
            c_size = cu.compute_size(cu_ctx)
            custom_unit_total_cycles += c_size
            custom_unit_plans.append(
                CustomUnitPlan(
                    name=cu.name,
                    interface_symbol=cu.interface_symbol,
                    ops=cu.ops,
                    memory_bytes=mreq.bytes_required,
                    aligned_bytes=mreq.aligned_bytes,
                    alignment_bytes=mreq.alignment_bytes,
                    granularity_elements=mreq.granularity_elements,
                    scratchpad_offset_bytes=offset,
                    compute_size_cycles=c_size,
                    compute_size_expr=cu.compute_size_expr_desc or cu.__class__.__name__,
                )
            )
        scratchpad_used_bytes = min(per_thread_scratch_cap, scratchpad_used_bytes)

        uses_mm_unit, mm_unit_name, mm_tile, mm_accum_bytes = heuristics.choose_matmul_tile(
            ir, arch, mode, elem_bytes, buffers, per_thread_scratch_cap
        )
        if mm_tile is not None:
            tm, tn, tk = mm_tile
            num_matmuls = max(1, sum(1 for op in ir.ops if op.op == "matmul"))
            scratchpad_used_bytes = min(
                per_thread_scratch_cap,
                buffers * (tm * tk + num_matmuls * tk * tn) * elem_bytes + mm_accum_bytes,
            )

        register_spills = max(0, ir.max_live_vectors - arch.simd.num_vector_registers)
        is_multi_stage = (
            len(ir.stages) > 1
            or ir.batch_axis is not None
            or any(st.kind in ("slice_concat", "transpose", "split_heads", "merge_heads") for st in ir.stages)
        )
        stage_order: tuple[int, ...] = ()
        workspace_pools: tuple[WorkspacePoolPlan, ...] = ()
        tensor_to_pool: dict[str, int] = {}
        unpooled_count = 0
        scratchpad_pool_count = 0
        ddr_pool_count = 0
        ddr_bytes_avoided = 0
        if is_multi_stage:
            stage_order = (
                order_stages_consumer_first(ir)
                if self._consumer_first
                else tuple(st.stage_id for st in ir.stages)
            )
            strategy = self._pool_strategy_override or heuristics.preferred_pool_strategy(ir, arch)
            workspace_pools, tensor_to_pool, unpooled_count = self.assign_workspace_pools(
                ir,
                strategy,
                stage_order=stage_order,
                per_thread_scratchpad_bytes=per_thread_scratch_cap,
                elem_bytes=elem_bytes,
            )
            scratchpad_pool_count = sum(1 for wp in workspace_pools if wp.tier == "scratchpad")
            ddr_pool_count = len(workspace_pools) - scratchpad_pool_count
            # Compute DDR traffic avoided by keeping scratchpad-tier intermediates on-chip across stages
            consumer_counts: dict[str, int] = {}
            for st in ir.stages:
                for inp_v in st.inputs:
                    consumer_counts[inp_v] = consumer_counts.get(inp_v, 0) + 1
            for t_name, pid in tensor_to_pool.items():
                wp = workspace_pools[pid]
                if wp.tier == "scratchpad":
                    t_bytes = _estimate_pool_bytes(
                        ir, (ir.values[t_name].dims,), elem_bytes, per_head=wp.per_head
                    )
                    head_mult = 16 if (wp.per_head and ir.values[t_name].dims[0] == "NH") else (4 if wp.per_head else 1)
                    ddr_bytes_avoided += (1 + consumer_counts.get(t_name, 1)) * t_bytes * head_mult

        return MemoryPlan(
            scratchpad_name=scratch.name,
            scratchpad_capacity_bytes=scratch.capacity_bytes,
            per_thread_scratchpad_bytes=per_thread_scratch_cap,
            double_buffered=double_buffered,
            tile_vectors=tile_vectors,
            tile_elements=tile_elements,
            scratchpad_used_bytes=scratchpad_used_bytes,
            max_live_vectors=ir.max_live_vectors,
            num_vector_registers=arch.simd.num_vector_registers,
            register_spills=register_spills,
            uses_matmul_unit=uses_mm_unit,
            matmul_unit_name=mm_unit_name,
            matmul_tile=mm_tile,
            matmul_accumulator_bytes=mm_accum_bytes,
            custom_unit_plans=tuple(custom_unit_plans),
            custom_unit_total_cycles=custom_unit_total_cycles,
            is_multi_stage=is_multi_stage,
            stage_order=stage_order,
            workspace_pools=workspace_pools,
            tensor_to_pool=tensor_to_pool,
            unpooled_workspace_count=unpooled_count,
            pooled_workspace_count=len(workspace_pools),
            scratchpad_pool_count=scratchpad_pool_count,
            ddr_pool_count=ddr_pool_count,
            ddr_bytes_avoided=ddr_bytes_avoided,
            planner_name=self.name,
        )


class NoReuseMemoryPlanner(GreedyPoolMemoryPlanner):
    """Memory planner that assigns every cross-stage intermediate its own dedicated buffer (ablation baseline)."""

    def __init__(self) -> None:
        super().__init__(pool_strategy="no_reuse", consumer_first=False)


class KernelScheduler(ABC):
    """Pluggable compute/DMA overlap & multi-stage kernel scheduler."""

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def schedule_kernel(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        memory_plan: MemoryPlan,
        heuristics: HardwareHeuristics,
        reference_elements: int = 16384,
        mode: DispatchMode = "auto",
    ) -> KernelSchedule: ...


class OverlapVectorScheduler(KernelScheduler):
    """Default DMA/compute overlap and consumer-first stage scheduler."""

    def schedule_kernel(
        self,
        ir: FusedGraphIR,
        arch: ArchSpec,
        memory_plan: MemoryPlan,
        heuristics: HardwareHeuristics,
        reference_elements: int = 16384,
        mode: DispatchMode = "auto",
    ) -> KernelSchedule:
        simd_lanes = arch.simd.lanes_for_dtype(ir.dtype)
        vector_bytes = arch.simd.vector_bytes
        active_threads = arch.compute.active_threads
        scratch = arch.scratchpad_level
        dram = arch.dram_level
        num_inputs = len(ir.inputs)
        num_outputs = len(ir.outputs)

        passes = 2 if ir.has_reduction else 1
        simd_ops = [op for op in ir.ops if op.op != "matmul" and op.custom_unit is None]
        compute_cyc_vec = heuristics.estimate_compute_cycles_per_vec(ir, simd_ops, arch, memory_plan)
        dma_cyc_vec = heuristics.estimate_dma_cycles_per_vec(ir, arch, memory_plan, passes)
        prefetch_dist = heuristics.choose_prefetch_distance(ir, arch, memory_plan, compute_cyc_vec)

        if memory_plan.double_buffered:
            steady_cyc_vec = max(dma_cyc_vec, compute_cyc_vec)
            hidden = min(dma_cyc_vec, compute_cyc_vec)
            total_serial_vec = dma_cyc_vec + compute_cyc_vec
            overlap_ratio = hidden / total_serial_vec if total_serial_vec > 0 else 0.0
        else:
            steady_cyc_vec = dma_cyc_vec + compute_cyc_vec
            overlap_ratio = 0.0

        total_vectors = max(1, math.ceil(reference_elements / simd_lanes))
        vecs_per_thread = max(1.0, total_vectors / active_threads)

        dram_bw_total = dram.bandwidth_gbps / max(0.1, arch.compute.clock_ghz)
        dram_bw_thread = max(0.5, dram_bw_total / active_threads)
        amortized_lat = (dram.latency_cycles / max(1, memory_plan.tile_vectors)) / max(1, scratch.dma_channels)
        unfused_dram_bytes_vec = sum((len(op.args) + 1) * vector_bytes for op in ir.ops)
        unfused_dma_vec = (unfused_dram_bytes_vec / dram_bw_thread) + amortized_lat * len(ir.ops)
        unfused_cycles = vecs_per_thread * (unfused_dma_vec + compute_cyc_vec)

        fused_serial_cycles = vecs_per_thread * (dma_cyc_vec + compute_cyc_vec)
        prologue_epilogue = (prefetch_dist * dma_cyc_vec) if memory_plan.double_buffered else 0.0
        fused_overlapped_cycles = prologue_epilogue + vecs_per_thread * steady_cyc_vec

        speedup_vs_unfused = unfused_cycles / max(1.0, fused_overlapped_cycles)
        speedup_vs_serial = fused_serial_cycles / max(1.0, fused_overlapped_cycles)

        if ir.has_matmul and memory_plan.matmul_tile is not None:
            tm, tn, tk = memory_plan.matmul_tile
            engine_label = memory_plan.matmul_unit_name if memory_plan.uses_matmul_unit else "nominal_simd"
            step_kind = "matmul_unit" if memory_plan.uses_matmul_unit else "simd_matmul"
            ep_only_plan = MemoryPlan(**{**memory_plan.__dict__, "matmul_tile": None, "custom_unit_total_cycles": 0.0})
            ep_cost = heuristics.estimate_compute_cycles_per_vec(ir, simd_ops, arch, ep_only_plan) if simd_ops else 0.0
            pipeline_steps = [
                ScheduleStep(
                    stage="prologue",
                    kind="dma_load",
                    vector_expr="k=0",
                    buffer_slot="ab_buf[0]",
                    cycles=dma_cyc_vec,
                    detail=f"DMA load initial A({tm}x{tk}) & B({tk}x{tn}) tile into {scratch.name}",
                ),
                ScheduleStep(
                    stage="steady_state",
                    kind="dma_load",
                    vector_expr=f"k+{tk}",
                    buffer_slot="ab_buf[(kt+1)%2]",
                    cycles=dma_cyc_vec,
                    detail=f"Async DMA load next K-tile overlapped with {engine_label}",
                ),
                ScheduleStep(
                    stage="steady_state",
                    kind=step_kind,
                    vector_expr="k",
                    buffer_slot=f"accum({tm}x{tn})",
                    cycles=compute_cyc_vec,
                    detail=f"Execute {tm}x{tn}x{tk} tile on {engine_label} into accumulator",
                ),
                ScheduleStep(
                    stage="epilogue",
                    kind="compute_vec",
                    vector_expr="v",
                    buffer_slot=f"vreg[0..{max(0, ir.max_live_vectors - 1)}]",
                    cycles=ep_cost,
                    detail=f"Stream accum tile 1 vector<{simd_lanes}x{ir.dtype}> at a time through {len(simd_ops)} fused epilogue op(s)",
                ),
                ScheduleStep(
                    stage="epilogue",
                    kind="dma_store",
                    vector_expr="v",
                    buffer_slot="out_buf[v%2]",
                    cycles=dma_cyc_vec * (num_outputs / max(1, num_inputs + num_outputs)),
                    detail=f"Writeback fused output vector<{simd_lanes}x{ir.dtype}> to DRAM",
                ),
            ]
        else:
            ep_only_plan = MemoryPlan(**{**memory_plan.__dict__, "matmul_tile": None, "custom_unit_total_cycles": 0.0})
            simd_cost = heuristics.estimate_compute_cycles_per_vec(ir, simd_ops, arch, ep_only_plan) if simd_ops else 0.0
            pipeline_steps = []
            if prefetch_dist > 0:
                pipeline_steps.append(
                    ScheduleStep(
                        stage="prologue",
                        kind="dma_load",
                        vector_expr=f"0..{prefetch_dist - 1}",
                        buffer_slot="ping_buf[0]",
                        cycles=dma_cyc_vec * prefetch_dist,
                        detail=f"DMA start initial {prefetch_dist} SIMD vector(s) into {scratch.name}",
                    )
                )
            pipeline_steps.append(
                ScheduleStep(
                    stage="steady_state",
                    kind="dma_load",
                    vector_expr=f"v+{prefetch_dist}" if prefetch_dist > 0 else "v",
                    buffer_slot=f"in_buf[(v+{prefetch_dist})%2]" if prefetch_dist > 0 else "in_buf[0]",
                    cycles=dma_cyc_vec,
                    detail=(
                        f"Async memref.dma_start {num_inputs} input vector(s) overlapped with compute"
                        if prefetch_dist > 0
                        else f"Load {num_inputs} input vector(s)"
                    ),
                )
            )
            if simd_ops:
                pipeline_steps.append(
                    ScheduleStep(
                        stage="steady_state",
                        kind="compute_vec",
                        vector_expr="v",
                        buffer_slot=f"vreg[0..{max(0, ir.max_live_vectors - 1)}]",
                        cycles=simd_cost,
                        detail=f"Execute {len(simd_ops)} SIMD op(s) on 1 vector<{simd_lanes}x{ir.dtype}> in registers",
                    )
                )
            for cu_plan in memory_plan.custom_unit_plans:
                pipeline_steps.append(
                    ScheduleStep(
                        stage="steady_state",
                        kind="custom_unit",
                        vector_expr="v",
                        buffer_slot=f"cu@{cu_plan.scratchpad_offset_bytes}B",
                        cycles=cu_plan.compute_size_cycles / max(1, memory_plan.tile_vectors),
                        detail=f"Call @{cu_plan.interface_symbol} (gran={cu_plan.granularity_elements}, mem={cu_plan.aligned_bytes} B)",
                    )
                )
            pipeline_steps.append(
                ScheduleStep(
                    stage="steady_state",
                    kind="dma_store",
                    vector_expr="v-1" if prefetch_dist > 0 else "v",
                    buffer_slot="out_buf[(v-1)%2]" if prefetch_dist > 0 else "out_buf[0]",
                    cycles=dma_cyc_vec * (num_outputs / max(1, num_inputs + num_outputs)),
                    detail=f"Writeback {num_outputs} output vector(s) to DRAM",
                )
            )
            if prefetch_dist > 0:
                pipeline_steps.append(
                    ScheduleStep(
                        stage="epilogue",
                        kind="dma_store",
                        vector_expr="V-1",
                        buffer_slot="out_buf[(V-1)%2]",
                        cycles=dma_cyc_vec,
                        detail="Drain final buffered output vector(s) via memref.dma_wait",
                    )
                )

        notes: list[str] = list(memory_plan.notes)
        if memory_plan.register_spills > 0:
            notes.append(
                f"Warning: {ir.max_live_vectors} live vectors exceed {arch.simd.num_vector_registers} registers "
                f"({memory_plan.register_spills} spills)."
            )
        if memory_plan.uses_matmul_unit and memory_plan.matmul_tile is not None:
            notes.append(
                f"Matmul dispatched to dedicated unit `{memory_plan.matmul_unit_name}` (tile={memory_plan.matmul_tile}); "
                f"epilogue fused directly from accumulator without DRAM roundtrip."
            )
        elif ir.has_matmul and memory_plan.matmul_tile is not None:
            notes.append(
                f"Matmul compiled using nominal SIMD approach (tile={memory_plan.matmul_tile}) with fused vector epilogue."
            )
        for cu_plan in memory_plan.custom_unit_plans:
            notes.append(
                f"Custom compute unit `{cu_plan.name}` handles {cu_plan.ops}: reserved {cu_plan.aligned_bytes} B "
                f"(granularity={cu_plan.granularity_elements} elems, align={cu_plan.alignment_bytes} B), "
                f"compute_size={cu_plan.compute_size_cycles:.2f} cyc/tile."
            )
        if ir.has_reduction and ir.has_matmul:
            notes.append(
                "Fused matmul + reduction pipeline: row-level matmul into L1 row scratchpad followed by "
                "multi-pass 1-SIMD-vector reduction & elementwise fusion."
            )
        elif ir.has_reduction:
            notes.append("Kernel contains axis reduction: scheduled as multi-pass row-wise 1-vector-at-a-time pipeline.")
        if dma_cyc_vec > compute_cyc_vec:
            notes.append("Memory-bandwidth bound in steady state: compute is fully hidden behind DMA overlap.")
        else:
            notes.append("Compute bound in steady state: DMA transfers are fully hidden behind SIMD compute.")

        stage_plans: list[StageSchedulePlan] = []
        stage_order = memory_plan.stage_order or tuple(st.stage_id for st in ir.stages)
        if memory_plan.is_multi_stage:
            for sid in stage_order:
                st = ir.stages[sid]
                if st.kind in ("matmul", "matmul_reduction"):
                    st_engine = (
                        memory_plan.matmul_unit_name
                        if memory_plan.uses_matmul_unit and memory_plan.matmul_unit_name
                        else "nominal_simd"
                    )
                    st_tile = memory_plan.matmul_tile
                else:
                    st_engine = "SIMD"
                    st_tile = None
                stage_plans.append(
                    StageSchedulePlan(
                        stage_id=st.stage_id,
                        kind=st.kind,
                        engine=st_engine,
                        inputs=st.inputs,
                        outputs=st.outputs,
                        dims=st.dims,
                        matmul_tile=st_tile,
                    )
                )

        return KernelSchedule(
            kernel_name=ir.name,
            arch_name=arch.name,
            dtype=ir.dtype,
            simd_lanes=simd_lanes,
            vector_bytes=vector_bytes,
            active_threads=active_threads,
            cores_per_thread=arch.compute.cores_per_thread,
            num_cores=arch.compute.num_cores,
            scratchpad_name=memory_plan.scratchpad_name,
            scratchpad_capacity_bytes=memory_plan.scratchpad_capacity_bytes,
            double_buffered=memory_plan.double_buffered,
            tile_vectors=memory_plan.tile_vectors,
            tile_elements=memory_plan.tile_elements,
            scratchpad_used_bytes=memory_plan.scratchpad_used_bytes,
            max_live_vectors=memory_plan.max_live_vectors,
            num_vector_registers=memory_plan.num_vector_registers,
            register_spills=memory_plan.register_spills,
            prefetch_distance_vectors=prefetch_dist,
            passes=passes,
            compute_cycles_per_vec=compute_cyc_vec,
            dma_cycles_per_vec=dma_cyc_vec,
            steady_state_cycles_per_vec=steady_cyc_vec,
            overlap_ratio=overlap_ratio,
            reference_elements=reference_elements,
            unfused_cycles=unfused_cycles,
            fused_serial_cycles=fused_serial_cycles,
            fused_overlapped_cycles=fused_overlapped_cycles,
            speedup_vs_unfused=speedup_vs_unfused,
            speedup_vs_serial=speedup_vs_serial,
            uses_matmul_unit=memory_plan.uses_matmul_unit,
            matmul_unit_name=memory_plan.matmul_unit_name,
            matmul_tile=memory_plan.matmul_tile,
            matmul_accumulator_bytes=memory_plan.matmul_accumulator_bytes,
            dispatch_mode=mode,
            custom_unit_plans=memory_plan.custom_unit_plans,
            is_multi_stage=memory_plan.is_multi_stage,
            per_thread_scratchpad_bytes=memory_plan.per_thread_scratchpad_bytes,
            stage_order=stage_order,
            stage_plans=tuple(stage_plans),
            workspace_pools=memory_plan.workspace_pools,
            tensor_to_pool=memory_plan.tensor_to_pool,
            unpooled_workspace_count=memory_plan.unpooled_workspace_count,
            pooled_workspace_count=memory_plan.pooled_workspace_count,
            scratchpad_pool_count=memory_plan.scratchpad_pool_count,
            ddr_pool_count=memory_plan.ddr_pool_count,
            ddr_bytes_avoided=memory_plan.ddr_bytes_avoided,
            planner_name=memory_plan.planner_name,
            scheduler_name=self.name,
            heuristics_name=heuristics.name,
            pipeline_steps=pipeline_steps,
            notes=notes,
        )


def resolve_heuristics(
    arch: ArchSpec,
    heuristics: HardwareHeuristics | None = None,
) -> HardwareHeuristics:
    """Resolve explicit, factory-loaded, or JSON-configured HardwareHeuristics for `arch`."""
    if heuristics is not None:
        return heuristics
    cfg = arch.heuristics_config
    factory_spec = cfg.get("heuristics_factory")
    if isinstance(factory_spec, str) and ":" in factory_spec:
        mod_name, sym_name = factory_spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        factory = getattr(mod, sym_name)
        inst = factory(cfg) if callable(factory) else factory
        if not isinstance(inst, HardwareHeuristics):
            raise TypeError(f"heuristics_factory {factory_spec!r} must return a HardwareHeuristics instance")
        return inst
    return DefaultHardwareHeuristics(cfg)
