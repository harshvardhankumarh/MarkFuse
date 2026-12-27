"""Memory hierarchy planner and 1-SIMD-vector DMA/compute overlap scheduler."""

from __future__ import annotations

from typing import Sequence

from .arch import ArchSpec
from .compute_units import CustomComputeUnitInterface
from .ir import FusedGraphIR
from .planners import (
    CustomUnitPlan,
    DefaultHardwareHeuristics,
    DispatchMode,
    GreedyPoolMemoryPlanner,
    HardwareHeuristics,
    KernelSchedule,
    KernelScheduler,
    MemoryPlan,
    MemoryPlanner,
    NoReuseMemoryPlanner,
    OverlapVectorScheduler,
    ScheduleStep,
    StageSchedulePlan,
    WorkspacePoolPlan,
    resolve_heuristics,
)

__all__ = [
    "CustomUnitPlan",
    "DefaultHardwareHeuristics",
    "DispatchMode",
    "GreedyPoolMemoryPlanner",
    "HardwareHeuristics",
    "KernelSchedule",
    "KernelScheduler",
    "MemoryPlan",
    "MemoryPlanner",
    "NoReuseMemoryPlanner",
    "OverlapVectorScheduler",
    "ScheduleStep",
    "StageSchedulePlan",
    "WorkspacePoolPlan",
    "plan_schedule",
    "resolve_heuristics",
]


def plan_schedule(
    ir: FusedGraphIR,
    arch: ArchSpec,
    reference_elements: int = 16384,
    custom_units: Sequence[CustomComputeUnitInterface] = (),
    mode: DispatchMode = "auto",
    memory_planner: MemoryPlanner | None = None,
    scheduler: KernelScheduler | None = None,
    heuristics: HardwareHeuristics | None = None,
) -> KernelSchedule:
    """Plan scratchpad/workspace memory and schedule execution using pluggable plugins."""
    if mode not in ("auto", "simd", "special_units"):
        raise ValueError(f"Unsupported dispatch mode {mode!r}; expected 'auto', 'simd', or 'special_units'")

    resolved_heuristics = resolve_heuristics(arch, heuristics)
    resolved_planner = memory_planner or GreedyPoolMemoryPlanner()
    resolved_scheduler = scheduler or OverlapVectorScheduler()

    memory_plan = resolved_planner.plan_memory(
        ir,
        arch,
        resolved_heuristics,
        custom_units=custom_units,
        reference_elements=reference_elements,
        mode=mode,
    )
    return resolved_scheduler.schedule_kernel(
        ir,
        arch,
        memory_plan,
        resolved_heuristics,
        reference_elements=reference_elements,
        mode=mode,
    )
