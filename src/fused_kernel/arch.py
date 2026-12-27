"""Target architecture specification model and JSON loader."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from .compute_units import CustomComputeUnitInterface, parse_declarative_compute_unit
from .dtypes import get_dtype, normalize_dtype


@dataclass(frozen=True)
class TargetInfo:
    """LLVM/MLIR target triple and CPU tuning attributes."""

    triple: str
    cpu: str
    arch: str
    features: str = ""


@dataclass(frozen=True)
class SimdConfig:
    """SIMD vector engine parameters for the target core."""

    vector_bits: int
    num_vector_registers: int
    alu_pipes: int = 2
    fma_latency_cycles: int = 3

    @property
    def vector_bytes(self) -> int:
        return self.vector_bits // 8

    def lanes_for_dtype(self, dtype: str) -> int:
        """Return number of SIMD lanes for a supported dtype (f16, f32, int8, int32, int64)."""
        spec = get_dtype(dtype)
        if self.vector_bits % spec.bits != 0:
            raise ValueError(f"vector_bits={self.vector_bits} not divisible by {spec.name} ({spec.bits} bits)")
        return self.vector_bits // spec.bits


@dataclass(frozen=True)
class ComputeConfig:
    """Multi-core and threading topology."""

    num_cores: int
    cores_per_thread: int = 1
    clock_ghz: float = 3.0

    def __post_init__(self) -> None:
        if self.num_cores < 1:
            raise ValueError("num_cores must be >= 1")
        if self.cores_per_thread < 1:
            raise ValueError("cores_per_thread must be >= 1")

    @property
    def active_threads(self) -> int:
        """Number of concurrent worker threads dispatched by the kernel."""
        return max(1, self.num_cores // self.cores_per_thread)


@dataclass(frozen=True)
class MemoryLevel:
    """Single level in the target memory hierarchy."""

    name: str
    level: int
    scope: str
    capacity_bytes: int
    bandwidth_gbps: float
    latency_cycles: int
    alignment_bytes: int = 16
    double_buffer: bool = False
    dma_capable: bool = False
    dma_channels: int = 1


@dataclass(frozen=True)
class MatmulUnitConfig:
    """Dedicated hardware matrix-multiply unit parameters."""

    name: str
    tile_m: int
    tile_n: int
    tile_k: int
    macs_per_cycle: int
    accumulator_bytes: int
    supports_dma_overlap: bool = True
    supported_dtypes: tuple[str, ...] = ("f16", "f32", "int8", "int32")


@dataclass(frozen=True)
class ArchSpec:
    """Complete target architecture specification parsed from JSON."""

    name: str
    target: TargetInfo
    simd: SimdConfig
    compute: ComputeConfig
    memory_hierarchy: tuple[MemoryLevel, ...] = field(default_factory=tuple)
    matmul_unit: MatmulUnitConfig | None = None
    custom_compute_units: tuple[CustomComputeUnitInterface, ...] = field(default_factory=tuple)
    heuristics_config: dict[str, Any] = field(default_factory=dict)

    @property
    def scratchpad_level(self) -> MemoryLevel:
        """Return innermost DMA-capable scratchpad/L1 level."""
        dma_levels = [lvl for lvl in self.memory_hierarchy if lvl.dma_capable and lvl.level > 0]
        if not dma_levels:
            raise ValueError(f"Architecture {self.name!r} defines no DMA-capable scratchpad/cache level")
        return min(dma_levels, key=lambda l: l.level)

    @property
    def dram_level(self) -> MemoryLevel:
        """Return outermost system memory (DRAM/HBM) level."""
        if not self.memory_hierarchy:
            raise ValueError(f"Architecture {self.name!r} defines empty memory_hierarchy")
        return max(self.memory_hierarchy, key=lambda l: l.level)

    @property
    def reg_level(self) -> MemoryLevel | None:
        """Return register file level if defined."""
        regs = [lvl for lvl in self.memory_hierarchy if lvl.level == 0]
        return regs[0] if regs else None


def load_arch_spec(path: str | Path) -> ArchSpec:
    """Load and validate an ArchSpec from a JSON file."""
    p = Path(path)
    data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))

    t = data["target"]
    target = TargetInfo(
        triple=str(t["triple"]),
        cpu=str(t["cpu"]),
        arch=str(t["arch"]),
        features=str(t.get("features", "")),
    )

    s = data["simd"]
    simd = SimdConfig(
        vector_bits=int(s["vector_bits"]),
        num_vector_registers=int(s["num_vector_registers"]),
        alu_pipes=int(s.get("alu_pipes", 2)),
        fma_latency_cycles=int(s.get("fma_latency_cycles", 3)),
    )

    c = data["compute"]
    compute = ComputeConfig(
        num_cores=int(c["num_cores"]),
        cores_per_thread=int(c.get("cores_per_thread", 1)),
        clock_ghz=float(c.get("clock_ghz", 3.0)),
    )

    levels = tuple(
        sorted(
            (
                MemoryLevel(
                    name=str(m["name"]),
                    level=int(m["level"]),
                    scope=str(m.get("scope", "core")),
                    capacity_bytes=int(m["capacity_bytes"]),
                    bandwidth_gbps=float(m["bandwidth_gbps"]),
                    latency_cycles=int(m["latency_cycles"]),
                    alignment_bytes=int(m.get("alignment_bytes", 16)),
                    double_buffer=bool(m.get("double_buffer", False)),
                    dma_capable=bool(m.get("dma_capable", False)),
                    dma_channels=int(m.get("dma_channels", 1)),
                )
                for m in data["memory_hierarchy"]
            ),
            key=lambda m: m.level,
        )
    )

    mm_raw = data.get("matmul_unit")
    matmul_unit = None
    if mm_raw is not None:
        matmul_unit = MatmulUnitConfig(
            name=str(mm_raw["name"]),
            tile_m=int(mm_raw["tile_m"]),
            tile_n=int(mm_raw["tile_n"]),
            tile_k=int(mm_raw["tile_k"]),
            macs_per_cycle=int(mm_raw["macs_per_cycle"]),
            accumulator_bytes=int(mm_raw["accumulator_bytes"]),
            supports_dma_overlap=bool(mm_raw.get("supports_dma_overlap", True)),
            supported_dtypes=tuple(
                normalize_dtype(d) for d in mm_raw.get("supported_dtypes", ["f16", "f32", "int8", "int32"])
            ),
        )

    custom_units = tuple(
        parse_declarative_compute_unit(u) for u in data.get("custom_compute_units", [])
    )
    heuristics_cfg = dict(data.get("heuristics", {}))

    return ArchSpec(
        name=str(data.get("name", p.stem)),
        target=target,
        simd=simd,
        compute=compute,
        memory_hierarchy=levels,
        matmul_unit=matmul_unit,
        custom_compute_units=custom_units,
        heuristics_config=heuristics_cfg,
    )
