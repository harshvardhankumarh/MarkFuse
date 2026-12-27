"""End-to-end FusedKernelCompiler orchestrator and CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from typing import Any

from .arch import ArchSpec, load_arch_spec
from .compute_units import CustomComputeUnitInterface
from .dtypes import get_dtype, normalize_dtype
from .ir import FusedGraphIR, build_fused_ir
from .llvm_backend import LLVMArtifacts, compile_mlir_to_llvm
from .md_parser import FusedKernelDef, ParamArg, ParsedModule, TensorArg, parse_markdown_file
from .mlir_codegen import emit_mlir
from .scheduler import (
    DispatchMode,
    HardwareHeuristics,
    KernelSchedule,
    KernelScheduler,
    MemoryPlanner,
    plan_schedule,
)
from .wrapper_gen import WrapperArtifacts, generate_wrappers_and_link


@dataclass
class CompiledKernel:
    """All artifacts and callable Python handle for a compiled fused kernel."""

    name: str
    ir: FusedGraphIR
    schedule: KernelSchedule
    mlir_source: str
    llvm: LLVMArtifacts
    wrappers: WrapperArtifacts
    schedule_report_path: Path

    def load_python_callable(self) -> Any:
        """Dynamically import and return the compiled Python kernel function."""
        spec = importlib.util.spec_from_file_location(
            f"fused_kernel_compiled_{self.name}", self.wrappers.python_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return getattr(mod, self.name)


class FusedKernelCompiler:
    """Compiles Markdown fused kernels to MLIR/LLVM/ASM and C++/Python wrappers."""

    def __init__(
        self,
        arch: ArchSpec,
        memory_planner: MemoryPlanner | None = None,
        scheduler: KernelScheduler | None = None,
        heuristics: HardwareHeuristics | None = None,
    ) -> None:
        self.arch = arch
        self._registered_units: list[CustomComputeUnitInterface] = []
        self._memory_planner = memory_planner
        self._scheduler = scheduler
        self._heuristics = heuristics

    def register_compute_unit(self, unit: CustomComputeUnitInterface) -> None:
        """Register a Python CustomComputeUnitInterface implementation for this compiler."""
        self._registered_units.append(unit)

    def set_memory_planner(self, planner: MemoryPlanner | None) -> None:
        """Set or replace the compiler's memory planner plugin."""
        self._memory_planner = planner

    def set_scheduler(self, scheduler: KernelScheduler | None) -> None:
        """Set or replace the compiler's kernel scheduler plugin."""
        self._scheduler = scheduler

    def set_hardware_heuristics(self, heuristics: HardwareHeuristics | None) -> None:
        """Set or replace custom hardware heuristics."""
        self._heuristics = heuristics

    @property
    def all_compute_units(self) -> tuple[CustomComputeUnitInterface, ...]:
        by_name: dict[str, CustomComputeUnitInterface] = {u.name: u for u in self.arch.custom_compute_units}
        for u in self._registered_units:
            by_name[u.name] = u
        return tuple(by_name.values())

    @classmethod
    def from_arch_file(
        cls,
        arch_path: str | Path,
        memory_planner: MemoryPlanner | None = None,
        scheduler: KernelScheduler | None = None,
        heuristics: HardwareHeuristics | None = None,
    ) -> "FusedKernelCompiler":
        return cls(
            load_arch_spec(arch_path),
            memory_planner=memory_planner,
            scheduler=scheduler,
            heuristics=heuristics,
        )

    def compile_markdown(
        self,
        md_path: str | Path,
        out_dir: str | Path,
        kernel_name: str | None = None,
        reference_elements: int = 16384,
        mode: DispatchMode | None = None,
        memory_planner: MemoryPlanner | None = None,
        scheduler: KernelScheduler | None = None,
        heuristics: HardwareHeuristics | None = None,
        dtype: str | None = None,
    ) -> list[CompiledKernel]:
        """Compile one or all Fused Kernels defined in a Markdown file."""
        parsed: ParsedModule = parse_markdown_file(md_path)
        if not parsed.kernels:
            raise ValueError(f"No `## Fused Kernel:` definitions found in {md_path}")

        targets = (
            [parsed.kernels[kernel_name]]
            if kernel_name is not None
            else list(parsed.kernels.values())
        )
        out_root = Path(out_dir)
        results: list[CompiledKernel] = []

        for kdef in targets:
            if dtype is not None:
                dt_norm = normalize_dtype(dtype)
                kdef = FusedKernelDef(
                    name=kdef.name,
                    inputs=tuple(TensorArg(a.name, dt_norm, a.dims) for a in kdef.inputs),
                    outputs=tuple(TensorArg(a.name, dt_norm, a.dims) for a in kdef.outputs),
                    params=tuple(
                        ParamArg(p.name, dt_norm if get_dtype(p.dtype).is_float else p.dtype, p.default)
                        for p in kdef.params
                    ),
                    body=kdef.body,
                    parallel_axes=kdef.parallel_axes,
                    vector_axis=kdef.vector_axis,
                    description=kdef.description,
                    source_file=kdef.source_file,
                    mode=kdef.mode,
                    batch_axes=kdef.batch_axes,
                )
            effective_mode: DispatchMode = mode or kdef.mode or "auto"  # type: ignore[assignment]
            k_out = out_root / kdef.name
            k_out.mkdir(parents=True, exist_ok=True)
            units = () if effective_mode == "simd" else self.all_compute_units
            ir = build_fused_ir(
                kdef,
                parsed.custom_ops,
                compute_units=units,
                use_custom_units=(effective_mode != "simd"),
            )
            schedule = plan_schedule(
                ir,
                self.arch,
                reference_elements=reference_elements,
                custom_units=units,
                mode=effective_mode,
                memory_planner=memory_planner or self._memory_planner,
                scheduler=scheduler or self._scheduler,
                heuristics=heuristics or self._heuristics,
            )
            report_path = k_out / f"{kdef.name}_schedule.txt"
            report_path.write_text(schedule.render_report() + "\n", encoding="utf-8")

            mlir_src = emit_mlir(ir, schedule, custom_units=units)
            llvm_arts = compile_mlir_to_llvm(mlir_src, kdef.name, k_out, self.arch)
            wrap_arts = generate_wrappers_and_link(
                ir, schedule, llvm_arts.obj_path, k_out, custom_units=units
            )
            results.append(
                CompiledKernel(
                    name=kdef.name,
                    ir=ir,
                    schedule=schedule,
                    mlir_source=mlir_src,
                    llvm=llvm_arts,
                    wrappers=wrap_arts,
                    schedule_report_path=report_path,
                )
            )
        return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile Markdown fused kernels via MLIR/LLVM")
    parser.add_argument("markdown", help="Path to Markdown kernel file")
    parser.add_argument("--arch", required=True, help="Path to target architecture JSON")
    parser.add_argument("--out", default="build", help="Output directory for generated artifacts")
    parser.add_argument("--kernel", default=None, help="Specific kernel name to compile")
    parser.add_argument("--ref-elements", type=int, default=16384, help="Reference N for schedule cost model")
    parser.add_argument(
        "--mode",
        choices=("auto", "simd", "special_units"),
        default="auto",
        help="Execution dispatch mode: auto (SIMD + special units), simd (nominal SIMD only), or special_units",
    )
    parser.add_argument(
        "--dtype",
        choices=("f16", "f32", "int8", "int32", "int64"),
        default=None,
        help="Optional dtype override for kernel arguments/outputs",
    )
    args = parser.parse_args(argv)

    compiler = FusedKernelCompiler.from_arch_file(args.arch)
    compiled = compiler.compile_markdown(
        args.markdown,
        args.out,
        kernel_name=args.kernel,
        reference_elements=args.ref_elements,
        mode=args.mode,
        dtype=args.dtype,
    )
    for ck in compiled:
        print(ck.schedule.render_report())
        print(f"\nGenerated artifacts in: {ck.wrappers.dylib_path.parent}")
        print(f"  MLIR  : {ck.llvm.mlir_path}")
        print(f"  ASM   : {ck.llvm.asm_path}")
        print(f"  C/C++ : {ck.wrappers.header_path}, {ck.wrappers.cpp_path}")
        print(f"  Dylib : {ck.wrappers.dylib_path}")
        print(f"  Python: {ck.wrappers.python_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
