"""Tests for architecture-driven memory planning and 1-SIMD-vector DMA overlap scheduling."""

from pathlib import Path

from fused_kernel.arch import load_arch_spec
from fused_kernel.ir import build_fused_ir
from fused_kernel.md_parser import parse_markdown_file
from fused_kernel.scheduler import plan_schedule

ROOT = Path(__file__).resolve().parents[1]


def test_schedule_adapts_to_architecture_configs():
    mod = parse_markdown_file(ROOT / "kernels" / "fused_swiglu.md")
    ir = build_fused_ir(mod.kernels["fused_swiglu_residual"], mod.custom_ops)

    arch_m4 = load_arch_spec(ROOT / "configs" / "apple_m4_neon.json")
    arch_edge = load_arch_spec(ROOT / "configs" / "edge_npu_doublebuf.json")

    sched_m4 = plan_schedule(ir, arch_m4, reference_elements=65536)
    sched_edge = plan_schedule(ir, arch_edge, reference_elements=65536)

    # Apple M4: 128-bit NEON -> 4 x f32, 8 cores / 1 core per thread -> 8 threads
    assert sched_m4.simd_lanes == 4
    assert sched_m4.active_threads == 8
    assert sched_m4.double_buffered
    assert sched_m4.scratchpad_used_bytes <= sched_m4.scratchpad_capacity_bytes
    assert sched_m4.speedup_vs_unfused > 1.0
    assert sched_m4.speedup_vs_serial > 1.0
    assert sched_m4.overlap_ratio > 0.0

    # Edge NPU: 256-bit SIMD -> 8 x f32, 4 cores / 2 cores per thread -> 2 threads
    assert sched_edge.simd_lanes == 8
    assert sched_edge.active_threads == 2
    assert sched_edge.scratchpad_used_bytes <= sched_edge.scratchpad_capacity_bytes
    assert sched_edge.tile_vectors < sched_m4.tile_vectors  # tighter 16KB SRAM
    assert "=== Schedule Report:" in sched_m4.render_report()


def test_matmul_unit_schedule_and_dtype_check(tmp_path: Path):
    import pytest
    from fused_kernel.arch import ArchSpec

    mod = parse_markdown_file(ROOT / "kernels" / "fused_matmul_bias_silu.md")
    ir = build_fused_ir(mod.kernels["fused_matmul_bias_silu"], mod.custom_ops)

    arch_m4 = load_arch_spec(ROOT / "configs" / "apple_m4_neon.json")
    arch_edge = load_arch_spec(ROOT / "configs" / "edge_npu_doublebuf.json")

    s_m4 = plan_schedule(ir, arch_m4, reference_elements=4096)
    s_edge = plan_schedule(ir, arch_edge, reference_elements=4096)
    assert s_m4.uses_matmul_unit
    assert s_m4.matmul_unit_name == "amx_matrix_engine"
    assert s_m4.matmul_tile == (16, 16, 16)
    assert s_edge.matmul_unit_name == "systolic_matmul_8x8"
    assert s_edge.matmul_tile == (8, 8, 16)
    assert "Matmul Unit" in s_m4.render_report()

    # Arch without matmul_unit: special_units mode rejects, auto/simd fall back to nominal SIMD
    arch_no_mm = ArchSpec(
        name=arch_m4.name,
        target=arch_m4.target,
        simd=arch_m4.simd,
        compute=arch_m4.compute,
        memory_hierarchy=arch_m4.memory_hierarchy,
        matmul_unit=None,
    )
    with pytest.raises(ValueError, match="no `matmul_unit`"):
        plan_schedule(ir, arch_no_mm, mode="special_units")

    s_simd_fallback = plan_schedule(ir, arch_no_mm, mode="auto")
    assert not s_simd_fallback.uses_matmul_unit
    assert s_simd_fallback.matmul_unit_name == "nominal_simd"
    assert "Matmul Mode      : nominal_simd" in s_simd_fallback.render_report()

    # Unsupported matmul dtype (int64) raises in special_units mode, falls back in simd mode
    md64 = tmp_path / "mm64.md"
    md64.write_text(
        """
## Fused Kernel: mm_i64
- **Inputs**: `a: int64[M, K]`, `b: int64[K, N]`
- **Outputs**: `out: int64[M, N]`

```kernel
out = matmul(a, b)
```
""",
        encoding="utf-8",
    )
    ir64 = build_fused_ir(parse_markdown_file(md64).kernels["mm_i64"], {})
    with pytest.raises(ValueError, match="does not support dtype"):
        plan_schedule(ir64, arch_m4, mode="special_units")
    s64_simd = plan_schedule(ir64, arch_m4, mode="simd")
    assert not s64_simd.uses_matmul_unit
    assert s64_simd.matmul_unit_name == "nominal_simd"


def test_declarative_custom_compute_unit_memory_and_expr(tmp_path: Path):
    import pytest
    from fused_kernel.compute_units import DeclarativeComputeUnit, evaluate_compute_expr

    # Safe expression evaluator sanity check
    val = evaluate_compute_expr("ceil(tile_elements / 8) * 6 + align_up(100, 64)", {"tile_elements": 64})
    assert val == (8 * 6 + 128)

    # Kernel invoking `sfu_gelu` dispatches directly to `sfu_gelu_lut` from apple_m4_neon.json
    arch_m4 = load_arch_spec(ROOT / "configs" / "apple_m4_neon.json")
    md_cu = tmp_path / "sfu_gelu_kernel.md"
    md_cu.write_text(
        """
## Fused Kernel: fused_sfu_gelu_res
- **Inputs**: `x: f32[N]`, `bias: f32[N]`, `res: f32[N]`
- **Outputs**: `out: f32[N]`

```kernel
h = add(x, bias)
g = sfu_gelu(h)
out = add(g, res)
```
""",
        encoding="utf-8",
    )
    mod = parse_markdown_file(md_cu)
    ir = build_fused_ir(
        mod.kernels["fused_sfu_gelu_res"],
        mod.custom_ops,
        compute_units=arch_m4.custom_compute_units,
    )
    assert "sfu_gelu_lut" in ir.custom_compute_units
    # Compiler keeps sfu_gelu as an opaque custom-unit op instead of expanding internals
    cu_ops = [op for op in ir.ops if op.custom_unit == "sfu_gelu_lut"]
    assert len(cu_ops) == 1 and cu_ops[0].op == "sfu_gelu"

    sched = plan_schedule(ir, arch_m4, reference_elements=16384)
    assert len(sched.custom_unit_plans) == 1
    cu = sched.custom_unit_plans[0]
    assert cu.name == "sfu_gelu_lut"
    assert cu.interface_symbol == "sfu_gelu_lut_exec"
    assert cu.alignment_bytes == 64
    assert cu.granularity_elements == 8
    assert cu.aligned_bytes % 64 == 0
    assert cu.scratchpad_offset_bytes % 64 == 0
    assert cu.compute_size_cycles > 0.0
    assert "Custom Unit      : sfu_gelu_lut -> call @sfu_gelu_lut_exec" in sched.render_report()

    # Over-budget custom unit memory must raise ValueError
    huge_unit = DeclarativeComputeUnit(
        name="sfu_gelu_lut",
        ops=("sfu_gelu",),
        memory_bytes=10_000_000,
        memory_expr=None,
        alignment_bytes=128,
        granularity_elements=16,
        compute_size_expr="tile_vectors * 2",
    )
    with pytest.raises(ValueError, match="exceeding"):
        plan_schedule(ir, arch_m4, custom_units=[huge_unit])


def test_pluggable_memory_planner_scheduler_and_custom_hardware_heuristics(tmp_path: Path):
    import json
    from fused_kernel import (
        DefaultHardwareHeuristics,
        FusedKernelCompiler,
        GreedyPoolMemoryPlanner,
        KernelSchedule,
        KernelScheduler,
        MemoryPlan,
        MemoryPlanner,
        NoReuseMemoryPlanner,
    )

    arch_m4 = load_arch_spec(ROOT / "configs" / "apple_m4_neon.json")
    mod = parse_markdown_file(ROOT / "kernels" / "gemma4_single_kernel.md")
    ir = build_fused_ir(mod.kernels["gemma4_decoder_block"], mod.custom_ops)

    # 1) Compare built-in GreedyPoolMemoryPlanner vs NoReuseMemoryPlanner ablation
    sched_pooled = plan_schedule(ir, arch_m4)
    sched_unpooled = plan_schedule(ir, arch_m4, memory_planner=NoReuseMemoryPlanner())
    assert sched_pooled.pooled_workspace_count < sched_unpooled.pooled_workspace_count
    assert sched_unpooled.pooled_workspace_count == sched_unpooled.unpooled_workspace_count
    assert sched_unpooled.planner_name == "NoReuseMemoryPlanner"

    # 2) Custom HardwareHeuristics subclass driving custom tiling, prefetch, and op latencies
    class EdgeTightHeuristics(DefaultHardwareHeuristics):
        def choose_tile_vectors(self, ir, arch, elem_bytes, buffers, per_thread_scratch_cap, active_custom_units, reference_elements):
            return 8

        def choose_matmul_tile(self, ir, arch, mode, elem_bytes, buffers, per_thread_scratch_cap):
            return True, "custom_tensor_pipe", (4, 8, 4), 4 * 8 * elem_bytes

        def choose_prefetch_distance(self, ir, arch, memory_plan, compute_cyc_vec):
            return 3

    # 3) Custom MemoryPlanner & Custom KernelScheduler plugged into FusedKernelCompiler end-to-end
    class TightMemoryPlanner(GreedyPoolMemoryPlanner):
        def __init__(self):
            super().__init__(pool_strategy="first_fit")

    class ZeroOverheadScheduler(KernelScheduler):
        def schedule_kernel(self, ir, arch, memory_plan, heuristics, reference_elements=16384, mode="auto") -> KernelSchedule:
            from fused_kernel.scheduler import OverlapVectorScheduler
            base = OverlapVectorScheduler().schedule_kernel(
                ir, arch, memory_plan, heuristics, reference_elements=reference_elements, mode=mode
            )
            base.scheduler_name = self.name
            base.notes.append("Scheduled with custom ZeroOverheadScheduler")
            return base

    md_simple = tmp_path / "plug_test.md"
    md_simple.write_text(
        """
## Fused Kernel: vec_add_mul
- **Inputs**: `x: f32[N]`, `y: f32[N]`
- **Outputs**: `out: f32[N]`

```kernel
s = add(x, y)
out = mul(s, 2.0)
```
""",
        encoding="utf-8",
    )
    compiler = FusedKernelCompiler(
        arch_m4,
        memory_planner=TightMemoryPlanner(),
        scheduler=ZeroOverheadScheduler(),
        heuristics=EdgeTightHeuristics(),
    )
    ck = compiler.compile_markdown(md_simple, tmp_path / "out_plug")[0]
    assert ck.schedule.tile_vectors == 8
    assert ck.schedule.prefetch_distance_vectors == 3
    assert ck.schedule.planner_name == "TightMemoryPlanner"
    assert ck.schedule.scheduler_name == "ZeroOverheadScheduler"
    assert ck.schedule.heuristics_name == "EdgeTightHeuristics"
    assert "Scheduled with custom ZeroOverheadScheduler" in ck.schedule.render_report()

    # Check custom matmul heuristics propagate into schedule & report cleanly
    mm_sched = plan_schedule(ir, arch_m4, heuristics=EdgeTightHeuristics())
    assert mm_sched.matmul_unit_name == "custom_tensor_pipe"
    assert mm_sched.matmul_tile == (4, 8, 4)

    # 4) Declarative JSON `"heuristics"` block on custom hardware config
    custom_arch_json = tmp_path / "custom_hw.json"
    raw_m4 = json.loads((ROOT / "configs" / "apple_m4_neon.json").read_text(encoding="utf-8"))
    raw_m4["name"] = "custom_research_npu"
    raw_m4["heuristics"] = {
        "tile_policy": "fixed",
        "fixed_tile_vectors": 16,
        "fixed_matmul_tile": [4, 16, 4],
        "max_prefetch_distance": 2,
        "pool_strategy": "first_fit",
        "op_latencies": {"exp": 4.0},
    }
    custom_arch_json.write_text(json.dumps(raw_m4), encoding="utf-8")
    custom_arch = load_arch_spec(custom_arch_json)
    sched_json = plan_schedule(ir, custom_arch)
    assert sched_json.tile_vectors == 16
    assert sched_json.matmul_tile == (4, 16, 4)
    assert sched_json.prefetch_distance_vectors <= 2


def test_consumer_first_scheduling_and_scratchpad_ddr_avoidance():
    from fused_kernel.mlir_codegen import emit_mlir
    from fused_kernel.planners import GreedyPoolMemoryPlanner

    arch_m4 = load_arch_spec(ROOT / "configs" / "apple_m4_neon.json")
    mod = parse_markdown_file(ROOT / "kernels" / "gemma4_decode_kernel.md")
    ir_dec = build_fused_ir(mod.kernels["gemma4_decode_step"], mod.custom_ops)
    ir_pre = build_fused_ir(mod.kernels["gemma4_prefill_kv_block"], mod.custom_ops)

    sched_dec = plan_schedule(ir_dec, arch_m4, memory_planner=GreedyPoolMemoryPlanner(consumer_first=True))
    assert len(sched_dec.stage_order) == len(ir_dec.stages)
    assert sched_dec.scratchpad_pool_count > 0
    assert sched_dec.ddr_bytes_avoided > 0
    mlir_dec = emit_mlir(ir_dec, sched_dec)
    assert "Consumer-first stage schedule order" in mlir_dec
    assert "memref.alloca()" in mlir_dec
    assert "arith.select" in mlir_dec

    # Larger prefill activations exceed 64 KB L1 budget and remain in DDR pools cleanly
    sched_pre = plan_schedule(ir_pre, arch_m4, memory_planner=GreedyPoolMemoryPlanner(consumer_first=True))
    assert len(sched_pre.stage_order) == len(ir_pre.stages)
    assert sched_pre.ddr_pool_count >= 1




