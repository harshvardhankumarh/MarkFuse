"""End-to-end tests: Markdown -> IR -> Schedule -> MLIR -> LLVM -> ARM64 NEON dylib -> NumPy & PyTorch execution."""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from fused_kernel.compiler import FusedKernelCompiler

ROOT = Path(__file__).resolve().parents[1]
ARCH_M4 = ROOT / "configs" / "apple_m4_neon.json"
KERNELS_DIR = ROOT / "kernels"


def test_e2e_fused_swiglu_residual(tmp_path: Path):
    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    compiled = compiler.compile_markdown(KERNELS_DIR / "fused_swiglu.md", tmp_path)
    assert len(compiled) == 1
    ck = compiled[0]

    # Verify MLIR, ASM (NEON instructions), C/C++ header & wrapper, and Python wrapper exist
    assert ck.llvm.mlir_path.exists()
    asm_text = ck.llvm.asm_path.read_text(encoding="utf-8")
    assert ".4s" in asm_text  # ARM64 NEON 4x32-bit vector instructions
    assert ck.wrappers.header_path.exists()
    assert ck.wrappers.cpp_path.exists()
    assert ck.wrappers.dylib_path.exists()

    fn = ck.load_python_callable()

    rng = np.random.default_rng(42)
    # Test odd non-multiple-of-4 size AND large multi-threaded size
    for n in (1027, 65541):
        gate = torch.from_numpy(rng.uniform(-3.0, 3.0, size=n).astype(np.float32))
        up = torch.from_numpy(rng.uniform(-2.0, 2.0, size=n).astype(np.float32))
        bias = torch.from_numpy(rng.uniform(-1.0, 1.0, size=n).astype(np.float32))
        residual = torch.from_numpy(rng.uniform(-1.0, 1.0, size=n).astype(np.float32))
        alpha = 0.75

        out = fn(gate, up, bias, residual, alpha=alpha)
        ref = F.silu(gate + bias) * up * alpha + residual
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

        # Also test NumPy inputs
        out_np = fn(gate.numpy(), up.numpy(), bias.numpy(), residual.numpy(), alpha=alpha)
        np.testing.assert_allclose(out_np, ref.numpy(), rtol=1e-5, atol=1e-5)


def test_e2e_fused_gelu_bias_residual(tmp_path: Path):
    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    ck = compiler.compile_markdown(KERNELS_DIR / "fused_gelu_bias.md", tmp_path)[0]
    fn = ck.load_python_callable()

    rng = np.random.default_rng(7)
    n = 16387
    x = torch.from_numpy(rng.uniform(-4.0, 4.0, size=n).astype(np.float32))
    bias = torch.from_numpy(rng.uniform(-0.5, 0.5, size=n).astype(np.float32))
    residual = torch.from_numpy(rng.uniform(-1.0, 1.0, size=n).astype(np.float32))

    out = fn(x, bias, residual)
    ref = F.gelu(x + bias, approximate="tanh") + residual
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_e2e_fused_rmsnorm(tmp_path: Path):
    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    ck = compiler.compile_markdown(KERNELS_DIR / "fused_rmsnorm.md", tmp_path)[0]
    fn = ck.load_python_callable()

    rng = np.random.default_rng(123)
    m, n = 33, 515  # odd rows & non-SIMD-multiple width
    x = torch.from_numpy(rng.normal(0.0, 1.5, size=(m, n)).astype(np.float32))
    weight = torch.from_numpy(rng.uniform(0.5, 1.5, size=n).astype(np.float32))
    eps = 1e-5

    out = fn(x, weight, eps=eps)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_e2e_fused_softmax(tmp_path: Path):
    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    ck = compiler.compile_markdown(KERNELS_DIR / "fused_softmax.md", tmp_path)[0]
    fn = ck.load_python_callable()

    rng = np.random.default_rng(99)
    m, n = 24, 307
    x = torch.from_numpy(rng.uniform(-10.0, 10.0, size=(m, n)).astype(np.float32))

    out = fn(x)
    ref = torch.softmax(x, dim=-1)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_e2e_alternate_arch_256bit_2threads(tmp_path: Path):
    compiler = FusedKernelCompiler.from_arch_file(ROOT / "configs" / "edge_npu_doublebuf.json")
    ck = compiler.compile_markdown(KERNELS_DIR / "fused_swiglu.md", tmp_path)[0]
    assert "vector<8xf32>" in ck.mlir_source
    assert ck.schedule.active_threads == 2
    fn = ck.load_python_callable()

    n = 8195
    x = torch.randn(n, dtype=torch.float32)
    u = torch.randn(n, dtype=torch.float32)
    b = torch.randn(n, dtype=torch.float32)
    r = torch.randn(n, dtype=torch.float32)
    out = fn(x, u, b, r, alpha=1.25)
    ref = F.silu(x + b) * u * 1.25 + r
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_e2e_all_supported_dtypes_f16_int8_int32_int64(tmp_path: Path):
    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)

    # 1) f16 (128-bit NEON -> vector<8xf16>)
    md_f16 = tmp_path / "k_f16.md"
    md_f16.write_text(
        f"""
- **Imports**: `{(KERNELS_DIR / "custom_ops.md").resolve()}`

## Fused Kernel: fused_silu_add_f16
- **Inputs**: `x: f16[N]`, `res: f16[N]`
- **Outputs**: `out: f16[N]`
- **Params**: `alpha: f16 = 1.0`

```kernel
s = silu(x)
out = fma(s, alpha, res)
```
""",
        encoding="utf-8",
    )
    ck_f16 = compiler.compile_markdown(md_f16, tmp_path / "f16")[0]
    assert "vector<8xf16>" in ck_f16.mlir_source
    fn_f16 = ck_f16.load_python_callable()
    x16 = torch.linspace(-3.0, 3.0, 523, dtype=torch.float16)
    r16 = torch.ones(523, dtype=torch.float16) * 0.5
    out16 = fn_f16(x16, r16, alpha=1.5)
    ref16 = (F.silu(x16.float()) * 1.5 + r16.float()).half()
    torch.testing.assert_close(out16, ref16, rtol=2e-2, atol=2e-2)

    # 2) int8 (128-bit NEON -> vector<16xi8>)
    md_i8 = tmp_path / "k_i8.md"
    md_i8.write_text(
        """
## Fused Kernel: fused_clamp_relu_i8
- **Inputs**: `x: int8[N]`, `bias: int8[N]`
- **Outputs**: `out: int8[N]`
- **Params**: `lo: int8 = -10`, `hi: int8 = 50`

```kernel
s = add(x, bias)
r = relu(s)
out = clamp(r, lo, hi)
```
""",
        encoding="utf-8",
    )
    ck_i8 = compiler.compile_markdown(md_i8, tmp_path / "i8")[0]
    assert "vector<16xi8>" in ck_i8.mlir_source
    fn_i8 = ck_i8.load_python_callable()
    xi8 = torch.tensor([((i * 7) % 80) - 40 for i in range(1031)], dtype=torch.int8)
    bi8 = torch.tensor([((i * 3) % 21) - 10 for i in range(1031)], dtype=torch.int8)
    out_i8 = fn_i8(xi8, bi8, lo=-10, hi=50)
    ref_i8 = torch.clamp(torch.clamp(xi8 + bi8, min=0), min=-10, max=50)
    assert torch.equal(out_i8, ref_i8)

    # 3) int32 (128-bit NEON -> vector<4xi32>) including row-wise reduction
    md_i32 = tmp_path / "k_i32.md"
    md_i32.write_text(
        """
## Fused Kernel: fused_row_shift_i32
- **Inputs**: `x: int32[M, N]`
- **Outputs**: `out: int32[M, N]`
- **Params**: `scale: int32 = 2`
- **Axes**: `M (parallel)`, `N (vectorizable)`

```kernel
mx = max_reduce(x, axis=N)
d = sub(x, mx)
out = mul_scalar(d, scale)
```
""",
        encoding="utf-8",
    )
    ck_i32 = compiler.compile_markdown(md_i32, tmp_path / "i32")[0]
    assert "vector<4xi32>" in ck_i32.mlir_source
    fn_i32 = ck_i32.load_python_callable()
    xi32 = torch.randint(-100, 100, (17, 133), dtype=torch.int32)
    out_i32 = fn_i32(xi32, scale=3)
    ref_i32 = (xi32 - xi32.max(dim=-1, keepdim=True).values) * 3
    assert torch.equal(out_i32, ref_i32)

    # 4) int64 (128-bit NEON -> vector<2xi64>)
    md_i64 = tmp_path / "k_i64.md"
    md_i64.write_text(
        """
## Fused Kernel: fused_fma_abs_i64
- **Inputs**: `a: int64[N]`, `b: int64[N]`, `c: int64[N]`
- **Outputs**: `out: int64[N]`

```kernel
out = abs(fma(a, b, c))
```
""",
        encoding="utf-8",
    )
    ck_i64 = compiler.compile_markdown(md_i64, tmp_path / "i64")[0]
    assert "vector<2xi64>" in ck_i64.mlir_source
    fn_i64 = ck_i64.load_python_callable()
    a64 = np.arange(-100, 415, dtype=np.int64)
    b64 = np.full(515, -3, dtype=np.int64)
    c64 = np.full(515, 17, dtype=np.int64)
    out_i64 = fn_i64(a64, b64, c64)
    ref_i64 = np.abs(a64 * b64 + c64)
    np.testing.assert_array_equal(out_i64, ref_i64)


def test_e2e_matmul_unit_f32_f16_int32(tmp_path: Path):
    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)

    # 1) f32 fused matmul + bias + silu on odd non-tile-multiple dims (M=37, K=53, N=45)
    ck = compiler.compile_markdown(KERNELS_DIR / "fused_matmul_bias_silu.md", tmp_path / "mm_f32")[0]
    assert ck.schedule.uses_matmul_unit
    assert ck.schedule.matmul_unit_name == "amx_matrix_engine"
    fn = ck.load_python_callable()

    rng = np.random.default_rng(2026)
    m, k, n = 37, 53, 45
    a = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32))
    b = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(k, n)).astype(np.float32))
    bias = torch.from_numpy(rng.uniform(-0.5, 0.5, size=(n,)).astype(np.float32))

    out = fn(a, b, bias)
    ref = F.silu((a @ b) + bias)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    # 2) f16 fused matmul + relu using systolic_matmul_8x8 on edge_npu_doublebuf
    md_f16 = tmp_path / "mm_f16.md"
    md_f16.write_text(
        """
## Fused Kernel: mm_relu_f16
- **Inputs**: `a: f16[M, K]`, `b: f16[K, N]`
- **Outputs**: `out: f16[M, N]`

```kernel
out = relu(matmul(a, b))
```
""",
        encoding="utf-8",
    )
    edge_compiler = FusedKernelCompiler.from_arch_file(ROOT / "configs" / "edge_npu_doublebuf.json")
    ck16 = edge_compiler.compile_markdown(md_f16, tmp_path / "mm_f16")[0]
    assert ck16.schedule.matmul_unit_name == "systolic_matmul_8x8"
    fn16 = ck16.load_python_callable()
    a16 = torch.from_numpy(rng.uniform(-0.5, 0.5, size=(19, 25)).astype(np.float16))
    b16 = torch.from_numpy(rng.uniform(-0.5, 0.5, size=(25, 21)).astype(np.float16))
    out16 = fn16(a16, b16)
    ref16 = torch.relu((a16.float() @ b16.float())).half()
    torch.testing.assert_close(out16, ref16, rtol=5e-2, atol=5e-2)

    # 3) int32 fused matmul + residual + clamp
    md_i32 = tmp_path / "mm_i32.md"
    md_i32.write_text(
        """
## Fused Kernel: mm_res_clamp_i32
- **Inputs**: `a: int32[M, K]`, `b: int32[K, N]`, `res: int32[M, N]`
- **Outputs**: `out: int32[M, N]`
- **Params**: `lo: int32 = -500`, `hi: int32 = 500`

```kernel
out = clamp(add(matmul(a, b), res), lo, hi)
```
""",
        encoding="utf-8",
    )
    ck32 = compiler.compile_markdown(md_i32, tmp_path / "mm_i32")[0]
    fn32 = ck32.load_python_callable()
    a32 = torch.randint(-10, 10, (23, 19), dtype=torch.int32)
    b32 = torch.randint(-10, 10, (19, 29), dtype=torch.int32)
    r32 = torch.randint(-50, 50, (23, 29), dtype=torch.int32)
    out32 = fn32(a32, b32, r32, lo=-500, hi=500)
    ref32 = torch.clamp((a32 @ b32) + r32, min=-500, max=500)
    assert torch.equal(out32, ref32)


def test_e2e_python_custom_compute_unit_interface(tmp_path: Path):
    from fused_kernel.compute_units import (
        ComputeUnitContext,
        CustomComputeUnitInterface,
        MemoryRequirement,
        evaluate_compute_expr,
    )

    class SquareScaleUnit(CustomComputeUnitInterface):
        name = "hw_sq_plus_one"
        ops = ("hw_sq_plus_one",)
        supported_dtypes = ("f32",)
        supports_dma_overlap = True
        compute_size_expr_desc = "ceil(tile_elements / 16) * 5 + 3"
        c_source = """
#include <arm_neon.h>
#include <cstdint>

extern "C" float32x4_t fk_unit_hw_sq_plus_one_vec(float32x4_t v, void* scratch, int64_t n) {
    (void)n;
    // Store & read via the aligned custom-unit scratchpad buffer
    vst1q_f32(static_cast<float*>(scratch), v);
    float32x4_t x = vld1q_f32(static_cast<float*>(scratch));
    float32x4_t one = vdupq_n_f32(1.0f);
    return vfmaq_f32(one, x, x);
}

extern "C" float fk_unit_hw_sq_plus_one_scalar(float v, void* scratch, int64_t n) {
    (void)n;
    static_cast<float*>(scratch)[0] = v;
    float x = static_cast<float*>(scratch)[0];
    return x * x + 1.0f;
}
"""

        def memory_requirement(self, ctx: ComputeUnitContext) -> MemoryRequirement:
            return MemoryRequirement(
                bytes_required=ctx.tile_elements * ctx.elem_bytes,
                alignment_bytes=64,
                granularity_elements=16,
            )

        def compute_size(self, ctx: ComputeUnitContext) -> float:
            return evaluate_compute_expr(self.compute_size_expr_desc, ctx.as_env())

    md = tmp_path / "custom_unit_kernel.md"
    md.write_text(
        """
## Fused Kernel: fused_hw_unit_kernel
- **Inputs**: `x: f32[N]`, `bias: f32[N]`
- **Outputs**: `out: f32[N]`

```kernel
h = add(x, bias)
out = hw_sq_plus_one(h)
```
""",
        encoding="utf-8",
    )

    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    compiler.register_compute_unit(SquareScaleUnit())
    ck = compiler.compile_markdown(md, tmp_path / "cu")[0]

    # Verify MLIR declares and calls the custom unit interface + allocates aligned scratchpad
    assert "func.func private @fk_unit_hw_sq_plus_one_vec" in ck.mlir_source
    assert "func.call @fk_unit_hw_sq_plus_one_vec" in ck.mlir_source
    assert "func.call @fk_unit_hw_sq_plus_one_scalar" in ck.mlir_source
    assert "alignment = 64 : i64" in ck.mlir_source

    assert len(ck.schedule.custom_unit_plans) == 1
    plan = ck.schedule.custom_unit_plans[0]
    assert plan.name == "hw_sq_plus_one"
    assert plan.interface_symbol == "fk_unit_hw_sq_plus_one"
    assert plan.alignment_bytes == 64
    assert plan.granularity_elements == 16
    assert plan.compute_size_cycles > 0.0

    fn = ck.load_python_callable()
    x = torch.randn(1029, dtype=torch.float32)
    b = torch.randn(1029, dtype=torch.float32)
    out = fn(x, b)
    ref = (x + b) ** 2 + 1.0
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    # Also verify declarative external custom unit (no c_source) compiles & links cleanly
    md_ext = tmp_path / "ext_unit.md"
    md_ext.write_text(
        """
## Fused Kernel: fused_ext_sfu_gelu
- **Inputs**: `x: f32[N]`
- **Outputs**: `out: f32[N]`

```kernel
out = sfu_gelu(x)
```
""",
        encoding="utf-8",
    )
    ck_ext = compiler.compile_markdown(md_ext, tmp_path / "ext")[0]
    assert "func.call @sfu_gelu_lut_exec_vec" in ck_ext.mlir_source
    assert ck_ext.wrappers.dylib_path.exists()


def test_e2e_both_nominal_simd_and_special_unit_interface_on_same_kernel(tmp_path: Path):
    from fused_kernel.compute_units import (
        ComputeUnitContext,
        CustomComputeUnitInterface,
        MemoryRequirement,
        evaluate_compute_expr,
    )

    class GeluSpecialUnit(CustomComputeUnitInterface):
        name = "gelu_sfu"
        ops = ("gelu_tanh",)
        supported_dtypes = ("f32",)
        supports_dma_overlap = True
        compute_size_expr_desc = "ceil(tile_elements / 8) * 3 + 2"
        c_source = """
#include <arm_neon.h>
#include <cmath>
#include <cstdint>

static inline float gelu_scalar_fn(float x) {
    float x3 = x * x * x;
    float inner = 0.79788456f * (x + 0.044715f * x3);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

extern "C" float32x4_t fk_unit_gelu_sfu_vec(float32x4_t v, void* scratch, int64_t n) {
    (void)n;
    float* buf = static_cast<float*>(scratch);
    vst1q_f32(buf, v);
    for (int i = 0; i < 4; ++i) {
        buf[i] = gelu_scalar_fn(buf[i]);
    }
    return vld1q_f32(buf);
}

extern "C" float fk_unit_gelu_sfu_scalar(float v, void* scratch, int64_t n) {
    (void)n;
    float* buf = static_cast<float*>(scratch);
    buf[0] = gelu_scalar_fn(v);
    return buf[0];
}
"""

        def memory_requirement(self, ctx: ComputeUnitContext) -> MemoryRequirement:
            return MemoryRequirement(
                bytes_required=max(64, ctx.vector_bytes * 4),
                alignment_bytes=64,
                granularity_elements=8,
            )

        def compute_size(self, ctx: ComputeUnitContext) -> float:
            return evaluate_compute_expr(self.compute_size_expr_desc, ctx.as_env())

    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    compiler.register_compute_unit(GeluSpecialUnit())

    # 1) Compile fused_gelu_bias.md in nominal SIMD mode (ignores special unit, expands gelu_tanh)
    ck_simd = compiler.compile_markdown(
        KERNELS_DIR / "fused_gelu_bias.md", tmp_path / "gelu_simd", mode="simd"
    )[0]
    assert "math.tanh" in ck_simd.mlir_source
    assert "func.call @fk_unit_gelu_sfu" not in ck_simd.mlir_source
    assert len(ck_simd.schedule.custom_unit_plans) == 0

    # 2) Compile the exact same Markdown kernel in auto/special_units mode (calls special unit interface)
    ck_unit = compiler.compile_markdown(
        KERNELS_DIR / "fused_gelu_bias.md", tmp_path / "gelu_unit", mode="auto"
    )[0]
    assert "math.tanh" not in ck_unit.mlir_source
    assert "func.call @fk_unit_gelu_sfu_vec" in ck_unit.mlir_source
    assert len(ck_unit.schedule.custom_unit_plans) == 1

    x = torch.randn(519, dtype=torch.float32)
    b = torch.randn(519, dtype=torch.float32)
    r = torch.randn(519, dtype=torch.float32)
    ref = F.gelu(x + b, approximate="tanh") + r

    out_simd = ck_simd.load_python_callable()(x, b, r)
    out_unit = ck_unit.load_python_callable()(x, b, r)
    torch.testing.assert_close(out_simd, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_unit, ref, rtol=1e-4, atol=1e-4)

    # 3) Compile fused_matmul_bias_silu.md in both nominal SIMD mode and matmul_unit mode
    ck_mm_simd = compiler.compile_markdown(
        KERNELS_DIR / "fused_matmul_bias_silu.md", tmp_path / "mm_simd", mode="simd"
    )[0]
    ck_mm_unit = compiler.compile_markdown(
        KERNELS_DIR / "fused_matmul_bias_silu.md", tmp_path / "mm_unit", mode="special_units"
    )[0]
    assert not ck_mm_simd.schedule.uses_matmul_unit
    assert ck_mm_simd.schedule.matmul_unit_name == "nominal_simd"
    assert ck_mm_unit.schedule.uses_matmul_unit
    assert ck_mm_unit.schedule.matmul_unit_name == "amx_matrix_engine"

    a = torch.randn(21, 17, dtype=torch.float32)
    w = torch.randn(17, 25, dtype=torch.float32)
    bias = torch.randn(25, dtype=torch.float32)
    ref_mm = F.silu((a @ w) + bias)
    torch.testing.assert_close(ck_mm_simd.load_python_callable()(a, w, bias), ref_mm, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ck_mm_unit.load_python_callable()(a, w, bias), ref_mm, rtol=1e-4, atol=1e-4)

    # 4) Default mode with NO mark on fused kernel or custom ops takes BOTH:
    #    `silu` runs on nominal SIMD, while `gelu_tanh` calls GeluSpecialUnit interface in the same kernel
    md_hybrid = tmp_path / "hybrid_unmarked.md"
    md_hybrid.write_text(
        f"""
- **Imports**: `{(KERNELS_DIR / "custom_ops.md").resolve()}`

## Fused Kernel: fused_hybrid_silu_gelu
- **Inputs**: `x: f32[N]`
- **Outputs**: `out: f32[N]`

```kernel
s = silu(x)
out = gelu_tanh(s)
```
""",
        encoding="utf-8",
    )
    ck_hybrid = compiler.compile_markdown(md_hybrid, tmp_path / "hybrid")[0]
    assert "math.exp" in ck_hybrid.mlir_source  # silu lowered via nominal SIMD
    assert "func.call @fk_unit_gelu_sfu_vec" in ck_hybrid.mlir_source  # gelu_tanh called via special unit
    hx = torch.randn(515, dtype=torch.float32)
    h_out = ck_hybrid.load_python_callable()(hx)
    h_ref = F.gelu(F.silu(hx), approximate="tanh")
    torch.testing.assert_close(h_out, h_ref, rtol=1e-4, atol=1e-4)


def test_e2e_gemma4_inference_kernels(tmp_path: Path):
    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    compiled = compiler.compile_markdown(KERNELS_DIR / "gemma4_kernels.md", tmp_path / "gemma4")
    fns = {ck.name: ck.load_python_callable() for ck in compiled}
    schedules = {ck.name: ck.schedule for ck in compiled}

    # Verify matmul kernels use dedicated matmul unit and GeGLU uses 2 matmuls
    assert schedules["gemma4_geglu_ffn"].uses_matmul_unit
    assert schedules["gemma4_attn_score_softcap"].uses_matmul_unit
    assert not schedules["gemma4_rope"].uses_matmul_unit
    assert not schedules["gemma4_softcap_softmax"].uses_matmul_unit

    rng = np.random.default_rng(4)
    # 1) Gemma 4 RMSNorm + Residual with (1 + weight)
    m, n = 19, 131
    x = torch.from_numpy(rng.normal(0.0, 1.0, (m, n)).astype(np.float32))
    w = torch.from_numpy(rng.uniform(-0.3, 0.3, (n,)).astype(np.float32))
    res = torch.from_numpy(rng.normal(0.0, 0.5, (m, n)).astype(np.float32))
    out_rms = fns["gemma4_rmsnorm_residual"](x, w, res, eps=1e-6)
    ref_rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + w) + res
    torch.testing.assert_close(out_rms, ref_rms, rtol=1e-5, atol=1e-5)

    # 2) Gemma 4 Dual-Output RoPE
    d2 = 35
    x0 = torch.from_numpy(rng.normal(0.0, 1.0, (m, d2)).astype(np.float32))
    x1 = torch.from_numpy(rng.normal(0.0, 1.0, (m, d2)).astype(np.float32))
    cos_t = torch.from_numpy(rng.uniform(-1.0, 1.0, (m, d2)).astype(np.float32))
    sin_t = torch.from_numpy(rng.uniform(-1.0, 1.0, (m, d2)).astype(np.float32))
    y0, y1 = fns["gemma4_rope"](x0, x1, cos_t, sin_t)
    torch.testing.assert_close(y0, x0 * cos_t - x1 * sin_t, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y1, x1 * cos_t + x0 * sin_t, rtol=1e-5, atol=1e-5)

    # 3) Gemma 4 Dual-Matmul Fused GeGLU FFN
    k, ffn_n = 37, 45
    fx = torch.from_numpy(rng.uniform(-0.5, 0.5, (m, k)).astype(np.float32))
    wg = torch.from_numpy(rng.uniform(-0.5, 0.5, (k, ffn_n)).astype(np.float32))
    wu = torch.from_numpy(rng.uniform(-0.5, 0.5, (k, ffn_n)).astype(np.float32))
    out_geglu = fns["gemma4_geglu_ffn"](fx, wg, wu)
    ref_geglu = F.gelu(fx @ wg, approximate="tanh") * (fx @ wu)
    torch.testing.assert_close(out_geglu, ref_geglu, rtol=1e-4, atol=1e-4)

    # 4) Gemma 4 Attn Score + Softcap
    s_len = 29
    q = torch.from_numpy(rng.uniform(-0.5, 0.5, (m, d2)).astype(np.float32))
    kt = torch.from_numpy(rng.uniform(-0.5, 0.5, (d2, s_len)).astype(np.float32))
    out_attn = fns["gemma4_attn_score_softcap"](q, kt, inv_sqrt_d=0.125, attn_cap=50.0)
    ref_attn = 50.0 * torch.tanh(((q @ kt) * 0.125) / 50.0)
    torch.testing.assert_close(out_attn, ref_attn, rtol=1e-5, atol=1e-5)

    # 5) Gemma 4 Logit Softcap + Softmax
    logits = torch.from_numpy(rng.uniform(-40.0, 40.0, (m, 113)).astype(np.float32))
    out_probs = fns["gemma4_softcap_softmax"](logits, cap=30.0)
    ref_probs = torch.softmax(30.0 * torch.tanh(logits / 30.0), dim=-1)
    torch.testing.assert_close(out_probs, ref_probs, rtol=1e-5, atol=1e-5)


def test_e2e_gemma4_deeply_fused_md_kernels(tmp_path: Path):
    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    compiled = compiler.compile_markdown(KERNELS_DIR / "gemma4_fused.md", tmp_path / "gemma4_fused")
    fns = {ck.name: ck.load_python_callable() for ck in compiled}
    schedules = {ck.name: ck.schedule for ck in compiled}

    assert schedules["gemma4_attn_score_softcap_softmax"].uses_matmul_unit
    assert schedules["gemma4_proj_postnorm_residual"].uses_matmul_unit
    assert schedules["gemma4_lmhead_softcap_softmax"].uses_matmul_unit

    rng = np.random.default_rng(2027)
    m, d2, s_len, k, n = 19, 17, 29, 25, 37

    # 1) Fused QK-Norm + RoPE (odd non-SIMD-multiple d2=17)
    x0 = torch.from_numpy(rng.normal(0.0, 1.0, (m, d2)).astype(np.float32))
    x1 = torch.from_numpy(rng.normal(0.0, 1.0, (m, d2)).astype(np.float32))
    w0 = torch.from_numpy(rng.uniform(-0.3, 0.3, (d2,)).astype(np.float32))
    w1 = torch.from_numpy(rng.uniform(-0.3, 0.3, (d2,)).astype(np.float32))
    cos_t = torch.from_numpy(rng.uniform(-1.0, 1.0, (m, d2)).astype(np.float32))
    sin_t = torch.from_numpy(rng.uniform(-1.0, 1.0, (m, d2)).astype(np.float32))
    y0, y1 = fns["gemma4_qk_norm_rope"](x0, x1, w0, w1, cos_t, sin_t, eps=1e-6, head_dim=float(2 * d2))

    x_cat = torch.cat([x0, x1], dim=-1)
    w_cat = torch.cat([w0, w1], dim=-1)
    normed = x_cat * torch.rsqrt(x_cat.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + w_cat)
    n0, n1 = normed[:, :d2], normed[:, d2:]
    torch.testing.assert_close(y0, n0 * cos_t - n1 * sin_t, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y1, n1 * cos_t + n0 * sin_t, rtol=1e-5, atol=1e-5)

    # 2) Fused Attention Score (matmul unit) + Scale + Softcap + Softmax (SIMD)
    q = torch.from_numpy(rng.uniform(-0.5, 0.5, (m, d2)).astype(np.float32))
    kt = torch.from_numpy(rng.uniform(-0.5, 0.5, (d2, s_len)).astype(np.float32))
    probs = fns["gemma4_attn_score_softcap_softmax"](q, kt, inv_sqrt_d=0.125, attn_cap=50.0)
    ref_probs = torch.softmax(50.0 * torch.tanh(((q @ kt) * 0.125) / 50.0), dim=-1)
    torch.testing.assert_close(probs, ref_probs, rtol=1e-5, atol=1e-5)

    # 3) Fused Proj (matmul unit) + Post-Norm RMSNorm + Residual (SIMD)
    px = torch.from_numpy(rng.uniform(-0.5, 0.5, (m, k)).astype(np.float32))
    pw = torch.from_numpy(rng.uniform(-0.5, 0.5, (k, n)).astype(np.float32))
    nw = torch.from_numpy(rng.uniform(-0.3, 0.3, (n,)).astype(np.float32))
    res = torch.from_numpy(rng.normal(0.0, 0.5, (m, n)).astype(np.float32))
    out_post = fns["gemma4_proj_postnorm_residual"](px, pw, nw, res, eps=1e-6)
    proj = px @ pw
    ref_post = proj * torch.rsqrt(proj.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + nw) + res
    torch.testing.assert_close(out_post, ref_post, rtol=1e-5, atol=1e-5)


def test_e2e_single_fused_gemma4_decoder_block(tmp_path: Path):
    import math

    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    compiled = compiler.compile_markdown(KERNELS_DIR / "gemma4_single_kernel.md", tmp_path / "single")
    assert len(compiled) == 1
    ck = compiled[0]

    # Verify multi-stage workspace pooling & single-kernel output
    assert ck.schedule.is_multi_stage
    assert ck.schedule.pooled_workspace_count < ck.schedule.unpooled_workspace_count
    assert ck.wrappers.dylib_path.exists()
    assert ck.llvm.mlir_path.exists()
    assert ck.llvm.asm_path.exists()
    mlir_text = ck.llvm.mlir_path.read_text(encoding="utf-8")
    assert "memref.dma_start" in mlir_text
    assert "memref.dma_wait" in mlir_text
    assert "@_fk_sync_barrier" in mlir_text
    assert ck.llvm.cpu_mlir_path is not None and ck.llvm.cpu_mlir_path.exists()

    fn = ck.load_python_callable()
    rng = np.random.default_rng(77)
    m, h, d, f = 17, 35, 22, 43  # odd dims across every tensor shape (M=17, H=35, D=22, D2=11, F=43)
    d2 = d // 2
    eps = 1e-6
    inv_sqrt_d = 1.0 / math.sqrt(d)
    attn_cap = 50.0

    def t(shape, scale=0.2):
        return torch.from_numpy(rng.normal(0.0, scale, shape).astype(np.float32))

    x = t((m, h), 0.3)
    in_norm_w = t((h,), 0.1)
    wq, wk, wv = t((h, d), 0.15), t((h, d), 0.15), t((h, d), 0.15)
    q_norm_w, k_norm_w = t((d,), 0.1), t((d,), 0.1)
    cos_t, sin_t = t((m, d2), 0.7), t((m, d2), 0.7)
    wo = t((d, h), 0.15)
    post_attn_norm_w = t((h,), 0.1)
    pre_ffn_norm_w = t((h,), 0.1)
    w_gate, w_up, w_down = t((h, f), 0.15), t((h, f), 0.15), t((f, h), 0.15)
    post_ffn_norm_w = t((h,), 0.1)

    out = fn(
        x, in_norm_w, wq, wk, wv, q_norm_w, k_norm_w, cos_t, sin_t,
        wo, post_attn_norm_w, pre_ffn_norm_w, w_gate, w_up, w_down, post_ffn_norm_w,
        eps=eps, inv_sqrt_d=inv_sqrt_d, attn_cap=attn_cap,
    )

    def ref_rms(val, w):
        return val * torch.rsqrt(val.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w)

    def ref_rope(val):
        v0, v1 = val[:, :d2], val[:, d2:]
        return torch.cat([v0 * cos_t - v1 * sin_t, v1 * cos_t + v0 * sin_t], dim=-1)

    rx = ref_rms(x, in_norm_w)
    rq = ref_rope(ref_rms(rx @ wq, q_norm_w))
    rk = ref_rope(ref_rms(rx @ wk, k_norm_w))
    rv = rx @ wv
    r_probs = torch.softmax(attn_cap * torch.tanh(((rq @ rk.t()) * inv_sqrt_d) / attn_cap), dim=-1)
    r_mid = ref_rms((r_probs @ rv) @ wo, post_attn_norm_w) + x
    r_ffn_in = ref_rms(r_mid, pre_ffn_norm_w)
    r_geglu = F.gelu(r_ffn_in @ w_gate, approximate="tanh") * (r_ffn_in @ w_up)
    r_out = ref_rms(r_geglu @ w_down, post_ffn_norm_w) + r_mid

    torch.testing.assert_close(out, r_out, rtol=1e-4, atol=1e-4)


def test_e2e_single_fused_gemma4_prefill_and_decode_kv_steps(tmp_path: Path):
    """Compile and execute single fused prefill+KV & decode-step Gemma 4 kernels across multiple decode steps."""
    import math
    import torch.nn.functional as F

    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    compiled = compiler.compile_markdown(KERNELS_DIR / "gemma4_decode_kernel.md", tmp_path / "decode_kv")
    by_name = {ck.ir.name: ck for ck in compiled}
    assert {"gemma4_prefill_kv_block", "gemma4_decode_step"} == set(by_name.keys())

    prefill_ck = by_name["gemma4_prefill_kv_block"]
    decode_ck = by_name["gemma4_decode_step"]
    assert decode_ck.schedule.is_multi_stage
    assert decode_ck.schedule.pooled_workspace_count < decode_ck.schedule.unpooled_workspace_count

    prefill_fn = prefill_ck.load_python_callable()
    decode_fn = decode_ck.load_python_callable()

    torch.manual_seed(17)
    prompt_len, h, d, f = 13, 35, 22, 43
    d2 = d // 2
    eps, inv_sqrt_d, attn_cap = 1e-6, 1.0 / math.sqrt(d), 50.0

    def t(shape, scale=0.2):
        return torch.randn(shape, dtype=torch.float32) * scale

    in_norm_w = t((h,), 0.1)
    wq, wk, wv = t((h, d), 0.15), t((h, d), 0.15), t((h, d), 0.15)
    q_norm_w, k_norm_w = t((d,), 0.1), t((d,), 0.1)
    wo = t((d, h), 0.15)
    post_attn_norm_w = t((h,), 0.1)
    pre_ffn_norm_w = t((h,), 0.1)
    w_gate, w_up, w_down = t((h, f), 0.15), t((h, f), 0.15), t((f, h), 0.15)
    post_ffn_norm_w = t((h,), 0.1)

    x_prompt = t((prompt_len, h), 0.5)
    cos_prompt, sin_prompt = t((prompt_len, d2), 0.7), t((prompt_len, d2), 0.7)

    out_p, k_cache, v_cache = prefill_fn(
        x_prompt, in_norm_w, wq, wk, wv, q_norm_w, k_norm_w, cos_prompt, sin_prompt,
        wo, post_attn_norm_w, pre_ffn_norm_w, w_gate, w_up, w_down, post_ffn_norm_w,
        eps=eps, inv_sqrt_d=inv_sqrt_d, attn_cap=attn_cap,
    )

    def ref_rms(val, w):
        return val * torch.rsqrt(val.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w)

    def ref_rope(val, c, s):
        v0, v1 = val[:, :d2], val[:, d2:]
        return torch.cat([v0 * c - v1 * s, v1 * c + v0 * s], dim=-1)

    def ref_block(x_in, c, s, past_k=None, past_v=None):
        rx = ref_rms(x_in, in_norm_w)
        rq = ref_rope(ref_rms(rx @ wq, q_norm_w), c, s)
        rk_new = ref_rope(ref_rms(rx @ wk, k_norm_w), c, s)
        rv_new = rx @ wv
        if past_k is not None:
            rk_all = torch.cat([past_k, rk_new], dim=0)
            rv_all = torch.cat([past_v, rv_new], dim=0)
        else:
            rk_all, rv_all = rk_new, rv_new
        r_probs = torch.softmax(attn_cap * torch.tanh(((rq @ rk_all.t()) * inv_sqrt_d) / attn_cap), dim=-1)
        r_mid = ref_rms((r_probs @ rv_all) @ wo, post_attn_norm_w) + x_in
        r_ffn_in = ref_rms(r_mid, pre_ffn_norm_w)
        r_geglu = F.gelu(r_ffn_in @ w_gate, approximate="tanh") * (r_ffn_in @ w_up)
        return ref_rms(r_geglu @ w_down, post_ffn_norm_w) + r_mid, rk_all, rv_all

    ref_out_p, ref_k, ref_v = ref_block(x_prompt, cos_prompt, sin_prompt)
    torch.testing.assert_close(out_p, ref_out_p, rtol=1e-4, atol=1e-4)

    # Run 4 autoregressive decode steps updating KV cache slice each step
    for step in range(4):
        x_step = t((1, h), 0.5)
        cos_s, sin_s = t((1, d2), 0.7), t((1, d2), 0.7)
        out_s, k_new, v_new = decode_fn(
            x_step, in_norm_w, wq, wk, wv, q_norm_w, k_norm_w, cos_s, sin_s,
            k_cache, v_cache,
            wo, post_attn_norm_w, pre_ffn_norm_w, w_gate, w_up, w_down, post_ffn_norm_w,
            eps=eps, inv_sqrt_d=inv_sqrt_d, attn_cap=attn_cap,
        )
        ref_out_s, ref_k, ref_v = ref_block(x_step, cos_s, sin_s, ref_k, ref_v)
        torch.testing.assert_close(out_s, ref_out_s, rtol=1e-4, atol=1e-4)
        k_cache = torch.cat([k_cache, k_new], dim=0)
        v_cache = torch.cat([v_cache, v_new], dim=0)


def test_e2e_vllm_dropin_ops_and_avx2_mlir(tmp_path: Path):
    """Verify vLLM drop-in custom ops execution against PyTorch and AVX2/AVX-512 MLIR generation."""
    import subprocess
    from fused_kernel.vllm_ops import (
        FusedGeluAndMul,
        FusedRMSNorm,
        FusedRotaryEmbedding,
        FusedSiluAndMul,
        compile_vllm_custom_ops,
        register_torch_library_ops,
    )

    build_dir = tmp_path / "vllm_ops"
    compile_vllm_custom_ops(ARCH_M4, build_dir)
    register_torch_library_ops(ARCH_M4)

    torch.manual_seed(11)
    x = torch.randn(7, 35, dtype=torch.float32)
    res = torch.randn(7, 35, dtype=torch.float32)
    rms = FusedRMSNorm(35, eps=1e-6, arch_path=ARCH_M4, build_dir=build_dir)
    with torch.no_grad():
        rms.weight.normal_(1.0, 0.1)
        out = rms(x)
        ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * rms.weight
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

        out_r, out_res = rms(x, res)
        ref_res = x + res
        ref_nr = ref_res * torch.rsqrt(ref_res.pow(2).mean(-1, keepdim=True) + 1e-6) * rms.weight
        torch.testing.assert_close(out_res, ref_res, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out_r, ref_nr, rtol=1e-4, atol=1e-4)

    ffn = torch.randn(5, 86, dtype=torch.float32)
    silu = FusedSiluAndMul(arch_path=ARCH_M4, build_dir=build_dir)
    gelu = FusedGeluAndMul(arch_path=ARCH_M4, build_dir=build_dir)
    torch.testing.assert_close(silu(ffn), torch.nn.functional.silu(ffn[..., :43]) * ffn[..., 43:], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        gelu(ffn), torch.nn.functional.gelu(ffn[..., :43], approximate="tanh") * ffn[..., 43:], rtol=1e-4, atol=1e-4
    )

    rope = FusedRotaryEmbedding(22, 22, arch_path=ARCH_M4, build_dir=build_dir)
    pos = torch.arange(5, dtype=torch.long)
    q, k = torch.randn(5, 22), torch.randn(5, 22)
    qo, ko = rope(pos, q, k)
    c, s = rope.cos_cache[:5], rope.sin_cache[:5]
    ref_q = torch.cat([q[:, :11] * c - q[:, 11:] * s, q[:, 11:] * c + q[:, :11] * s], dim=-1)
    torch.testing.assert_close(qo, ref_q, rtol=1e-4, atol=1e-4)
    assert ko.shape == k.shape

    # Verify Intel i7 AVX2 (256-bit -> vector<8xf32>) & AVX-512 (512-bit -> vector<16xf32>) MLIR emit + verify cleanly
    from fused_kernel.arch import load_arch_spec
    from fused_kernel.ir import build_fused_ir
    from fused_kernel.md_parser import parse_markdown_file
    from fused_kernel.mlir_codegen import emit_mlir
    from fused_kernel.scheduler import plan_schedule

    mod = parse_markdown_file(KERNELS_DIR / "llama_fused.md")
    for cfg_name, vec_str in [("intel_i7_avx2.json", "vector<8xf32>"), ("intel_i7_avx512.json", "vector<16xf32>")]:
        arch = load_arch_spec(ROOT / "configs" / cfg_name)
        ir = build_fused_ir(mod.kernels["llama_o_ffn_block"], mod.custom_ops)
        sched = plan_schedule(ir, arch)
        mlir = emit_mlir(ir, sched)
        assert vec_str in mlir
        proc = subprocess.run(["mlir-opt", "-", "-o", "/dev/null"], input=mlir, text=True, capture_output=True)
        assert proc.returncode == 0, proc.stderr


def test_vectorized_transcendental_veclib_and_fused_silu_gelu(tmp_path: Path):
    """Verify vector math library lowering (vexpf/vtanhf) and zero-copy [M, 2D] fused SiluAndMul/GeluAndMul."""
    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    compiled = compiler.compile_markdown(KERNELS_DIR / "vllm_custom_ops.md", tmp_path / "vllm_veclib")
    by_name = {ck.name: ck for ck in compiled}

    silu_ll = by_name["vllm_silu_and_mul_fused"].llvm.llvm_ir_path.read_text(encoding="utf-8")
    gelu_ll = by_name["vllm_gelu_and_mul_fused"].llvm.llvm_ir_path.read_text(encoding="utf-8")
    assert "call <4 x float> @vexpf" in silu_ll
    assert "call <4 x float> @llvm.exp.v" not in silu_ll
    assert "call <4 x float> @vtanhf" in gelu_ll
    assert "call <4 x float> @llvm.tanh.v" not in gelu_ll

    silu_fn = by_name["vllm_silu_and_mul_fused"].load_python_callable()
    gelu_fn = by_name["vllm_gelu_and_mul_fused"].load_python_callable()

    torch.manual_seed(77)
    for m, d in [(1, 64), (17, 131)]:
        x = torch.randn(m, 2 * d, dtype=torch.float32)
        out_s = silu_fn(x)
        ref_s = F.silu(x[:, :d]) * x[:, d:]
        torch.testing.assert_close(out_s, ref_s, rtol=1e-4, atol=1e-4)

        out_g = gelu_fn(x)
        ref_g = F.gelu(x[:, :d], approximate="tanh") * x[:, d:]
        torch.testing.assert_close(out_g, ref_g, rtol=1e-4, atol=1e-4)


def test_batched_head_prefill_and_decode_attn_mha_and_gqa(tmp_path: Path):
    """Verify 3D batched-head MHA and GQA attention kernels including strided zero-copy KV slices."""
    import math

    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    compiled = compiler.compile_markdown(KERNELS_DIR / "llama_fused.md", tmp_path / "llama_batched")
    by_name = {ck.name: ck for ck in compiled}
    prefill_fn = by_name["llama_batched_prefill_attn"].load_python_callable()
    decode_fn = by_name["llama_batched_decode_attn"].load_python_callable()

    def _ref_rope(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        d2 = t.shape[-1] // 2
        x1, x2 = t[..., :d2], t[..., d2:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    torch.manual_seed(99)
    for num_heads, num_kv_heads in [(4, 4), (8, 2)]:
        seq_len, max_seq, head_dim = 12, 20, 32
        inv_sqrt_d = 1.0 / math.sqrt(head_dim)
        groups = num_heads // num_kv_heads

        # Non-contiguous transposed Q/K/V like transformer projections
        q = torch.randn(seq_len, num_heads, head_dim, dtype=torch.float32).transpose(0, 1)
        k = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.float32).transpose(0, 1)
        v = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.float32).transpose(0, 1)
        cos_t = torch.randn(seq_len, head_dim // 2, dtype=torch.float32)
        sin_t = torch.randn(seq_len, head_dim // 2, dtype=torch.float32)

        lk = torch.empty(num_kv_heads, max_seq, head_dim, dtype=torch.float32)
        lv = torch.empty(num_kv_heads, max_seq, head_dim, dtype=torch.float32)
        lv[:, :seq_len].copy_(v)

        # Write k_rot directly into non-contiguous KV cache slice lk[:, :seq_len]
        out_p = torch.empty(num_heads, seq_len, head_dim, dtype=torch.float32)
        prefill_fn(q, k, v, cos_t, sin_t, out=out_p, k_rot=lk[:, :seq_len], inv_sqrt_d=inv_sqrt_d)

        q_rot = _ref_rope(q, cos_t.unsqueeze(0), sin_t.unsqueeze(0))
        k_rot = _ref_rope(k, cos_t.unsqueeze(0), sin_t.unsqueeze(0))
        torch.testing.assert_close(lk[:, :seq_len], k_rot, rtol=1e-4, atol=1e-4)

        k_exp = k_rot.repeat_interleave(groups, dim=0)
        v_exp = v.repeat_interleave(groups, dim=0)
        scores = torch.matmul(q_rot, k_exp.transpose(-1, -2)) * inv_sqrt_d
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
        probs = torch.softmax(scores + mask.unsqueeze(0), dim=-1)
        ref_p = torch.matmul(probs, v_exp)
        torch.testing.assert_close(out_p, ref_p, rtol=1e-4, atol=1e-4)

        # Decode step writing k_rot into lk[:, seq_len:seq_len+1] and reading strided k_cache=lk[:, :seq_len]
        qd = torch.randn(num_heads, 1, head_dim, dtype=torch.float32)
        kd = torch.randn(num_kv_heads, 1, head_dim, dtype=torch.float32)
        vd = torch.randn(num_kv_heads, 1, head_dim, dtype=torch.float32)
        lv[:, seq_len : seq_len + 1].copy_(vd)
        cd = torch.randn(1, head_dim // 2, dtype=torch.float32)
        sd = torch.randn(1, head_dim // 2, dtype=torch.float32)

        out_d = torch.empty(num_heads, 1, head_dim, dtype=torch.float32)
        decode_fn(
            qd,
            kd,
            vd,
            cd,
            sd,
            lk[:, :seq_len],
            lv[:, :seq_len],
            out=out_d,
            k_rot=lk[:, seq_len : seq_len + 1],
            inv_sqrt_d=inv_sqrt_d,
        )

        qd_rot = _ref_rope(qd, cd.unsqueeze(0), sd.unsqueeze(0))
        kd_rot = _ref_rope(kd, cd.unsqueeze(0), sd.unsqueeze(0))
        torch.testing.assert_close(lk[:, seq_len : seq_len + 1], kd_rot, rtol=1e-4, atol=1e-4)

        k_all = lk[:, : seq_len + 1].repeat_interleave(groups, dim=0)
        v_all = lv[:, : seq_len + 1].repeat_interleave(groups, dim=0)
        scores_d = torch.matmul(qd_rot, k_all.transpose(-1, -2)) * inv_sqrt_d
        ref_d = torch.matmul(torch.softmax(scores_d, dim=-1), v_all)
        torch.testing.assert_close(out_d, ref_d, rtol=1e-4, atol=1e-4)


def test_full_layer_transformer_fusion_f32_and_f16(tmp_path: Path):
    """Verify single-kernel complete Transformer prefill & decode layers across f32 and f16."""
    import math

    compiler = FusedKernelCompiler.from_arch_file(ARCH_M4)
    rng = np.random.default_rng(2028)

    def _ref_rope(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        d2 = t.shape[-1] // 2
        x1, x2 = t[..., :d2], t[..., d2:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    def _ref_rmsnorm(t: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        t32 = t.float()
        return (t32 * torch.rsqrt((t32 * t32).mean(dim=-1, keepdim=True) + eps) * w.float()).to(t.dtype)

    nh, hkv, d, ffn_dim = 9, 3, 64, 128
    hq, hkvh, h = nh * d, hkv * d, nh * d
    d2 = d // 2
    eps = 1e-5
    inv_sqrt_d = 1.0 / math.sqrt(d)

    for dtype_str, np_dt, torch_dt, rtol, atol, x_scale in [
        ("f32", np.float32, torch.float32, 1e-4, 1e-4, 0.1),
        ("f16", np.float16, torch.float16, 2e-2, 2e-2, 12.0),  # exercises FP32 RMSNorm square accumulation
    ]:
        prefill_ck = compiler.compile_markdown(
            KERNELS_DIR / "llama_fused.md",
            tmp_path / f"full_{dtype_str}",
            kernel_name="llama_fused_prefill_layer",
            dtype=dtype_str,
        )[0]
        decode_ck = compiler.compile_markdown(
            KERNELS_DIR / "llama_fused.md",
            tmp_path / f"full_{dtype_str}",
            kernel_name="llama_fused_decode_layer",
            dtype=dtype_str,
        )[0]
        prefill_fn = prefill_ck.load_python_callable()
        decode_fn = decode_ck.load_python_callable()

        # Use M=128 (exceeds stack L1 scratchpad slab so per_head worker DDR fallback is exercised)
        M, max_s = 128 if dtype_str == "f32" else 16, 144
        x = torch.from_numpy((rng.standard_normal((M, h)) * x_scale).astype(np_dt))
        nw = torch.from_numpy((0.5 + rng.uniform(0, 1, (h,))).astype(np_dt))
        pw = torch.from_numpy((0.5 + rng.uniform(0, 1, (h,))).astype(np_dt))
        wq = torch.from_numpy((rng.standard_normal((h, hq)) * 0.05).astype(np_dt))
        wk = torch.from_numpy((rng.standard_normal((h, hkvh)) * 0.05).astype(np_dt))
        wv = torch.from_numpy((rng.standard_normal((h, hkvh)) * 0.05).astype(np_dt))
        wo = torch.from_numpy((rng.standard_normal((hq, h)) * 0.05).astype(np_dt))
        wg = torch.from_numpy((rng.standard_normal((h, ffn_dim)) * 0.05).astype(np_dt))
        wu = torch.from_numpy((rng.standard_normal((h, ffn_dim)) * 0.05).astype(np_dt))
        wd = torch.from_numpy((rng.standard_normal((ffn_dim, h)) * 0.05).astype(np_dt))
        c = torch.from_numpy(rng.standard_normal((M, d2)).astype(np_dt))
        s = torch.from_numpy(rng.standard_normal((M, d2)).astype(np_dt))

        lk = torch.empty(hkv, max_s, d, dtype=torch_dt)
        lv = torch.empty(hkv, max_s, d, dtype=torch_dt)
        out_p = torch.empty(M, h, dtype=torch_dt)
        prefill_fn(x, nw, wq, wk, wv, c, s, wo, pw, wg, wu, wd, out=out_p, k_rot_out=lk[:, :M], v_out=lv[:, :M], eps=eps, inv_sqrt_d=inv_sqrt_d)

        xn = _ref_rmsnorm(x, nw, eps)
        q = (xn @ wq).view(M, nh, d).transpose(0, 1)
        k = (xn @ wk).view(M, hkv, d).transpose(0, 1)
        v = (xn @ wv).view(M, hkv, d).transpose(0, 1)
        qr = _ref_rope(q, c.unsqueeze(0), s.unsqueeze(0))
        kr = _ref_rope(k, c.unsqueeze(0), s.unsqueeze(0))
        g = nh // hkv
        mask = torch.triu(torch.full((M, M), float("-inf"), dtype=torch.float32), diagonal=1)
        sc = torch.matmul(qr.float(), kr.repeat_interleave(g, dim=0).float().transpose(-1, -2)) * inv_sqrt_d + mask.unsqueeze(0)
        av = torch.matmul(torch.softmax(sc, dim=-1).to(torch_dt), v.repeat_interleave(g, dim=0)).transpose(0, 1).contiguous().view(M, h)
        h1 = x + av @ wo
        h1n = _ref_rmsnorm(h1, pw, eps)
        ref_p = h1 + (F.silu(h1n @ wg) * (h1n @ wu)) @ wd
        torch.testing.assert_close(lk[:, :M], kr, rtol=rtol, atol=atol)
        torch.testing.assert_close(out_p, ref_p, rtol=rtol, atol=atol)

        # Decode step against cached KV [:, :M]
        xd = torch.from_numpy((rng.standard_normal((1, h)) * x_scale).astype(np_dt))
        cd = torch.from_numpy(rng.standard_normal((1, d2)).astype(np_dt))
        sd = torch.from_numpy(rng.standard_normal((1, d2)).astype(np_dt))
        out_d = torch.empty(1, h, dtype=torch_dt)
        decode_fn(xd, nw, wq, wk, wv, cd, sd, lk[:, :M], lv[:, :M], wo, pw, wg, wu, wd, out=out_d, k_rot_out=lk[:, M : M + 1], v_out=lv[:, M : M + 1], eps=eps, inv_sqrt_d=inv_sqrt_d)

        xdn = _ref_rmsnorm(xd, nw, eps)
        qd = _ref_rope((xdn @ wq).view(1, nh, d).transpose(0, 1), cd.unsqueeze(0), sd.unsqueeze(0))
        scd = torch.matmul(qd.float(), lk[:, : M + 1].repeat_interleave(g, dim=0).float().transpose(-1, -2)) * inv_sqrt_d
        avd = torch.matmul(torch.softmax(scd, dim=-1).to(torch_dt), lv[:, : M + 1].repeat_interleave(g, dim=0)).transpose(0, 1).contiguous().view(1, h)
        h1d = xd + avd @ wo
        h1dn = _ref_rmsnorm(h1d, pw, eps)
        ref_d = h1d + (F.silu(h1dn @ wg) * (h1dn @ wu)) @ wd
        torch.testing.assert_close(out_d, ref_d, rtol=rtol, atol=atol)











