# MarkFuse: Language-Agnostic Synthesis of Fused Kernels from Declarative Markdown Expressions

**MarkFuse** is a kernel-synthesis compiler infrastructure whose core contribution is taking declarative mathematical expressions in **Markdown** paired with **JSON hardware configurations**, performing architecture-driven **memory & scratchpad planning**, **consumer-first DDR-avoiding scheduling**, and **DMA–compute overlap scheduling**, and emitting scheduled **MLIR**—leaving native target code generation strictly to the downstream **MLIR -> LLVM -> ASM** toolchain. Real-model runs (eight HuggingFace LLMs, Gemma-4, and vLLM drop-in ops) serve as end-to-end usage examples validating the generated MLIR.

- **Author:** Harsh Kumar

---

## Core Architecture

1. **Three-Level Markdown Kernel Language & IR** (`src/fused_kernel/md_parser.py`, `src/fused_kernel/ir.py`, `src/fused_kernel/primitives.py`, `src/fused_kernel/dtypes.py`):
   - **Level 0**: 34 SIMD-portable primitives (`f16`, `f32`, `int8`, `int32`, `int64`) across unary, binary, ternary, row reductions, `matmul`, and shape/slice ops (`transpose`, `slice_lo`, `slice_hi`, `concat`, `split_heads`, `merge_heads`).
   - **Level 1**: Reusable `## Custom Op` compositions (`- **Imports**:`) with optional dual hardware-unit bindings (`- **Compute Unit**:` / `- **Hardware Unit**:`).
   - **Level 2**: Multi-stage `## Fused Kernel` DAGs with transposed-RHS matmul folding, stage partitioning, `[M, 2D]` half-vector slicing, mixed 2D/rank-3 head splitting (`split_heads`/`merge_heads`), and rank-3 batch/head axes (`- **Axes**:`) for single-kernel MHA/GQA Transformer execution.
2. **Architecture Specs, Consumer-First Scratchpad Reuse & DMA Overlap Planning** (`src/fused_kernel/arch.py`, `src/fused_kernel/planners.py`, `src/fused_kernel/scheduler.py`, `src/fused_kernel/compute_units.py`):
   - JSON target specs (`configs/apple_m4_neon.json`, `configs/edge_npu_doublebuf.json`, `configs/intel_i7_avx2.json`, `configs/intel_i7_avx512.json`) specify core counts, L1 scratchpad budget, DRAM hierarchy, DMA channels, matrix units, and custom compute unit resource expressions.
   - Pluggable memory-planning, scheduling, and heuristics modules implement consumer-first stage ordering (retiring live intermediates early to minimize DDR traffic), L1 scratchpad promotion (`memref.alloca` for in-budget pools), workspace interval coloring (`no_reuse`, `first_fit`, `exact_shape_first`), and double-buffered DMA–compute overlap schedules.
3. **Scheduled MLIR Emission, Downstream `MLIR -> LLVM -> ASM` & Usage Harnesses** (`src/fused_kernel/mlir_codegen.py`, `src/fused_kernel/llvm_backend.py`, `src/fused_kernel/wrapper_gen.py`, `src/fused_kernel/vllm_ops.py`):
   - Emits canonical double-buffered `memref.dma_start` / `memref.dma_wait` MLIR with consumer-first stage ordering and scratchpad-promoted pools, lowering downstream through `mlir-opt` -> `mlir-translate` (`--replace-with-veclib`) -> `llc` to LLVM IR (`.ll`), assembly (`.s`), and PIC objects (`.o`).
   - Wraps the compiled artifacts in thin `extern "C"` ABIs, `ctypes` bindings, and `torch.library` layers purely as usage harnesses (`examples/`) running real LLMs end-to-end.

---

## Quick Start

```bash
# Run the complete unit and end-to-end test suite (28+ tests)
PYTHONPATH=src pytest -v

# Compile an example fused kernel cleanly from Markdown
PYTHONPATH=src python3 -m fused_kernel kernels/fused_swiglu.md --arch configs/apple_m4_neon.json --out build/swiglu

# Run controlled infrastructure ablations
PYTHONPATH=src python3 examples/run_ablations.py

# Benchmark vLLM drop-in custom operators (Eager vs torch.compile vs Fused MD)
PYTHONPATH=src python3 examples/vllm_dropin_benchmark.py --arch configs/apple_m4_neon.json --batch-tokens 1 64 512 --hidden 2048 --ffn-dim 8192

# Benchmark single-block Gemma-4 prefill & decode vs Apple Metal (MPS)
PYTHONPATH=src python3 examples/benchmark_gemma4_vs_mps.py --prompts 256 512 1024 --gen-lens 128 256

# Evaluate WikiText-2 perplexity, prefill, and decode across open-source HF LLMs
PYTHONPATH=src python3 examples/eval_real_models_vs_hf.py --arch configs/apple_m4_neon.json
```

---

## Directory Layout

- `src/fused_kernel/`: Core parser, IR builder, swappable planners/scheduler, MLIR/LLVM backends, C++/Python wrapper generator, and `vllm_ops`.
- `configs/`: Declarative target architecture JSON specifications (ARM64 NEON + AMX, Edge NPU, x86_64 AVX2, x86_64 AVX-512).
- `kernels/`: Declarative Level-1 custom ops and Level-2 fused kernels (standalone examples, Gemma-4 decoder blocks, batched MHA/GQA Llama blocks, vLLM operators).
- `examples/`: Ablation harness, vLLM operator benchmark, Gemma-4 vs. MPS runner, and multi-model HuggingFace WikiText-2 evaluation harness.
- `tests/`: Parser, IR, planner/scheduler modularity, custom unit, and end-to-end execution test suite (`pytest`).
