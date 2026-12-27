"""LLVM/MLIR lowering pipeline: .mlir -> LLVM IR (.ll) -> ASM (.s) + Object (.o)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

from .arch import ArchSpec


@dataclass(frozen=True)
class LLVMArtifacts:
    mlir_path: Path
    lowered_mlir_path: Path
    llvm_ir_path: Path
    asm_path: Path
    obj_path: Path
    cpu_mlir_path: Path | None = None


_DMA_START_RE = re.compile(
    r"^(\s*)memref\.dma_start\s+([^,\s]+)\[([^\]]+)\],\s*([^,\s]+)\[([^\]]+)\],\s*([^,\s]+),\s*([^,\s]+)\[([^\]]+)\]\s*:\s*(.+)$"
)
_DMA_WAIT_RE = re.compile(
    r"^(\s*)memref\.dma_wait\s+([^\s]+)\[([^\]]+)\],\s*([^\s:]+)\s*:\s*(.+)$"
)


def _split_top_level_types(type_str: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in type_str:
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _memref_elem_type(memref_ty: str) -> str:
    inner = memref_ty.strip()
    assert inner.startswith("memref<") and inner.endswith(">")
    return inner[len("memref<"):-1].rsplit("x", 1)[-1].strip()


def _lanes_for_mlir_elem(elem_ty: str, vector_bytes: int) -> int:
    bits_map = {"f16": 16, "f32": 32, "i8": 8, "i32": 32, "i64": 64}
    bits = bits_map.get(elem_ty, 32)
    return max(1, (vector_bytes * 8) // bits)


def lower_dma_intrinsics_for_cpu(mlir_source: str, vector_bytes: int = 16) -> str:
    """Lower `memref.dma_start`/`memref.dma_wait` into vectorized CPU prefetch + SIMD copy loops.

    Preserves the canonical async DMA IR in `<name>.mlir` for NPU/DMA targets while producing
    a valid LLVM-lowerable CPU MLIR module for `llc`.
    """
    if "memref.dma_start" not in mlir_source and "memref.dma_wait" not in mlir_source:
        return mlir_source

    out_lines: list[str] = []
    uid = 0
    for line in mlir_source.splitlines():
        m_start = _DMA_START_RE.match(line)
        if m_start:
            indent, src, soff, dst, doff, cnt, tag, toff, tys_raw = m_start.groups()
            tys = _split_top_level_types(tys_raw)
            src_ty, dst_ty = tys[0], tys[1]
            elem_ty = _memref_elem_type(src_ty)
            lanes = _lanes_for_mlir_elem(elem_ty, vector_bytes)
            uid += 1
            p = f"_dma{uid}"
            if lanes > 1:
                vty = f"vector<{lanes}x{elem_ty}>"
                out_lines.extend([
                    f"{indent}// lowered memref.dma_start ({src}[{soff}] -> {dst}[{doff}], len={cnt}, tag={tag}[{toff}])",
                    f"{indent}memref.prefetch {src}[{soff}], read, locality<3>, data : {src_ty}",
                    f"{indent}%{p}_c0 = arith.constant 0 : index",
                    f"{indent}%{p}_c1 = arith.constant 1 : index",
                    f"{indent}%{p}_cW = arith.constant {lanes} : index",
                    f"{indent}%{p}_rem = arith.remui {cnt}, %{p}_cW : index",
                    f"{indent}%{p}_ve = arith.subi {cnt}, %{p}_rem : index",
                    f"{indent}scf.for %{p}_i = %{p}_c0 to %{p}_ve step %{p}_cW {{",
                    f"{indent}  %{p}_si = arith.addi {soff}, %{p}_i : index",
                    f"{indent}  %{p}_di = arith.addi {doff}, %{p}_i : index",
                    f"{indent}  %{p}_vec = vector.load {src}[%{p}_si] : {src_ty}, {vty}",
                    f"{indent}  vector.store %{p}_vec, {dst}[%{p}_di] : {dst_ty}, {vty}",
                    f"{indent}}}",
                    f"{indent}scf.for %{p}_ti = %{p}_ve to {cnt} step %{p}_c1 {{",
                    f"{indent}  %{p}_tsi = arith.addi {soff}, %{p}_ti : index",
                    f"{indent}  %{p}_tdi = arith.addi {doff}, %{p}_ti : index",
                    f"{indent}  %{p}_val = memref.load {src}[%{p}_tsi] : {src_ty}",
                    f"{indent}  memref.store %{p}_val, {dst}[%{p}_tdi] : {dst_ty}",
                    f"{indent}}}",
                ])
            else:
                out_lines.extend([
                    f"{indent}// lowered memref.dma_start ({src}[{soff}] -> {dst}[{doff}], len={cnt}, tag={tag}[{toff}])",
                    f"{indent}memref.prefetch {src}[{soff}], read, locality<3>, data : {src_ty}",
                    f"{indent}%{p}_c0 = arith.constant 0 : index",
                    f"{indent}%{p}_c1 = arith.constant 1 : index",
                    f"{indent}scf.for %{p}_i = %{p}_c0 to {cnt} step %{p}_c1 {{",
                    f"{indent}  %{p}_si = arith.addi {soff}, %{p}_i : index",
                    f"{indent}  %{p}_di = arith.addi {doff}, %{p}_i : index",
                    f"{indent}  %{p}_val = memref.load {src}[%{p}_si] : {src_ty}",
                    f"{indent}  memref.store %{p}_val, {dst}[%{p}_di] : {dst_ty}",
                    f"{indent}}}",
                ])
            continue

        m_wait = _DMA_WAIT_RE.match(line)
        if m_wait:
            indent, tag, toff, cnt, _tag_ty = m_wait.groups()
            out_lines.append(f"{indent}// lowered memref.dma_wait {tag}[{toff}], {cnt} (in-order CPU complete)")
            continue

        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


class BackendCompileError(RuntimeError):
    """Raised when mlir-opt, mlir-translate, llc, or clang fails."""


def _run(cmd: list[str], step: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise BackendCompileError(
            f"{step} failed (exit {proc.returncode}):\nCMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
        )


def _apply_vector_math_library(llvm_ir_path: Path, arch: ArchSpec) -> None:
    """Lower vector math intrinsics (llvm.exp/tanh/log/sin/cos) to Accelerate vForce/vecLib or SLEEF."""
    triple = arch.target.triple.lower()
    if "apple" in triple or "darwin" in triple:
        veclib = "Accelerate"
    elif "linux" in triple:
        veclib = "sleefgnuabi"
    else:
        return
    src_ll = llvm_ir_path.read_text(encoding="utf-8")
    if not any(tok in src_ll for tok in ("@llvm.exp.v", "@llvm.tanh.v", "@llvm.log.v", "@llvm.sin.v", "@llvm.cos.v")):
        return
    veclib_ll = llvm_ir_path.with_suffix(".veclib.ll")
    proc = subprocess.run(
        ["opt", "-S", f"--vector-library={veclib}", "--replace-with-veclib", str(llvm_ir_path), "-o", str(veclib_ll)],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        llvm_ir_path.write_text(veclib_ll.read_text(encoding="utf-8"), encoding="utf-8")
        veclib_ll.unlink(missing_ok=True)


def compile_mlir_to_llvm(
    mlir_source: str,
    kernel_name: str,
    out_dir: Path,
    arch: ArchSpec,
    opt_level: int = 3,
) -> LLVMArtifacts:
    """Lower MLIR source through mlir-opt -> mlir-translate -> llc (ASM + OBJ)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mlir_path = out_dir / f"{kernel_name}.mlir"
    lowered_mlir_path = out_dir / f"{kernel_name}.llvm.mlir"
    llvm_ir_path = out_dir / f"{kernel_name}.ll"
    asm_path = out_dir / f"{kernel_name}.s"
    obj_path = out_dir / f"{kernel_name}.o"

    mlir_path.write_text(mlir_source, encoding="utf-8")
    has_dma = ("memref.dma_start" in mlir_source) or ("memref.dma_wait" in mlir_source)
    cpu_mlir_path: Path | None = None
    opt_input_path = mlir_path
    if has_dma:
        # Verify canonical MLIR including memref.dma_start/dma_wait before lowering for CPU LLVM
        _run(["mlir-opt", str(mlir_path), "-o", "/dev/null"], "mlir-opt (dma-verify)")
        cpu_mlir_path = out_dir / f"{kernel_name}.cpu_dma.mlir"
        cpu_mlir_path.write_text(
            lower_dma_intrinsics_for_cpu(mlir_source, vector_bytes=arch.simd.vector_bytes),
            encoding="utf-8",
        )
        opt_input_path = cpu_mlir_path

    _run(
        [
            "mlir-opt",
            str(opt_input_path),
            "--convert-vector-to-scf",
            "--convert-scf-to-cf",
            "--convert-vector-to-llvm",
            "--convert-math-to-llvm",
            "--expand-strided-metadata",
            "--lower-affine",
            "--convert-arith-to-llvm",
            "--convert-cf-to-llvm",
            "--finalize-memref-to-llvm",
            "--convert-func-to-llvm",
            "--reconcile-unrealized-casts",
            "-o",
            str(lowered_mlir_path),
        ],
        "mlir-opt",
    )

    _run(
        [
            "mlir-translate",
            "--mlir-to-llvmir",
            str(lowered_mlir_path),
            "-o",
            str(llvm_ir_path),
        ],
        "mlir-translate",
    )
    _apply_vector_math_library(llvm_ir_path, arch)

    llc_base = [
        "llc",
        f"-O{opt_level}",
        "-relocation-model=pic",
        f"-mtriple={arch.target.triple}",
        f"-mcpu={arch.target.cpu}",
    ]
    if arch.target.features:
        llc_base.append(f"-mattr={arch.target.features}")
    _run([*llc_base, "-filetype=asm", str(llvm_ir_path), "-o", str(asm_path)], "llc (asm)")
    _run([*llc_base, "-filetype=obj", str(llvm_ir_path), "-o", str(obj_path)], "llc (obj)")

    return LLVMArtifacts(
        mlir_path=mlir_path,
        lowered_mlir_path=lowered_mlir_path,
        llvm_ir_path=llvm_ir_path,
        asm_path=asm_path,
        obj_path=obj_path,
        cpu_mlir_path=cpu_mlir_path,
    )
