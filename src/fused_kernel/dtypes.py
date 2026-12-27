"""Supported scalar/SIMD element dtypes: f16, f32, int8, int32, int64."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DTypeSpec:
    """Descriptor mapping a framework dtype across Markdown, MLIR, C/C++, NumPy, and PyTorch."""

    name: str
    bits: int
    is_float: bool
    mlir_type: str
    cpp_elem_type: str
    c_ptr_in: str
    c_ptr_out: str
    c_param_type: str
    cpp_default_suffix: str
    numpy_dtype: str
    torch_dtype: str
    ctypes_param: str
    neg_inf_literal: str
    pos_inf_literal: str

    @property
    def bytes(self) -> int:
        return self.bits // 8


DTYPES: dict[str, DTypeSpec] = {
    "f16": DTypeSpec(
        name="f16",
        bits=16,
        is_float=True,
        mlir_type="f16",
        cpp_elem_type="_Float16",
        c_ptr_in="const void*",
        c_ptr_out="void*",
        c_param_type="float",
        cpp_default_suffix="f",
        numpy_dtype="np.float16",
        torch_dtype="torch.float16",
        ctypes_param="ctypes.c_float",
        neg_inf_literal="-65504.0",
        pos_inf_literal="65504.0",
    ),
    "f32": DTypeSpec(
        name="f32",
        bits=32,
        is_float=True,
        mlir_type="f32",
        cpp_elem_type="float",
        c_ptr_in="const float*",
        c_ptr_out="float*",
        c_param_type="float",
        cpp_default_suffix="f",
        numpy_dtype="np.float32",
        torch_dtype="torch.float32",
        ctypes_param="ctypes.c_float",
        neg_inf_literal="0xFF800000",
        pos_inf_literal="0x7F800000",
    ),
    "int8": DTypeSpec(
        name="int8",
        bits=8,
        is_float=False,
        mlir_type="i8",
        cpp_elem_type="int8_t",
        c_ptr_in="const int8_t*",
        c_ptr_out="int8_t*",
        c_param_type="int8_t",
        cpp_default_suffix="",
        numpy_dtype="np.int8",
        torch_dtype="torch.int8",
        ctypes_param="ctypes.c_int8",
        neg_inf_literal="-128",
        pos_inf_literal="127",
    ),
    "int32": DTypeSpec(
        name="int32",
        bits=32,
        is_float=False,
        mlir_type="i32",
        cpp_elem_type="int32_t",
        c_ptr_in="const int32_t*",
        c_ptr_out="int32_t*",
        c_param_type="int32_t",
        cpp_default_suffix="",
        numpy_dtype="np.int32",
        torch_dtype="torch.int32",
        ctypes_param="ctypes.c_int32",
        neg_inf_literal="-2147483648",
        pos_inf_literal="2147483647",
    ),
    "int64": DTypeSpec(
        name="int64",
        bits=64,
        is_float=False,
        mlir_type="i64",
        cpp_elem_type="int64_t",
        c_ptr_in="const int64_t*",
        c_ptr_out="int64_t*",
        c_param_type="int64_t",
        cpp_default_suffix="LL",
        numpy_dtype="np.int64",
        torch_dtype="torch.int64",
        ctypes_param="ctypes.c_int64",
        neg_inf_literal="-9223372036854775808",
        pos_inf_literal="9223372036854775807",
    ),
}

_ALIASES: dict[str, str] = {
    "f16": "f16",
    "float16": "f16",
    "half": "f16",
    "f32": "f32",
    "float32": "f32",
    "float": "f32",
    "int8": "int8",
    "i8": "int8",
    "s8": "int8",
    "int32": "int32",
    "i32": "int32",
    "s32": "int32",
    "int64": "int64",
    "i64": "int64",
    "s64": "int64",
}

SUPPORTED_DTYPES: tuple[str, ...] = ("f16", "f32", "int8", "int32", "int64")


def normalize_dtype(raw: str) -> str:
    """Normalize dtype name/alias to one of: f16, f32, int8, int32, int64."""
    key = raw.strip().lower()
    if key not in _ALIASES:
        raise ValueError(
            f"Unsupported dtype {raw!r}. Supported dtypes: {', '.join(SUPPORTED_DTYPES)}"
        )
    return _ALIASES[key]


def get_dtype(raw: str) -> DTypeSpec:
    """Return DTypeSpec for a dtype name or alias."""
    return DTYPES[normalize_dtype(raw)]
