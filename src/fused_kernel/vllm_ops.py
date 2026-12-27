"""Drop-in vLLM CustomOp & `torch.library.custom_op` replacements compiled from Markdown."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .compiler import FusedKernelCompiler

ROOT = Path(__file__).resolve().parents[2]
_COMPILED_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def compile_vllm_custom_ops(
    arch_path: str | Path | None = None,
    build_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compile `kernels/vllm_custom_ops.md` for `arch_path` and cache callable handles."""
    arch_p = Path(arch_path) if arch_path is not None else (ROOT / "configs" / "apple_m4_neon.json")
    out_p = Path(build_dir) if build_dir is not None else (ROOT / "build" / f"vllm_ops_{arch_p.stem}")
    cache_key = (str(arch_p.resolve()), str(out_p.resolve()))
    if cache_key not in _COMPILED_CACHE:
        compiler = FusedKernelCompiler.from_arch_file(arch_p)
        compiled = compiler.compile_markdown(ROOT / "kernels" / "vllm_custom_ops.md", out_p)
        _COMPILED_CACHE[cache_key] = {ck.name: ck.load_python_callable() for ck in compiled}
    return _COMPILED_CACHE[cache_key]


class FusedRMSNorm(nn.Module):
    """Drop-in replacement for `vllm.model_executor.layers.layernorm.RMSNorm`."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        arch_path: str | Path | None = None,
        build_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self._ops = compile_vllm_custom_ops(arch_path, build_dir)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_size).contiguous()
        w = self.weight.detach().contiguous()
        if residual is None:
            out = self._ops["vllm_rms_norm"](x_2d, w, eps=float(self.variance_epsilon))
            return out.reshape(orig_shape)
        res_2d = residual.reshape(-1, self.hidden_size).contiguous()
        out, out_res = self._ops["vllm_fused_add_rms_norm"](
            x_2d, res_2d, w, eps=float(self.variance_epsilon)
        )
        return out.reshape(orig_shape), out_res.reshape(orig_shape)


class FusedSiluAndMul(nn.Module):
    """Drop-in replacement for `vllm.model_executor.layers.activation.SiluAndMul`."""

    def __init__(
        self,
        arch_path: str | Path | None = None,
        build_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self._ops = compile_vllm_custom_ops(arch_path, build_dir)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        d = orig_shape[-1] // 2
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        out = self._ops["vllm_silu_and_mul_fused"](x_2d)
        return out.view(*orig_shape[:-1], d)


class FusedGeluAndMul(nn.Module):
    """Drop-in replacement for `vllm.model_executor.layers.activation.GeluAndMul`."""

    def __init__(
        self,
        arch_path: str | Path | None = None,
        build_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self._ops = compile_vllm_custom_ops(arch_path, build_dir)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        d = orig_shape[-1] // 2
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        out = self._ops["vllm_gelu_and_mul_fused"](x_2d)
        return out.view(*orig_shape[:-1], d)


class FusedRotaryEmbedding(nn.Module):
    """Drop-in replacement for `vllm.model_executor.layers.rotary_embedding.RotaryEmbedding`."""

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int = 4096,
        base: float = 10000.0,
        arch_path: str | Path | None = None,
        build_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        half = rotary_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        pos = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_cache", torch.cos(freqs).contiguous(), persistent=False)
        self.register_buffer("sin_cache", torch.sin(freqs).contiguous(), persistent=False)
        self._half = half
        self._ops = compile_vllm_custom_ops(arch_path, build_dir)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q2 = query.reshape(-1, self.head_size).contiguous()
        k2 = key.reshape(-1, self.head_size).contiguous()
        pos_flat = positions.reshape(-1)
        cos_t = self.cos_cache.index_select(0, pos_flat).contiguous()
        sin_t = self.sin_cache.index_select(0, pos_flat).contiguous()
        if q2.shape[0] != pos_flat.shape[0]:
            rep = q2.shape[0] // pos_flat.shape[0]
            cos_t = cos_t.repeat_interleave(rep, dim=0).contiguous()
            sin_t = sin_t.repeat_interleave(rep, dim=0).contiguous()
        q_out, k_out = self._ops["vllm_rotary_embedding"](q2, k2, cos_t, sin_t)
        return q_out.reshape(query.shape), k_out.reshape(key.shape)


_CUSTOM_OPS_REGISTERED = False


def register_torch_library_ops(arch_path: str | Path | None = None) -> None:
    """Register `fused_kernel::*` ops into PyTorch's dispatcher (`torch.ops.fused_kernel.*`)."""
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED:
        return
    ops = compile_vllm_custom_ops(arch_path)

    @torch.library.custom_op("fused_kernel::rms_norm", mutates_args=())
    def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        out = ops["vllm_rms_norm"](x.reshape(-1, x.shape[-1]).contiguous(), weight.contiguous(), eps=float(eps))
        return out.reshape(x.shape)

    @rms_norm.register_fake
    def _(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op("fused_kernel::silu_and_mul", mutates_args=())
    def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        out = ops["vllm_silu_and_mul_fused"](x_2d)
        return out.view(*x.shape[:-1], d)

    @silu_and_mul.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty((*x.shape[:-1], x.shape[-1] // 2), dtype=x.dtype, device=x.device)

    @torch.library.custom_op("fused_kernel::gelu_and_mul", mutates_args=())
    def gelu_and_mul(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        out = ops["vllm_gelu_and_mul_fused"](x_2d)
        return out.view(*x.shape[:-1], d)

    @gelu_and_mul.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty((*x.shape[:-1], x.shape[-1] // 2), dtype=x.dtype, device=x.device)

    _CUSTOM_OPS_REGISTERED = True


def patch_vllm_custom_ops(arch_path: str | Path | None = None) -> dict[str, bool]:
    """Patch vLLM's CPU/model-executor layers with Markdown-compiled fused kernels if vLLM is installed."""
    ops = compile_vllm_custom_ops(arch_path)
    register_torch_library_ops(arch_path)
    patched: dict[str, bool] = {"SiluAndMul": False, "GeluAndMul": False, "RMSNorm": False}
    try:
        from vllm.model_executor.layers import activation, layernorm  # type: ignore[import-not-found]
    except ImportError:
        return patched

    def _silu_fwd(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return ops["vllm_silu_and_mul_fused"](x.reshape(-1, x.shape[-1]).contiguous()).view(*x.shape[:-1], d)

    def _gelu_fwd(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return ops["vllm_gelu_and_mul_fused"](x.reshape(-1, x.shape[-1]).contiguous()).view(*x.shape[:-1], d)

    def _rms_fwd(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        w = self.weight.detach().contiguous()
        if residual is None:
            return ops["vllm_rms_norm"](x2, w, eps=float(self.variance_epsilon)).reshape(x.shape)
        r2 = residual.reshape(-1, x.shape[-1]).contiguous()
        o, or2 = ops["vllm_fused_add_rms_norm"](x2, r2, w, eps=float(self.variance_epsilon))
        return o.reshape(x.shape), or2.reshape(x.shape)

    activation.SiluAndMul.forward_native = _silu_fwd  # type: ignore[method-assign]
    activation.SiluAndMul.forward_cpu = _silu_fwd  # type: ignore[method-assign]
    activation.GeluAndMul.forward_native = _gelu_fwd  # type: ignore[method-assign]
    activation.GeluAndMul.forward_cpu = _gelu_fwd  # type: ignore[method-assign]
    layernorm.RMSNorm.forward_native = _rms_fwd  # type: ignore[method-assign]
    layernorm.RMSNorm.forward_cpu = _rms_fwd  # type: ignore[method-assign]
    patched["SiluAndMul"] = True
    patched["GeluAndMul"] = True
    patched["RMSNorm"] = True
    return patched
