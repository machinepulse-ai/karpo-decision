"""FP8 (e4m3) projections for serving: each weight row scaled into the e4m3 range once at load, each activation row
scaled as it arrives, products by ``torch._scaled_mm`` (rowwise scales, float32 accumulation, bf16 out). Faster on
GPUs with FP8 tensor cores; answers move by more than bf16 noise. An activation read by several projections is
quantized once, in the fused op that produces it (``norm``, ``mlp``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ..families.gemma import fused

E4M3 = torch.float8_e4m3fn
E4M3_MAX = torch.finfo(E4M3).max
#: The first compute capability with FP8 tensor cores (Ada); ``torch._scaled_mm`` needs it.
FP8_MIN_CAPABILITY = (8, 9)
#: A decoder layer's projections (a global layer has no ``v_proj``: keys and values share one).
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _to_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of ``x`` scaled into the e4m3 range, and each row's float32 scale."""
    scale = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-12) / E4M3_MAX
    return (x.float() / scale).clamp(-E4M3_MAX, E4M3_MAX).to(E4M3), scale


def _rows_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_to_e4m3`` over the rows of an activation (..., K)."""
    return _to_e4m3(x.reshape(-1, x.shape[-1]))


#: Like ``fused``'s ops, in one kernel on GPU, compiled for static widths with only the sequence (dimension 1) dynamic.
to_e4m3 = fused._on_gpu(_rows_e4m3)


@dataclass
class Quantized:
    """An activation's rows in e4m3 with one float32 scale each, quantized once for every projection that reads it."""

    values: torch.Tensor  # (N, K) e4m3
    scale: torch.Tensor  # (N, 1) float32
    shape: torch.Size  # the activation's shape (..., K), N = its rows
    dtype: torch.dtype

    @staticmethod
    def of(x: torch.Tensor) -> Quantized:
        """``x`` is (1, T, K): the sequence, dimension 1, is the only dimension compiled as dynamic."""
        values, scale = to_e4m3(x)
        return Quantized(values, scale, x.shape, x.dtype)

    def __getitem__(self, index: tuple) -> Quantized:
        """``q[:, rows]`` of a (1, T, K) activation: those rows' values and scales."""
        _, rows = index
        return Quantized(self.values[rows], self.scale[rows], torch.Size((1, rows.numel(), self.shape[-1])), self.dtype)


def _norm_e4m3(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _rows_e4m3(fused._rms_norm(x, weight, eps))


def _gelu_mul_e4m3(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``fused.gelu_mul``'s result quantized by row; computed in float32 and rounded once, as the compiled op does."""
    return _rows_e4m3(fused._gelu_mul(gate.float(), up.float()).to(gate.dtype))


#: ``emulate_precision_casts`` keeps the bf16 rounding of the op output before the scale, as when the projection
#: quantized it.
norm_e4m3 = fused._on_gpu(_norm_e4m3, emulate_precision_casts=True)
gelu_mul_e4m3 = fused._on_gpu(_gelu_mul_e4m3, emulate_precision_casts=True)


def norm(module: Any, x: torch.Tensor) -> Quantized:
    """A ``Gemma4RMSNorm`` applied to ``x`` and its rows quantized, in one kernel."""
    weight = module.weight if module.with_scale else None
    values, scale = norm_e4m3(x, weight, fused.norm_eps(module))
    return Quantized(values, scale, x.shape, x.dtype)


def mlp(module: Any, x: Quantized) -> torch.Tensor:
    """A ``Gemma4TextMLP`` over a quantized input; ``down_proj``'s input is quantized as the gate is applied."""
    gate, up = module.gate_proj(x), module.up_proj(x)
    values, scale = gelu_mul_e4m3(gate, up)
    return module.down_proj(Quantized(values, scale, gate.shape, gate.dtype))


class Fp8Linear(torch.nn.Module):
    """A bias-free ``nn.Linear`` with an e4m3 weight and one scale per output feature: quantized from a bf16 linear
    at load (``Fp8Linear(linear)``) or read from a pre-quantized checkpoint (``Fp8Linear.stored``)."""

    def __init__(self, linear: torch.nn.Linear) -> None:
        super().__init__()
        if linear.bias is not None:
            raise ValueError("FP8 projections have no bias")
        self._hold(*_to_e4m3(linear.weight.detach()))

    @classmethod
    def stored(cls, weight: torch.Tensor, scale: torch.Tensor) -> Fp8Linear:
        """The projection a checkpoint holds: ``weight`` (out, in) e4m3 and ``scale`` (out, 1) float32, as
        ``_to_e4m3`` makes them."""
        module = cls.__new__(cls)
        torch.nn.Module.__init__(module)
        module._hold(weight, scale.float())
        return module

    def _hold(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        if weight.dtype != E4M3 or scale.shape != (weight.shape[0], 1):
            raise ValueError(f"an FP8 projection is an e4m3 (out, in) weight and (out, 1) scales, not {weight.dtype} "
                             f"{tuple(weight.shape)} and {tuple(scale.shape)}")
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale.t().contiguous())  # (1, out)
        self.out_features, self.in_features = weight.shape

    def forward(self, x: torch.Tensor | Quantized) -> torch.Tensor:
        q = x if isinstance(x, Quantized) else Quantized.of(x)
        out = torch._scaled_mm(q.values, self.weight.t(), scale_a=q.scale, scale_b=self.scale, out_dtype=q.dtype)
        return out.reshape(*q.shape[:-1], self.out_features)


def quantize(model: torch.nn.Module) -> int:
    """Every decoder layer's projections to ``Fp8Linear``, in place, a layer at a time (each layer's bf16 weights freed
    as it goes), and ``norm`` and ``mlp`` as the ``norm_input`` and ``mlp`` hooks of ``model`` (a ``Packed``). Returns
    how many projections were replaced. On compute capability 10.x, MXFP8 projections and hooks instead
    (``serve.mxfp8``)."""
    from . import mxfp8  # it builds on this module

    if mxfp8.applies(model):
        return mxfp8.quantize(model)
    replaced = 0
    for layer in model.layers:
        for parent in list(layer.modules()):
            for name, child in list(parent.named_children()):
                if name in PROJECTIONS and isinstance(child, torch.nn.Linear):
                    setattr(parent, name, Fp8Linear(child))
                    replaced += 1
        torch.cuda.empty_cache()
    attach(model)
    return replaced


def attach(model: torch.nn.Module) -> None:
    """``norm`` and ``mlp`` as the ``norm_input`` and ``mlp`` hooks of ``model`` (a ``Packed`` whose decoder projections
    are ``Fp8Linear``): each activation quantized once, inside the fused op that makes it."""
    model.norm_input, model.mlp = norm, mlp
