"""Hooks of a Gemma ``Packed`` whose decoder layers mix NVFP4, FP8 and bf16 projections, a unit (a layer's attention
or MLP projections) at a time: a mixed-precision pre-quantized checkpoint, or a bf16 model with some units swapped for
NVFP4 ones (``benchmarks/sensitivity.py``). Each norm hands its output to the projections it feeds as they read it
(quantized once to FP4 or e4m3, or bf16), and each MLP quantizes its gate as its down projection reads it."""

from __future__ import annotations

from typing import Any

import torch

from ..families.gemma import fused
from . import fp8, nvfp4

#: The attribute marking a norm that feeds FP8 projections.
FP8_FEED = "fp8_feed"


def norm(module: Any, x: torch.Tensor) -> Any:
    if getattr(module, nvfp4.INPUT_SCALE, None) is not None:
        return nvfp4.norm(module, x)
    if getattr(module, FP8_FEED, False):
        return fp8.norm(module, x)
    return fused.norm(module, x)


def mlp(module: Any, x: Any) -> torch.Tensor:
    if isinstance(module.down_proj, nvfp4.Nvfp4Linear):
        return nvfp4.mlp(module, x)
    if isinstance(module.down_proj, fp8.Fp8Linear):
        return fp8.mlp(module, x)
    return fused.mlp(module, x)


def attach(model: Any) -> None:
    """``norm`` and ``mlp`` as the hooks of ``model``, each norm marked by the projections it feeds: NVFP4 ones
    sharing an input scale (the norm quantizes to FP4 with it), FP8 ones (to e4m3), or others (bf16)."""
    for layer in model.layers:
        attn, ffn = layer.self_attn, layer.mlp
        for norm_module, readers in ((layer.input_layernorm, (attn.q_proj, attn.k_proj, attn.v_proj)),
                                     (layer.pre_feedforward_layernorm, (ffn.gate_proj, ffn.up_proj))):
            readers = [r for r in readers if r is not None]
            norm_module._buffers.pop(nvfp4.INPUT_SCALE, None)
            setattr(norm_module, FP8_FEED, all(isinstance(r, fp8.Fp8Linear) for r in readers))
            if all(isinstance(r, nvfp4.Nvfp4Linear) for r in readers):
                scale = readers[0].input_scale
                if all(torch.equal(r.input_scale, scale) for r in readers[1:]):
                    norm_module.register_buffer(nvfp4.INPUT_SCALE, scale, persistent=False)
    model.norm_input, model.mlp = norm, mlp
