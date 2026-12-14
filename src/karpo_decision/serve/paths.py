"""The opt-in serving paths each backbone ``model_type`` runs: ``fp8`` (``serve.fp8``, ``serve.qwen_fp8``), ``graphs``
(CUDA graphs, with or without ``fp8``: ``serve.graphs``, ``serve.qwen_graphs``) and ``triton_attention``
(``families.gemma.triton_attention``). Read from the checkpoint's files, before any weights load. A pre-quantized
checkpoint (``prequantized``) runs its own FP8, NVFP4 or mixed projections: ``fp8`` is refused for it, and so is the
MLX backend."""

from __future__ import annotations

from pathlib import Path

import torch

from ..config import DecisionConfig
from ..families import model_type
from ..families.qwen import MODEL_TYPE as QWEN
from ..prequantized import CUDA, MIXED, NVFP4, checkpoint_scheme

#: The names of the opt-in paths, also the engine's options.
FP8, GRAPHS, TRITON_ATTENTION = "fp8", "graphs", "triton_attention"
#: The names of the paths a server runs, by FP8 and graphs.
PLAIN_PATH, GRAPHS_PATH, FP8_PATH, FP8_GRAPHS_PATH = "plain", "graphs", "fp8", "fp8-graphs"
NVFP4_PATH, NVFP4_GRAPHS_PATH = "nvfp4", "nvfp4-graphs"
MIXED_PATH, MIXED_GRAPHS_PATH = "nvfp4-fp8", "nvfp4-fp8-graphs"
#: Supported inference backends.
BACKEND_TORCH = "torch"
BACKEND_MLX = "mlx"
BACKENDS = (BACKEND_TORCH, BACKEND_MLX)
#: Backbone ``model_type`` values supported by ``backend="mlx"``.
MLX_MODELS = frozenset({"gemma4", "gemma4_unified"})

GEMMA_PATHS = frozenset({FP8, GRAPHS, TRITON_ATTENTION})
PATHS: dict[str, frozenset[str]] = {
    "gemma4": GEMMA_PATHS,
    "gemma4_unified": GEMMA_PATHS,
    QWEN: frozenset({FP8, GRAPHS}),
}


def backbone_type(checkpoint: str | Path) -> str:
    """The ``model_type`` of the checkpoint's backbone: its ``backbone`` directory when it is not yet trained, else
    its own."""
    return model_type(DecisionConfig.load(checkpoint).backbone or checkpoint)


def require(checkpoint: str | Path, fp8: bool = False, triton_attention: bool = False,
            graphs: bool = False, backend: str = BACKEND_TORCH,
            device: torch.device | str | None = None) -> frozenset[str]:
    """The opt-in paths of the checkpoint's backbone; ValueError when ``fp8``, ``triton_attention`` or ``graphs`` is
    asked of a backbone, backend or device that does not run it."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    name = backbone_type(checkpoint)
    quantized = checkpoint_scheme(checkpoint)
    if quantized and fp8:
        raise ValueError(f"the checkpoint's projections are already {quantized}: fp8 quantizes a bf16 checkpoint at "
                         "load")
    if quantized and backend == BACKEND_MLX:
        raise ValueError(f"backend={BACKEND_MLX!r} reads bf16 checkpoints, not {quantized} ones")
    if backend == BACKEND_MLX:
        for path, asked in ((FP8, fp8), (TRITON_ATTENTION, triton_attention), (GRAPHS, graphs)):
            if asked:
                raise ValueError(f"{path} is not supported for backend={BACKEND_MLX!r}")
        if name not in MLX_MODELS:
            raise ValueError(f"backend={BACKEND_MLX!r} is not supported for {name} checkpoints")
        return frozenset()
    if fp8 and name == QWEN and device is not None and torch.device(device).type != CUDA:
        raise ValueError(f"fp8 requires CUDA for Qwen3.5 checkpoints, got {device}")
    supported = PATHS.get(name, frozenset())
    for path, asked in ((FP8, fp8), (TRITON_ATTENTION, triton_attention), (GRAPHS, graphs)):
        if asked and path not in supported:
            raise ValueError(f"{path} is not supported for {name} checkpoints")
    return supported


def path_name(fp8: bool, captured: bool, quantization: str | None = None) -> str:
    """The name of the path a server runs: ``fp8`` for FP8 projections (made at load, or a pre-quantized FP8
    checkpoint's), ``quantization`` for a pre-quantized checkpoint's scheme, ``captured`` for CUDA graphs."""
    if quantization == NVFP4:
        return NVFP4_GRAPHS_PATH if captured else NVFP4_PATH
    if quantization == MIXED:
        return MIXED_GRAPHS_PATH if captured else MIXED_PATH
    if fp8 or quantization:
        return FP8_GRAPHS_PATH if captured else FP8_PATH
    return GRAPHS_PATH if captured else PLAIN_PATH
