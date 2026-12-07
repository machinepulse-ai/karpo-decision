"""The opt-in serving paths each backbone ``model_type`` runs: ``fp8`` (``serve.fp8``, ``serve.qwen_fp8``), ``graphs``
(CUDA graphs, with or without ``fp8``: ``serve.graphs``, ``serve.qwen_graphs``) and ``triton_attention``
(``families.gemma.triton_attention``). Read from the checkpoint's files, before any weights load."""

from __future__ import annotations

from pathlib import Path

from ..config import DecisionConfig
from ..families import model_type

#: The names of the opt-in paths, also the engine's options.
FP8, GRAPHS, TRITON_ATTENTION = "fp8", "graphs", "triton_attention"
#: The names of the paths a server runs, by FP8 and graphs.
PLAIN_PATH, GRAPHS_PATH, FP8_PATH, FP8_GRAPHS_PATH = "plain", "graphs", "fp8", "fp8-graphs"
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
    "qwen3_5": frozenset({FP8, GRAPHS}),
}


def backbone_type(checkpoint: str | Path) -> str:
    """The ``model_type`` of the checkpoint's backbone: its ``backbone`` directory when it is not yet trained, else
    its own."""
    return model_type(DecisionConfig.load(checkpoint).backbone or checkpoint)


def require(checkpoint: str | Path, fp8: bool = False, triton_attention: bool = False,
            graphs: bool = False, backend: str = BACKEND_TORCH) -> frozenset[str]:
    """The opt-in paths of the checkpoint's backbone; ValueError when ``fp8``, ``triton_attention`` or ``graphs`` is
    asked of a backbone or backend that does not run it."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    name = backbone_type(checkpoint)
    if backend == BACKEND_MLX:
        for path, asked in ((FP8, fp8), (TRITON_ATTENTION, triton_attention), (GRAPHS, graphs)):
            if asked:
                raise ValueError(f"{path} is not supported for backend={BACKEND_MLX!r}")
        if name not in MLX_MODELS:
            raise ValueError(f"backend={BACKEND_MLX!r} is not supported for {name} checkpoints")
        return frozenset()
    supported = PATHS.get(name, frozenset())
    for path, asked in ((FP8, fp8), (TRITON_ATTENTION, triton_attention), (GRAPHS, graphs)):
        if asked and path not in supported:
            raise ValueError(f"{path} is not supported for {name} checkpoints")
    return supported


def path_name(fp8: bool, captured: bool) -> str:
    """The name of the path a server runs: ``fp8`` for FP8 projections, ``captured`` for CUDA graphs."""
    if fp8:
        return FP8_GRAPHS_PATH if captured else FP8_PATH
    return GRAPHS_PATH if captured else PLAIN_PATH
