"""Native Apple Silicon MLX backend for Karpo Decision Gemma 4 checkpoints (12B ``gemma4_unified`` and 31B ``gemma4``),
supporting text and image inputs with only ``mlx`` as an optional dependency."""

from __future__ import annotations

from .decider import MLXDecider, load
from .model import DEFAULT_GROUP_SIZE, SUPPORTED_BITS, SUPPORTED_GROUP_SIZES

__all__ = ["DEFAULT_GROUP_SIZE", "MLXDecider", "SUPPORTED_BITS", "SUPPORTED_GROUP_SIZES", "load"]
