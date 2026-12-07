"""Pure-MLX Gemma 4 text model (``gemma4`` 31B and ``gemma4_unified`` 12B), depending only on ``mlx``.

Re-expresses Transformers' ``Gemma4TextModel`` / ``Gemma4UnifiedTextModel`` layers directly on ``mlx.core`` arrays
(BF16/FP32 dense projections or 8-bit/4-bit affine-quantized decoder projections), with float32 RMS norms, exact
Gemma 4 RoPE (default sliding, proportional global), ``gelu_pytorch_tanh`` MLP, and ``layer_scalar``.

Certain design patterns (last-layer marker-only readout and chunked score flushing) are adapted from
``fluxcodestudio/karpo-apple-silicon`` (Copyright 2026 FluxCode Studio and contributors, Apache-2.0).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...config import Attention

SLIDING, GLOBAL = "sliding_attention", "full_attention"
MODEL_TYPE_GEMMA4 = "gemma4"
MODEL_TYPE_GEMMA4_UNIFIED = "gemma4_unified"
SUPPORTED_MODEL_TYPES = (MODEL_TYPE_GEMMA4, MODEL_TYPE_GEMMA4_UNIFIED)
SUPPORTED_BITS = (4, 8)
SUPPORTED_GROUP_SIZES = (32, 64, 128)
DEFAULT_GROUP_SIZE = 64
ACTIVATION = "gelu_pytorch_tanh"
BIDIRECTIONAL_ALL = "all"
DEFAULT_RMS_NORM_EPS = 1e-6
DEFAULT_LAYER_NORM_EPS = 1e-5
DEFAULT_ROPE_TYPE = "default"
PROPORTIONAL_ROPE_TYPE = "proportional"
SUPPORTED_ROPE_TYPES = (DEFAULT_ROPE_TYPE, PROPORTIONAL_ROPE_TYPE)
DEFAULT_ROPE_FACTOR = 1.0
FULL_ROTARY_FACTOR = 1.0
REQUIRED_TEXT_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "sliding_window",
    "layer_types",
    "rope_parameters",
)
#: Token rows per MLP chunk; keeps 32k-token MLP activations under ~2 GB on 31B without overhead on short inputs.
MLP_CHUNK = 2048
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
READOUT_DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16}


@dataclass(frozen=True)
class LayerSpec:
    layer_type: str
    head_dim: int
    num_kv_heads: int
    use_k_eq_v: bool


@dataclass(frozen=True)
class TextConfig:
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    sliding_window: int
    rms_norm_eps: float
    final_logit_softcapping: float | None
    layers: tuple[LayerSpec, ...]
    rope: dict[str, tuple[float, float]]  # layer_type -> (rope_theta, partial_rotary_factor)


def _per_layer_overrides(text: dict[str, Any]) -> dict[int, dict[str, Any]]:
    raw = text.get("per_layer_config") or {}
    overrides: dict[int, dict[str, Any]] = {}
    for key, values in raw.items():
        try:
            idx = int(key)
        except (TypeError, ValueError):
            continue
        if isinstance(values, dict):
            overrides[idx] = values
    return overrides


def parse_text_config(config_dict: dict[str, Any], attention: Attention) -> TextConfig:
    """Validate a Gemma 4 ``config.json`` dictionary and build ``TextConfig``."""
    model_type = config_dict.get("model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(f"MLX backend supports {', '.join(SUPPORTED_MODEL_TYPES)}, not {model_type!r}")
    text = config_dict.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("config.json has no text_config")
    if text.get("hidden_size_per_layer_input") or text.get("num_kv_shared_layers") or text.get("enable_moe_block"):
        raise ValueError("per-layer embeddings, shared key-value layers and expert blocks are not supported")
    if text.get("attention_bias"):
        raise ValueError("attention_bias is not supported")
    if text.get("use_bidirectional_attention") == BIDIRECTIONAL_ALL:
        raise ValueError(f"use_bidirectional_attention={BIDIRECTIONAL_ALL!r} is not supported")
    activation = text.get("hidden_activation", ACTIVATION)
    if activation != ACTIVATION:
        raise ValueError(f"only {ACTIVATION} MLP activation is supported, not {activation!r}")

    missing = [k for k in REQUIRED_TEXT_FIELDS if text.get(k) is None]
    if missing:
        raise ValueError(f"text_config is missing required fields: {', '.join(missing)}")

    layer_types = list(text["layer_types"])
    num_layers = int(text["num_hidden_layers"])
    if len(layer_types) != num_layers:
        raise ValueError(f"{len(layer_types)} layer_types for {num_layers} layers")
    unknown = set(layer_types) - {SLIDING, GLOBAL}
    if unknown:
        raise ValueError(f"unknown layer types: {', '.join(sorted(unknown))}")
    if attention == "bidirectional" and layer_types[-1] != GLOBAL:
        raise ValueError("pruning the last layer needs a global last layer")

    default_head_dim = int(text["head_dim"])
    default_kv_heads = int(text["num_key_value_heads"])
    attention_k_eq_v = bool(text.get("attention_k_eq_v", False))
    overrides = _per_layer_overrides(text)
    global_head_dim = text.get("global_head_dim")
    num_global_kv = text.get("num_global_key_value_heads")

    specs: list[LayerSpec] = []
    for idx, kind in enumerate(layer_types):
        override = overrides.get(idx)
        if override is not None:
            hd = int(override.get("head_dim", default_head_dim))
            kv = int(override.get("num_key_value_heads", default_kv_heads))
        elif kind == GLOBAL:
            hd = int(global_head_dim) if global_head_dim is not None else default_head_dim
            kv = int(num_global_kv) if (num_global_kv is not None and attention_k_eq_v) else default_kv_heads
        else:
            hd = default_head_dim
            kv = default_kv_heads
        specs.append(LayerSpec(kind, hd, kv, attention_k_eq_v and kind == GLOBAL))

    rope: dict[str, tuple[float, float]] = {}
    for kind, params in text["rope_parameters"].items():
        if not isinstance(params, dict):
            continue
        rope_type = params.get("rope_type", DEFAULT_ROPE_TYPE)
        if rope_type not in SUPPORTED_ROPE_TYPES or params.get("factor", DEFAULT_ROPE_FACTOR) != DEFAULT_ROPE_FACTOR:
            raise ValueError(f"the {kind} layers' rotary type {rope_type!r} is not supported")
        fraction = (float(params.get("partial_rotary_factor", FULL_ROTARY_FACTOR))
                    if rope_type == PROPORTIONAL_ROPE_TYPE else FULL_ROTARY_FACTOR)
        rope[kind] = (float(params["rope_theta"]), fraction)
    missing_rope = set(layer_types) - rope.keys()
    if missing_rope:
        raise ValueError(f"rope_parameters has no entry for {', '.join(sorted(missing_rope))}")

    cap = text.get("final_logit_softcapping")
    return TextConfig(
        model_type=model_type,
        vocab_size=int(text["vocab_size"]),
        hidden_size=int(text["hidden_size"]),
        intermediate_size=int(text["intermediate_size"]),
        num_hidden_layers=num_layers,
        num_attention_heads=int(text["num_attention_heads"]),
        sliding_window=int(text["sliding_window"]),
        rms_norm_eps=float(text.get("rms_norm_eps", DEFAULT_RMS_NORM_EPS)),
        final_logit_softcapping=None if cap is None else float(cap),
        layers=tuple(specs),
        rope=rope,
    )


def rms_norm(x: mx.array, weight: mx.array | None, eps: float) -> mx.array:
    """Gemma 4 RMSNorm: normalized and scaled in float32, cast back to ``x.dtype``."""
    w = None if weight is None else (weight if weight.dtype == mx.float32 else weight.astype(mx.float32))
    return mx.fast.rms_norm(x.astype(mx.float32), w, eps).astype(x.dtype)


def layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float = DEFAULT_LAYER_NORM_EPS) -> mx.array:
    """LayerNorm in float32, cast back to ``x.dtype`` (matches PyTorch ``nn.LayerNorm``)."""
    return mx.fast.layer_norm(x.astype(mx.float32), weight.astype(mx.float32), bias.astype(mx.float32), eps).astype(
        x.dtype
    )


@dataclass(frozen=True)
class DenseLinear:
    weight: mx.array
    bias: mx.array | None = None

    def __call__(self, x: mx.array) -> mx.array:
        out = x @ self.weight.T
        return out if self.bias is None else out + self.bias


@dataclass(frozen=True)
class QuantizedLinear:
    weight: mx.array
    scales: mx.array
    biases: mx.array
    group_size: int
    bits: int

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x, self.weight, scales=self.scales, biases=self.biases,
            transpose=True, group_size=self.group_size, bits=self.bits,
        )


Projection = DenseLinear | QuantizedLinear


def rotary_frequencies(head_dim: int, base: float, fraction: float) -> np.ndarray:
    """Gemma 4 rotary inverse frequencies for half a head: the first ``fraction`` rotate, the rest are 0."""
    rotated = int(fraction * head_dim // 2)
    exponents = np.arange(0, 2 * rotated, 2, dtype=np.float64) / float(head_dim)
    active = (1.0 / (float(base) ** exponents)).astype(np.float32)
    if rotated == head_dim // 2:
        return active
    return np.concatenate([active, np.zeros(head_dim // 2 - rotated, dtype=np.float32)])


def rotary_tables(positions: mx.array, head_dim: int, base: float, fraction: float,
                  dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """``(T, head_dim // 2)`` half-head cosines and sines for ``positions`` (1-D), angles computed in float32."""
    freqs = mx.array(rotary_frequencies(head_dim, base, fraction), dtype=mx.float32)
    angles = positions.astype(mx.float32)[:, None] * freqs[None, :]
    return mx.cos(angles).astype(dtype), mx.sin(angles).astype(dtype)


@partial(mx.compile, shapeless=True)
def _rope_half(x1: mx.array, x2: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply rotary position embeddings to ``(..., head_dim)`` with half- or full-head ``cos``/``sin``."""
    half = x.shape[-1] // 2
    cos_h = cos[..., :half] if cos.shape[-1] == x.shape[-1] else cos
    sin_h = sin[..., :half] if sin.shape[-1] == x.shape[-1] else sin
    return _rope_half(x[..., :half], x[..., half:], cos_h, sin_h)


@partial(mx.compile, shapeless=True)
def gelu_mul(gate: mx.array, up: mx.array) -> mx.array:
    """``gelu_pytorch_tanh(gate) * up`` with the tanh gate computed in float32 (matching PyTorch in bf16)."""
    return nn.gelu_approx(gate.astype(mx.float32)).astype(gate.dtype) * up


@partial(mx.compile, shapeless=True)
def _add_scale(h: mx.array, x: mx.array, scale: mx.array) -> mx.array:
    return (h + x) * scale


@dataclass
class DecoderLayer:
    spec: LayerSpec
    n_heads: int
    eps: float
    q_proj: Projection
    k_proj: Projection
    v_proj: Projection | None
    o_proj: Projection
    q_norm: mx.array
    k_norm: mx.array
    gate_proj: Projection
    up_proj: Projection
    down_proj: Projection
    input_layernorm: mx.array
    post_attention_layernorm: mx.array
    pre_feedforward_layernorm: mx.array
    post_feedforward_layernorm: mx.array
    layer_scalar: mx.array

    def _mlp_block(self, h: mx.array) -> mx.array:
        x = rms_norm(h, self.pre_feedforward_layernorm, self.eps)
        hidden = gelu_mul(self.gate_proj(x), self.up_proj(x))
        return rms_norm(self.down_proj(hidden), self.post_feedforward_layernorm, self.eps)

    def _mlp(self, h: mx.array) -> mx.array:
        rows = h.shape[0]
        if rows <= MLP_CHUNK:
            return self._mlp_block(h)
        parts: list[mx.array] = []
        for start in range(0, rows, MLP_CHUNK):
            part = self._mlp_block(h[start:start + MLP_CHUNK])
            mx.eval(part)
            parts.append(part)
        return mx.concatenate(parts, axis=0)

    def _kv(self, x: mx.array, cos: mx.array, sin: mx.array) -> tuple[mx.array, mx.array]:
        rows, hd = x.shape[0], self.spec.head_dim
        raw_k = self.k_proj(x).reshape(rows, self.spec.num_kv_heads, hd)
        raw_v = raw_k if self.v_proj is None else self.v_proj(x).reshape(rows, self.spec.num_kv_heads, hd)
        key = apply_rope(rms_norm(raw_k, self.k_norm, self.eps), cos[:, None, :], sin[:, None, :])
        val = rms_norm(raw_v, None, self.eps)
        return key.transpose(1, 0, 2)[None], val.transpose(1, 0, 2)[None]

    def _q(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        rows, hd = x.shape[0], self.spec.head_dim
        q = self.q_proj(x).reshape(rows, self.n_heads, hd)
        q = apply_rope(rms_norm(q, self.q_norm, self.eps), cos[:, None, :], sin[:, None, :])
        return q.transpose(1, 0, 2)[None]

    def forward(self, h: mx.array, cos: mx.array, sin: mx.array, plan: Any, causal_global: bool,
                window: int, markers_only: bool = False) -> mx.array:
        from .attention import global_attend, global_attend_markers, sliding_attend

        source = rms_norm(h, self.input_layernorm, self.eps)
        key, value = self._kv(source, cos, sin)
        if markers_only:
            markers = plan.markers
            h = h[markers]
            q = self._q(source[markers], cos[markers], sin[markers])
            attended = global_attend_markers(q, key, value, plan)
        else:
            q = self._q(source, cos, sin)
            if self.spec.layer_type == SLIDING:
                attended = sliding_attend(q, key, value, plan, window)
            else:
                attended = global_attend(q, key, value, plan, causal=causal_global)
        attended = attended[0].transpose(1, 0, 2).reshape(h.shape[0], -1)
        out = self.o_proj(attended)
        h = h + rms_norm(out, self.post_attention_layernorm, self.eps)
        scale = self.layer_scalar if self.layer_scalar.dtype == h.dtype else self.layer_scalar.astype(h.dtype)
        return _add_scale(h, self._mlp(h), scale)


class Gemma4TextModel:
    """Pure-MLX Gemma 4 text backbone over packed block layouts."""

    def __init__(self, config: TextConfig, embed_tokens: mx.array, layers: Sequence[DecoderLayer],
                 norm_weight: mx.array) -> None:
        self.config = config
        self.embed_tokens = embed_tokens
        self.layers = list(layers)
        self.norm_weight = norm_weight
        self.embed_scale = mx.array(math.sqrt(config.hidden_size), dtype=embed_tokens.dtype)

    def forward(self, input_ids: mx.array, positions: mx.array, plan: Any, attention: Attention,
                image_features: mx.array | None = None) -> mx.array:
        """Final-normed hidden states ``(M, hidden)`` at the readout markers in pack order."""
        causal_global = attention == "causal"
        prune_last = attention == "bidirectional"
        h = self.embed_tokens[input_ids] * self.embed_scale
        if image_features is not None:
            if plan.images is None:
                raise ValueError("image features supplied without an image plan")
            if image_features.shape[0] != plan.images.rows.shape[0]:
                raise ValueError(f"{plan.images.rows.shape[0]} soft tokens for {image_features.shape[0]} image "
                                 "features")
            h[plan.images.rows] = image_features.astype(h.dtype)

        tables: dict[tuple[str, int], tuple[mx.array, mx.array]] = {}
        for layer in self.layers:
            key = (layer.spec.layer_type, layer.spec.head_dim)
            if key not in tables:
                base, frac = self.config.rope[layer.spec.layer_type]
                tables[key] = rotary_tables(positions, layer.spec.head_dim, base, frac, h.dtype)

        body_layers = self.layers[:-1] if prune_last else self.layers
        # Pipeline up to 2 layers asynchronously on short/medium packs to hide Python dispatch overhead;
        # keep strict per-layer evaluation on long packs (> MLP_CHUNK) so 32k peak memory never grows.
        pipeline = h.shape[0] <= MLP_CHUNK
        prev_h: mx.array | None = None
        for layer in body_layers:
            cos, sin = tables[(layer.spec.layer_type, layer.spec.head_dim)]
            h = layer.forward(h, cos, sin, plan, causal_global, self.config.sliding_window)
            if pipeline:
                mx.async_eval(h)
                if prev_h is not None:
                    mx.eval(prev_h)
                prev_h = h
            else:
                mx.eval(h)

        if prune_last:
            last = self.layers[-1]
            cos, sin = tables[(last.spec.layer_type, last.spec.head_dim)]
            h = last.forward(h, cos, sin, plan, causal_global, self.config.sliding_window, markers_only=True)
        else:
            h = h[plan.markers]
        return rms_norm(h, self.norm_weight, self.config.rms_norm_eps)
