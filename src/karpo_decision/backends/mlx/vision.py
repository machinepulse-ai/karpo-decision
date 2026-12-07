"""Pure-MLX Gemma 4 vision models and sliding-layer image attention (``see_whole``).

Supports both Gemma 4 vision architectures in unquantized BF16/FP32 precision:
- 31B (``gemma4``): ``Gemma4VisionModel`` (patch embedder, 2D axial RoPE, 27-layer bidirectional encoder, spatial
  pooler, optional standardization) + ``Gemma4MultimodalEmbedder`` (RMSNorm + projection).
- 12B (``gemma4_unified``): encoder-free ``Gemma4UnifiedVisionEmbedder`` (10 tensors: ``patch_ln1`` -> ``patch_dense``
  -> ``patch_ln2`` -> factorized 2D ``pos_embedding`` -> ``pos_norm`` -> RMSNorm -> projection).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from .model import (
    DEFAULT_RMS_NORM_EPS,
    MODEL_TYPE_GEMMA4,
    MODEL_TYPE_GEMMA4_UNIFIED,
    DenseLinear,
    apply_rope,
    gelu_mul,
    layer_norm,
    rms_norm,
)

RGB_CHANNELS = 3
VISION_ROPE_TYPE = "axial"
DEFAULT_VISION_ROPE_THETA = 100.0
PATCH_SCALE_FACTOR = 2.0
PATCH_SCALE_CENTER = 0.5
PAD_POSITION_ID = -1
VISION_ATTENTION_SCALE = 1.0
REQUIRED_VISION_TOWER_FIELDS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "patch_size",
    "pooling_kernel_size",
    "position_embedding_size",
)
REQUIRED_UNIFIED_VISION_FIELDS = (
    "patch_size",
    "pooling_kernel_size",
    "mm_embed_dim",
    "mm_posemb_size",
)


@dataclass(frozen=True)
class VisionTowerConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    patch_size: int
    pooling_kernel_size: int
    position_embedding_size: int
    rms_norm_eps: float
    rope_theta: float
    standardize: bool
    use_clipped_linears: bool
    text_hidden_size: int


@dataclass(frozen=True)
class UnifiedVisionConfig:
    patch_size: int
    pooling_kernel_size: int
    mm_embed_dim: int
    mm_posemb_size: int
    output_proj_dims: int
    rms_norm_eps: float
    text_hidden_size: int

    @property
    def patch_dim(self) -> int:
        return RGB_CHANNELS * (self.patch_size * self.pooling_kernel_size) ** 2


def parse_vision_config(config_dict: dict[str, Any]) -> VisionTowerConfig | UnifiedVisionConfig | None:
    """Parse ``vision_config`` from ``config.json``; returns ``None`` for text-only checkpoints."""
    vcfg = config_dict.get("vision_config")
    if not vcfg:
        return None
    text_hidden = int(config_dict["text_config"]["hidden_size"])
    model_type = config_dict.get("model_type")
    if model_type == MODEL_TYPE_GEMMA4:
        missing = [k for k in REQUIRED_VISION_TOWER_FIELDS if vcfg.get(k) is None]
        if missing:
            raise ValueError(f"vision_config is missing required fields: {', '.join(missing)}")
        rope_params = vcfg.get("rope_parameters") or {}
        rope_type = rope_params.get("rope_type", VISION_ROPE_TYPE)
        if rope_type != VISION_ROPE_TYPE:
            raise ValueError(f"Gemma 4 vision encoder supports only {VISION_ROPE_TYPE} RoPE, not {rope_type!r}")
        num_heads = int(vcfg["num_attention_heads"])
        hidden_size = int(vcfg["hidden_size"])
        head_dim = int(vcfg.get("head_dim") or hidden_size // num_heads)
        return VisionTowerConfig(
            hidden_size=hidden_size,
            intermediate_size=int(vcfg["intermediate_size"]),
            num_hidden_layers=int(vcfg["num_hidden_layers"]),
            num_attention_heads=num_heads,
            num_key_value_heads=int(vcfg.get("num_key_value_heads", num_heads)),
            head_dim=head_dim,
            patch_size=int(vcfg["patch_size"]),
            pooling_kernel_size=int(vcfg["pooling_kernel_size"]),
            position_embedding_size=int(vcfg["position_embedding_size"]),
            rms_norm_eps=float(vcfg.get("rms_norm_eps", DEFAULT_RMS_NORM_EPS)),
            rope_theta=float(rope_params.get("rope_theta", DEFAULT_VISION_ROPE_THETA)),
            standardize=bool(vcfg.get("standardize", False)),
            use_clipped_linears=bool(vcfg.get("use_clipped_linears", False)),
            text_hidden_size=text_hidden,
        )
    if model_type == MODEL_TYPE_GEMMA4_UNIFIED:
        missing = [k for k in REQUIRED_UNIFIED_VISION_FIELDS if vcfg.get(k) is None]
        if missing:
            raise ValueError(f"vision_config is missing required fields: {', '.join(missing)}")
        mm_embed_dim = int(vcfg["mm_embed_dim"])
        return UnifiedVisionConfig(
            patch_size=int(vcfg["patch_size"]),
            pooling_kernel_size=int(vcfg["pooling_kernel_size"]),
            mm_embed_dim=mm_embed_dim,
            mm_posemb_size=int(vcfg["mm_posemb_size"]),
            output_proj_dims=int(vcfg.get("output_proj_dims", mm_embed_dim)),
            rms_norm_eps=float(vcfg.get("rms_norm_eps", DEFAULT_RMS_NORM_EPS)),
            text_hidden_size=text_hidden,
        )
    raise ValueError(f"unsupported model_type for vision: {model_type!r}")


@dataclass(frozen=True)
class ClippableLinear:
    weight: mx.array
    input_min: mx.array | None = None
    input_max: mx.array | None = None
    output_min: mx.array | None = None
    output_max: mx.array | None = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.input_min is not None and self.input_max is not None:
            x = mx.clip(x, self.input_min, self.input_max)
        out = x @ self.weight.T
        if self.output_min is not None and self.output_max is not None:
            out = mx.clip(out, self.output_min, self.output_max)
        return out


@dataclass
class VisionEncoderLayer:
    n_heads: int
    n_kv_heads: int
    head_dim: int
    eps: float
    q_proj: ClippableLinear
    k_proj: ClippableLinear
    v_proj: ClippableLinear
    o_proj: ClippableLinear
    q_norm: mx.array
    k_norm: mx.array
    gate_proj: ClippableLinear
    up_proj: ClippableLinear
    down_proj: ClippableLinear
    input_layernorm: mx.array
    post_attention_layernorm: mx.array
    pre_feedforward_layernorm: mx.array
    post_feedforward_layernorm: mx.array

    def _apply_2d_rope(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        """Apply 2-D axial RoPE: split head_dim into H and W halves and rotate each half independently."""
        half = self.head_dim // 2
        y0 = apply_rope(x[..., :half], cos[:, :, None, :half], sin[:, :, None, :half])
        y1 = apply_rope(x[..., half:], cos[:, :, None, half:], sin[:, :, None, half:])
        return mx.concatenate([y0, y1], axis=-1)

    def forward(self, h: mx.array, cos: mx.array, sin: mx.array, mask: mx.array | None) -> mx.array:
        bsz, seqlen, _ = h.shape
        x = rms_norm(h, self.input_layernorm, self.eps)
        q = self.q_proj(x).reshape(bsz, seqlen, self.n_heads, self.head_dim)
        q = self._apply_2d_rope(rms_norm(q, self.q_norm, self.eps), cos, sin).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(bsz, seqlen, self.n_kv_heads, self.head_dim)
        k = self._apply_2d_rope(rms_norm(k, self.k_norm, self.eps), cos, sin).transpose(0, 2, 1, 3)
        v = rms_norm(self.v_proj(x).reshape(bsz, seqlen, self.n_kv_heads, self.head_dim), None, self.eps)
        v = v.transpose(0, 2, 1, 3)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=VISION_ATTENTION_SCALE, mask=mask)
        attn = self.o_proj(attn.transpose(0, 2, 1, 3).reshape(bsz, seqlen, -1))
        h = h + rms_norm(attn, self.post_attention_layernorm, self.eps)

        m = rms_norm(h, self.pre_feedforward_layernorm, self.eps)
        m = self.down_proj(gelu_mul(self.gate_proj(m), self.up_proj(m)))
        return h + rms_norm(m, self.post_feedforward_layernorm, self.eps)


class Gemma4VisionTower:
    """31B-style Gemma 4 vision tower + multimodal projector in MLX."""

    def __init__(self, config: VisionTowerConfig, input_proj: DenseLinear, position_embedding_table: mx.array,
                 layers: list[VisionEncoderLayer], embedding_projection: DenseLinear,
                 std_bias: mx.array | None = None, std_scale: mx.array | None = None) -> None:
        self.config = config
        self.input_proj = input_proj
        self.position_embedding_table = position_embedding_table
        self.layers = layers
        self.embedding_projection = embedding_projection
        self.std_bias = std_bias
        self.std_scale = std_scale
        spatial_dim = config.head_dim // 2
        exponents = np.arange(0, spatial_dim, 2, dtype=np.float64) / float(spatial_dim)
        self.inv_freq = mx.array((1.0 / (config.rope_theta ** exponents)).astype(np.float32), dtype=mx.float32)
        self.root_hidden_size = math.sqrt(config.hidden_size)

    def _axial_rope(self, position_ids: mx.array, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        freqs = position_ids[..., None].astype(mx.float32) * self.inv_freq
        cos_f, sin_f = mx.cos(freqs), mx.sin(freqs)
        cos = mx.concatenate([cos_f[:, :, 0], cos_f[:, :, 0], cos_f[:, :, 1], cos_f[:, :, 1]], axis=-1)
        sin = mx.concatenate([sin_f[:, :, 0], sin_f[:, :, 0], sin_f[:, :, 1], sin_f[:, :, 1]], axis=-1)
        return cos.astype(dtype), sin.astype(dtype)

    def _patch_embed(self, pixel_values: mx.array, pos_ids: mx.array, padding: mx.array | None) -> mx.array:
        dtype = self.input_proj.weight.dtype
        scaled = (PATCH_SCALE_FACTOR * (pixel_values.astype(mx.float32) - PATCH_SCALE_CENTER)).astype(dtype)
        hidden = self.input_proj(scaled)
        clamped = mx.maximum(pos_ids, 0)
        pos_emb = self.position_embedding_table[0][clamped[..., 0]] + self.position_embedding_table[1][clamped[..., 1]]
        if padding is not None:
            pos_emb = mx.where(padding[..., None], mx.array(0, dtype=pos_emb.dtype), pos_emb)
        return hidden + pos_emb

    def _encode_one(self, pixels_np: np.ndarray, pos_np: np.ndarray, *, allow_compact: bool = True) -> mx.array:
        """Encode one image ``(P, C)`` and ``(P, 2)`` into ``(soft_tokens, text_hidden)``."""
        k = self.config.pooling_kernel_size
        k_sq = k * k
        total_patches = pos_np.shape[0]
        output_length = total_patches // k_sq
        valid_mask = (pos_np != PAD_POSITION_ID).all(axis=-1)
        valid_idx = np.flatnonzero(valid_mask)
        n_valid = int(valid_idx.size)
        if n_valid == 0:
            return mx.zeros((0, self.config.text_hidden_size), dtype=self.embedding_projection.weight.dtype)

        pos_valid = pos_np[valid_idx]
        max_x = int(pos_valid[:, 0].max()) + 1
        kernel_idxs = (pos_valid[:, 0] // k) + (max_x // k) * (pos_valid[:, 1] // k)
        n_soft = n_valid // k_sq
        can_compact = (
            allow_compact
            and n_valid == n_soft * k_sq
            and n_soft > 0
            and int(kernel_idxs.max()) < n_soft
            and bool(np.all(np.bincount(kernel_idxs, minlength=n_soft) == k_sq))
        )

        if can_compact:
            # Strip padding patches before the vision encoder: identical to masked full-padded attention.
            pv = mx.array(pixels_np[valid_idx])[None]
            pids = mx.array(pos_valid.astype(np.int32))[None]
            h = self._patch_embed(pv, pids, padding=None)
            cos, sin = self._axial_rope(pids, h.dtype)
            for layer in self.layers:
                h = layer.forward(h, cos, sin, mask=None)
            order = mx.array(np.argsort(kernel_idxs, kind="stable").astype(np.int32))
            pooled = h[0][order].reshape(n_soft, k_sq, self.config.hidden_size).astype(mx.float32).mean(axis=1)
        else:
            pv = mx.array(pixels_np)[None]
            pids = mx.array(pos_np.astype(np.int32))[None]
            pad = mx.array(~valid_mask)[None]
            h = self._patch_embed(pv, pids, padding=pad)
            cos, sin = self._axial_rope(pids, h.dtype)
            attn_mask = mx.array(valid_mask)[None, None, None, :]
            for layer in self.layers:
                h = layer.forward(h, cos, sin, mask=attn_mask)
            h_valid = mx.where(pad[..., None], mx.array(0, dtype=h.dtype), h)[0].astype(mx.float32)
            weights_np = np.zeros((output_length, total_patches), dtype=np.float32)
            weights_np[kernel_idxs, valid_idx] = 1.0 / k_sq
            keep = np.flatnonzero(weights_np.any(axis=1))
            pooled = mx.array(weights_np[keep]) @ h_valid

        pooled = pooled * self.root_hidden_size
        if self.config.standardize and self.std_bias is not None and self.std_scale is not None:
            pooled = (pooled - self.std_bias.astype(mx.float32)) * self.std_scale.astype(mx.float32)
        pooled = pooled.astype(self.embedding_projection.weight.dtype)
        normed = rms_norm(pooled, None, self.config.rms_norm_eps)
        return self.embedding_projection(normed)

    def embed(self, pixel_values: np.ndarray, image_position_ids: np.ndarray) -> mx.array:
        """``(total_soft_tokens, text_hidden)`` for a batch of images ``(B, P, C)`` and ``(B, P, 2)``."""
        parts = []
        for idx in range(pixel_values.shape[0]):
            part = self._encode_one(pixel_values[idx], image_position_ids[idx])
            mx.eval(part)
            parts.append(part)
        if not parts:
            return mx.zeros((0, self.config.text_hidden_size), dtype=self.embedding_projection.weight.dtype)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


class Gemma4UnifiedVisionEmbedder:
    """12B-style encoder-free Gemma 4 vision embedder (10 tensors) in MLX."""

    def __init__(self, config: UnifiedVisionConfig, patch_ln1_w: mx.array, patch_ln1_b: mx.array,
                 patch_dense: DenseLinear, patch_ln2_w: mx.array, patch_ln2_b: mx.array,
                 pos_embedding: mx.array, pos_norm_w: mx.array, pos_norm_b: mx.array,
                 embedding_projection: DenseLinear) -> None:
        self.config = config
        self.patch_ln1_w, self.patch_ln1_b = patch_ln1_w, patch_ln1_b
        self.patch_dense = patch_dense
        self.patch_ln2_w, self.patch_ln2_b = patch_ln2_w, patch_ln2_b
        self.pos_embedding = pos_embedding
        self.pos_norm_w, self.pos_norm_b = pos_norm_w, pos_norm_b
        self.embedding_projection = embedding_projection

    def embed(self, pixel_values: np.ndarray, image_position_ids: np.ndarray) -> mx.array:
        """``(total_soft_tokens, text_hidden)`` for merged patches ``(B, P, patch_dim)`` and ``(B, P, 2)``."""
        non_pad = (image_position_ids != PAD_POSITION_ID).all(axis=-1)
        valid_pixels = pixel_values[non_pad]
        valid_pos = image_position_ids[non_pad]
        dtype = self.patch_dense.weight.dtype
        if valid_pixels.shape[0] == 0:
            return mx.zeros((0, self.config.text_hidden_size), dtype=dtype)

        x = mx.array(valid_pixels).astype(dtype)
        h = layer_norm(x, self.patch_ln1_w, self.patch_ln1_b)
        h = self.patch_dense(h)
        h = layer_norm(h, self.patch_ln2_w, self.patch_ln2_b)

        pos = mx.array(valid_pos.astype(np.int32))
        clamped = mx.maximum(pos, 0)
        valid_x = (pos[:, 0] != PAD_POSITION_ID).astype(self.pos_embedding.dtype)[:, None]
        valid_y = (pos[:, 1] != PAD_POSITION_ID).astype(self.pos_embedding.dtype)[:, None]
        pos_embs = self.pos_embedding[clamped[:, 0], 0] * valid_x + self.pos_embedding[clamped[:, 1], 1] * valid_y
        h = layer_norm(h + pos_embs, self.pos_norm_w, self.pos_norm_b)

        proj_dtype = self.embedding_projection.weight.dtype
        h = rms_norm(h.astype(proj_dtype), None, self.config.rms_norm_eps)
        return self.embedding_projection(h)


VisionModel = Gemma4VisionTower | Gemma4UnifiedVisionEmbedder


@dataclass(frozen=True)
class ImageSpanPlan:
    """Each image's soft-token rows in a pack, for bidirectional image attention in sliding layers."""

    rows: mx.array  # (total_soft_tokens,) int32
    spans: tuple[tuple[int, int], ...]  # (start, end) pack rows per image
    keys: tuple[mx.array, ...]  # (n_keys,) int32 key row indices per image
    masks: tuple[mx.array, ...]  # (end - start, n_keys) bool per image


def plan_images(input_ids: Any, bounds: list[int], segments: Any, positions: Any, soft_token_id: int,
                window: int) -> ImageSpanPlan:
    """Build MLX ``ImageSpanPlan`` reusing ``families.gemma.vision.plan_images`` on CPU."""
    import torch

    from ...families.gemma import vision as gemma_vision

    pt_plan = gemma_vision.plan_images(input_ids, bounds, segments, positions, soft_token_id, window,
                                       torch.device("cpu"))
    return ImageSpanPlan(
        rows=mx.array(pt_plan.rows.numpy().astype(np.int32)),
        spans=tuple(pt_plan.spans),
        keys=tuple(mx.array(k.numpy().astype(np.int32)) for k in pt_plan.keys),
        masks=tuple(mx.array(m.numpy()) for m in pt_plan.masks),
    )


def see_whole(out: mx.array, query: mx.array, key: mx.array, value: mx.array, plan: ImageSpanPlan) -> mx.array:
    """Recompute each image's soft-token rows in a sliding layer so they see their whole image.

    ``out`` and ``query`` have shape ``(1, n_heads, T, head_dim)``; ``key`` and ``value`` have shape
    ``(1, n_kv_heads, T, head_dim)``.
    """
    parts = []
    for (s, e), key_rows, mask in zip(plan.spans, plan.keys, plan.masks, strict=True):
        q = query[:, :, s:e, :]
        kk = key[:, :, key_rows, :]
        vv = value[:, :, key_rows, :]
        seen = mx.fast.scaled_dot_product_attention(q, kk, vv, scale=VISION_ATTENTION_SCALE, mask=mask)
        parts.append(seen)
    updated = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
    out[:, :, plan.rows, :] = updated.astype(out.dtype)
    return out
