"""Weight expectations, integrity verification, and all-or-nothing loading for the MLX Gemma 4 backend.

Supports three loading modes transparently:
1. Direct BF16/FP32 load from an original Hugging Face safetensors checkpoint.
2. On-the-fly 8-bit or 4-bit quantization while streaming original HF shards (quantizing decoder linear projections
   one tensor at a time and immediately discarding BF16 source tensors).
3. Pre-quantized MLX directory load (written by ``python -m karpo_decision.backends.mlx.convert``), validated
   all-or-nothing against ``mlx_config.json`` and expected tensor names/shapes.

Embeddings, norms, ``layer_scalar``, ``readout``, and all vision weights (``vision_tower`` / ``embed_vision``) are
never quantized.

Directory integrity checks and all-or-nothing tensor validation are adapted from
``fluxcodestudio/karpo-apple-silicon`` (Copyright 2026 FluxCode Studio and contributors, Apache-2.0).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import mlx.core as mx
from safetensors import safe_open

from ...checkpoint import READOUT_FILE, READOUT_KEY, SINGLE_FILE, WEIGHTS_INDEX
from ...config import DecisionConfig
from .model import (
    DEFAULT_GROUP_SIZE,
    PROJECTIONS,
    READOUT_DTYPES,
    SUPPORTED_BITS,
    SUPPORTED_GROUP_SIZES,
    DecoderLayer,
    DenseLinear,
    Gemma4TextModel,
    Projection,
    QuantizedLinear,
    TextConfig,
    parse_text_config,
)
from .vision import (
    RGB_CHANNELS,
    ClippableLinear,
    Gemma4UnifiedVisionEmbedder,
    Gemma4VisionTower,
    UnifiedVisionConfig,
    VisionEncoderLayer,
    VisionModel,
    VisionTowerConfig,
    parse_vision_config,
)

MLX_CONFIG_FILE = "mlx_config.json"
MLX_FORMAT_VERSION = 1
HF_CONFIG_FILE = "config.json"
TOKENIZER_FILE = "tokenizer.json"
TOKENIZER_CONFIG_FILE = "tokenizer_config.json"
HF_SHARD_GLOB = "model-*.safetensors"
WEIGHTS_GLOB = "weights-*.safetensors"
PARTIAL_SUFFIX = ".partial"
TEXT_PREFIX = "language_model."
IGNORED_AUDIO_PREFIXES = ("audio_tower.", "embed_audio.")
DECODER_PROJECTION_PARTS = 6
BITS_PER_UINT32 = 32
WEIGHT_SUFFIX = "weight"
SCALES_SUFFIX = "scales"
BIASES_SUFFIX = "biases"
MLX_META_REQUIRED_KEYS = ("format_version", "bits", "group_size", "files")
MODE_PREQUANTIZED = "prequantized"
MODE_QUANTIZED_ON_THE_FLY = "quantized-on-the-fly"
MODE_BF16 = "bf16"
LAYER_NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
CLIP_BOUNDS = ("input_min", "input_max", "output_min", "output_max")


def is_mlx_directory(directory: Path) -> bool:
    """Whether ``directory`` is a pre-quantized MLX checkpoint directory."""
    return (directory / MLX_CONFIG_FILE).is_file()


def is_ignored_audio(name: str) -> bool:
    """Audio weights present in base Gemma 4 checkpoints are unused by Karpo Decision."""
    return name.startswith(IGNORED_AUDIO_PREFIXES)


def is_text_projection(name: str) -> bool:
    """Whether ``name`` is a decoder layer linear projection (the only tensors eligible for quantization)."""
    if not name.startswith(f"{TEXT_PREFIX}layers.") or not name.endswith(f".{WEIGHT_SUFFIX}"):
        return False
    parts = name.split(".")
    return len(parts) == DECODER_PROJECTION_PARTS and parts[-2] in PROJECTIONS


def _proj_shapes(prefix: str, out_dim: int, in_dim: int, bits: int | None,
                 group_size: int) -> dict[str, tuple[int, ...]]:
    if bits is None:
        return {f"{prefix}.{WEIGHT_SUFFIX}": (out_dim, in_dim)}
    if in_dim % group_size != 0:
        raise ValueError(f"projection {prefix} input dim {in_dim} is not divisible by group_size {group_size}")
    pack_factor = BITS_PER_UINT32 // bits
    return {
        f"{prefix}.{WEIGHT_SUFFIX}": (out_dim, in_dim // pack_factor),
        f"{prefix}.{SCALES_SUFFIX}": (out_dim, in_dim // group_size),
        f"{prefix}.{BIASES_SUFFIX}": (out_dim, in_dim // group_size),
    }


def expected_tensors(text_cfg: TextConfig, vision_cfg: VisionTowerConfig | UnifiedVisionConfig | None,
                     bits: int | None = None, group_size: int = DEFAULT_GROUP_SIZE) -> dict[str, tuple[int, ...]]:
    """Exact name -> shape map of every tensor required by the MLX backend (text + unquantized vision)."""
    if bits is not None and bits not in SUPPORTED_BITS:
        raise ValueError(f"quantize_bits must be one of {SUPPORTED_BITS}, got {bits!r}")
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"group_size must be one of {SUPPORTED_GROUP_SIZES}, got {group_size!r}")

    expected: dict[str, tuple[int, ...]] = {
        f"{TEXT_PREFIX}embed_tokens.weight": (text_cfg.vocab_size, text_cfg.hidden_size),
        f"{TEXT_PREFIX}norm.weight": (text_cfg.hidden_size,),
    }
    h, inter, n_heads = text_cfg.hidden_size, text_cfg.intermediate_size, text_cfg.num_attention_heads
    for i, spec in enumerate(text_cfg.layers):
        p = f"{TEXT_PREFIX}layers.{i}"
        expected[f"{p}.layer_scalar"] = (1,)
        for norm in LAYER_NORMS:
            expected[f"{p}.{norm}.weight"] = (h,)
        expected[f"{p}.self_attn.q_norm.weight"] = (spec.head_dim,)
        expected[f"{p}.self_attn.k_norm.weight"] = (spec.head_dim,)
        expected.update(_proj_shapes(f"{p}.self_attn.q_proj", n_heads * spec.head_dim, h, bits, group_size))
        expected.update(_proj_shapes(f"{p}.self_attn.k_proj", spec.num_kv_heads * spec.head_dim, h, bits, group_size))
        if not spec.use_k_eq_v:
            expected.update(_proj_shapes(f"{p}.self_attn.v_proj", spec.num_kv_heads * spec.head_dim, h,
                                         bits, group_size))
        expected.update(_proj_shapes(f"{p}.self_attn.o_proj", h, n_heads * spec.head_dim, bits, group_size))
        expected.update(_proj_shapes(f"{p}.mlp.gate_proj", inter, h, bits, group_size))
        expected.update(_proj_shapes(f"{p}.mlp.up_proj", inter, h, bits, group_size))
        expected.update(_proj_shapes(f"{p}.mlp.down_proj", h, inter, bits, group_size))

    if isinstance(vision_cfg, VisionTowerConfig):
        vh, vi, vhd = vision_cfg.hidden_size, vision_cfg.intermediate_size, vision_cfg.head_dim
        vnh, vnkv = vision_cfg.num_attention_heads, vision_cfg.num_key_value_heads
        expected["vision_tower.patch_embedder.input_proj.weight"] = (vh, RGB_CHANNELS * vision_cfg.patch_size ** 2)
        expected["vision_tower.patch_embedder.position_embedding_table"] = (2, vision_cfg.position_embedding_size, vh)
        if vision_cfg.standardize:
            expected["vision_tower.std_bias"] = (vh,)
            expected["vision_tower.std_scale"] = (vh,)
        for i in range(vision_cfg.num_hidden_layers):
            vp = f"vision_tower.encoder.layers.{i}"
            for norm in LAYER_NORMS:
                expected[f"{vp}.{norm}.weight"] = (vh,)
            expected[f"{vp}.self_attn.q_norm.weight"] = (vhd,)
            expected[f"{vp}.self_attn.k_norm.weight"] = (vhd,)
            projs = (
                (f"{vp}.self_attn.q_proj", vnh * vhd, vh),
                (f"{vp}.self_attn.k_proj", vnkv * vhd, vh),
                (f"{vp}.self_attn.v_proj", vnkv * vhd, vh),
                (f"{vp}.self_attn.o_proj", vh, vnh * vhd),
                (f"{vp}.mlp.gate_proj", vi, vh),
                (f"{vp}.mlp.up_proj", vi, vh),
                (f"{vp}.mlp.down_proj", vh, vi),
            )
            for name, out_d, in_d in projs:
                expected[f"{name}.linear.weight"] = (out_d, in_d)
                if vision_cfg.use_clipped_linears:
                    for bound in CLIP_BOUNDS:
                        expected[f"{name}.{bound}"] = ()
        expected["embed_vision.embedding_projection.weight"] = (vision_cfg.text_hidden_size, vh)
    elif isinstance(vision_cfg, UnifiedVisionConfig):
        pd, md = vision_cfg.patch_dim, vision_cfg.mm_embed_dim
        expected["embed_vision.patch_ln1.weight"] = (pd,)
        expected["embed_vision.patch_ln1.bias"] = (pd,)
        expected["embed_vision.patch_dense.weight"] = (md, pd)
        expected["embed_vision.patch_dense.bias"] = (md,)
        expected["embed_vision.patch_ln2.weight"] = (md,)
        expected["embed_vision.patch_ln2.bias"] = (md,)
        expected["embed_vision.pos_embedding"] = (vision_cfg.mm_posemb_size, 2, md)
        expected["embed_vision.pos_norm.weight"] = (md,)
        expected["embed_vision.pos_norm.bias"] = (md,)
        expected["embed_vision.multimodal_embedder.embedding_projection.weight"] = (
            vision_cfg.text_hidden_size, vision_cfg.output_proj_dims
        )
    return expected


def diff_tensors(found: dict[str, tuple[int, ...] | None], expected: dict[str, tuple[int, ...]]) -> str | None:
    """Human-readable diff between ``found`` and ``expected`` tensor maps; ``None`` when exact match."""
    missing = sorted(expected.keys() - found.keys())
    extra = sorted(found.keys() - expected.keys())
    bad_shape = sorted(
        name for name in expected.keys() & found.keys()
        if found[name] is not None and found[name] != expected[name]
    )
    parts: list[str] = []
    if missing:
        parts.append(f"{len(missing)} missing (first: {missing[0]})")
    if extra:
        parts.append(f"{len(extra)} unexpected (first: {extra[0]})")
    if bad_shape:
        first = bad_shape[0]
        parts.append(f"{len(bad_shape)} wrong shape (first: {first} is {found[first]}, expected {expected[first]})")
    return "; ".join(parts) or None


def hf_weight_files(weights_dir: Path) -> list[Path]:
    """Locate original HF safetensors files in ``weights_dir``."""
    index_path = weights_dir / WEIGHTS_INDEX
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text()).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"{index_path} has no valid weight_map")
        ordered = list(dict.fromkeys(weight_map.values()))
        files = [weights_dir / name for name in ordered]
        absent = [f.name for f in files if not f.is_file()]
        if absent:
            raise FileNotFoundError(f"{weights_dir} is missing weight shards: {', '.join(absent)}")
        return files
    shards = sorted(weights_dir.glob(HF_SHARD_GLOB))
    if shards:
        return shards
    single = weights_dir / SINGLE_FILE
    if single.is_file():
        return [single]
    raise FileNotFoundError(f"{weights_dir} has neither {WEIGHTS_INDEX}, {HF_SHARD_GLOB} shards, nor {SINGLE_FILE}")


def inspect_safetensors_headers(files: list[Path], *, ignore_audio: bool = False) -> dict[str, tuple[int, ...]]:
    """Read tensor names and shapes from safetensors headers without loading weight data; reject duplicates."""
    found: dict[str, tuple[int, ...]] = {}
    counts: Counter[str] = Counter()
    for path in files:
        try:
            with safe_open(str(path), framework="numpy") as handle:
                for name in handle.keys():  # noqa: SIM118 - safetensors handle is not directly iterable
                    if ignore_audio and is_ignored_audio(name):
                        continue
                    counts[name] += 1
                    if counts[name] == 1:
                        found[name] = tuple(handle.get_slice(name).get_shape())
        except Exception as error:
            raise ValueError(f"cannot read safetensors file {path.name}: {error}") from error
    repeated = sorted(name for name, count in counts.items() if count > 1)
    if repeated:
        raise ValueError(f"{len(repeated)} duplicate tensors across shards (first: {repeated[0]})")
    return found


def load_readout(directory: Path, decision_config: DecisionConfig, hidden_size: int) -> mx.array:
    """Load and validate ``readout.safetensors`` in ``decision_config.readout_dtype``."""
    if decision_config.readout_dtype not in READOUT_DTYPES:
        raise ValueError(f"unsupported readout_dtype {decision_config.readout_dtype!r}")
    path = directory / READOUT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{directory} has no {READOUT_FILE}")
    try:
        tensors = mx.load(str(path))
    except RuntimeError as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    weight = tensors.get(READOUT_KEY)
    expected_shape = (len(decision_config.codes), hidden_size)
    if weight is None or tuple(weight.shape) != expected_shape:
        found = "no weight tensor" if weight is None else f"shape {tuple(weight.shape)}"
        raise ValueError(f"{READOUT_FILE} has {found}, expected {expected_shape}")
    out = weight.astype(READOUT_DTYPES[decision_config.readout_dtype])
    mx.eval(out)
    return out


def _read_mlx_metadata(directory: Path) -> dict[str, Any]:
    path = directory / MLX_CONFIG_FILE
    meta = json.loads(path.read_text())
    missing = [k for k in MLX_META_REQUIRED_KEYS if k not in meta]
    if missing:
        raise ValueError(f"{path} is missing required keys: {', '.join(missing)}")
    if meta["format_version"] != MLX_FORMAT_VERSION:
        raise ValueError(f"unsupported {MLX_CONFIG_FILE} format_version {meta['format_version']!r}")
    if meta["bits"] not in SUPPORTED_BITS:
        raise ValueError(f"unsupported bits {meta['bits']!r} in {path}")
    if meta["group_size"] not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"unsupported group_size {meta['group_size']!r} in {path}")
    if not isinstance(meta["files"], list) or not meta["files"]:
        raise ValueError(f"{path} has an empty or invalid file list")
    return meta


def _take_projection(weights: dict[str, mx.array], prefix: str, bits: int | None, group_size: int) -> Projection:
    if bits is None:
        return DenseLinear(weights.pop(f"{prefix}.weight"))
    return QuantizedLinear(
        weight=weights.pop(f"{prefix}.weight"),
        scales=weights.pop(f"{prefix}.scales"),
        biases=weights.pop(f"{prefix}.biases"),
        group_size=group_size,
        bits=bits,
    )


def _as_fp32(tensor: mx.array) -> mx.array:
    out = tensor if tensor.dtype == mx.float32 else tensor.astype(mx.float32)
    mx.eval(out)
    return out


def _build_text_model(text_cfg: TextConfig, weights: dict[str, mx.array], bits: int | None,
                      group_size: int) -> Gemma4TextModel:
    embed_tokens = weights.pop(f"{TEXT_PREFIX}embed_tokens.weight")
    act_dtype = embed_tokens.dtype
    norm_weight = _as_fp32(weights.pop(f"{TEXT_PREFIX}norm.weight"))
    layers: list[DecoderLayer] = []
    for i, spec in enumerate(text_cfg.layers):
        p = f"{TEXT_PREFIX}layers.{i}"
        scalar = weights.pop(f"{p}.layer_scalar").astype(act_dtype)
        mx.eval(scalar)
        layers.append(DecoderLayer(
            spec=spec,
            n_heads=text_cfg.num_attention_heads,
            eps=text_cfg.rms_norm_eps,
            q_proj=_take_projection(weights, f"{p}.self_attn.q_proj", bits, group_size),
            k_proj=_take_projection(weights, f"{p}.self_attn.k_proj", bits, group_size),
            v_proj=None if spec.use_k_eq_v else _take_projection(weights, f"{p}.self_attn.v_proj", bits, group_size),
            o_proj=_take_projection(weights, f"{p}.self_attn.o_proj", bits, group_size),
            q_norm=_as_fp32(weights.pop(f"{p}.self_attn.q_norm.weight")),
            k_norm=_as_fp32(weights.pop(f"{p}.self_attn.k_norm.weight")),
            gate_proj=_take_projection(weights, f"{p}.mlp.gate_proj", bits, group_size),
            up_proj=_take_projection(weights, f"{p}.mlp.up_proj", bits, group_size),
            down_proj=_take_projection(weights, f"{p}.mlp.down_proj", bits, group_size),
            input_layernorm=_as_fp32(weights.pop(f"{p}.input_layernorm.weight")),
            post_attention_layernorm=_as_fp32(weights.pop(f"{p}.post_attention_layernorm.weight")),
            pre_feedforward_layernorm=_as_fp32(weights.pop(f"{p}.pre_feedforward_layernorm.weight")),
            post_feedforward_layernorm=_as_fp32(weights.pop(f"{p}.post_feedforward_layernorm.weight")),
            layer_scalar=scalar,
        ))
    return Gemma4TextModel(text_cfg, embed_tokens, layers, norm_weight)


def _take_clippable(weights: dict[str, mx.array], prefix: str, clipped: bool) -> ClippableLinear:
    w = weights.pop(f"{prefix}.linear.weight")
    if not clipped:
        return ClippableLinear(w)
    return ClippableLinear(
        w,
        input_min=weights.pop(f"{prefix}.input_min"),
        input_max=weights.pop(f"{prefix}.input_max"),
        output_min=weights.pop(f"{prefix}.output_min"),
        output_max=weights.pop(f"{prefix}.output_max"),
    )


def _build_vision_model(vision_cfg: VisionTowerConfig | UnifiedVisionConfig | None,
                        weights: dict[str, mx.array]) -> VisionModel | None:
    if vision_cfg is None:
        return None
    if isinstance(vision_cfg, VisionTowerConfig):
        clipped = vision_cfg.use_clipped_linears
        layers = []
        for i in range(vision_cfg.num_hidden_layers):
            vp = f"vision_tower.encoder.layers.{i}"
            layers.append(VisionEncoderLayer(
                n_heads=vision_cfg.num_attention_heads,
                n_kv_heads=vision_cfg.num_key_value_heads,
                head_dim=vision_cfg.head_dim,
                eps=vision_cfg.rms_norm_eps,
                q_proj=_take_clippable(weights, f"{vp}.self_attn.q_proj", clipped),
                k_proj=_take_clippable(weights, f"{vp}.self_attn.k_proj", clipped),
                v_proj=_take_clippable(weights, f"{vp}.self_attn.v_proj", clipped),
                o_proj=_take_clippable(weights, f"{vp}.self_attn.o_proj", clipped),
                q_norm=weights.pop(f"{vp}.self_attn.q_norm.weight"),
                k_norm=weights.pop(f"{vp}.self_attn.k_norm.weight"),
                gate_proj=_take_clippable(weights, f"{vp}.mlp.gate_proj", clipped),
                up_proj=_take_clippable(weights, f"{vp}.mlp.up_proj", clipped),
                down_proj=_take_clippable(weights, f"{vp}.mlp.down_proj", clipped),
                input_layernorm=weights.pop(f"{vp}.input_layernorm.weight"),
                post_attention_layernorm=weights.pop(f"{vp}.post_attention_layernorm.weight"),
                pre_feedforward_layernorm=weights.pop(f"{vp}.pre_feedforward_layernorm.weight"),
                post_feedforward_layernorm=weights.pop(f"{vp}.post_feedforward_layernorm.weight"),
            ))
        std_bias = weights.pop("vision_tower.std_bias") if vision_cfg.standardize else None
        std_scale = weights.pop("vision_tower.std_scale") if vision_cfg.standardize else None
        return Gemma4VisionTower(
            config=vision_cfg,
            input_proj=DenseLinear(weights.pop("vision_tower.patch_embedder.input_proj.weight")),
            position_embedding_table=weights.pop("vision_tower.patch_embedder.position_embedding_table"),
            layers=layers,
            embedding_projection=DenseLinear(weights.pop("embed_vision.embedding_projection.weight")),
            std_bias=std_bias,
            std_scale=std_scale,
        )
    return Gemma4UnifiedVisionEmbedder(
        config=vision_cfg,
        patch_ln1_w=weights.pop("embed_vision.patch_ln1.weight"),
        patch_ln1_b=weights.pop("embed_vision.patch_ln1.bias"),
        patch_dense=DenseLinear(
            weights.pop("embed_vision.patch_dense.weight"),
            weights.pop("embed_vision.patch_dense.bias"),
        ),
        patch_ln2_w=weights.pop("embed_vision.patch_ln2.weight"),
        patch_ln2_b=weights.pop("embed_vision.patch_ln2.bias"),
        pos_embedding=weights.pop("embed_vision.pos_embedding"),
        pos_norm_w=weights.pop("embed_vision.pos_norm.weight"),
        pos_norm_b=weights.pop("embed_vision.pos_norm.bias"),
        embedding_projection=DenseLinear(weights.pop("embed_vision.multimodal_embedder.embedding_projection.weight")),
    )


def load_model(directory: Path, decision_config: DecisionConfig, quantize_bits: int | None = None,
               group_size: int | None = None,
               ) -> tuple[Gemma4TextModel, VisionModel | None, mx.array, dict[str, Any]]:
    """Load MLX text model, optional vision model, readout matrix, and metadata (all-or-nothing)."""
    if directory.name.endswith(PARTIAL_SUFFIX):
        raise ValueError(f"{directory} is an unfinished {PARTIAL_SUFFIX} conversion directory and cannot be loaded")
    if quantize_bits is not None and quantize_bits not in SUPPORTED_BITS:
        raise ValueError(f"quantize_bits must be None or one of {SUPPORTED_BITS}, got {quantize_bits!r}")
    if group_size is not None and group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"group_size must be one of {SUPPORTED_GROUP_SIZES}, got {group_size!r}")

    prequantized = is_mlx_directory(directory)
    weights_dir = directory if prequantized else (Path(decision_config.backbone) if decision_config.backbone
                                                  else directory)
    config_path = weights_dir / HF_CONFIG_FILE
    if not config_path.is_file():
        raise FileNotFoundError(f"{weights_dir} has no {HF_CONFIG_FILE}")
    config_dict = json.loads(config_path.read_text())
    text_cfg = parse_text_config(config_dict, decision_config.attention)
    vision_cfg = parse_vision_config(config_dict)

    if prequantized:
        meta = _read_mlx_metadata(directory)
        bits = int(meta["bits"])
        gs = int(meta["group_size"])
        if quantize_bits is not None and quantize_bits != bits:
            raise ValueError(f"{directory} is already pre-quantized at {bits}-bit; got quantize_bits={quantize_bits}")
        if group_size is not None and group_size != gs:
            raise ValueError(f"{directory} is pre-quantized with group_size={gs}; got group_size={group_size}")
        listed = [directory / name for name in meta["files"]]
        absent = [f.name for f in listed if not f.is_file()]
        if absent:
            raise ValueError(f"{directory} is missing weight files listed in {MLX_CONFIG_FILE}: {', '.join(absent)}")
        disk_shards = sorted(p.name for p in directory.glob(WEIGHTS_GLOB))
        if sorted(meta["files"]) != disk_shards:
            raise ValueError(f"{directory} weight files on disk do not match {MLX_CONFIG_FILE}")
        expected = expected_tensors(text_cfg, vision_cfg, bits=bits, group_size=gs)
        found = inspect_safetensors_headers(listed, ignore_audio=False)
        problem = diff_tensors(found, expected)
        if problem:
            raise ValueError(f"{directory} failed MLX tensor integrity check: {problem}")
        readout = load_readout(directory, decision_config, text_cfg.hidden_size)
        weights: dict[str, mx.array] = {}
        try:
            for shard_path in listed:
                shard = mx.load(str(shard_path))
                for name in list(shard.keys()):
                    arr = shard.pop(name)
                    mx.eval(arr)
                    weights[name] = arr
                del shard
                mx.clear_cache()
        except RuntimeError as error:
            raise ValueError(f"{directory} contains a corrupted weight shard: {error}") from error
        for name, arr in weights.items():
            if is_text_projection(name) and arr.dtype != mx.uint32:
                raise ValueError(f"{directory}: quantized projection {name} has dtype {arr.dtype}, expected uint32")
        info = {"mode": MODE_PREQUANTIZED, "bits": bits, "group_size": gs, "model_type": text_cfg.model_type}
    else:
        bits = quantize_bits
        gs = DEFAULT_GROUP_SIZE if group_size is None else group_size
        files = hf_weight_files(weights_dir)
        expected_src = expected_tensors(text_cfg, vision_cfg, bits=None, group_size=gs)
        found_src = inspect_safetensors_headers(files, ignore_audio=True)
        problem = diff_tensors(found_src, expected_src)
        if problem:
            raise ValueError(f"{weights_dir} failed checkpoint tensor check: {problem}")
        expected = expected_tensors(text_cfg, vision_cfg, bits=bits, group_size=gs)
        readout = load_readout(directory, decision_config, text_cfg.hidden_size)
        weights = {}
        try:
            for shard_path in files:
                shard = mx.load(str(shard_path))
                for name in list(shard.keys()):
                    tensor = shard.pop(name)
                    if is_ignored_audio(name):
                        del tensor
                        continue
                    if bits is not None and is_text_projection(name):
                        packed, scales, biases = mx.quantize(tensor, group_size=gs, bits=bits)
                        mx.eval(packed, scales, biases)
                        del tensor
                        stem = name.removesuffix(WEIGHT_SUFFIX)
                        weights[name] = packed
                        weights[stem + SCALES_SUFFIX] = scales
                        weights[stem + BIASES_SUFFIX] = biases
                    else:
                        mx.eval(tensor)
                        weights[name] = tensor
                del shard
                mx.clear_cache()
        except RuntimeError as error:
            raise ValueError(f"{weights_dir} contains an unreadable weight shard: {error}") from error
        loaded_shapes = {name: tuple(arr.shape) for name, arr in weights.items()}
        problem = diff_tensors(loaded_shapes, expected)
        if problem:
            raise ValueError(f"loaded MLX weights failed integrity check: {problem}")
        info = {"mode": MODE_QUANTIZED_ON_THE_FLY if bits is not None else MODE_BF16,
                "bits": bits, "group_size": gs if bits is not None else None, "model_type": text_cfg.model_type}

    text_model = _build_text_model(text_cfg, weights, bits, gs)
    vision_model = _build_vision_model(vision_cfg, weights)
    if weights:
        raise ValueError(f"internal error: {len(weights)} unconsumed tensors (first: {min(weights)})")
    mx.clear_cache()
    return text_model, vision_model, readout, info
