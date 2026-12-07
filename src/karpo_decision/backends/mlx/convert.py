"""Offline converter writing a pre-quantized MLX copy of a Karpo Decision Gemma 4 checkpoint (12B or 31B).

    python -m karpo_decision.backends.mlx.convert path/to/checkpoint path/to/checkpoint-mlx-4bit --bits 4

Quantizes only the text decoder linear projections (``q/k/v/o/gate/up/down_proj``) to 8-bit or 4-bit affine MLX format.
Token embeddings, norms, ``layer_scalar``, ``readout``, and all vision weights (31B ``vision_tower`` +
``embed_vision``, 12B ``embed_vision``) stay unquantized for fidelity.

Writes into ``<target>.partial``, verifies every written tensor name and shape against ``expected_tensors``, writes
``mlx_config.json`` last, and atomically renames ``<target>.partial`` to ``<target>``. Any existing ``<target>`` or
leftover ``<target>.partial`` is refused before anything is written.

Atomic ``.partial`` staging and integrity verification are adapted from ``fluxcodestudio/karpo-apple-silicon``
(Copyright 2026 FluxCode Studio and contributors, Apache-2.0).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx

from ...checkpoint import READOUT_FILE
from ...config import CONFIG_FILE, DecisionConfig
from ...families import gemma
from .model import DEFAULT_GROUP_SIZE, SUPPORTED_BITS, SUPPORTED_GROUP_SIZES, parse_text_config
from .vision import parse_vision_config
from .weights import (
    BIASES_SUFFIX,
    HF_CONFIG_FILE,
    MLX_CONFIG_FILE,
    MLX_FORMAT_VERSION,
    PARTIAL_SUFFIX,
    SCALES_SUFFIX,
    TOKENIZER_CONFIG_FILE,
    TOKENIZER_FILE,
    WEIGHT_SUFFIX,
    diff_tensors,
    expected_tensors,
    hf_weight_files,
    inspect_safetensors_headers,
    is_ignored_audio,
    is_mlx_directory,
    is_text_projection,
    load_readout,
)

DEFAULT_CONVERT_BITS = 8
SHARD_NAME_TEMPLATE = "weights-{idx:05d}.safetensors"
NOTICE_FILE = "NOTICE"
REQUIRED_FILES = (CONFIG_FILE, READOUT_FILE, TOKENIZER_FILE, TOKENIZER_CONFIG_FILE)
COPY_REQUIRED_FILES = (READOUT_FILE, TOKENIZER_FILE, TOKENIZER_CONFIG_FILE)
OPTIONAL_TOKENIZER_FILES = ("chat_template.jinja", "special_tokens_map.json", "tokenizer.model",
                            "added_tokens.json", "processor_config.json")
LICENSE_FILES = ("LICENSE", NOTICE_FILE, "licenses")

MODIFICATION_NOTICE = """\
---
Modification notice ({name})

This folder is a quantized MLX conversion of {source_name}. The text decoder linear
projections were quantized to {bits} bits (group size {group_size}) with
karpo_decision.backends.mlx.convert. Token embeddings, norms, layer scalars, readout
weights, vision weights, tokenizer, chat template, and decision configuration remain
unquantized/unchanged.
"""


def convert(source: str | Path, target: str | Path, bits: int = DEFAULT_CONVERT_BITS,
            group_size: int = DEFAULT_GROUP_SIZE) -> Path:
    """Convert a Karpo Decision Gemma 4 checkpoint in ``source`` to a pre-quantized MLX directory at ``target``."""
    source, target = Path(source), Path(target)
    partial = target.with_name(target.name + PARTIAL_SUFFIX)

    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {bits!r}")
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"group_size must be one of {SUPPORTED_GROUP_SIZES}, got {group_size!r}")
    if target.exists():
        raise ValueError(f"{target} already exists; nothing was written")
    if partial.exists():
        raise ValueError(f"{partial} is left from an unfinished run: remove it and run again")
    if is_mlx_directory(source):
        raise ValueError(f"{source} is already a converted MLX directory ({MLX_CONFIG_FILE} present)")

    absent = [name for name in REQUIRED_FILES if not (source / name).is_file()]
    if absent:
        raise FileNotFoundError(f"{source} is missing required files: {', '.join(absent)}")

    decision_config = DecisionConfig.load(source)
    if decision_config.template not in gemma.TEMPLATES:
        raise ValueError(f"template {decision_config.template!r} is not a Gemma block layout "
                         f"({', '.join(gemma.TEMPLATES)})")
    weights_dir = Path(decision_config.backbone) if decision_config.backbone else source
    config_path = weights_dir / HF_CONFIG_FILE
    if not config_path.is_file():
        raise FileNotFoundError(f"{weights_dir} has no {HF_CONFIG_FILE}")
    config_dict = json.loads(config_path.read_text())
    text_cfg = parse_text_config(config_dict, decision_config.attention)
    vision_cfg = parse_vision_config(config_dict)

    # Validate readout and every source tensor name/shape BEFORE creating .partial or writing anything.
    load_readout(source, decision_config, text_cfg.hidden_size)
    files = hf_weight_files(weights_dir)
    expected_src = expected_tensors(text_cfg, vision_cfg, bits=None, group_size=group_size)
    found_src = inspect_safetensors_headers(files, ignore_audio=True)
    problem = diff_tensors(found_src, expected_src)
    if problem:
        raise ValueError(f"{weights_dir} does not hold the tensors expected for conversion: {problem}")
    expected_out = expected_tensors(text_cfg, vision_cfg, bits=bits, group_size=group_size)

    partial.mkdir(parents=True)
    written_shapes: dict[str, tuple[int, ...]] = {}
    shard_names: list[str] = []
    for idx, shard_path in enumerate(files, start=1):
        out_tensors: dict[str, mx.array] = {}
        shard = mx.load(str(shard_path))
        for name in list(shard.keys()):
            tensor = shard.pop(name)
            if is_ignored_audio(name):
                del tensor
                continue
            if is_text_projection(name):
                packed, scales, biases = mx.quantize(tensor, group_size=group_size, bits=bits)
                mx.eval(packed, scales, biases)
                del tensor
                stem = name.removesuffix(WEIGHT_SUFFIX)
                out_tensors[name] = packed
                out_tensors[stem + SCALES_SUFFIX] = scales
                out_tensors[stem + BIASES_SUFFIX] = biases
            else:
                mx.eval(tensor)
                out_tensors[name] = tensor
        del shard
        if out_tensors:
            shard_name = SHARD_NAME_TEMPLATE.format(idx=idx)
            mx.save_safetensors(str(partial / shard_name), out_tensors)
            shard_names.append(shard_name)
            for name, arr in out_tensors.items():
                written_shapes[name] = tuple(arr.shape)
            del out_tensors
            mx.clear_cache()

    problem = diff_tensors(written_shapes, expected_out)
    if problem:
        raise ValueError(f"written copy in {partial} failed integrity check: {problem}. "
                         "Remove it before running again.")

    # Copy metadata, config (from weights_dir if backbone was external), readout, and tokenizer files.
    shutil.copy2(config_path, partial / HF_CONFIG_FILE)
    for name in COPY_REQUIRED_FILES:
        shutil.copy2(source / name, partial / name)
    for name in OPTIONAL_TOKENIZER_FILES:
        src_file = source / name
        if src_file.is_file():
            shutil.copy2(src_file, partial / name)
    # Persist decision_config with backbone=None since the converted directory is self-contained.
    dec_dict = json.loads((source / CONFIG_FILE).read_text())
    dec_dict["backbone"] = None
    (partial / CONFIG_FILE).write_text(json.dumps(dec_dict, indent=1, ensure_ascii=False) + "\n")

    for name in LICENSE_FILES:
        src_item = source / name
        if src_item.is_dir():
            shutil.copytree(src_item, partial / name)
        elif src_item.is_file():
            shutil.copy2(src_item, partial / name)
    notice_path = partial / NOTICE_FILE
    if notice_path.is_file():
        upstream = notice_path.read_text(encoding="utf-8").rstrip("\n")
        notice_path.write_text(
            upstream + "\n\n" + MODIFICATION_NOTICE.format(
                name=target.name, source_name=source.name, bits=bits, group_size=group_size
            ),
            encoding="utf-8",
        )

    # Write mlx_config.json LAST before atomic rename.
    meta = {
        "format_version": MLX_FORMAT_VERSION,
        "model_type": text_cfg.model_type,
        "bits": bits,
        "group_size": group_size,
        "files": shard_names,
        "tensor_count": len(written_shapes),
    }
    (partial / MLX_CONFIG_FILE).write_text(json.dumps(meta, indent=2) + "\n")
    partial.rename(target)
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="original Karpo Decision Gemma 4 checkpoint directory")
    parser.add_argument("target", type=Path, help="output directory for the pre-quantized MLX checkpoint")
    parser.add_argument("--bits", type=int, choices=SUPPORTED_BITS, default=DEFAULT_CONVERT_BITS,
                        help="quantization bit width (4 or 8)")
    parser.add_argument("--group-size", type=int, choices=SUPPORTED_GROUP_SIZES, default=DEFAULT_GROUP_SIZE,
                        help="affine quantization group size (default: 64)")
    args = parser.parse_args(argv)
    try:
        out = convert(args.source, args.target, bits=args.bits, group_size=args.group_size)
        print(f"wrote {out}", flush=True)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
