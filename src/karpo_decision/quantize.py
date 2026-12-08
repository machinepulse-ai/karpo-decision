"""Pre-quantized copies of a Gemma 4 decision checkpoint (karpo-decision-31B or -12B), which ``Decider``,
``serve.server`` and ``DecisionIndexEngine`` read as such without a flag (``prequantized``): the text decoder's linear
projections in FP8 or NVFP4, in compressed-tensors' format; every other tensor (token embeddings, norms, layer scalars,
the vision tower or image embedder) unchanged, and the readout, tokenizer and decision config copied.

    python -m karpo_decision.quantize path/to/karpo-decision-31B path/to/karpo-decision-31B-FP8 --scheme fp8
    python -m karpo_decision.quantize path/to/karpo-decision-31B path/to/karpo-decision-31B-NVFP4 --scheme nvfp4 \\
        --calibration requests.jsonl

``fp8``: each weight row scaled into e4m3 with one float32 scale, as ``--fp8`` does at load (``serve.fp8``), so the
checkpoint answers as ``--fp8`` does. No calibration.

``nvfp4``: each weight in groups of 16 inputs, FP4 values with e4m3 group scales and a float32 per-tensor scale,
rounded to nearest (no GPTQ or other search); projections that read one activation (q/k/v, gate/up) share their
per-tensor weight scale, as llm-compressor writes it and vLLM's fused projections need. Each projection's activation
scale comes from its input's absolute maximum over the calibration requests, answered by the bf16 checkpoint on its
plain path after the server's reading of a body (``serve.server.read_body``): one request per line, a System One
request body or an object with the body at ``request``. Calibrate on requests like the ones the model will answer,
never on evaluation items.

Writes into ``<target>.partial`` and renames it to ``<target>`` when done; an existing target or a leftover
``.partial`` is refused before anything is written.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import families, prequantized
from .checkpoint import READOUT_FILE
from .config import CONFIG_FILE, DecisionConfig
from .families import gemma
from .serve import fp8, nvfp4

PARTIAL_SUFFIX = ".partial"
HF_CONFIG_FILE = prequantized.HF_CONFIG_FILE
#: A calibration line's request body, when the line holds more than the body.
REQUEST_KEY = "request"
#: What Transformers writes in a safetensors header.
SAFETENSORS_METADATA = {"format": prequantized.FRAMEWORK}
CPU = "cpu"
ENCODING = "utf-8"
#: Copied as they are when the source has them.
COPIED = (READOUT_FILE, "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json",
          "tokenizer.model", "added_tokens.json", "processor_config.json", "LICENSE")
LICENSES_DIR = "licenses"
NOTICE_FILE = "NOTICE"
MODIFICATION_NOTICE = """
---
Modification notice ({name})

This folder is a quantized copy of {source}: the text decoder's linear projections were quantized to {scheme} with
karpo_decision.quantize. Token embeddings, norms, layer scalars, vision weights, the readout, the tokenizer and the
decision configuration are unchanged.
"""
#: Projections that read one activation: they share their per-tensor weight and input scales in NVFP4.
SIBLINGS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))
#: Calibration requests per ``Decider.decide`` call.
DEFAULT_BATCH = 16
WEIGHT_SUFFIX = ".weight"


def projection(name: str) -> str | None:
    """The module of a decoder projection's bf16 weight tensor, else None."""
    if not name.endswith(WEIGHT_SUFFIX):
        return None
    module = name[: -len(WEIGHT_SUFFIX)]
    return module if prequantized.PROJECTION.match(module) else None


def siblings(module: str, present: set[str]) -> list[str]:
    """The projections of ``present`` that read the same activation as ``module`` (itself included)."""
    parent, _, kind = module.rpartition(".")
    group = next((g for g in SIBLINGS if kind in g), (kind,))
    return [f"{parent}.{k}" for k in group if f"{parent}.{k}" in present]


def calibrate(source: Path, requests: Path, device: torch.device, limit: int | None = None,
              batch: int = DEFAULT_BATCH) -> tuple[dict[str, float], dict[str, int]]:
    """Each decoder projection's input absolute maximum over the requests in ``requests``, answered by the bf16
    checkpoint in ``source`` on its plain path; and how many requests and tokens that was."""
    from .decider import Decider
    from .encoding import LengthError
    from .protocol import RequestError
    from .serve.server import check_images, read_body

    decider = Decider.from_pretrained(source, device=str(device))
    if decider.quantization:
        raise ValueError(f"{source} is already quantized ({decider.quantization})")
    peaks: dict[str, torch.Tensor] = {}

    def recorder(name: str) -> Any:
        def record(_module: torch.nn.Module, args: tuple) -> None:
            peak = args[0].detach().abs().amax().float()
            peaks[name] = torch.maximum(peaks[name], peak) if name in peaks else peak
        return record

    handles = [module.register_forward_pre_hook(recorder(name))
               for name, module in decider.ckpt.backbone.named_modules() if prequantized.PROJECTION.match(name)]
    counts = {"requests": 0, "skipped": 0, "sequences": 0, "tokens": 0}
    pending: list[tuple[dict, list]] = []

    def run() -> None:
        if pending:
            decider.decide([r for r, _ in pending], [p for _, p in pending])
            pending.clear()

    try:
        with requests.open(encoding=ENCODING) as lines:
            for line in lines:
                if not line.strip():
                    continue
                if limit is not None and counts["requests"] >= limit:
                    break
                item = json.loads(line)
                body = item[REQUEST_KEY] if isinstance(item, dict) and REQUEST_KEY in item else item
                try:
                    request = read_body(body, {})
                    check_images(request)
                    plan = decider.plan(request)
                except (RequestError, LengthError, ValueError, OSError):
                    counts["skipped"] += 1
                    continue
                counts["requests"] += 1
                counts["sequences"] += len(plan)
                counts["tokens"] += sum(part.length for part in plan)
                pending.append((request, plan))
                if len(pending) == batch:
                    run()
        run()
    finally:
        for handle in handles:
            handle.remove()
    if not counts["requests"]:
        raise ValueError(f"no calibration request in {requests} could be read")
    return {name: float(peak) for name, peak in peaks.items()}, counts


def _weight_scales(files: list[Path], device: torch.device) -> dict[str, torch.Tensor]:
    """NVFP4 per-tensor weight scales: from each projection's absolute maximum, shared by siblings (the smallest
    scale, from the largest maximum)."""
    peaks: dict[str, torch.Tensor] = {}
    for path in files:
        with safe_open(str(path), prequantized.FRAMEWORK, device=str(device)) as shard:
            for name in shard.keys():  # noqa: SIM118 - safe_open has no iterator
                module = projection(name)
                if module is not None:
                    peaks[module] = shard.get_tensor(name).abs().amax().float()
    present = set(peaks)
    return {module: nvfp4.global_scale(torch.stack([peaks[s] for s in siblings(module, present)]).amax())
            for module in peaks}


def _input_scales(peaks: dict[str, float], modules: set[str], device: torch.device) -> dict[str, torch.Tensor]:
    """NVFP4 per-tensor input scales: from the largest input maximum among the projections reading one activation."""
    missing = sorted(modules - set(peaks))
    if missing:
        raise ValueError(f"calibration never reached {missing[:3]}")
    return {module: nvfp4.global_scale(torch.tensor(max(peaks[s] for s in siblings(module, modules)),
                                                    device=device))
            for module in modules}


def _quantized(module: str, weight: torch.Tensor, scheme: str, weight_scales: dict[str, torch.Tensor],
               input_scales: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The tensors a projection is stored as (compressed-tensors' names), on CPU."""
    if scheme == prequantized.FP8:
        values, scale = fp8._to_e4m3(weight)
        tensors = {prequantized.WEIGHT: values, prequantized.WEIGHT_SCALE: scale}
    else:
        packed, scales = nvfp4._quantize(weight, weight_scales[module])
        tensors = {prequantized.WEIGHT_PACKED: packed, prequantized.WEIGHT_SCALE: scales,
                   prequantized.WEIGHT_GLOBAL_SCALE: weight_scales[module],
                   prequantized.INPUT_GLOBAL_SCALE: input_scales[module]}
    return {f"{module}.{suffix}": tensor.contiguous().cpu() for suffix, tensor in tensors.items()}


def quantize(source: str | Path, target: str | Path, scheme: str, calibration: str | Path | None = None,
             limit: int | None = None, device: str = prequantized.CUDA,
             batch: int = DEFAULT_BATCH) -> dict[str, Any]:
    """A ``scheme`` copy of the decision checkpoint in ``source`` written to ``target``; returns a summary."""
    source, target, device_ = Path(source), Path(target), torch.device(device)
    partial = target.with_name(target.name + PARTIAL_SUFFIX)
    if scheme not in prequantized.SCHEMES:
        raise ValueError(f"scheme must be one of {prequantized.SCHEMES}, not {scheme!r}")
    if target.exists():
        raise ValueError(f"{target} already exists; nothing was written")
    if partial.exists():
        raise ValueError(f"{partial} is left from an unfinished run: remove it and run again")
    if (scheme == prequantized.NVFP4) != (calibration is not None):
        raise ValueError("nvfp4 needs --calibration requests; fp8 takes none")
    config = DecisionConfig.load(source)
    weights = Path(config.backbone) if config.backbone else source
    if families.of(weights) is not gemma:
        raise ValueError(f"{weights} is not a Gemma 4 backbone; pre-quantized checkpoints are Gemma 4 ones")
    if prequantized.scheme(weights) is not None:
        raise ValueError(f"{weights} is already quantized")
    files = prequantized.weight_files(weights)
    started = time.time()
    summary: dict[str, Any] = {"scheme": scheme, "source": str(source)}
    input_scales: dict[str, torch.Tensor] = {}
    weight_scales: dict[str, torch.Tensor] = {}
    if scheme == prequantized.NVFP4:
        peaks, summary["calibration"] = calibrate(source, Path(calibration), device_, limit, batch)
        gc.collect()  # the bf16 checkpoint calibrate loaded
        torch.cuda.empty_cache()
        weight_scales = _weight_scales(files, device_)
        input_scales = _input_scales(peaks, set(weight_scales), device_)
        summary["input_peaks"] = {"min": min(peaks.values()), "max": max(peaks.values())}
    partial.mkdir(parents=True)
    weight_map: dict[str, str] = {}
    total = 0
    projections = 0
    for path in files:
        out: dict[str, torch.Tensor] = {}
        with safe_open(str(path), prequantized.FRAMEWORK, device=CPU) as shard:
            for name in shard.keys():  # noqa: SIM118 - safe_open has no iterator
                tensor = shard.get_tensor(name)
                module = projection(name)
                if module is None:
                    out[name] = tensor
                    continue
                out.update(_quantized(module, tensor.to(device_), scheme, weight_scales, input_scales))
                projections += 1
        save_file(out, str(partial / path.name), metadata=SAFETENSORS_METADATA)
        weight_map.update(dict.fromkeys(out, path.name))
        total += sum(t.numel() * t.element_size() for t in out.values())
        del out
    if len(files) > 1 or files[0].name != prequantized.SINGLE_FILE:
        (partial / prequantized.WEIGHTS_INDEX).write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2)
            + "\n")
    hf_config = json.loads((weights / HF_CONFIG_FILE).read_text())
    hf_config["quantization_config"] = prequantized.config_of(scheme)
    (partial / HF_CONFIG_FILE).write_text(json.dumps(hf_config, indent=2) + "\n")
    decision = json.loads((source / CONFIG_FILE).read_text())
    decision["backbone"] = None
    (partial / CONFIG_FILE).write_text(json.dumps(decision, indent=1, ensure_ascii=False) + "\n")
    for name in COPIED:
        if (source / name).is_file():
            shutil.copy2(source / name, partial / name)
    if (source / LICENSES_DIR).is_dir():
        shutil.copytree(source / LICENSES_DIR, partial / LICENSES_DIR)
    if (source / NOTICE_FILE).is_file():
        notice = (source / NOTICE_FILE).read_text(encoding=ENCODING).rstrip("\n") + "\n"
        (partial / NOTICE_FILE).write_text(notice + MODIFICATION_NOTICE.format(
            name=target.name, source=source.name, scheme=scheme.upper()), encoding=ENCODING)
    if prequantized.scheme(partial) != scheme:
        raise ValueError(f"{partial} does not read back as {scheme}")
    partial.rename(target)
    summary.update(target=str(target), projections=projections, tensor_bytes=total, files=len(files),
                   seconds=round(time.time() - started, 1))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="the bf16 decision checkpoint")
    parser.add_argument("target", type=Path, help="the directory to write the quantized copy to")
    parser.add_argument("--scheme", choices=prequantized.SCHEMES, required=True)
    parser.add_argument("--calibration", type=Path, help="nvfp4: JSONL of calibration requests")
    parser.add_argument("--limit", type=int, help="nvfp4: read at most this many calibration requests")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH, help="calibration requests per forward pass")
    parser.add_argument("--device", default=prequantized.CUDA)
    args = parser.parse_args(argv)
    try:
        summary = quantize(args.source, args.target, args.scheme, args.calibration, args.limit, args.device,
                           args.batch)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
