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
rounded to nearest (no GPTQ); projections that read one activation (q/k/v, gate/up) share their per-tensor weight
scale, as llm-compressor writes it and vLLM's fused projections need. Each projection's activation scale comes from
its input's absolute maximum over the calibration requests, answered by the bf16 checkpoint on its plain path after
the server's reading of a body (``serve.server.read_body``): one request per line, a System One request body or an
object with the body at ``request``. Calibrate on requests like the ones the model will answer, never on evaluation
items. ``--statistics`` keeps what calibration measured in a file, so that other options reuse it without the bf16
forward passes. Options, all off by default:

- ``--weight-scales mse``: each group's e4m3 scale chosen among codes around its absolute-maximum one, the one with
  the least squared error over the group (some of the group's largest values may clip);
- ``--clip P``: activation scales at the P-th percentile of the inputs' 16-input group maxima instead of their
  maximum (groups above it saturate);
- ``--smooth ALPHA``: SmoothQuant's migration of activation outliers into weights, per input channel
  s = max|X|^ALPHA / max|W|^(1 - ALPHA), folded into the norms before q/k/v and gate/up and into up_proj's rows for
  down_proj (o_proj's input, after the value norm, is left as it is): the bf16 function is unchanged;
- ``--fp8-units 12.attn,30.mlp``: those units (a layer's attention or MLP projections) stored in FP8 as ``fp8`` stores
  them, the rest in NVFP4, under compressed-tensors' mixed-precision format.

Writes into ``<target>.partial`` and renames it to ``<target>`` when done; an existing target or a leftover
``.partial`` is refused before anything is written.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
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
#: A smoothed copy's notice: the norms SmoothQuant changed (``smooth``) are named.
SMOOTHED_MODIFICATION_NOTICE = """
---
Modification notice ({name})

This folder is a quantized copy of {source}: the text decoder's linear projections were quantized to {scheme} with
karpo_decision.quantize. With SmoothQuant (alpha {alpha}), the weights of each layer's input_layernorm and
pre_feedforward_layernorm were divided by per-channel factors that the projections reading them absorb. Token
embeddings, the other norms, layer scalars, vision weights, the readout, the tokenizer and the decision configuration
are unchanged.
"""
#: Projections that read one activation: they share their per-tensor weight and input scales in NVFP4.
SIBLINGS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))
#: Calibration requests per ``Decider.decide`` call.
DEFAULT_BATCH = 16
WEIGHT_SUFFIX = ".weight"
#: How NVFP4 weight group scales are chosen: from each group's absolute maximum, or, among ``MSE_STEPS`` e4m3 codes
#: around that scale, the one with the least squared error over the group.
ABSMAX, MSE = "absmax", "mse"
WEIGHT_SCALES = (ABSMAX, MSE)
#: The codes tried around the absolute-maximum group scale: three below (the group's largest values clipped) to five
#: above (its largest value near code 4, finer steps under it).
MSE_STEPS = range(-3, 6)
#: The smallest and largest positive e4m3 codes (2^-9 and 448; 0x7F is NaN).
E4M3_FIRST_CODE, E4M3_TOP_CODE = 0x01, 0x7E
#: Histograms of an activation's 16-input group maxima (``clip``): log2 of the maximum, ``BINS_PER_OCTAVE`` bins per
#: octave from 2^LOWEST_OCTAVE to 2^-LOWEST_OCTAVE.
LOWEST_OCTAVE, BINS_PER_OCTAVE = -32, 16
BINS = -2 * LOWEST_OCTAVE * BINS_PER_OCTAVE
PERCENT = 100.0
#: A layer's two units: its attention projections and its MLP's (``--fp8-units 12.attn,12.mlp``).
ATTENTION, MLP = "attn", "mlp"
BLOCKS = {"self_attn": ATTENTION, "mlp": MLP}
#: The activations SmoothQuant smooths, by the norm or projection its factors fold into: a layer's attention input
#: (input_layernorm, read by q/k/v), its MLP input (pre_feedforward_layernorm, read by gate/up) and its MLP's down input
#: (up_proj's rows, read by down_proj).
ATTENTION_IN, MLP_IN, MLP_DOWN = "input_layernorm", "pre_feedforward_layernorm", "mlp_down"
SMOOTHED_BY = {"q_proj": ATTENTION_IN, "k_proj": ATTENTION_IN, "v_proj": ATTENTION_IN, "gate_proj": MLP_IN,
               "up_proj": MLP_IN, "down_proj": MLP_DOWN}
UP_PROJ = "up_proj"
#: SmoothQuant's floor on maxima and on factors.
SMOOTH_FLOOR = 1e-5
LAYER = re.compile(r"^(?P<layer>(?:model\.)?language_model\.layers\.(?P<index>\d+))\.(?P<block>self_attn|mlp)"
                   r"\.(?P<kind>\w+)$")


@dataclass
class Statistics:
    """What calibration measured of each decoder projection's input: its absolute maximum, its absolute maximum per
    channel, and a histogram of its 16-input group maxima (``BINS`` bins); and how many requests and tokens that
    was."""

    peaks: dict[str, float]
    channels: dict[str, torch.Tensor]
    groups: dict[str, torch.Tensor]
    counts: dict[str, int]

    def save(self, path: Path) -> None:
        torch.save(asdict(self), path)

    @staticmethod
    def load(path: Path) -> Statistics:
        return Statistics(**torch.load(path))


def projection(name: str) -> str | None:
    """The module of a decoder projection's bf16 weight tensor, else None."""
    if not name.endswith(WEIGHT_SUFFIX):
        return None
    module = name[: -len(WEIGHT_SUFFIX)]
    return module if prequantized.PROJECTION.match(module) else None


def unit(module: str) -> str:
    """The unit of a decoder projection: ``<layer index>.attn`` or ``<layer index>.mlp``."""
    parsed = LAYER.match(module)
    return f"{parsed['index']}.{BLOCKS[parsed['block']]}"


def siblings(module: str, present: set[str]) -> list[str]:
    """The projections of ``present`` that read the same activation as ``module`` (itself included)."""
    parent, _, kind = module.rpartition(".")
    group = next((g for g in SIBLINGS if kind in g), (kind,))
    return [f"{parent}.{k}" for k in group if f"{parent}.{k}" in present]


def _bins(peaks: torch.Tensor) -> torch.Tensor:
    """The histogram bins of group maxima."""
    octaves = torch.log2(peaks.clamp(min=2.0 ** LOWEST_OCTAVE)) - LOWEST_OCTAVE
    return (octaves * BINS_PER_OCTAVE).long().clamp(0, BINS - 1)


def clipped_peak(histogram: torch.Tensor, percentile: float) -> float:
    """The group maximum under which ``percentile`` percent of a histogram's groups fall (the upper edge of its bin)."""
    cumulative = histogram.double().cumsum(0)
    index = int((cumulative >= cumulative[-1] * percentile / PERCENT).nonzero()[0])
    return 2.0 ** ((index + 1) / BINS_PER_OCTAVE + LOWEST_OCTAVE)


def calibrate(source: Path, requests: Path, device: torch.device, limit: int | None = None,
              batch: int = DEFAULT_BATCH) -> Statistics:
    """Each decoder projection's input statistics over the requests in ``requests``, answered by the bf16 checkpoint
    in ``source`` on its plain path."""
    from .decider import Decider
    from .encoding import LengthError
    from .protocol import RequestError
    from .serve.server import check_images, read_body

    decider = Decider.from_pretrained(source, device=str(device))
    if decider.quantization:
        raise ValueError(f"{source} is already quantized ({decider.quantization})")
    channels: dict[str, torch.Tensor] = {}
    groups: dict[str, torch.Tensor] = {}

    def recorder(name: str) -> Any:
        def record(_module: torch.nn.Module, args: tuple) -> None:
            x = args[0].detach().reshape(-1, args[0].shape[-1]).abs()  # in its own dtype: the maxima are exact
            channel = x.amax(0).float()
            channels[name] = torch.maximum(channels[name], channel) if name in channels else channel
            peaks = x.reshape(x.shape[0], -1, nvfp4.GROUP).amax(-1).float()
            counted = torch.bincount(_bins(peaks).flatten(), minlength=BINS)
            groups[name] = groups[name] + counted if name in groups else counted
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
    return Statistics({name: float(c.max()) for name, c in channels.items()},
                      {name: c.cpu() for name, c in channels.items()}, {name: g.cpu() for name, g in groups.items()},
                      counts)


def _weights(files: list[Path], device: torch.device, wanted: set[str]) -> Iterator[tuple[str, str, torch.Tensor]]:
    """(tensor name, projection module, weight on ``device``) of the projections in ``wanted``."""
    for path in files:
        with safe_open(str(path), prequantized.FRAMEWORK, device=str(device)) as shard:
            for name in shard.keys():  # noqa: SIM118 - safe_open has no iterator
                module = projection(name)
                if module in wanted:
                    yield name, module, shard.get_tensor(name)


def smoothing(files: list[Path], statistics: Statistics, alpha: float, device: torch.device,
              modules: set[str]) -> dict[str, torch.Tensor]:
    """SmoothQuant's per-channel factors, s = max|X|^alpha / max|W|^(1 - alpha), of each activation the projections
    in ``modules`` read, by the norm or projection the factors fold into (``<layer>.input_layernorm``,
    ``<layer>.pre_feedforward_layernorm``, ``<layer>.mlp_down``); o_proj's input (after the value norm) has none."""
    columns = {module: weight.abs().amax(0).float() for _, module, weight in _weights(files, device, modules)}
    readers: dict[str, list[str]] = {}
    for module in sorted(modules):
        parsed = LAYER.match(module)
        if parsed["kind"] in SMOOTHED_BY:
            readers.setdefault(f"{parsed['layer']}.{SMOOTHED_BY[parsed['kind']]}", []).append(module)
    factors = {}
    for key, reading in readers.items():
        x = torch.stack([statistics.channels[m].to(device) for m in reading]).amax(0)
        w = torch.stack([columns[m] for m in reading]).amax(0)
        factors[key] = (x.clamp(min=SMOOTH_FLOOR).pow(alpha) / w.clamp(min=SMOOTH_FLOOR).pow(1 - alpha)).clamp(
            min=SMOOTH_FLOOR)
    return factors


def smooth(name: str, tensor: torch.Tensor, factors: dict[str, torch.Tensor]) -> torch.Tensor:
    """``tensor`` (the source's ``name``) with the smoothing ``factors`` folded in, in float32: a norm weight divided
    by its activation's factors, a projection's columns multiplied by its input's, up_proj's rows divided by the down
    input's. ``tensor`` itself where no factor applies."""
    module = name.removesuffix(WEIGHT_SUFFIX)
    if module in factors:  # a norm whose output is smoothed
        return tensor.float() / factors[module]
    parsed = LAYER.match(module)
    if parsed is None or parsed["kind"] not in SMOOTHED_BY or name == module:
        return tensor
    out = tensor
    columns = factors.get(f"{parsed['layer']}.{SMOOTHED_BY[parsed['kind']]}")
    if columns is not None:
        out = out.float() * columns[None, :]
    rows = factors.get(f"{parsed['layer']}.{MLP_DOWN}") if parsed["kind"] == UP_PROJ else None
    if rows is not None:
        out = out.float() / rows[:, None]
    return out


def weight_global_scales(files: list[Path], device: torch.device, modules: set[str],
                         factors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """NVFP4 per-tensor weight scales of ``modules`` (smoothed by ``factors``): from each projection's absolute
    maximum, shared by siblings (the smallest scale, from the largest maximum)."""
    peaks = {module: smooth(name, weight, factors).abs().amax().float()
             for name, module, weight in _weights(files, device, modules)}
    present = set(peaks)
    return {module: nvfp4.global_scale(torch.stack([peaks[s] for s in siblings(module, present)]).amax())
            for module in peaks}


def input_global_scales(statistics: Statistics, modules: set[str], device: torch.device,
                        factors: dict[str, torch.Tensor], clip: float | None) -> dict[str, torch.Tensor]:
    """NVFP4 per-tensor input scales: from the largest input maximum among the projections reading one activation,
    after smoothing (``factors``), or at ``clip`` percent of its group maxima."""
    missing = sorted(modules - set(statistics.peaks))
    if missing:
        raise ValueError(f"calibration never reached {missing[:3]}")
    scales = {}
    for module in modules:
        parsed = LAYER.match(module)
        key = f"{parsed['layer']}.{SMOOTHED_BY.get(parsed['kind'], '')}"
        reading = siblings(module, modules)
        if key in factors:
            peak = max(float((statistics.channels[s].to(device) / factors[key]).max()) for s in reading)
        elif clip is not None:
            peak = max(clipped_peak(statistics.groups[s], clip) for s in reading)
        else:
            peak = max(statistics.peaks[s] for s in reading)
        scales[module] = nvfp4.global_scale(torch.tensor(peak, device=device))
    return scales


def quantize_mse(x: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``nvfp4._quantize`` with each group's e4m3 scale chosen among ``MSE_STEPS`` codes around its absolute-maximum
    scale, the one with the least squared error over the group."""
    rows, width = x.shape
    groups = x.float().reshape(rows, width // nvfp4.GROUP, nvfp4.GROUP)
    base = (groups.abs().amax(-1) * (scale / nvfp4.FP4_MAX)).clamp(max=nvfp4.E4M3_MAX).to(nvfp4.E4M3)
    base = base.view(torch.uint8).int()
    best = None
    for step in MSE_STEPS:
        codes_of_scale = (base + step).clamp(E4M3_FIRST_CODE, E4M3_TOP_CODE).to(torch.uint8)
        wide = codes_of_scale.view(nvfp4.E4M3).float()
        codes = nvfp4._codes(groups * (scale / wide)[..., None])
        error = (groups - nvfp4.decode(codes) * (wide / scale)[..., None]).square().sum(-1)
        if best is None:
            best = [error, codes, codes_of_scale]
            continue
        better = error < best[0]
        best = [torch.where(better, error, best[0]), torch.where(better[..., None], codes, best[1]),
                torch.where(better, codes_of_scale, best[2])]
    codes = best[1].reshape(rows, width)
    return codes[:, 0::nvfp4.PACK] | (codes[:, 1::nvfp4.PACK] << nvfp4.NIBBLE_BITS), best[2].view(nvfp4.E4M3)


def quantized_tensors(module: str, weight: torch.Tensor, scheme: str, weight_scales: dict[str, torch.Tensor],
                      input_scales: dict[str, torch.Tensor], weight_mode: str = ABSMAX) -> dict[str, torch.Tensor]:
    """The tensors a projection is stored as (compressed-tensors' names), on CPU."""
    if scheme == prequantized.FP8:
        values, scale = fp8._to_e4m3(weight)
        tensors = {prequantized.WEIGHT: values, prequantized.WEIGHT_SCALE: scale}
    else:
        packed, scales = (quantize_mse if weight_mode == MSE else nvfp4._quantize)(weight, weight_scales[module])
        tensors = {prequantized.WEIGHT_PACKED: packed, prequantized.WEIGHT_SCALE: scales,
                   prequantized.WEIGHT_GLOBAL_SCALE: weight_scales[module],
                   prequantized.INPUT_GLOBAL_SCALE: input_scales[module]}
    return {f"{module}.{suffix}": tensor.contiguous().cpu() for suffix, tensor in tensors.items()}


def quantize(source: str | Path, target: str | Path, scheme: str, calibration: str | Path | None = None,
             limit: int | None = None, device: str = prequantized.CUDA, batch: int = DEFAULT_BATCH, *,
             statistics: str | Path | None = None, weight_scales: str = ABSMAX, clip: float | None = None,
             smoothing_alpha: float | None = None, fp8_units: Iterable[str] = ()) -> dict[str, Any]:
    """A ``scheme`` copy of the decision checkpoint in ``source`` written to ``target``; returns a summary. NVFP4
    options: ``statistics`` (a file of calibration statistics: read when it exists, else written after calibrating),
    ``weight_scales`` (``absmax`` or ``mse``), ``clip`` (input scales at this percentile of the group maxima),
    ``smoothing_alpha`` (SmoothQuant's migration strength), ``fp8_units`` (units kept in FP8: ``<layer>.attn``,
    ``<layer>.mlp``)."""
    source, target, device_ = Path(source), Path(target), torch.device(device)
    partial = target.with_name(target.name + PARTIAL_SUFFIX)
    fp8_units = set(fp8_units)
    if scheme not in prequantized.SCHEMES:
        raise ValueError(f"scheme must be one of {prequantized.SCHEMES}, not {scheme!r}")
    if target.exists():
        raise ValueError(f"{target} already exists; nothing was written")
    if partial.exists():
        raise ValueError(f"{partial} is left from an unfinished run: remove it and run again")
    stats_path = Path(statistics) if statistics is not None else None
    have_stats = stats_path is not None and stats_path.exists()
    if scheme == prequantized.FP8 and (calibration is not None or have_stats):
        raise ValueError("fp8 takes no calibration")
    if scheme == prequantized.NVFP4 and calibration is None and not have_stats:
        raise ValueError("nvfp4 needs --calibration requests or --statistics from an earlier calibration")
    if scheme == prequantized.FP8 and (weight_scales != ABSMAX or clip is not None or smoothing_alpha is not None
                                       or fp8_units):
        raise ValueError("weight scales, clipping, smoothing and FP8 units are NVFP4 options")
    if weight_scales not in WEIGHT_SCALES:
        raise ValueError(f"weight scales must be one of {WEIGHT_SCALES}, not {weight_scales!r}")
    if clip is not None and smoothing_alpha is not None:
        raise ValueError("clipping reads the calibration's unsmoothed group maxima: use it without smoothing")
    config = DecisionConfig.load(source)
    weights = Path(config.backbone) if config.backbone else source
    if families.of(weights) is not gemma:
        raise ValueError(f"{weights} is not a Gemma 4 backbone; pre-quantized checkpoints are Gemma 4 ones")
    if prequantized.scheme(weights) is not None:
        raise ValueError(f"{weights} is already quantized")
    files = prequantized.weight_files(weights)
    modules = set()
    for path in files:
        with safe_open(str(path), prequantized.FRAMEWORK) as shard:
            modules |= {m for m in map(projection, shard.keys()) if m is not None}
    unknown = sorted(fp8_units - {unit(m) for m in modules})
    if unknown:
        raise ValueError(f"no such units: {unknown[:3]} (units are <layer>.{ATTENTION} and <layer>.{MLP})")
    fp8_modules = {m for m in modules if unit(m) in fp8_units}
    nvfp4_modules = modules - fp8_modules if scheme == prequantized.NVFP4 else set()
    started = time.time()
    summary: dict[str, Any] = {"scheme": scheme, "source": str(source)}
    input_scales: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    factors: dict[str, torch.Tensor] = {}
    if scheme == prequantized.NVFP4:
        if have_stats:
            stats = Statistics.load(stats_path)
        else:
            stats = calibrate(source, Path(calibration), device_, limit, batch)
            gc.collect()  # the bf16 checkpoint calibrate loaded
            torch.cuda.empty_cache()
            if stats_path is not None:
                stats.save(stats_path)
        summary["calibration"] = stats.counts
        if smoothing_alpha is not None:
            factors = smoothing(files, stats, smoothing_alpha, device_, nvfp4_modules)
        scales = weight_global_scales(files, device_, nvfp4_modules, factors)
        input_scales = input_global_scales(stats, nvfp4_modules, device_, factors, clip)
        summary["input_peaks"] = {"min": min(stats.peaks.values()), "max": max(stats.peaks.values())}
        summary["options"] = {"weight_scales": weight_scales, "clip": clip, "smoothing_alpha": smoothing_alpha,
                              "fp8_units": sorted(fp8_units, key=lambda u: (int(u.split(".")[0]), u))}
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
                    norm = name.removesuffix(WEIGHT_SUFFIX) in factors
                    out[name] = smooth(name, tensor.to(device_), factors).to(tensor.dtype).cpu() if norm else tensor
                    continue
                if module in nvfp4_modules:
                    out.update(quantized_tensors(module, smooth(name, tensor.to(device_), factors), prequantized.NVFP4,
                                          scales, input_scales, weight_scales))
                else:
                    out.update(quantized_tensors(module, tensor.to(device_), prequantized.FP8, scales, input_scales))
                projections += 1
        save_file(out, str(partial / path.name), metadata=SAFETENSORS_METADATA)
        weight_map.update(dict.fromkeys(out, path.name))
        total += sum(t.numel() * t.element_size() for t in out.values())
        del out
    if len(files) > 1 or files[0].name != prequantized.SINGLE_FILE:
        (partial / prequantized.WEIGHTS_INDEX).write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2)
            + "\n")
    written = prequantized.MIXED if fp8_modules and nvfp4_modules else scheme
    hf_config = json.loads((weights / HF_CONFIG_FILE).read_text())
    hf_config["quantization_config"] = prequantized.config_of(written, fp8_modules, nvfp4_modules)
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
        template = MODIFICATION_NOTICE if smoothing_alpha is None else SMOOTHED_MODIFICATION_NOTICE
        (partial / NOTICE_FILE).write_text(notice + template.format(
            name=target.name, source=source.name, scheme=written.upper(), alpha=smoothing_alpha), encoding=ENCODING)
    if prequantized.scheme(partial) != written:
        raise ValueError(f"{partial} does not read back as {written}")
    partial.rename(target)
    summary.update(target=str(target), written=written, projections=projections, fp8_projections=len(fp8_modules),
                   tensor_bytes=total, files=len(files), seconds=round(time.time() - started, 1))
    return summary


def units(text: str) -> list[str]:
    return [u.strip() for u in text.split(",") if u.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="the bf16 decision checkpoint")
    parser.add_argument("target", type=Path, help="the directory to write the quantized copy to")
    parser.add_argument("--scheme", choices=prequantized.SCHEMES, required=True)
    parser.add_argument("--calibration", type=Path, help="nvfp4: JSONL of calibration requests")
    parser.add_argument("--limit", type=int, help="nvfp4: read at most this many calibration requests")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH, help="calibration requests per forward pass")
    parser.add_argument("--statistics", type=Path,
                        help="nvfp4: calibration statistics file, read when it exists, else written")
    parser.add_argument("--weight-scales", choices=WEIGHT_SCALES, default=ABSMAX,
                        help="nvfp4: group scales from the absolute maximum or by least squared error")
    parser.add_argument("--clip", type=float, help="nvfp4: input scales at this percentile of the group maxima")
    parser.add_argument("--smooth", type=float, help="nvfp4: SmoothQuant migration strength (alpha)")
    parser.add_argument("--fp8-units", type=units, default=[],
                        help="nvfp4: units kept in FP8, comma-separated <layer>.attn / <layer>.mlp")
    parser.add_argument("--device", default=prequantized.CUDA)
    args = parser.parse_args(argv)
    try:
        summary = quantize(args.source, args.target, args.scheme, args.calibration, args.limit, args.device,
                           args.batch, statistics=args.statistics, weight_scales=args.weight_scales, clip=args.clip,
                           smoothing_alpha=args.smooth, fp8_units=args.fp8_units)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
