"""Pre-quantized checkpoints: a Gemma 4 decision checkpoint whose text decoder projections are stored in FP8 or NVFP4
(``karpo_decision.quantize`` writes them), every other tensor as in the original. Its ``config.json`` carries a
compressed-tensors ``quantization_config`` (the format llm-compressor writes and vLLM, SGLang and Transformers read),
which ``scheme`` reads before any weight loads:

- ``fp8``: ``float-quantized``, e4m3 weights with one float32 scale per output feature, activations scaled per row as
  they arrive (``serve.fp8``, the projections ``--fp8`` makes at load);
- ``nvfp4``: ``nvfp4-pack-quantized``, FP4 weights and activations in groups of 16 with e4m3 group scales and float32
  per-tensor scales, the activations' calibrated (``serve.nvfp4``);
- ``nvfp4-fp8``: ``mixed-precision``, one group of each, whose targets name whole units (a layer's attention or MLP
  projections) by regular expression (``serve.mixed``).

``load_backbone`` builds the backbone with its parameters on the meta device (no memory) and its buffers as
Transformers makes them, then reads the checkpoint's tensors one at a time straight onto the device: the projections
into ``Fp8Linear`` or ``Nvfp4Linear`` modules (by their config group), every other tensor into its parameter or
buffer, in ``dtype``. The
bf16 projections never exist, so the backbone takes about its quantized size in memory from the start.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from . import families
from .config import DecisionConfig
from .families import gemma

QUANT_METHOD = "compressed-tensors"
FP8, NVFP4 = "fp8", "nvfp4"
SCHEMES = (FP8, NVFP4)
#: NVFP4 projections with some units (a layer's attention or MLP projections) kept in FP8: two config groups, under
#: compressed-tensors' mixed-precision format.
MIXED, MIXED_FORMAT = "nvfp4-fp8", "mixed-precision"
REGEX_PREFIX = "re:"
#: What a checkpoint without a scheme stores (``weights`` in a server's health and an engine's provenance).
BF16 = "bf16"
#: compressed-tensors' state of a checkpoint whose tensors are stored quantized, and the observer of its scales.
STATUS, OBSERVER = "compressed", "minmax"
HF_CONFIG_FILE = "config.json"
#: safetensors' framework name for torch tensors.
FRAMEWORK = "pt"
CUDA, META = "cuda", "meta"
#: The attention the backbone is built with, as ``families.gemma.load_backbone`` builds it.
ATTENTION = "sdpa"
#: The prefix of tensor names saved from the conditional-generation model (llm-compressor's output, for one); the
#: backbone's own names are without it.
GENERATION_PREFIX = "model."
#: The compressed-tensors format of each scheme.
FORMATS = {FP8: "float-quantized", NVFP4: "nvfp4-pack-quantized"}
#: The quantization arguments of each scheme (weights, input activations) that loading relies on.
ARGUMENTS = {
    FP8: ({"num_bits": 8, "type": "float", "strategy": "channel", "symmetric": True, "dynamic": False},
          {"num_bits": 8, "type": "float", "strategy": "token", "symmetric": True, "dynamic": True}),
    NVFP4: ({"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16, "symmetric": True,
             "dynamic": False},
            {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16, "symmetric": True,
             "dynamic": "local"}),
}
#: The suffixes, after a projection module's name, of the tensors it is stored as (compressed-tensors' names): an FP8
#: weight and its row scales; NVFP4 packed codes, their group scales and the per-tensor weight and input scales.
WEIGHT, WEIGHT_SCALE, WEIGHT_PACKED = "weight", "weight_scale", "weight_packed"
WEIGHT_GLOBAL_SCALE, INPUT_GLOBAL_SCALE = "weight_global_scale", "input_global_scale"
#: The tensors each scheme stores per projection, by suffix after the module's name.
TENSORS = {FP8: (WEIGHT, WEIGHT_SCALE),
           NVFP4: (WEIGHT_PACKED, WEIGHT_SCALE, WEIGHT_GLOBAL_SCALE, INPUT_GLOBAL_SCALE)}
#: The projections that are quantized: every linear projection of every text decoder layer.
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROJECTION = re.compile(r"^(?:model\.)?language_model\.layers\.\d+\.(?:self_attn|mlp)\.(?:"
                        + "|".join(PROJECTIONS) + r")$")
#: ``quantization_config.config_groups`` targets: the projections' module names, as regular expressions.
TARGETS = [r"re:.*language_model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj$",
           r"re:.*language_model\.layers\.\d+\.mlp\.(gate|up|down)_proj$"]
#: A unit of a layer (its attention or MLP projections) and the projections' pattern in a unit's target.
UNIT = re.compile(r"^(?:model\.)?language_model\.layers\.(?P<index>\d+)\.(?P<block>self_attn|mlp)\.\w+$")
UNIT_PROJECTIONS = {"self_attn": "(q|k|v|o)_proj", "mlp": "(gate|up|down)_proj"}
WEIGHTS_INDEX = "model.safetensors.index.json"
SINGLE_FILE = "model.safetensors"


def _group(scheme: str, targets: list[str]) -> dict[str, Any]:
    weights, inputs = ARGUMENTS[scheme]
    args = {"actorder": None, "block_structure": None, "group_size": None, "observer": OBSERVER,
            "observer_kwargs": {}}
    return {"targets": targets, "format": FORMATS[scheme], "weights": {**args, **weights},
            "input_activations": {**args, **inputs, "observer": None if inputs["dynamic"] is True else OBSERVER},
            "output_activations": None}


def targets_of(modules: Iterable[str]) -> list[str]:
    """Regular-expression targets naming exactly the projections of ``modules``, whole units (a layer's attention or
    MLP projections) at a time."""
    layers: dict[str, set[str]] = {}
    for module in modules:
        parsed = UNIT.match(module)
        layers.setdefault(parsed["block"], set()).add(parsed["index"])
    return [f"{REGEX_PREFIX}.*language_model\\.layers\\.({'|'.join(sorted(layers[block], key=int))})\\.{block}"
            f"\\.{UNIT_PROJECTIONS[block]}$" for block in sorted(layers)]


def config_of(scheme: str, fp8_modules: Iterable[str] = (), nvfp4_modules: Iterable[str] = ()) -> dict[str, Any]:
    """The ``quantization_config`` of a checkpoint quantized with ``scheme``; for ``MIXED``, the projections of each
    group."""
    if scheme == MIXED:
        groups = {"group_0": _group(FP8, targets_of(fp8_modules)), "group_1": _group(NVFP4, targets_of(nvfp4_modules))}
        format_ = MIXED_FORMAT
    else:
        groups, format_ = {"group_0": _group(scheme, TARGETS)}, FORMATS[scheme]
    return {
        "quant_method": QUANT_METHOD,
        "format": format_,
        "quantization_status": STATUS,
        "config_groups": groups,
        "ignore": [],
        "kv_cache_scheme": None,
        "sparsity_config": {},
        "transform_config": {},
        "global_compression_ratio": None,
    }


def scheme(weights: str | Path) -> str | None:
    """The scheme of the checkpoint whose ``config.json`` is in ``weights``: None when it has no
    ``quantization_config``; ValueError for one this package does not run."""
    config = json.loads((Path(weights) / HF_CONFIG_FILE).read_text())
    quantization = config.get("quantization_config")
    if quantization is None:
        return None
    if quantization.get("quant_method") != QUANT_METHOD:
        raise ValueError(f"quantization_config: quant_method {quantization.get('quant_method')!r} is not supported; "
                         f"pre-quantized checkpoints are {QUANT_METHOD} FP8 or NVFP4")
    groups = list((quantization.get("config_groups") or {}).values())
    if quantization.get("format") == MIXED_FORMAT:
        formats = [next((n for n, f in FORMATS.items() if g.get("format") == f), None) for g in groups]
        if sorted(formats, key=str) != sorted(SCHEMES):
            raise ValueError(f"quantization_config: {MIXED_FORMAT} with groups {formats} is not supported; expected "
                             f"one {FORMATS[FP8]} group and one {FORMATS[NVFP4]} group")
        found = MIXED
    else:
        single = next((name for name, fmt in FORMATS.items() if quantization.get("format") == fmt), None)
        if single is None or len(groups) != 1 or groups[0].get("format", FORMATS[single]) != FORMATS[single]:
            raise ValueError(f"quantization_config: format {quantization.get('format')!r} with {len(groups)} config "
                             f"groups is not supported; expected one group of {' or '.join(FORMATS.values())}")
        formats, found = [single], single
    for group, group_scheme in zip(groups, formats, strict=True):
        weights_args, input_args = ARGUMENTS[group_scheme]
        for kind, expected in (("weights", weights_args), ("input_activations", input_args)):
            given = group.get(kind) or {}
            wrong = {key: given.get(key) for key, value in expected.items() if given.get(key) != value}
            if wrong:
                raise ValueError(f"quantization_config: {FORMATS[group_scheme]} {kind} {wrong} differ from {expected}")
        if group.get("output_activations"):
            raise ValueError("quantization_config: output_activations are not supported")
    for key in ("kv_cache_scheme", "sparsity_config", "transform_config"):
        if quantization.get(key):
            raise ValueError(f"quantization_config: {key} is not supported")
    return found


def module_schemes(weights: str | Path, found: str) -> Callable[[str], str]:
    """The scheme of each projection module of a checkpoint whose scheme is ``found``: that scheme, or for ``MIXED``
    the scheme of the config group whose targets name the module (ValueError for a module not in exactly one)."""
    if found != MIXED:
        return lambda module: found
    quantization = json.loads((Path(weights) / HF_CONFIG_FILE).read_text())["quantization_config"]
    matchers = []
    for group in quantization["config_groups"].values():
        group_scheme = next(n for n, f in FORMATS.items() if group["format"] == f)
        for target in group["targets"]:
            matchers.append((re.compile(target.removeprefix(REGEX_PREFIX)), group_scheme))

    def of(module: str) -> str:
        found_schemes = {s for pattern, s in matchers if pattern.match(module)}
        if len(found_schemes) != 1:
            raise ValueError(f"{module}: in {len(found_schemes)} config groups")
        return found_schemes.pop()

    return of


def weight_files(weights: Path) -> list[Path]:
    """The safetensors files of the backbone in ``weights``, in the index's order."""
    if (weights / WEIGHTS_INDEX).exists():
        names = json.loads((weights / WEIGHTS_INDEX).read_text())["weight_map"].values()
        return [weights / name for name in dict.fromkeys(names)]
    return [weights / SINGLE_FILE]


@contextlib.contextmanager
def _parameters_on_meta() -> Iterator[None]:
    """Modules built inside get their parameters on the meta device (no memory) and their buffers as usual."""
    register = torch.nn.Module.register_parameter

    def on_meta(module: torch.nn.Module, name: str, param: torch.nn.Parameter | None) -> None:
        register(module, name, param)
        if param is not None:
            kept = module._parameters[name]
            module._parameters[name] = type(kept)(kept.to(META), requires_grad=kept.requires_grad)

    torch.nn.Module.register_parameter = on_meta
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


def _tensors(files: list[Path], device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    for path in files:
        with safe_open(str(path), FRAMEWORK, device=str(device)) as shard:
            for name in shard.keys():  # noqa: SIM118 - safe_open has no iterator
                yield name, shard.get_tensor(name)


def _module(scheme_name: str, parts: dict[str, torch.Tensor], fp4_gemm: bool) -> torch.nn.Module:
    if scheme_name == FP8:
        from .serve.fp8 import Fp8Linear

        return Fp8Linear.stored(parts[WEIGHT], parts[WEIGHT_SCALE])
    from .serve.nvfp4 import Nvfp4Linear

    return Nvfp4Linear(parts[WEIGHT_PACKED], parts[WEIGHT_SCALE], parts[WEIGHT_GLOBAL_SCALE],
                       parts[INPUT_GLOBAL_SCALE], fp4_gemm)


def load_backbone(weights: str | Path, scheme_name: str, dtype: torch.dtype, device: torch.device) -> Any:
    """The Gemma 4 backbone of a pre-quantized checkpoint, on ``device``, its decoder projections quantized."""
    weights, device = Path(weights), torch.device(device)
    family = families.of(weights)
    if family is not gemma:
        raise ValueError(f"pre-quantized checkpoints are Gemma 4 checkpoints, not {families.model_type(weights)}")
    if scheme_name in (FP8, MIXED):
        from .serve.fp8 import FP8_MIN_CAPABILITY

        if device.type != CUDA or torch.cuda.get_device_capability(device) < FP8_MIN_CAPABILITY:
            raise ValueError(f"an {scheme_name.upper()} checkpoint needs a CUDA GPU with FP8 tensor cores (compute "
                             f"capability {'.'.join(map(str, FP8_MIN_CAPABILITY))} or later)")
    fp4_gemm = False
    if scheme_name in (NVFP4, MIXED):
        from .serve.nvfp4 import native

        fp4_gemm = native(device)
    scheme_of = module_schemes(weights, scheme_name)
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(str(weights))
    config.quantization_config = None  # read here; Transformers' own quantizer stays out of it
    with _parameters_on_meta():
        backbone = family.BACKBONES[config.model_type]._from_config(config, dtype=dtype,
                                                                     attn_implementation=ATTENTION)
    projections = {name for name, module in backbone.named_modules() if PROJECTION.match(name)}
    if not projections or any(not isinstance(backbone.get_submodule(name), torch.nn.Linear) for name in projections):
        raise ValueError("the backbone's decoder projections are not linear layers")
    expected = {name: TENSORS[scheme_of(name)] for name in projections}
    pending: dict[str, dict[str, torch.Tensor]] = {}
    loaded: set[str] = set()
    for name, tensor in _tensors(weight_files(weights), device):
        name = name.removeprefix(GENERATION_PREFIX)
        owner, _, suffix = name.rpartition(".")
        if owner in projections:
            if suffix not in expected[owner]:
                raise ValueError(f"{name}: a {scheme_of(owner)} projection holds {', '.join(expected[owner])}")
            parts = pending.setdefault(owner, {})
            parts[suffix] = tensor
            if len(parts) == len(expected[owner]):
                linear = backbone.get_submodule(owner)
                module = _module(scheme_of(owner), pending.pop(owner), fp4_gemm)
                if (module.in_features, module.out_features) != (linear.in_features, linear.out_features):
                    raise ValueError(f"{owner}: stored as {module.in_features} -> {module.out_features}, the backbone "
                                     f"has {linear.in_features} -> {linear.out_features}")
                parent, _, child = owner.rpartition(".")
                setattr(backbone.get_submodule(parent), child, module)
            continue
        module = backbone.get_submodule(owner)
        current = module._parameters.get(suffix, module._buffers.get(suffix))
        if current is None or suffix in module._non_persistent_buffers_set:
            raise ValueError(f"{name}: not a tensor of the backbone")
        if tuple(tensor.shape) != tuple(current.shape):
            raise ValueError(f"{name}: shape {tuple(tensor.shape)}, the backbone has {tuple(current.shape)}")
        if tensor.is_floating_point():
            tensor = tensor.to(dtype)
        if suffix in module._parameters:
            module._parameters[suffix] = torch.nn.Parameter(tensor, requires_grad=False)
        else:
            module._buffers[suffix] = tensor
        loaded.add(name)
    if pending:
        raise ValueError(f"incomplete quantized projections: {sorted(pending)[:3]}")
    missing = sorted(name for name, p in backbone.named_parameters() if p.is_meta)
    missing += sorted(f"{owner}.{name}" for owner, module in backbone.named_modules() if owner not in projections
                      for name, buffer in module._buffers.items()
                      if buffer is not None and name not in module._non_persistent_buffers_set
                      and f"{owner}.{name}" not in loaded)
    if missing:
        raise ValueError(f"the checkpoint lacks {len(missing)} tensors, e.g. {missing[:3]}")
    unquantized = sorted(name for name in projections if isinstance(backbone.get_submodule(name), torch.nn.Linear))
    if unquantized:
        raise ValueError(f"projections without {scheme_name} tensors: {unquantized[:3]}")
    backbone.requires_grad_(False)
    return backbone.to(device).eval()


def attach(model: Any, scheme_name: str) -> None:
    """The fused activation quantization of ``scheme_name`` as the hooks of ``model``, a Gemma ``Packed`` over a
    pre-quantized backbone."""
    if scheme_name == FP8:
        from .serve import fp8

        fp8.attach(model)
    elif scheme_name == NVFP4:
        from .serve import nvfp4

        nvfp4.attach(model)
    else:
        from .serve import mixed

        mixed.attach(model)


def kernels(backbone: torch.nn.Module) -> list[str]:
    """The GEMM the NVFP4 projections of ``backbone`` run (``fp4-gemm`` on Blackwell, ``fp4-emulated`` elsewhere), as
    reported next to the opt-in kernels; nothing for other backbones."""
    from .serve.nvfp4 import Nvfp4Linear

    found = {m.fp4_gemm for m in backbone.modules() if isinstance(m, Nvfp4Linear)}
    return [f"fp4-{'gemm' if gemm else 'emulated'}" for gemm in sorted(found, reverse=True)]


def checkpoint_scheme(checkpoint: str | Path) -> str | None:
    """``scheme`` of a decision checkpoint's backbone: its ``backbone`` directory when it names one, else its own."""
    return scheme(DecisionConfig.load(checkpoint).backbone or checkpoint)
