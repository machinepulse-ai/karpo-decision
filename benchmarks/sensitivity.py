"""How far NVFP4 moves a checkpoint's answers from bf16's on training requests, to compare NVFP4 recipes and choose the
units to keep in FP8 without evaluation items:

- ``reference``: a bf16 checkpoint's answers to requests (lines ``--skip`` to ``--skip + --count`` of a JSONL of
  request bodies, read as ``karpo_decision.quantize`` reads calibration requests), saved with the requests;
- ``compare``: another checkpoint's (a pre-quantized one, say) divergence from the reference's answers;
- ``scan``: each unit of the bf16 checkpoint (a layer's attention or MLP projections) alone in NVFP4, quantized as
  ``karpo_decision.quantize`` would from its calibration statistics, the rest bf16: the divergence, and the memory
  keeping the unit in FP8 instead would add;
- ``select``: the units of a scan to keep in FP8 within a memory budget, by divergence per byte.

    python benchmarks/sensitivity.py reference path/to/karpo-decision-31B --requests calib.jsonl --skip 512 \\
        --count 64 --out reference.pt
    python benchmarks/sensitivity.py compare path/to/karpo-decision-31B-NVFP4 --reference reference.pt
    python benchmarks/sensitivity.py scan path/to/karpo-decision-31B --reference reference.pt \\
        --statistics statistics.pt --weight-scales mse --json scan.json
    python benchmarks/sensitivity.py select scan.json --budget-gib 1.1

A question's divergence is KL(reference || answer) between its answer distributions (the softmax of its logits over
its type's temperature, as ``Decider.decide`` answers); a run reports their mean over the questions, their maximum,
and how many questions change their most likely option.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from karpo_decision import prequantized, quantize
from karpo_decision.config import DecisionConfig
from karpo_decision.decider import Decider
from karpo_decision.encoding import LengthError
from karpo_decision.protocol import RequestError
from karpo_decision.serve import mixed, nvfp4
from karpo_decision.serve.server import check_images, read_body

CUDA = "cuda"
ENCODING = "utf-8"
GIB = 2**30
#: Bytes of a float32 scale; an NVFP4 projection stores two per tensor (its weight's and its input's).
SCALE_BYTES, NVFP4_TENSOR_SCALES = 4, 2
#: The largest divergence of the bf16 checkpoint from its own reference: the same passes give the same answers.
REPRODUCED_KL = 1e-6


def read_requests(decider: Decider, path: Path, skip: int, count: int) -> tuple[list[dict], int]:
    """The requests on lines ``skip`` to ``skip + count`` that the decider plans, and how many it could not."""
    with path.open(encoding=ENCODING) as lines:
        chosen = [line for line in lines if line.strip()][skip:skip + count]
    requests, skipped = [], 0
    for line in chosen:
        item = json.loads(line)
        body = item[quantize.REQUEST_KEY] if isinstance(item, dict) and quantize.REQUEST_KEY in item else item
        try:
            request = read_body(body, {})
            check_images(request)
            decider.plan(request)
        except (RequestError, LengthError, ValueError, OSError):
            skipped += 1
            continue
        requests.append(request)
    return requests, skipped


def answers(decider: Decider, requests: list[dict]) -> list[dict[str, torch.Tensor]]:
    """Each question's answer log-probabilities (CPU, float32), per request."""
    out = []
    for request, logits in zip(requests, decider.question_logits(requests), strict=True):
        out.append({key: (logits[key].float() / decider.config.temperatures[question["type"]]).log_softmax(-1)
                    for key, question in request["questions"].items()})
    return out


def divergence(reference: list[dict[str, torch.Tensor]], got: list[dict[str, torch.Tensor]]) -> dict[str, Any]:
    kls, flips = [], 0
    for want_rows, got_rows in zip(reference, got, strict=True):
        for key, want in want_rows.items():
            kls.append(float((want.exp() * (want - got_rows[key])).sum()))
            flips += int(want.argmax() != got_rows[key].argmax())
    return {"kl": sum(kls) / len(kls), "kl_max": max(kls), "flips": flips, "questions": len(kls)}


def load_reference(path: Path) -> dict[str, Any]:
    saved = torch.load(path)
    return {**saved, "requests": json.loads(saved["requests"])}


def reference(args: argparse.Namespace) -> dict[str, Any]:
    decider = Decider.from_pretrained(args.checkpoint, device=CUDA)
    if decider.quantization:
        raise SystemExit(f"the reference is a bf16 checkpoint's, not a {decider.quantization} one's")
    requests, skipped = read_requests(decider, args.requests, args.skip, args.count)
    start = time.perf_counter()
    log_probs = answers(decider, requests)
    torch.save({"checkpoint": str(args.checkpoint), "source": str(args.requests), "skip": args.skip,
                "requests": json.dumps(requests), "log_probs": log_probs}, args.out)
    return {"checkpoint": str(args.checkpoint), "requests": len(requests), "skipped": skipped,
            "questions": sum(len(r) for r in log_probs), "seconds": round(time.perf_counter() - start, 1)}


def compare(args: argparse.Namespace) -> dict[str, Any]:
    saved = load_reference(args.reference)
    decider = Decider.from_pretrained(args.checkpoint, device=CUDA)
    start = time.perf_counter()
    result = divergence(saved["log_probs"], answers(decider, saved["requests"]))
    return {"checkpoint": str(args.checkpoint), "quantization": decider.quantization,
            "kernels": prequantized.kernels(decider.ckpt.backbone), **result,
            "seconds": round(time.perf_counter() - start, 1)}


def fp8_extra_bytes(linear: torch.nn.Linear) -> int:
    """How much more a projection takes in FP8 (a byte per weight, a scale per row) than in NVFP4 (half a byte per
    weight, an e4m3 scale per 16, two per-tensor scales)."""
    out, width = linear.out_features, linear.in_features
    fp8_bytes = out * width + out * SCALE_BYTES
    nvfp4_bytes = out * width // nvfp4.PACK + out * width // nvfp4.GROUP + NVFP4_TENSOR_SCALES * SCALE_BYTES
    return fp8_bytes - nvfp4_bytes


def swap_in_nvfp4(backbone: torch.nn.Module, members: list[str], recipe: dict[str, Any]) -> Callable[[], None]:
    """The projections ``members`` of ``backbone`` replaced by their NVFP4 quantization under ``recipe`` (smoothing
    folded into the norms they read); returns what puts the bf16 ones back."""
    factors = recipe["factors"]
    kept: dict[str, torch.nn.Module] = {}
    for module in members:
        linear = backbone.get_submodule(module)
        weight = quantize.smooth(module + quantize.WEIGHT_SUFFIX, linear.weight, factors)
        parts = quantize.quantized_tensors(module, weight, prequantized.NVFP4, recipe["weights"], recipe["inputs"],
                                           recipe["weight_mode"])
        parts = {name.rpartition(".")[2]: tensor.to(linear.weight.device) for name, tensor in parts.items()}
        parent, _, child = module.rpartition(".")
        kept[module] = linear
        setattr(backbone.get_submodule(parent), child, nvfp4.Nvfp4Linear(
            parts[prequantized.WEIGHT_PACKED], parts[prequantized.WEIGHT_SCALE],
            parts[prequantized.WEIGHT_GLOBAL_SCALE], parts[prequantized.INPUT_GLOBAL_SCALE], recipe["fp4_gemm"]))
    norms: dict[str, torch.Tensor] = {}
    for module in members:
        parsed = quantize.LAYER.match(module)
        key = f"{parsed['layer']}.{quantize.SMOOTHED_BY.get(parsed['kind'], '')}"
        if key in factors and key not in norms and not key.endswith(quantize.MLP_DOWN):
            norm = backbone.get_submodule(key)
            norms[key] = norm.weight.data
            norm.weight.data = quantize.smooth(key + quantize.WEIGHT_SUFFIX, norm.weight.data, factors).to(
                norm.weight.dtype)

    def restore() -> None:
        for module, linear in kept.items():
            parent, _, child = module.rpartition(".")
            setattr(backbone.get_submodule(parent), child, linear)
        for key, weight in norms.items():
            backbone.get_submodule(key).weight.data = weight

    return restore


def unit_order(unit: str) -> tuple[int, str]:
    index, _, block = unit.partition(".")
    return int(index), block


def scan(args: argparse.Namespace) -> dict[str, Any]:
    saved = load_reference(args.reference)
    decider = Decider.from_pretrained(args.checkpoint, device=CUDA)
    if decider.quantization:
        raise SystemExit(f"scan reads a bf16 checkpoint, not a {decider.quantization} one")
    backbone, device = decider.ckpt.backbone, decider.device
    files = prequantized.weight_files(Path(DecisionConfig.load(args.checkpoint).backbone or args.checkpoint))
    stored = set()
    for path in files:
        with safe_open(str(path), prequantized.FRAMEWORK) as shard:
            stored |= {m for m in map(quantize.projection, shard.keys()) if m is not None}
    stats = quantize.Statistics.load(args.statistics)
    factors = quantize.smoothing(files, stats, args.smooth, device, stored) if args.smooth is not None else {}
    recipe = {"factors": factors, "weights": quantize.weight_global_scales(files, device, stored, factors),
              "inputs": quantize.input_global_scales(stats, stored, device, factors, args.clip),
              "weight_mode": args.weight_scales, "fp4_gemm": nvfp4.native(device)}
    modules = sorted(stored)
    units = sorted({quantize.unit(m) for m in modules}, key=unit_order)
    if args.units:
        units = [u for u in units if u in set(args.units)]
    mixed.attach(decider.model)
    start = time.perf_counter()
    baseline = divergence(saved["log_probs"], answers(decider, saved["requests"]))
    if baseline["kl"] > REPRODUCED_KL:  # another checkpoint than the reference's, or the scan measures nothing
        raise SystemExit(f"the bf16 checkpoint does not reproduce the reference: {baseline}")
    results = []
    for unit in units:
        members = [m for m in modules if quantize.unit(m) == unit]
        extra = sum(fp8_extra_bytes(backbone.get_submodule(m)) for m in members)
        restore = swap_in_nvfp4(backbone, members, recipe)
        mixed.attach(decider.model)
        result = divergence(saved["log_probs"], answers(decider, saved["requests"]))
        restore()
        results.append({"unit": unit, **result, "fp8_extra_bytes": extra})
        print(json.dumps(results[-1]), flush=True)
    mixed.attach(decider.model)
    return {"checkpoint": str(args.checkpoint), "reference": str(args.reference),
            "recipe": {"weight_scales": args.weight_scales, "clip": args.clip, "smoothing_alpha": args.smooth,
                       "fp4_gemm": recipe["fp4_gemm"]},
            "baseline": baseline, "units": results, "seconds": round(time.perf_counter() - start, 1)}


def select(args: argparse.Namespace) -> dict[str, Any]:
    """Units by divergence per extra byte, each taken while the budget holds (greedy knapsack)."""
    units = json.loads(args.scan.read_text())["units"]
    budget = args.budget_gib * GIB
    chosen, used = [], 0
    for unit in sorted(units, key=lambda u: u["kl"] / u["fp8_extra_bytes"], reverse=True):
        if used + unit["fp8_extra_bytes"] <= budget:
            chosen.append(unit)
            used += unit["fp8_extra_bytes"]
    total = sum(u["kl"] for u in units)
    return {"units": ",".join(sorted((u["unit"] for u in chosen), key=unit_order)), "count": len(chosen),
            "extra_gib": round(used / GIB, 4), "kl_share": round(sum(u["kl"] for u in chosen) / total, 4)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("reference", help="a bf16 checkpoint's answers to the requests")
    ref.add_argument("checkpoint", type=Path)
    ref.add_argument("--requests", type=Path, required=True, help="JSONL of request bodies")
    ref.add_argument("--skip", type=int, default=0, help="requests skipped from the start of the file")
    ref.add_argument("--count", type=int, required=True, help="requests read after the skipped ones")
    ref.add_argument("--out", type=Path, required=True)
    cmp_ = commands.add_parser("compare", help="a checkpoint's divergence from the reference")
    cmp_.add_argument("checkpoint", type=Path)
    cmp_.add_argument("--reference", type=Path, required=True)
    sc = commands.add_parser("scan", help="each unit alone in NVFP4")
    sc.add_argument("checkpoint", type=Path, help="the bf16 checkpoint of the reference")
    sc.add_argument("--reference", type=Path, required=True)
    sc.add_argument("--statistics", type=Path, required=True, help="karpo_decision.quantize --statistics output")
    sc.add_argument("--weight-scales", choices=quantize.WEIGHT_SCALES, default=quantize.ABSMAX)
    sc.add_argument("--clip", type=float)
    sc.add_argument("--smooth", type=float)
    sc.add_argument("--units", type=quantize.units, default=[], help="only these units (default: all)")
    sel = commands.add_parser("select", help="units to keep in FP8 within a budget")
    sel.add_argument("scan", type=Path)
    sel.add_argument("--budget-gib", type=float, required=True)
    for sub in (ref, cmp_, sc, sel):
        sub.add_argument("--json", type=Path, help="also write the result here")
    args = parser.parse_args(argv)
    if args.command == "scan" and args.clip is not None and args.smooth is not None:
        parser.error("--clip reads unsmoothed group maxima: use it without --smooth")
    result = {"reference": reference, "compare": compare, "scan": scan, "select": select}[args.command](args)
    text = json.dumps(result)
    print(text, flush=True)
    if args.json:
        args.json.write_text(text + "\n")


if __name__ == "__main__":
    main()
