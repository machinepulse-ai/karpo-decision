"""A mixed-precision pre-quantized checkpoint on GPU (a tiny random Gemma 4, quantized here with two units kept in
FP8): those units load as ``Fp8Linear`` and the rest as ``Nvfp4Linear``, each norm quantizing its output for the
projections it feeds (to e4m3 for FP8 ones, to FP4 for NVFP4 ones), and the decider answers."""

import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers.models.gemma4")
from karpo_decision import checkpoint as checkpoints  # noqa: E402
from karpo_decision import prequantized, quantize  # noqa: E402
from karpo_decision.decider import Decider  # noqa: E402
from karpo_decision.serve import fp8, mixed, nvfp4  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_prequantized import REQUESTS, write_checkpoint  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < fp8.FP8_MIN_CAPABILITY,
    reason="needs FP8 tensor cores")]


def test_a_mixed_copy_loads_and_answers(tmp_path):
    source = write_checkpoint(tmp_path / "bf16")
    calibration = tmp_path / "requests.jsonl"
    calibration.write_text("".join(json.dumps(r) + "\n" for r in REQUESTS))
    target = tmp_path / "mixed"
    quantize.quantize(source, target, prequantized.NVFP4, calibration, device="cuda", fp8_units=["0.attn", "2.mlp"])
    decider = Decider(checkpoints.load(target, "cuda"))
    assert decider.quantization == prequantized.MIXED
    assert decider.model.norm_input is mixed.norm and decider.model.mlp is mixed.mlp
    first, third = decider.model.layers[0], decider.model.layers[2]
    assert isinstance(first.self_attn.q_proj, fp8.Fp8Linear) and isinstance(first.mlp.up_proj, nvfp4.Nvfp4Linear)
    assert isinstance(third.mlp.down_proj, fp8.Fp8Linear) and isinstance(third.self_attn.o_proj, nvfp4.Nvfp4Linear)
    assert getattr(first.input_layernorm, mixed.FP8_FEED) and not hasattr(first.input_layernorm, nvfp4.INPUT_SCALE)
    assert hasattr(first.pre_feedforward_layernorm, nvfp4.INPUT_SCALE)
    assert getattr(third.pre_feedforward_layernorm, mixed.FP8_FEED)
    requests = [r.get("request", r) for r in REQUESTS]
    logits = decider.question_logits(requests)
    assert all(torch.isfinite(row).all() for rows in logits for row in rows.values())
    assert decider.decide(requests[0])["answers"].keys() == requests[0]["questions"].keys()
