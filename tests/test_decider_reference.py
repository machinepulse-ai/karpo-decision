"""``Decider`` off CUDA: a family with a reference forward pass (Qwen3.5) answers through it, never building the packed
pass whose kernels need CUDA; a family without one keeps the packed pass.

A tiny random Qwen3.5 backbone exercises both linear and full attention without a checkpoint.
"""

import inspect
import sys
import types

import pytest
import torch
import transformers
from packaging.version import Version

from karpo_decision import decider as module
from karpo_decision.encoding import Encoded
from karpo_decision.families import qwen
from karpo_decision.families.qwen.reference import MIN_TRANSFORMERS_FOR_DEVICE_DISPATCH, bidirectional_masks
from karpo_decision.model.readout import Readout

#: Plain-text token ids used for random sequences (well below the special tokens), and the pad id.
TOKENS, PAD = (1, 512), 0
CODES = 8


class Built(Exception):
    """Raised by a fake ``Packed``: the packed pass was built."""


def family(reference=None):
    def packed(backbone, attention):
        raise Built

    fam = types.SimpleNamespace(Packed=packed)
    if reference is not None:
        fam.reference_hidden = reference
    return fam


def checkpoint(fam, backbone, quantization=None, pad=PAD):
    """A checkpoint around ``backbone`` (on the CPU) with a random readout head when it has a text config."""
    config = types.SimpleNamespace(codes=None, template=None, marker=None, attention="bidirectional")
    processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(pad_token_id=pad), vision=None)
    text = getattr(getattr(backbone, "config", None), "text_config", None)
    # A random head: a zero one reads every marker row as the same logits.
    readout = (Readout.from_rows(torch.randn(CODES, text.hidden_size, generator=torch.Generator().manual_seed(5)))
               if text is not None else torch.nn.Identity())
    return types.SimpleNamespace(config=config, processor=processor, backbone=backbone, readout=readout, family=fam,
                                 quantization=quantization)


@pytest.fixture
def no_encoder(monkeypatch):
    monkeypatch.setattr(module, "Encoder", lambda *args: types.SimpleNamespace(processor=args[0]))
    monkeypatch.setattr(module, "template", lambda name: None)


def test_off_cuda_a_family_with_a_reference_pass_never_builds_the_packed_one(no_encoder):
    d = module.Decider(checkpoint(family(reference=lambda *a: None), torch.nn.Linear(2, 2)))
    assert d.model is None and d.pad_id == PAD and d.reference is not None


def test_off_cuda_a_family_without_a_reference_pass_builds_the_packed_one(no_encoder):
    with pytest.raises(Built):
        module.Decider(checkpoint(family(), torch.nn.Linear(2, 2)))


def test_the_reference_pass_puts_the_backbone_in_eval_mode(no_encoder):
    backbone = torch.nn.Linear(2, 2).train()
    module.Decider(checkpoint(family(reference=lambda *a: None), backbone))
    assert not backbone.training


def lengths_per_pack(d, lengths):
    parts = [(i, Encoded(keys=("q",), counts=(2,), input_ids=torch.zeros(n, dtype=torch.long),
                         markers=torch.tensor([0]))) for i, n in enumerate(lengths)]
    return [[part.length for _, part in group] for group in d._packs(parts)]


def test_a_reference_pack_counts_its_padding_against_the_token_budget():
    d = module.Decider.__new__(module.Decider)
    d.token_budget = 100
    assert lengths_per_pack(d, [90, 5, 5]) == [[90, 5, 5]]  # packed: 100 tokens
    d.reference = lambda *a: None
    assert lengths_per_pack(d, [90, 5, 5]) == [[90], [5, 5]]  # padded: 3 x 90 would be 270
    assert lengths_per_pack(d, [5, 5, 30, 30, 120]) == [[5, 5, 30], [30], [120]]


def test_the_reference_pass_refuses_a_pre_quantized_checkpoint(no_encoder):
    with pytest.raises(ValueError, match="pre-quantized"):
        module.Decider(checkpoint(family(reference=lambda *a: None), torch.nn.Linear(2, 2), quantization="fp8"))


def test_the_reference_pass_needs_a_pad_token(no_encoder):
    with pytest.raises(ValueError, match="pad token"):
        module.Decider(checkpoint(family(reference=lambda *a: None), torch.nn.Linear(2, 2), pad=None))


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen3_5Config, Qwen3_5Model

    config = Qwen3_5Config(
        text_config=dict(vocab_size=TOKENS[1], hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                         num_attention_heads=2, num_key_value_heads=1, linear_num_key_heads=2,
                         linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32),
        vision_config=dict(depth=1, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=128),
    )
    torch.manual_seed(0)
    return Qwen3_5Model(config).float().eval()


def sequence(length, questions, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(*TOKENS, (length,), generator=g)
    markers = torch.arange(length - questions, length)
    return Encoded(keys=tuple(f"q{i}" for i in range(questions)), counts=(3,) * questions, input_ids=ids,
                   markers=markers)


def install_kernel(monkeypatch, package, kernel):
    """Repeat Transformers' import-time choice with a test double for the optional kernel."""
    from transformers.integrations import use_kernel_func_from_hub_with_fallback
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    if package == "causal_conv1d":
        name = target = "causal_conv1d_fn"
    else:
        name, target = "chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"
    monkeypatch.setattr(sys.modules[package], name, kernel, raising=False)
    dispatch = use_kernel_func_from_hub_with_fallback(name, package.split(".")[0])
    monkeypatch.setattr(modeling, target, dispatch(inspect.unwrap(getattr(modeling, target))))


@pytest.fixture
def native_kernels(monkeypatch, tiny):
    """Isolate CPU tests from optional GPU packages on the development machine."""
    packages = ("fla", "fla.ops.gated_delta_rule", "causal_conv1d")
    loaded = {name for name in packages if name in sys.modules}
    for name in packages:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    if Version(transformers.__version__) < MIN_TRANSFORMERS_FOR_DEVICE_DISPATCH:
        for package in loaded & {"fla", "causal_conv1d"}:
            install_kernel(monkeypatch, package, None)


def test_sequences_of_different_lengths_read_out_alone_or_together(tiny, no_encoder, native_kernels):
    """Left padding never leaks into a sequence: a pack gives each sequence the logits it gets on its own."""
    torch.manual_seed(1)
    d = module.Decider(checkpoint(qwen, tiny))
    assert d.model is None
    seqs = [sequence(23, 2, 0), sequence(61, 1, 1), sequence(40, 3, 2)]
    together = d.logits(seqs)
    for s, joint in zip(seqs, together, strict=True):
        (alone,) = d.logits([s])
        assert len(alone) == len(joint) == len(s.keys)
        for a, b in zip(alone, joint, strict=True):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_logits_follow_the_original_marker_order(tiny, no_encoder, native_kernels):
    d = module.Decider(checkpoint(qwen, tiny))
    seqs = [sequence(30, 2, 3), sequence(12, 3, 4)]
    expected = []
    with bidirectional_masks(tiny.language_model):
        for s in seqs:
            hidden = tiny(input_ids=s.input_ids[None], use_cache=False).last_hidden_state
            expected.append(d.readout(hidden[0, s.markers])[:, :3])
    for rows, target in zip(d.logits(seqs), expected, strict=True):
        torch.testing.assert_close(torch.stack(rows), target, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(("packages", "installed"), [
    (("fla",), "flash-linear-attention"),
    (("fla.ops.gated_delta_rule",), "flash-linear-attention"),
    (("causal_conv1d",), "causal-conv1d"),
    (("causal_conv1d", "fla"), "causal-conv1d and flash-linear-attention"),
])
def test_cpu_with_optional_gpu_kernels(tiny, no_encoder, native_kernels, monkeypatch, packages, installed):
    def gpu_only(*args, **kwargs):
        pytest.fail(f"{installed} received CPU tensors")

    ckpt = checkpoint(qwen, tiny)
    ckpt.config.temperatures = {"choice": 1.0}
    d = module.Decider(ckpt)
    request = {"questions": {"q0": {"type": "choice", "criteria": {"a": None, "b": None, "c": None}}}}
    plan = [sequence(12, 1, 5)]
    expected = d.decide(request, plans=[plan])
    for package in packages:
        install_kernel(monkeypatch, package, gpu_only)

    if Version(transformers.__version__) >= MIN_TRANSFORMERS_FOR_DEVICE_DISPATCH:
        assert d.decide(request, plans=[plan]) == expected
        # Exercise the guard even when the installed Transformers already dispatches by device.
        monkeypatch.setattr(qwen.reference, "transformers", types.SimpleNamespace(__version__="5.21.0"))
    with pytest.raises(ImportError) as error:
        d.decide(request, plans=[plan])
    assert f"with {installed} requires transformers>={MIN_TRANSFORMERS_FOR_DEVICE_DISPATCH}." in str(error.value)
