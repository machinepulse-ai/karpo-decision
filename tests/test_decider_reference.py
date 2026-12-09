"""``Decider`` off CUDA: a family with a reference forward pass (Qwen3.5) answers through it, never building the packed
pass whose kernels need CUDA; a family without one keeps the packed pass.

The tests with a backbone need KARPO_TOKENIZER pointing at a Qwen3.5 checkpoint directory, whose config is shrunk here.
"""

import os
import types

import pytest
import torch

from karpo_decision import decider as module
from karpo_decision.encoding import Encoded
from karpo_decision.model.readout import Readout

PATH = os.environ.get("KARPO_TOKENIZER")
needs_config = pytest.mark.skipif(not PATH, reason="set KARPO_TOKENIZER to a Qwen3.5 checkpoint directory")
#: Plain-text token ids used for random sequences (well below the special tokens), and the pad id.
TOKENS, PAD = (1000, 50_000), 0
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
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    config = AutoConfig.from_pretrained(PATH)
    text = config.text_config
    text.hidden_size, text.intermediate_size = 256, 512
    text.num_attention_heads, text.num_key_value_heads = 2, 1
    text.linear_num_key_heads, text.linear_num_value_heads = 2, 4
    text.linear_key_head_dim = text.linear_value_head_dim = 64
    text.num_hidden_layers, text.layer_types = 4, text.layer_types[:4]
    config.vision_config.depth, config.vision_config.out_hidden_size = 1, text.hidden_size
    torch.manual_seed(0)
    return Qwen3_5Model(config).float().eval()


def sequence(length, questions, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(*TOKENS, (length,), generator=g)
    markers = torch.arange(length - questions, length)
    return Encoded(keys=tuple(f"q{i}" for i in range(questions)), counts=(3,) * questions, input_ids=ids,
                   markers=markers)


@needs_config
def test_sequences_of_different_lengths_read_out_alone_or_together(tiny, no_encoder):
    """Left padding never leaks into a sequence: a pack gives each sequence the logits it gets on its own."""
    from karpo_decision.families import qwen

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


@needs_config
def test_the_logits_are_the_reference_pass_read_out(tiny, no_encoder):
    from karpo_decision.families import qwen
    from karpo_decision.families.qwen.reference import reference_hidden

    d = module.Decider(checkpoint(qwen, tiny))
    seqs = [sequence(30, 2, 3), sequence(12, 1, 4)]
    flat = d.readout(reference_hidden(tiny, seqs, "bidirectional", PAD))
    got = torch.cat([row[None] for logits in d.logits(seqs) for row in logits])
    torch.testing.assert_close(got, flat[:, :3])
