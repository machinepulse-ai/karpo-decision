"""MXFP8 on CPU, no GPU needed:
- a block's e8m0 code is the smallest power of two at least its absolute maximum / 448, so no value saturates; a zero
  block gets code 0 and zeros, a NaN block e8m0's NaN; values dequantize within e4m3 rounding;
- only compute capability 10.x serves MXFP8 (``supported``), and only with every projection width a multiple of 128
  (``applies``); elsewhere ``fp8.quantize`` keeps its row-scaled projections and hooks."""

import types

import pytest
import torch

from karpo_decision.serve import fp8, mxfp8


def spread(rows: int, width: int) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(rows, width) * torch.logspace(-4, 4, width)


def test_codes_are_the_smallest_power_of_two_scale_that_does_not_saturate():
    x = spread(5, 256)
    values, codes = mxfp8._quantize(x)
    assert values.dtype == fp8.E4M3 and codes.dtype == torch.uint8 and codes.shape == (5, 256 // mxfp8.GROUP)
    peak = x.reshape(5, -1, mxfp8.GROUP).abs().amax(-1) / fp8.E4M3_MAX
    scale = torch.exp2(codes.float() - 127)
    assert (scale >= peak).all() and (scale / 2 < peak).all()
    assert values.float().abs().max() <= fp8.E4M3_MAX


def test_exact_powers_of_two_keep_their_exponent():
    x = torch.zeros(1, 64)
    x[0, 0], x[0, 32] = fp8.E4M3_MAX * 2.0 ** 3, fp8.E4M3_MAX * 2.0 ** -5
    values, codes = mxfp8._quantize(x)
    assert codes.tolist() == [[127 + 3, 127 - 5]]
    assert values.float()[0, 0] == fp8.E4M3_MAX and values.float()[0, 32] == fp8.E4M3_MAX


def test_zero_tiny_and_nan_blocks():
    x = torch.ones(1, 96)
    x[0, :32] = 0
    x[0, 32:64] = 1e-40  # float32 subnormal: amax / 448 is below the smallest normal, code 1
    x[0, 64] = float("nan")
    values, codes = mxfp8._quantize(x)
    assert codes.tolist() == [[0, 1, mxfp8.E8M0_NAN]]
    assert (values.float()[0, :32] == 0).all()


def test_values_dequantize_within_e4m3_rounding():
    x = spread(7, 512)
    got = mxfp8.dequantize(*mxfp8._quantize(x))
    blocks = x.reshape(7, -1, mxfp8.GROUP)
    step = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1, keepdim=True) / fp8.E4M3_MAX)))
    # e4m3: 3 mantissa bits, so half an ulp is at most 2^-4 of the value; below 2^-6 * scale, subnormal steps of 2^-9
    bound = torch.maximum(blocks.abs() * 2.0 ** -4, step * 2.0 ** -10)
    assert ((got.reshape(blocks.shape) - blocks).abs() <= bound).all()


def test_representable_values_round_trip_exactly():
    torch.manual_seed(1)
    codes = torch.randint(100, 150, (3, 4), dtype=torch.uint8)
    values = (torch.randn(3, 128) * 100).clamp(-448, 448).to(fp8.E4M3)
    values[:, ::mxfp8.GROUP] = fp8.E4M3_MAX  # each block's peak is 448, so its code is the one it was built with
    x = mxfp8.dequantize(values, codes)
    got_values, got_codes = mxfp8._quantize(x)
    assert torch.equal(got_codes, codes) and torch.equal(got_values.view(torch.uint8), values.view(torch.uint8))


@pytest.mark.parametrize(("capability", "served"), [((10, 0), True), ((10, 3), True), ((12, 0), False),
                                                     ((9, 0), False), ((8, 9), False)])
def test_only_compute_capability_10_is_supported(monkeypatch, capability, served):
    monkeypatch.setattr(mxfp8, "triton", types.SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert mxfp8.supported(torch.device("cuda", 0)) is served
    assert not mxfp8.supported(torch.device("cpu"))


def tiny_layers(width: int) -> types.SimpleNamespace:
    def linear(i, o):
        return torch.nn.Linear(i, o, bias=False, dtype=torch.bfloat16)

    attn = torch.nn.Module()
    attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj = (linear(width, width) for _ in range(4))
    mlp = torch.nn.Module()
    mlp.gate_proj, mlp.up_proj, mlp.down_proj = linear(width, 2 * width), linear(width, 2 * width), linear(2 * width,
                                                                                                         width)
    layer = torch.nn.Module()
    layer.self_attn, layer.mlp = attn, mlp
    return types.SimpleNamespace(layers=[layer])


@pytest.mark.parametrize(("width", "served"), [(256, True), (96, False)])
def test_applies_needs_whole_tiles(monkeypatch, width, served):
    monkeypatch.setattr(mxfp8, "supported", lambda device: True)
    assert mxfp8.applies(tiny_layers(width)) is served


def test_fp8_quantize_keeps_row_scales_off_compute_capability_10():
    model = tiny_layers(256)
    assert fp8.quantize(model) == 7
    assert all(isinstance(m, fp8.Fp8Linear) for m in model.layers[0].modules() if m.__class__ is not torch.nn.Module)
    assert model.norm_input is fp8.norm and model.mlp is fp8.mlp


def test_fp8_quantize_goes_to_mxfp8_where_it_applies(monkeypatch):
    calls = []
    monkeypatch.setattr(mxfp8, "applies", lambda model: True)
    monkeypatch.setattr(mxfp8, "quantize", lambda model: calls.append(model) or 7)
    model = tiny_layers(256)
    assert fp8.quantize(model) == 7 and calls == [model]
    assert isinstance(model.layers[0].self_attn.q_proj, torch.nn.Linear)
