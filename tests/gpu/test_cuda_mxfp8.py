"""MXFP8 on GPU:
- the Triton quantization gives ``_quantize``'s values and codes and ``swizzle``'s layout bit for bit (rows on and
  off the 128-row tiles), and its fused norm and gelu match the compiled ops' outputs quantized;
- on compute capability 10.x: the block-scaled GEMM matches the float32 product of the dequantized operands (one row to
  many, rows on and off the tiles), an ``MxLinear`` stays near its bf16 ``Linear``, a CUDA graph replays it, and
  ``fp8.quantize`` makes every projection of a tiny Gemma 4 an ``MxLinear`` (gate and up merged into one) near the
  bf16 one it replaced, its packed forward finite."""

import sys
import types
from pathlib import Path

import pytest
import torch

from karpo_decision.families.gemma import fused
from karpo_decision.families.gemma import packed as gp
from karpo_decision.model.packed import pack
from karpo_decision.serve import fp8, mxfp8, nvfp4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_gemma_blocks as cpu  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available() or mxfp8.triton is None,
                                                  reason="needs CUDA and Triton")]
GPU = torch.device("cuda")
needs_mx = pytest.mark.skipif(not torch.cuda.is_available() or not mxfp8.supported(GPU),
                              reason="needs compute capability 10.x")


class Norm(torch.nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(1 + 0.1 * torch.randn(width, device=GPU, dtype=torch.bfloat16))
        self.with_scale, self.eps = True, 1e-6


def activation(rows: int, width: int) -> torch.Tensor:
    spread = torch.logspace(-3, 3, width, device=GPU)[torch.randperm(width, device=GPU)]
    x = torch.randn(1, rows, width, device=GPU) * spread
    x[0, ::3, :mxfp8.GROUP] = 0  # whole zero blocks
    return x.to(torch.bfloat16)


@pytest.mark.parametrize("rows", [1, 127, 129, 1000])
@pytest.mark.parametrize("width", [128, 5376])
def test_kernel_quantizes_like_the_reference(rows, width):
    torch.manual_seed(0)
    x = activation(rows, width)
    got = mxfp8.Quantized.of(x)
    values, codes = mxfp8._quantize(x.reshape(-1, width))
    assert torch.equal(got.values.view(torch.uint8), values.view(torch.uint8))
    assert torch.equal(got.codes, codes)
    assert torch.equal(got.swizzled().view(torch.uint8), nvfp4.swizzle(codes).view(torch.uint8))
    rows_ = torch.tensor([0, rows - 1], device=GPU)
    part = got[:, rows_]
    assert torch.equal(part.swizzled().view(torch.uint8), nvfp4.swizzle(codes[rows_]).view(torch.uint8))


def test_kernel_fuses_the_norm_and_the_gate():
    torch.manual_seed(0)
    x, norm = activation(300, 5376), Norm(5376)
    got = mxfp8.Quantized.of(x, norm=norm)
    values, codes = mxfp8._quantize(fused.norm(norm, x).reshape(-1, 5376))
    assert (got.values.view(torch.uint8) != values.view(torch.uint8)).float().mean() < 1e-4  # the RMS sum's order
    assert (got.codes != codes).float().mean() < 1e-4
    gate, up = (torch.randn(1, 300, 1024, device=GPU, dtype=torch.bfloat16) * 2 for _ in range(2))
    got = mxfp8.Quantized.of(torch.cat((gate, up), -1), gated=True)
    assert got.shape == gate.shape
    values, codes = mxfp8._quantize(fused.gelu_mul(gate, up).reshape(-1, 1024))
    assert (got.values.view(torch.uint8) != values.view(torch.uint8)).float().mean() < 1e-4  # tanh's last bit
    assert torch.equal(got.codes, codes)


def linear(width: int, out: int) -> torch.nn.Linear:
    torch.manual_seed(0)
    layer = torch.nn.Linear(width, out, bias=False, device=GPU, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.normal_(0, 0.02)
    return layer


@needs_mx
@pytest.mark.parametrize("rows", [1, 2, 7, 127, 128, 300, 4096])
@pytest.mark.parametrize(("width", "out"), [(5376, 4096), (21504, 5376), (16384, 5376)])
def test_gemm_matches_the_dequantized_product(rows, width, out):
    bf16 = linear(width, out)
    mx = mxfp8.MxLinear(bf16)
    x = activation(rows, width) / 100
    with torch.inference_mode():
        got = mx(x).float()
        q = mxfp8.Quantized.of(x)
        a = mxfp8.dequantize(q.values, q.codes)
        b = mxfp8.dequantize(mx.weight, mxfp8._quantize(bf16.weight)[1])
        want = a @ b.t()
        plain = bf16(x).float()
    assert got.shape == (1, rows, out) and torch.isfinite(got).all()
    assert ((got - want).norm() / want.norm()) < 1e-2  # float32 sums in another order, bf16 out
    assert ((got - plain).norm() / plain.norm()) < 0.05  # two e4m3 roundings


@needs_mx
def test_gemm_is_the_block_scaled_recipe_bit_for_bit():
    """``torch._scaled_mm`` on e8m0 scales runs ``scaled_mm``'s BlockWise1x32 recipe: the same product exactly."""
    import torch.nn.functional as F

    if not hasattr(F, "ScalingType"):
        pytest.skip("needs torch.nn.functional.scaled_mm")
    mx = mxfp8.MxLinear(linear(5376, 4096))
    q = mxfp8.Quantized.of(activation(300, 5376))
    with torch.inference_mode():
        got = mx(q)
        want = F.scaled_mm(q.values, mx.weight.t(), q.swizzled(), F.ScalingType.BlockWise1x32, mx.weight_scales,
                           F.ScalingType.BlockWise1x32, swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                           swizzle_b=F.SwizzleType.SWIZZLE_32_4_4, output_dtype=torch.bfloat16)
    assert torch.equal(got.reshape(want.shape), want)


@needs_mx
def test_mx_linear_replays_under_a_cuda_graph():
    mx = mxfp8.MxLinear(linear(5376, 1024))
    x = activation(256, 5376)
    with torch.inference_mode():
        eager = mx(x)
        static = x.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            mx(static)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = mx(static)
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(out, eager)


def build_wide():
    """``build_tiny`` with every projection input a multiple of 128 wide."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

    config = Gemma4TextConfig(vocab_size=97, hidden_size=128, intermediate_size=256, num_hidden_layers=len(cpu.TYPES),
                              num_attention_heads=4, num_key_value_heads=2, head_dim=32, global_head_dim=64,
                              num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=cpu.WINDOW,
                              layer_types=cpu.TYPES, hidden_size_per_layer_input=0, final_logit_softcapping=30.0)
    config._attn_implementation = "sdpa"
    lm = Gemma4TextModel(config).float()
    with torch.no_grad():
        for p in lm.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return lm


@needs_mx
def test_fp8_quantize_makes_mx_projections_near_bf16():
    torch.manual_seed(0)
    lm = build_wide().to(GPU, torch.bfloat16)
    packed = gp.Packed(types.SimpleNamespace(language_model=lm), "bidirectional")
    torch.manual_seed(1)
    seqs = [cpu.sequence(13, []), cpu.sequence(11, [5, 7])]
    linears = {path: m for path, m in lm.named_modules() if path.rsplit(".", 1)[-1] in fp8.PROJECTIONS}
    inputs = {}

    def keep(module, args):
        inputs[module] = args[0]

    hooks = [m.register_forward_pre_hook(keep) for m in linears.values()]
    with torch.inference_mode():
        packed(pack(seqs, None, GPU))
    for hook in hooks:
        hook.remove()
    sliding = sum(t == gp.SLIDING for t in cpu.TYPES)
    assert fp8.quantize(packed) == 7 * sliding + 6 * (len(cpu.TYPES) - sliding)
    assert packed.norm_input is mxfp8.norm and packed.mlp is mxfp8.mlp
    with torch.inference_mode():
        for path, plain in linears.items():
            parent, name = path.rsplit(".", 1)
            x, y = inputs[plain], plain(inputs[plain]).float()
            if name in ("gate_proj", "up_proj"):  # one GEMM, gate's outputs then up's
                assert getattr(lm.get_submodule(parent), name) is None, path
                both = getattr(lm.get_submodule(parent), mxfp8.GATE_UP)
                assert isinstance(both, mxfp8.MxLinear), path
                got = both(x).float().split(both.out_features // 2, -1)[name == "up_proj"]
            else:
                replaced = lm.get_submodule(path)
                assert isinstance(replaced, mxfp8.MxLinear), path
                got = replaced(x).float()
            assert ((got - y).norm() / y.norm()) < 0.05, path
        got = packed(pack(seqs, None, GPU)).float()
    assert torch.isfinite(got).all()
