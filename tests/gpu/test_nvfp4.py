"""NVFP4 on GPU, with random weights and activations:
- the Triton quantization gives ``_quantize``'s codes and group scales and ``swizzle``'s layout bit for bit (rows on
  and off the 128-row tiles), and its fused norm and gelu match the compiled ops' outputs quantized;
- on Blackwell, the FP4 GEMM stays within accumulation noise of the emulated product of the same quantized values;
- an ``Nvfp4Linear`` stays near its bf16 product (4-bit rounding of weights and activations);
- under a CUDA graph, a replay gives the eager result."""

import pytest
import torch

from karpo_decision.families.gemma import fused
from karpo_decision.serve import nvfp4

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]
GPU = torch.device("cuda")
needs_triton = pytest.mark.skipif(nvfp4.triton is None, reason="needs Triton")
needs_fp4 = pytest.mark.skipif(not torch.cuda.is_available() or not nvfp4.native(GPU),
                               reason="needs FP4 tensor cores (Blackwell)")


class Norm(torch.nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(1 + 0.1 * torch.randn(width, device=GPU, dtype=torch.bfloat16))
        self.with_scale, self.eps = True, 1e-6


def activation(rows: int, width: int) -> torch.Tensor:
    spread = torch.linspace(0.1, 30, width, device=GPU)
    return (torch.randn(1, rows, width, device=GPU) * spread).to(torch.bfloat16)


@needs_triton
@pytest.mark.parametrize("rows", [1, 127, 129, 1000])
@pytest.mark.parametrize("width", [64, 5376])
def test_kernel_quantizes_like_the_reference(rows, width):
    torch.manual_seed(0)
    x = activation(rows, width)
    scale = nvfp4.global_scale(x.abs().amax() * 0.8)  # some groups saturate
    got = nvfp4._kernel_quantize(x, scale)
    packed, scales = nvfp4._quantize(x.reshape(-1, width), scale)
    assert torch.equal(got.values, packed)
    assert torch.equal(got.scales.view(torch.uint8), scales.view(torch.uint8))
    assert torch.equal(got.swizzled().view(torch.uint8), nvfp4.swizzle(scales).view(torch.uint8))


@needs_triton
def test_kernel_fuses_the_norm_and_the_gate():
    torch.manual_seed(0)
    x, norm = activation(300, 5376), Norm(5376)
    scale = nvfp4.global_scale(fused.norm(norm, x).abs().amax())
    got = nvfp4._kernel_quantize(x, scale, norm)
    packed, scales = nvfp4._quantize(fused.norm(norm, x).reshape(-1, 5376), scale)
    assert (got.values != packed).float().mean() < 1e-4  # the RMS's float32 sum in another order, rarely
    assert (got.scales.view(torch.uint8) != scales.view(torch.uint8)).float().mean() < 1e-4
    gate, up = (torch.randn(1, 300, 1024, device=GPU, dtype=torch.bfloat16) * 2 for _ in range(2))
    scale = nvfp4.global_scale(fused.gelu_mul(gate, up).abs().amax())
    got = nvfp4._kernel_quantize(gate, scale, up=up)
    packed, scales = nvfp4._quantize(fused.gelu_mul(gate, up).reshape(-1, 1024), scale)
    assert torch.equal(got.values, packed) and torch.equal(got.scales.view(torch.uint8), scales.view(torch.uint8))


def linear_pair(rows: int, width: int, out: int) -> tuple[torch.Tensor, nvfp4.Nvfp4Linear, nvfp4.Nvfp4Linear]:
    torch.manual_seed(0)
    x = activation(rows, width) / 10
    weight = torch.randn(out, width, device=GPU, dtype=torch.bfloat16) * 0.02
    w_scale, x_scale = nvfp4.global_scale(weight.abs().amax()), nvfp4.global_scale(x.abs().amax())
    packed, scales = nvfp4._quantize(weight, w_scale)
    return x, *(nvfp4.Nvfp4Linear(packed, scales, w_scale, x_scale, fp4_gemm=gemm) for gemm in (True, False))


@needs_fp4
@pytest.mark.parametrize("rows", [1, 7, 129, 2048])
def test_fp4_gemm_matches_the_emulated_product(rows):
    x, native, emulated = linear_pair(rows, 5376, 1024)
    with torch.inference_mode():
        got, want = native(x).float(), emulated(x).float()
        bf16 = x.float() @ nvfp4.dequantize(native.weight, emulated.weight_scales, native.weight_scale).t()
    assert got.shape == (1, rows, 1024)
    assert ((got - want).norm() / want.norm()) < 1e-2  # bf16 products, float32 sums in another order
    assert ((got - bf16).norm() / bf16.norm()) < 0.15  # the activation's 4-bit rounding


@needs_fp4
def test_fp4_gemm_replays_under_a_cuda_graph():
    x, native, _ = linear_pair(256, 5376, 1024)
    with torch.inference_mode():
        eager = native(x)
        static = x.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            native(static)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = native(static)
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(out, eager)
