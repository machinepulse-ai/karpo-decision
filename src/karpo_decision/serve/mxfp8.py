"""MXFP8 decoder projections, the FP8 path (``serve.fp8.quantize``) on compute capability 10.x: weights and
activations in e4m3 with one power-of-two (e8m0) scale per 32 inputs along K, products by the block-scaled tensor-core
GEMM (cuBLASLt, through ``torch._scaled_mm`` given e8m0 scales: float32 accumulation, bf16 out).
There the row-scaled GEMM of ``serve.fp8`` runs well below this one, and a block's scale needs no reduction over its
row, so each activation is quantized in the Triton kernel that makes it (its norm, the MLP's gelu * up) in one pass.

A block's scale is the smallest power of two at least its absolute maximum / 448, so no value saturates; its e8m0
code is that power's biased float32 exponent. An activation read by several projections is quantized once, as in
``serve.fp8``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from ..families.gemma import fused
from ..prequantized import CUDA
from .fp8 import E4M3, E4M3_MAX, PROJECTIONS
from .nvfp4 import RUN_BYTES, TILE_BYTES, TILE_COLS, TILE_ROWS, TILE_RUNS, swizzle

try:  # Triton comes with PyTorch's CUDA builds
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover - macOS and CPU-only builds
    triton = None

E8M0 = torch.float8_e8m0fnu
#: Inputs per scale.
GROUP = 32
#: A float32's mantissa bits; e8m0 codes are float32 exponents (bias 127), so 2 ** (127 - code) has the exponent bits
#: ``FACTOR_BIAS - code``.
MANTISSA_BITS = 23
MANTISSA_MASK = (1 << MANTISSA_BITS) - 1
FACTOR_BIAS = 254
#: e8m0's NaN; a block holding a NaN gets it, so the product shows it.
E8M0_NAN = 255
#: Activation widths the kernel takes: whole 128-row by 4-scale tiles of cuBLASLt's layout.
WIDTH_MULTIPLE = GROUP * TILE_COLS
#: The attribute holding an MLP's merged gate and up projections: one GEMM a layer fewer to launch.
GATE_UP = "gate_up_proj"
#: The compute capabilities served this way (data center Blackwell).
MX_MAJORS = (10,)
#: gelu_pytorch_tanh: 0.5 * x * (1 + tanh(GELU_SCALE * (x + GELU_CUBIC * x^3))).
GELU_SCALE, GELU_CUBIC = math.sqrt(2 / math.pi), 0.044715


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of ``x`` (N, K) in blocks of 32: (N, K) e4m3 values, (N, K / 32) uint8 e8m0 codes."""
    rows, width = x.shape
    blocks = x.float().reshape(rows, width // GROUP, GROUP)
    bits = (blocks.abs().amax(-1) / E4M3_MAX).view(torch.int32)
    code = ((bits >> MANTISSA_BITS) + (bits & MANTISSA_MASK).ne(0)).clamp(max=E8M0_NAN)
    factor = ((FACTOR_BIAS - code) << MANTISSA_BITS).view(torch.float32)  # 2 ** -(code - 127), exact
    values = (blocks * factor[..., None]).clamp(-E4M3_MAX, E4M3_MAX).to(E4M3)
    return values.reshape(rows, width), code.to(torch.uint8)


def dequantize(values: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """The float32 values (N, K) that e4m3 ``values`` (N, K) and their e8m0 ``codes`` (N, K / 32) stand for."""
    rows, width = values.shape
    scale = torch.exp2(codes.float() - (FACTOR_BIAS // 2))
    return (values.float().reshape(rows, width // GROUP, GROUP) * scale[..., None]).reshape(rows, width)


#: Inputs per program step of the Triton quantization (a multiple of ``GROUP``), and its warps per program.
KERNEL_BLOCK = 2048
KERNEL_WARPS = 4

if triton is not None:
    # The module's constants as the kernel reads them: a Triton kernel reads only constexpr globals. Globals rather
    # than arguments keep each launch's argument binding short; a layer launches the kernel four times.
    _GROUP, _E4M3_MAX, _MANTISSA_BITS, _MANTISSA_MASK, _FACTOR_BIAS, _E8M0_NAN = map(
        tl.constexpr, (GROUP, E4M3_MAX, MANTISSA_BITS, MANTISSA_MASK, FACTOR_BIAS, E8M0_NAN))
    _TILE_ROWS, _TILE_COLS, _TILE_RUNS, _TILE_BYTES, _RUN_BYTES = map(
        tl.constexpr, (TILE_ROWS, TILE_COLS, TILE_RUNS, TILE_BYTES, RUN_BYTES))
    _GELU_SCALE, _GELU_CUBIC = tl.constexpr(GELU_SCALE), tl.constexpr(GELU_CUBIC)

    @triton.jit(do_not_specialize=["rows"])
    def _quantize_kernel(x_ptr, second_ptr, values_ptr, codes_ptr, swizzled_ptr, rows, width, stride, eps,
                         NORM: tl.constexpr, WEIGHTED: tl.constexpr, GATED: tl.constexpr, BLOCK: tl.constexpr):
        """One row per program, ``BLOCK`` inputs per step: the row (with ``NORM``, its RMS norm, ``second_ptr``
        holding the norm's weight when ``WEIGHTED``; with ``GATED``, gelu_tanh(x) * up, ``second_ptr`` holding ``up``;
        rows of ``x`` and ``up`` ``stride`` apart) rounded to bf16, then ``_quantize``'s values and codes, the codes
        written twice (row-major and in cuBLASLt's layout, ``swizzle``'s). Rows past ``rows`` up to the next multiple
        of ``TILE_ROWS`` only zero their codes in that layout. Not specialized on ``rows``, which changes with every
        pack."""
        row = tl.program_id(0).to(tl.int64)  # row * width passes 2^31 on long packs of the widest projections
        groups = width // _GROUP
        tile = ((row // _TILE_ROWS) * (groups // _TILE_COLS) * _TILE_BYTES + (row % _TILE_RUNS) * _RUN_BYTES
                + ((row % _TILE_ROWS) // _TILE_RUNS) * _TILE_COLS)
        group = tl.arange(0, BLOCK // _GROUP)
        if row < rows:
            step = tl.arange(0, BLOCK)
            if NORM:
                total = tl.zeros((BLOCK,), tl.float32)
                for start in range(0, width, BLOCK):
                    v = tl.load(x_ptr + row * stride + start + step, mask=start + step < width, other=0.0)
                    v = v.to(tl.float32)
                    total += v * v
                inverse_rms = 1.0 / tl.sqrt_rn(tl.sum(total) / width + eps)
            for start in range(0, width, BLOCK):
                inside = start + step < width
                v = tl.load(x_ptr + row * stride + start + step, mask=inside, other=0.0).to(tl.float32)
                if NORM:
                    v = v * inverse_rms
                    if WEIGHTED:
                        v = v * tl.load(second_ptr + start + step, mask=inside, other=0.0).to(tl.float32)
                    v = v.to(tl.bfloat16).to(tl.float32)
                if GATED:
                    up = tl.load(second_ptr + row * stride + start + step, mask=inside, other=0.0).to(tl.float32)
                    inner = _GELU_SCALE * (v + _GELU_CUBIC * v * v * v)
                    v = (0.5 * v * (1.0 + libdevice.tanh(inner)) * up).to(tl.bfloat16).to(tl.float32)
                v = tl.reshape(v, (BLOCK // _GROUP, _GROUP))
                peak = tl.max(tl.abs(v), axis=1)
                bits = tl.fdiv(peak, tl.full(peak.shape, _E4M3_MAX, tl.float32), ieee_rounding=True)
                bits = bits.to(tl.int32, bitcast=True)
                code = tl.minimum((bits >> _MANTISSA_BITS) + ((bits & _MANTISSA_MASK) != 0).to(tl.int32), _E8M0_NAN)
                factor = ((_FACTOR_BIAS - code) << _MANTISSA_BITS).to(tl.float32, bitcast=True)
                q = tl.minimum(tl.maximum(v * factor[:, None], -_E4M3_MAX), _E4M3_MAX).to(tl.float8e4nv)
                tl.store(values_ptr + row * width + start + step, tl.reshape(q, (BLOCK,)), mask=inside)
                g = start // _GROUP + group
                raw = code.to(tl.uint8)
                tl.store(codes_ptr + row * groups + g, raw, mask=g < groups)
                tl.store(swizzled_ptr + tile + (g // _TILE_COLS) * _TILE_BYTES + g % _TILE_COLS, raw, mask=g < groups)
        else:
            for start in range(0, width, BLOCK):
                g = start // _GROUP + group
                tl.store(swizzled_ptr + tile + (g // _TILE_COLS) * _TILE_BYTES + g % _TILE_COLS,
                         tl.zeros((BLOCK // _GROUP,), tl.uint8), mask=g < groups)


@dataclass
class Quantized:
    """An activation's rows in e4m3 with their e8m0 block codes, quantized once for every projection that reads it."""

    values: torch.Tensor  # (N, K) e4m3
    codes: torch.Tensor  # (N, K / 32) uint8
    shape: torch.Size  # the activation's shape (..., K), N = its rows
    dtype: torch.dtype
    _swizzled: torch.Tensor | None = field(default=None, repr=False)

    @staticmethod
    def of(x: torch.Tensor, norm: Any = None, gated: bool = False) -> Quantized:
        """``x`` (..., K) quantized by the Triton kernel: after ``norm`` (a ``Gemma4RMSNorm``) when given; with
        ``gated``, ``x`` is (..., 2K), gate then up (``MxLinear.merged``), and gelu_tanh(gate) * up is quantized."""
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        stride = flat.shape[1]
        width = stride // 2 if gated else stride
        rows = flat.shape[0]
        padded = -(-rows // TILE_ROWS) * TILE_ROWS
        groups = width // GROUP
        # One allocation (short requests are bound by the host's launches): the swizzled codes first, so each part
        # starts on a multiple of 128 bytes.
        swizzled_bytes, values_bytes = padded * groups, rows * width
        memory = torch.empty(swizzled_bytes + values_bytes + rows * groups, dtype=torch.uint8, device=x.device)
        swizzled = memory[:swizzled_bytes]
        values = memory[swizzled_bytes:swizzled_bytes + values_bytes].view(E4M3).view(rows, width)
        codes = memory[swizzled_bytes + values_bytes:].view(rows, groups)
        weight = norm.weight if norm is not None and norm.with_scale else None
        second = flat[:, width:] if gated else weight
        eps = float(fused.norm_eps(norm)) if norm is not None else 0.0
        if padded:
            _quantize_kernel[(padded,)](flat, flat if second is None else second, values, codes, swizzled, rows,
                                        width, stride, eps, NORM=norm is not None, WEIGHTED=weight is not None,
                                        GATED=gated, BLOCK=KERNEL_BLOCK, num_warps=KERNEL_WARPS)
        return Quantized(values, codes, torch.Size((*x.shape[:-1], width)), x.dtype, swizzled.view(E8M0))

    def swizzled(self) -> torch.Tensor:
        """The codes in cuBLASLt's layout (e8m0), made once for every projection that reads the activation."""
        if self._swizzled is None:
            self._swizzled = swizzle(self.codes).view(E8M0)
        return self._swizzled

    def __getitem__(self, index: tuple) -> Quantized:
        """``q[:, rows]`` of a (1, T, K) activation: those rows' values and codes."""
        _, rows = index
        return Quantized(self.values[rows], self.codes[rows], torch.Size((1, rows.numel(), self.shape[-1])),
                         self.dtype)


def supported(device: torch.device) -> bool:
    """Whether ``device`` serves FP8 this way: compute capability 10.x, Triton, and a PyTorch with MXFP8
    ``_scaled_mm`` (e8m0 scales)."""
    if device.type != CUDA or triton is None or not hasattr(torch, "float8_e8m0fnu"):
        return False
    return torch.cuda.get_device_capability(device)[0] in MX_MAJORS


class MxLinear(torch.nn.Module):
    """A bias-free ``nn.Linear`` with an e4m3 weight and an e8m0 scale per 32 inputs, quantized from a bf16 linear at
    load."""

    def __init__(self, *linears: torch.nn.Linear) -> None:
        """One linear, or several reading the same input (``merged``), their outputs side by side."""
        super().__init__()
        if any(linear.bias is not None for linear in linears):
            raise ValueError("FP8 projections have no bias")
        weight = torch.cat([linear.weight.detach() for linear in linears]) if len(linears) > 1 else linears[0].weight
        q = Quantized.of(weight.detach())
        self.register_buffer("weight", q.values.clone())
        self.register_buffer("weight_scales", q.swizzled().clone())
        self.weight_t = self.weight.t()  # the GEMM's (in, out) operand, a view made once
        self.out_features, self.in_features = q.values.shape

    def forward(self, x: torch.Tensor | Quantized) -> torch.Tensor:
        q = x if isinstance(x, Quantized) else Quantized.of(x)
        # The block-scaled GEMM as torch._scaled_mm picks it from e8m0 scales: the same cuBLASLt kernel as
        # torch.nn.functional.scaled_mm's BlockWise1x32 recipe, with about 8 us less host time a call (short requests
        # are bound by the host's launches).
        out = torch._scaled_mm(q.values, self.weight_t, scale_a=q.swizzled(), scale_b=self.weight_scales,
                               out_dtype=q.dtype)
        return out.reshape(*q.shape[:-1], self.out_features)


def norm(module: Any, x: torch.Tensor) -> Quantized:
    """A ``Gemma4RMSNorm`` applied to ``x`` and its rows quantized, in one kernel."""
    return Quantized.of(x, norm=module)


def mlp(module: Any, x: Quantized) -> torch.Tensor:
    """A ``Gemma4TextMLP`` over a quantized input: gate and up in one GEMM (``GATE_UP``), ``down_proj``'s input
    quantized as the gate is applied."""
    return module.down_proj(Quantized.of(getattr(module, GATE_UP)(x), gated=True))


def _projections(layers: Any) -> list[tuple[torch.nn.Module, str, torch.nn.Linear]]:
    """The bf16 projections of decoder ``layers``: (parent, attribute, linear)."""
    return [(parent, name, child) for layer in layers for parent in layer.modules()
            for name, child in parent.named_children() if name in PROJECTIONS and isinstance(child, torch.nn.Linear)]


def applies(model: torch.nn.Module) -> bool:
    """Whether ``model``'s decoder projections go to MXFP8: on a ``supported`` device, every input width a multiple of
    ``WIDTH_MULTIPLE``."""
    found = _projections(model.layers)
    return (bool(found) and supported(found[0][2].weight.device)
            and all(linear.in_features % WIDTH_MULTIPLE == 0 for _, _, linear in found))


def quantize(model: torch.nn.Module) -> int:
    """``serve.fp8.quantize`` with ``MxLinear`` projections and this module's ``norm`` and ``mlp`` hooks; an MLP's
    gate and up projections become one (``GATE_UP``, gate first), its ``gate_proj`` and ``up_proj`` None. Returns how
    many projections were replaced."""
    replaced = 0
    for layer in model.layers:
        for parent, name, child in _projections([layer]):
            if name == "gate_proj":
                setattr(parent, GATE_UP, MxLinear(child, parent.up_proj))
                parent.gate_proj = parent.up_proj = None
                replaced += 2
            elif name != "up_proj":
                setattr(parent, name, MxLinear(child))
                replaced += 1
        torch.cuda.empty_cache()
    model.norm_input, model.mlp = norm, mlp
    return replaced
