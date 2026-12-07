"""NVFP4 (W4A4) decoder projections, read from a pre-quantized checkpoint (compressed-tensors' ``nvfp4-pack-quantized``,
written by ``karpo_decision.quantize``): each weight in FP4 (e2m1, two per byte) with one e4m3 scale per 16 inputs and
one float32 scale per tensor; each activation row quantized the same way as it arrives, its per-tensor scale
calibrated offline. An activation read by several projections is quantized once, in the fused op that produces it
(``norm``, ``mlp``), as in ``serve.fp8``.

On Blackwell (sm_100, sm_120) the product is one FP4 GEMM (cuBLASLt, through the op behind PyTorch's
``torch.nn.functional.scaled_mm``: float32 accumulation, the two per-tensor scales applied in its epilogue, bf16 out).
Elsewhere it is emulated with the same quantized values: the 4-bit weights stay in memory and are expanded per call,
the activation is quantized as on Blackwell, and the product runs in bf16 (exact products, float32 accumulation), so
answers stay within accumulation noise of the native path at about the same weight memory, more slowly.

Scales follow compressed-tensors: a tensor's ``global_scale`` is 448 * 6 / its absolute maximum, a group's e4m3 scale
is ``global_scale`` * its absolute maximum / 6, and a value is ``code * scale / global_scale``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from ..families.gemma import fused

try:  # Triton comes with PyTorch's CUDA builds; without it the compiled torch ops quantize
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover - macOS and CPU-only builds
    triton = None

E4M3 = torch.float8_e4m3fn
E4M3_MAX = torch.finfo(E4M3).max
#: The largest e2m1 magnitude (the magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6 by their 3-bit codes).
FP4_MAX = 6.0
#: Inputs per e4m3 scale.
GROUP = 16
#: The 4-bit code's sign bit.
SIGN = 8
#: cuBLASLt's scale layout: tiles of 128 rows by 4 scales.
TILE_ROWS, TILE_COLS = 128, 4
#: The compute capabilities with FP4 tensor cores (data center and workstation Blackwell).
FP4_MAJORS = (10, 12)
#: The name of the buffer holding the activation scale on a norm that feeds NVFP4 projections (``attach``).
INPUT_SCALE = "nvfp4_input_scale"
#: ``scaled_mm``'s two-level NVFP4 recipe for each operand (block scales, then the per-tensor factor) and their
#: layouts, as the integers ``torch._scaled_mm_v2`` takes.
RECIPE, SWIZZLE = (([F.ScalingType.BlockWise1x16.value, F.ScalingType.TensorWise.value],
                    [F.SwizzleType.SWIZZLE_32_4_4.value, F.SwizzleType.NO_SWIZZLE.value])
                   if hasattr(F, "ScalingType") else ([], []))


def global_scale(amax: torch.Tensor) -> torch.Tensor:
    """The per-tensor scale of a tensor whose absolute maximum is ``amax`` (float32, shape (1,))."""
    return (E4M3_MAX * FP4_MAX / amax.float().clamp(min=torch.finfo(torch.float32).tiny)).reshape(1)


def _codes(q: torch.Tensor) -> torch.Tensor:
    """e2m1 codes of ``q`` (float32, |q| <= 6 up to the e4m3 rounding of its scale), rounded to nearest, ties to the
    even code, as the hardware conversion rounds; beyond 6 saturates."""
    a = q.abs()
    code = ((a > 0.25).to(torch.uint8) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5)
            + (a > 5.0))
    return code | (torch.signbit(q).to(torch.uint8) << 3)


def _quantize(x: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of ``x`` (N, K) in groups of 16 with the per-tensor ``scale``: (N, K / 2) uint8 codes, two per byte, the
    first in the low half; (N, K / 16) e4m3 group scales."""
    rows, width = x.shape
    groups = x.float().reshape(rows, width // GROUP, GROUP)
    scales = (groups.abs().amax(-1) * (scale / FP4_MAX)).clamp(max=E4M3_MAX).to(E4M3)
    wide = scales.float()
    inverse = torch.where(wide > 0, scale / wide, torch.zeros_like(wide))
    codes = _codes(groups * inverse[..., None]).reshape(rows, width)
    return codes[:, 0::2] | (codes[:, 1::2] << 4), scales


def quantize(x: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_quantize`` over the rows of ``x`` (..., K)."""
    return _quantize(x.reshape(-1, x.shape[-1]), scale)


def values(packed: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(N, K) code * group scale of packed codes (N, K / 2) and their scales (N, K / 16), without the per-tensor
    scale: exact in bf16 (at most 6 significant bits)."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(packed.shape[0], -1)
    exponent, mantissa = ((codes >> 1) & 3).float(), (codes & 1).float()
    magnitude = torch.where(exponent == 0, mantissa * 0.5, torch.exp2(exponent - 1) * (1 + mantissa * 0.5))
    signed = torch.where(codes >= SIGN, -magnitude, magnitude)
    rows, width = signed.shape
    grouped = signed.reshape(rows, width // GROUP, GROUP) * scales.float()[..., None]
    return grouped.reshape(rows, width).to(dtype)


def dequantize(packed: torch.Tensor, scales: torch.Tensor, scale: torch.Tensor,
               dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The values a quantized tensor stands for, (N, K)."""
    return (values(packed, scales) / scale.float()).to(dtype)


def swizzle(scales: torch.Tensor) -> torch.Tensor:
    """Group scales (N, K / 16) in cuBLASLt's block-scaling layout (rows padded to 128, columns to 4), flat."""
    rows, cols = scales.shape
    padded_rows, padded_cols = -(-rows // TILE_ROWS) * TILE_ROWS, -(-cols // TILE_COLS) * TILE_COLS
    raw = scales.view(torch.uint8)
    if (rows, cols) != (padded_rows, padded_cols):
        raw = F.pad(raw, (0, padded_cols - cols, 0, padded_rows - rows))
    tiles = raw.view(padded_rows // TILE_ROWS, TILE_ROWS, padded_cols // TILE_COLS, TILE_COLS).permute(0, 2, 1, 3)
    return tiles.reshape(-1, 4, 32, TILE_COLS).transpose(1, 2).reshape(-1).view(E4M3).contiguous()


#: Like ``fused``'s ops, in one kernel on GPU, compiled for static widths with only the sequence (dimension 1) dynamic.
to_fp4 = fused._on_gpu(quantize)


def _norm_fp4(x: torch.Tensor, weight: torch.Tensor | None, eps: float,
              scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize(fused._rms_norm(x, weight, eps), scale)


def _gelu_mul_fp4(gate: torch.Tensor, up: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``fused.gelu_mul``'s result quantized; computed in float32 and rounded once to bf16, as the compiled op does."""
    return quantize(fused._gelu_mul(gate.float(), up.float()).to(gate.dtype), scale)


#: ``emulate_precision_casts`` keeps the bf16 rounding of the op output before the quantization, as when the
#: projection quantized it.
norm_fp4 = fused._on_gpu(_norm_fp4, emulate_precision_casts=True)
gelu_mul_fp4 = fused._on_gpu(_gelu_mul_fp4, emulate_precision_casts=True)

#: Inputs per program step of the Triton quantization (a multiple of 64: four groups per scale tile column).
KERNEL_BLOCK = 256

if triton is not None:

    @triton.jit
    def _quantize_kernel(x_ptr, weight_ptr, packed_ptr, scales_ptr, swizzled_ptr, scale_ptr, rows, width, eps,
                         NORM: tl.constexpr, WEIGHTED: tl.constexpr, GATED: tl.constexpr, BLOCK: tl.constexpr):
        """One row per program, ``BLOCK`` inputs per step: the row (with ``NORM``, its RMS norm; with ``GATED``,
        gelu_tanh(x) * up, ``weight_ptr`` holding ``up``) rounded to bf16, then ``_quantize``'s codes and group
        scales, the scales written twice (row-major and in cuBLASLt's layout). Rows past ``rows`` up to the next
        multiple of 128 only zero their scales in that layout."""
        row = tl.program_id(0)
        groups = width // 16
        tile = (row // 128) * (groups // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4
        group = tl.arange(0, BLOCK // 16)
        if row < rows:
            scale = tl.load(scale_ptr)
            step = tl.arange(0, BLOCK)
            if NORM:
                total = tl.zeros((BLOCK,), tl.float32)
                for start in range(0, width, BLOCK):
                    v = tl.load(x_ptr + row * width + start + step, mask=start + step < width, other=0.0)
                    v = v.to(tl.float32)
                    total += v * v
                inverse_rms = 1.0 / tl.sqrt_rn(tl.sum(total) / width + eps)
            for start in range(0, width, BLOCK):
                inside = start + step < width
                v = tl.load(x_ptr + row * width + start + step, mask=inside, other=0.0).to(tl.float32)
                if NORM:
                    v = v * inverse_rms
                    if WEIGHTED:
                        v = v * tl.load(weight_ptr + start + step, mask=inside, other=0.0).to(tl.float32)
                    v = v.to(tl.bfloat16).to(tl.float32)
                if GATED:
                    up = tl.load(weight_ptr + row * width + start + step, mask=inside, other=0.0).to(tl.float32)
                    inner = 0.7978845608028654 * (v + 0.044715 * v * v * v)
                    v = (0.5 * v * (1.0 + libdevice.tanh(inner)) * up).to(tl.bfloat16).to(tl.float32)
                v = tl.reshape(v, (BLOCK // 16, 16))
                peak = tl.max(tl.abs(v), axis=1)
                group_scale = tl.minimum(peak * (scale / 6.0), 448.0).to(tl.float8e4nv)
                wide = group_scale.to(tl.float32)
                factor = tl.where(wide > 0, tl.fdiv(tl.zeros_like(wide) + scale, wide, ieee_rounding=True), 0.0)
                q = v * factor[:, None]
                a = tl.abs(q)
                code = ((a > 0.25).to(tl.uint8) + (a >= 0.75).to(tl.uint8) + (a > 1.25).to(tl.uint8)
                        + (a >= 1.75).to(tl.uint8) + (a > 2.5).to(tl.uint8) + (a >= 3.5).to(tl.uint8)
                        + (a > 5.0).to(tl.uint8))
                code = code | ((q.to(tl.int32, bitcast=True) < 0).to(tl.uint8) << 3)
                low, high = tl.split(tl.reshape(code, (BLOCK // 2, 2)))
                half = tl.arange(0, BLOCK // 2)
                tl.store(packed_ptr + row * (width // 2) + start // 2 + half, low | (high << 4),
                         mask=start + 2 * half < width)
                g = start // 16 + group
                raw = group_scale.to(tl.uint8, bitcast=True)
                tl.store(scales_ptr + row * groups + g, raw, mask=g < groups)
                tl.store(swizzled_ptr + tile + (g // 4) * 512 + g % 4, raw, mask=g < groups)
        else:
            for start in range(0, width, BLOCK):
                g = start // 16 + group
                tl.store(swizzled_ptr + tile + (g // 4) * 512 + g % 4, tl.zeros((BLOCK // 16,), tl.uint8),
                         mask=g < groups)


def _kernel_quantize(x: torch.Tensor, scale: torch.Tensor, norm: Any = None,
                     up: torch.Tensor | None = None) -> Quantized | None:
    """``x`` (..., K) quantized by the Triton kernel: after ``norm`` (a ``Gemma4RMSNorm``) when given, or as the gate
    of ``gelu_tanh(x) * up``; None where the kernel does not run (no Triton, not CUDA, K not a multiple of 64)."""
    width = x.shape[-1]
    if triton is None or not x.is_cuda or width % (4 * GROUP):
        return None
    flat = x.reshape(-1, width).contiguous()
    rows = flat.shape[0]
    padded = -(-rows // TILE_ROWS) * TILE_ROWS
    packed = torch.empty(rows, width // 2, dtype=torch.uint8, device=x.device)
    scales = torch.empty(rows, width // GROUP, dtype=torch.uint8, device=x.device)
    swizzled = torch.empty(padded * width // GROUP, dtype=torch.uint8, device=x.device)
    weight = norm.weight if norm is not None and norm.with_scale else None
    second = up.reshape(-1, width).contiguous() if up is not None else weight
    eps = float(fused.norm_eps(norm)) if norm is not None else 0.0
    if padded:
        _quantize_kernel[(padded,)](flat, flat if second is None else second, packed, scales, swizzled, scale, rows,
                                    width, eps, NORM=norm is not None, WEIGHTED=weight is not None,
                                    GATED=up is not None, BLOCK=KERNEL_BLOCK)
    return Quantized(packed, scales.view(E4M3), scale, x.shape, x.dtype, swizzled.view(E4M3))


@dataclass
class Quantized:
    """An activation's rows in FP4 with their group scales, quantized once for every projection that reads it."""

    values: torch.Tensor  # (N, K / 2) uint8, two codes per byte
    scales: torch.Tensor  # (N, K / 16) e4m3
    scale: torch.Tensor  # (1,) float32, the per-tensor scale it was quantized with
    shape: torch.Size  # the activation's shape (..., K), N = its rows
    dtype: torch.dtype
    _swizzled: torch.Tensor | None = field(default=None, repr=False)

    @staticmethod
    def of(x: torch.Tensor, scale: torch.Tensor) -> Quantized:
        """``x`` is (1, T, K): the sequence, dimension 1, is the only dimension compiled as dynamic."""
        quantized = _kernel_quantize(x, scale)
        if quantized is not None:
            return quantized
        packed, scales = to_fp4(x, scale)
        return Quantized(packed, scales, scale, x.shape, x.dtype)

    def swizzled(self) -> torch.Tensor:
        """The group scales in cuBLASLt's layout, made once for every projection that reads the activation."""
        if self._swizzled is None:
            self._swizzled = swizzle(self.scales)
        return self._swizzled

    def __getitem__(self, index: tuple) -> Quantized:
        """``q[:, rows]`` of a (1, T, K) activation: those rows' codes and scales."""
        _, rows = index
        return Quantized(self.values[rows], self.scales[rows], self.scale,
                         torch.Size((1, rows.numel(), self.shape[-1])), self.dtype)


def native(device: torch.device) -> bool:
    """Whether ``device`` runs the FP4 GEMM: a Blackwell GPU and a PyTorch with two-level-scaled NVFP4 ``scaled_mm``."""
    if device.type != "cuda" or not RECIPE or not hasattr(torch, "_scaled_mm_v2"):
        return False
    return torch.cuda.get_device_capability(device)[0] in FP4_MAJORS


class Nvfp4Linear(torch.nn.Module):
    """A bias-free ``nn.Linear`` read from a checkpoint in NVFP4: ``weight`` (out, in / 2) packed codes,
    ``weight_scales`` (out, in / 16) e4m3 group scales (in cuBLASLt's layout when ``fp4_gemm``), the per-tensor weight
    and input scales."""

    def __init__(self, packed: torch.Tensor, scales: torch.Tensor, weight_scale: torch.Tensor,
                 input_scale: torch.Tensor, fp4_gemm: bool) -> None:
        super().__init__()
        self.out_features, self.in_features = packed.shape[0], packed.shape[1] * 2
        if scales.shape != (self.out_features, self.in_features // GROUP):
            raise ValueError(f"group scales {tuple(scales.shape)} do not fit a ({self.out_features}, "
                             f"{self.in_features}) weight")
        self.fp4_gemm = fp4_gemm
        self.register_buffer("weight", packed.view(torch.uint8))
        self.register_buffer("weight_scales", swizzle(scales) if fp4_gemm else scales.view(E4M3))
        self.register_buffer("weight_scale", weight_scale.float().reshape(1))
        self.register_buffer("input_scale", input_scale.float().reshape(1))
        # The GEMM's dequantization factors: a value is code * group scale / per-tensor scale.
        self.register_buffer("weight_factor", 1.0 / self.weight_scale)
        self.register_buffer("input_factor", 1.0 / self.input_scale)

    @property
    def fp4_weight(self) -> torch.Tensor:
        """The weight as the GEMM's (in / 2, out) FP4 operand."""
        return self.weight.view(torch.float4_e2m1fn_x2).t()

    def forward(self, x: torch.Tensor | Quantized) -> torch.Tensor:
        q = x if isinstance(x, Quantized) else Quantized.of(x, self.input_scale)
        if self.fp4_gemm:  # torch.nn.functional.scaled_mm's op, without its per-call argument conversions
            out = torch._scaled_mm_v2(q.values.view(torch.float4_e2m1fn_x2), self.fp4_weight,
                                      [q.swizzled(), self.input_factor], RECIPE, SWIZZLE,
                                      [self.weight_scales, self.weight_factor], RECIPE, SWIZZLE, None, q.dtype)
        else:
            a = values(q.values, q.scales, q.dtype)
            b = values(self.weight, self.weight_scales, q.dtype)
            out = ((a @ b.t()).float() * (self.input_factor * self.weight_factor)).to(q.dtype)
        return out.reshape(*q.shape[:-1], self.out_features)


def norm(module: Any, x: torch.Tensor) -> Quantized | torch.Tensor:
    """A ``Gemma4RMSNorm`` applied to ``x`` and, when it feeds NVFP4 projections, its rows quantized in one kernel."""
    weight = module.weight if module.with_scale else None
    scale = getattr(module, INPUT_SCALE, None)
    if scale is None:
        return fused.norm(module, x)
    quantized = _kernel_quantize(x, scale, module)
    if quantized is not None:
        return quantized
    packed, scales = norm_fp4(x, weight, fused.norm_eps(module), scale)
    return Quantized(packed, scales, scale, x.shape, x.dtype)


def mlp(module: Any, x: Quantized) -> torch.Tensor:
    """A ``Gemma4TextMLP`` over a quantized input; ``down_proj``'s input is quantized as the gate is applied."""
    gate, up = module.gate_proj(x), module.up_proj(x)
    scale = module.down_proj.input_scale
    quantized = _kernel_quantize(gate, scale, up=up)
    if quantized is not None:
        return module.down_proj(quantized)
    packed, scales = gelu_mul_fp4(gate, up, scale)
    return module.down_proj(Quantized(packed, scales, scale, gate.shape, gate.dtype))


def attach(model: Any) -> None:
    """``norm`` and ``mlp`` as the ``norm_input`` and ``mlp`` hooks of ``model`` (a Gemma ``Packed`` whose decoder
    projections are ``Nvfp4Linear``), each norm holding the input scale of the projections it feeds: they read one
    activation, so they share it (``karpo_decision.quantize`` and llm-compressor calibrate it once)."""
    for layer in model.layers:
        attn, ffn = layer.self_attn, layer.mlp
        for norm_module, readers in ((layer.input_layernorm, (attn.q_proj, attn.k_proj, attn.v_proj)),
                                     (layer.pre_feedforward_layernorm, (ffn.gate_proj, ffn.up_proj))):
            readers = [r for r in readers if r is not None]
            scale = readers[0].input_scale
            if any(not torch.equal(r.input_scale, scale) for r in readers[1:]):
                raise ValueError("projections reading one activation must share its input scale")
            norm_module.register_buffer(INPUT_SCALE, scale, persistent=False)
    model.norm_input, model.mlp = norm, mlp
