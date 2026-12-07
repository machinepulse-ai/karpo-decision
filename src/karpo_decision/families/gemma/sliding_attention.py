"""Gemma's sliding-window layers (head size 256, causal by position, a query sees itself and the window - 1 keys
before it) over a pack's virtual sequences, queries and keys with their own boundaries (a branch's keys are the shared
block's tail, then its own rows; causal aligned at each sequence's end).

On Blackwell with flash-attention 4 installed (CuTe DSL kernels, ``flash-attn-4``), its varlen kernels; on other
CUDA devices torch's varlen flash attention (FlashAttention-2 kernels); off CUDA (CPU, Apple Silicon MPS), chunked
masked ``scaled_dot_product_attention`` where each chunk of ``CHUNK`` query rows reads only the keys its window
reaches, so attention memory scales linearly with sequence length. FA4's dedicated d256 backward refuses windowed
attention; its generic SM100 d256 backward (``FLASH_ATTENTION_HD256_GENERIC_BWD=1``) takes it. Against float32,
outputs and gradients stay within bf16 rounding (as the FA2 path's).

FA4 runs as a torch operator (``karpo::fa4_sliding``, its backward ``karpo::fa4_sliding_backward``) rather than FA4's
own autograd function: a selectively recomputed layer then keeps its output (``model.packed.KEPT_OPS``) instead of
running the forward kernel again in backward.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention.varlen import varlen_attn

os.environ.setdefault("FLASH_ATTENTION_HD256_GENERIC_BWD", "1")
# FA4 compiles a kernel per configuration it picks from the shapes (GQA packing, splits, tiles), each in ~0.4 s, on
# every rank: compiled kernels persist on disk (file-locked, under FLASH_ATTENTION_CUTE_DSL_CACHE_DIR or the temporary
# directory) so a run or rank finds the ones any earlier one built.
os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
try:
    from flash_attn.cute import interface as _fa4
except ImportError:  # no flash-attn-4: torch's varlen attention serves
    _fa4 = None

HEAD = 256
#: Query rows answered per SDPA call off CUDA; each chunk reads at most ``CHUNK + window`` keys.
CHUNK = 256


@torch.library.custom_op("karpo::fa4_sliding", mutates_args=())
def _forward(query: Tensor, key: Tensor, value: Tensor, q_cu: Tensor, k_cu: Tensor, max_q: int, max_k: int,
             scale: float, window: int) -> tuple[Tensor, Tensor]:
    out, lse, *_ = _fa4._flash_attn_fwd(query, key, value, cu_seqlens_q=q_cu, cu_seqlens_k=k_cu, max_seqlen_q=max_q,
                                        max_seqlen_k=max_k, softmax_scale=scale, causal=True,
                                        window_size_left=window, window_size_right=0, return_lse=True)
    return out, lse


@_forward.register_fake
def _(query, key, value, q_cu, k_cu, max_q, max_k, scale, window):
    return query.new_empty(query.shape), query.new_empty(query.shape[1], query.shape[0], dtype=torch.float32)


@torch.library.custom_op("karpo::fa4_sliding_backward", mutates_args=())
def _backward(grad: Tensor, query: Tensor, key: Tensor, value: Tensor, out: Tensor, lse: Tensor, q_cu: Tensor,
              k_cu: Tensor, max_q: int, max_k: int, scale: float, window: int) -> tuple[Tensor, Tensor, Tensor]:
    dq, dk, dv, *_ = _fa4._flash_attn_bwd(query, key, value, out, grad, lse, scale, True, 0.0,
                                          window_size_left=window, window_size_right=0, cu_seqlens_q=q_cu,
                                          cu_seqlens_k=k_cu, max_seqlen_q=max_q, max_seqlen_k=max_k)
    return dq, dk, dv


@_backward.register_fake
def _(grad, query, key, value, out, lse, q_cu, k_cu, max_q, max_k, scale, window):
    return torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)


def _setup(ctx, inputs, output):
    query, key, value, q_cu, k_cu, ctx.max_q, ctx.max_k, ctx.scale, ctx.window = inputs
    ctx.save_for_backward(query, key, value, *output, q_cu, k_cu)


def _gradient(ctx, grad, _lse_grad):
    query, key, value, out, lse, q_cu, k_cu = ctx.saved_tensors
    dq, dk, dv = _backward(grad.contiguous(), query, key, value, out, lse, q_cu, k_cu, ctx.max_q, ctx.max_k,
                           ctx.scale, ctx.window)
    return dq, dk, dv, None, None, None, None, None, None


_forward.register_autograd(_gradient, setup_context=_setup)


def usable(query: torch.Tensor) -> bool:
    return (_fa4 is not None and query.is_cuda and query.shape[-1] == HEAD
            and query.dtype in (torch.bfloat16, torch.float16)
            and torch.cuda.get_device_capability(query.device)[0] == 10)


def _window_mask(lq: int, lk: int, window: int, device: torch.device) -> torch.Tensor:
    """(lq, lk) bool mask, True where query i sees key j: ``i + (lk - lq) - window <= j <= i + (lk - lq)``."""
    i = torch.arange(lq, device=device)[:, None] + (lk - lq)
    j = torch.arange(lk, device=device)[None, :]
    return (j <= i) & (j >= i - window)


def _chunked(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, q_cu: torch.Tensor, k_cu: torch.Tensor,
             scale: float, window: int) -> torch.Tensor:
    """Non-CUDA fallback: per virtual sequence, answer ``CHUNK`` query rows at a time over only the keys their windows
    reach (at most ``CHUNK + window`` keys), keeping attention memory linear in sequence length."""
    if window < 0:
        raise ValueError(f"sliding window must be non-negative, not {window}")
    q_bounds, k_bounds = q_cu.tolist(), k_cu.tolist()
    if len(q_bounds) != len(k_bounds):
        raise ValueError(f"{len(q_bounds) - 1} query sequences for {len(k_bounds) - 1} key sequences")
    enable_gqa = key.shape[1] != query.shape[1]
    outs = []
    for qa, qb, ka, kb in zip(q_bounds[:-1], q_bounds[1:], k_bounds[:-1], k_bounds[1:], strict=True):
        lq, lk = qb - qa, kb - ka
        if lq == 0:
            continue
        if lk < lq:
            raise ValueError(f"sliding attention: {lq} queries over {lk} keys leaves queries without a key")
        q = query[qa:qb].transpose(0, 1)[None]
        k = key[ka:kb].transpose(0, 1)[None]
        v = value[ka:kb].transpose(0, 1)[None]
        shift = lk - lq
        for start in range(0, lq, CHUNK):
            end = min(start + CHUNK, lq)
            lo = max(0, start + shift - window)
            hi = end + shift
            mask = _window_mask(end - start, hi - lo, window, query.device)
            out = F.scaled_dot_product_attention(q[:, :, start:end], k[:, :, lo:hi], v[:, :, lo:hi], attn_mask=mask,
                                                 scale=scale, enable_gqa=enable_gqa)
            outs.append(out[0].transpose(0, 1))
    if not outs:
        return query.new_empty(query.shape)
    return torch.cat(outs)


def attend(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, q_cu: torch.Tensor, k_cu: torch.Tensor,
           max_q: int, max_k: int, scale: float, window: int) -> torch.Tensor:
    """(T, heads, 256) queries over (Tk, kv heads, 256) keys and values (``q_cu`` / ``k_cu``: int32 boundaries),
    each query seeing at most ``window`` keys before its own position; (T, heads, 256)."""
    if usable(query):
        return _forward(query.contiguous(), key.contiguous(), value.contiguous(), q_cu, k_cu, max_q, max_k, scale,
                        window)[0]
    if not query.is_cuda:
        return _chunked(query, key, value, q_cu, k_cu, scale, window)
    return varlen_attn(query, key, value, q_cu, k_cu, max_q, max_k, scale=scale, window_size=(window, 0),
                       enable_gqa=key.shape[1] != query.shape[1])
