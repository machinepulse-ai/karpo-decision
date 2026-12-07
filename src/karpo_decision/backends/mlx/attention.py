"""Chunked on-the-fly attention over Gemma 4 block plans in MLX, without ``L x L`` mask allocation.

Masks are generated per chunk directly from ``MLXBlockPlan``:
- Sliding layers slice only the keys reachable by each query chunk (at most ``SLIDING_CHUNK + window - 1`` keys),
  followed by ``see_whole`` for image spans.
- Global layers chunk over query rows (bidirectional ``mask=None`` or causal ``mask="causal"`` / chunk-local mask),
  avoiding K-way shared-block K/V duplication across question branches.
- Bidirectional last layers compute attention only at the readout marker rows over zero-copy sequence K/V slices.
- Chunks whose score matrix exceeds ``SCORES_AT_ONCE`` are evaluated eagerly so lazy graphs stay memory-bounded even
  at 32,768 tokens.

Chunked evaluation threshold and marker-only last-layer design draw on ``fluxcodestudio/karpo-apple-silicon``
(Copyright 2026 FluxCode Studio and contributors, Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from ...families.gemma.packed import block_plan as gemma_block_plan
from .vision import ImageSpanPlan, see_whole

#: Query rows per sliding-window SDPA call when an explicit window mask is needed.
SLIDING_CHUNK = 512
#: Query rows per global SDPA call.
GLOBAL_CHUNK = 1024
#: Score-matrix byte threshold above which a chunk is evaluated immediately to bound peak memory.
SCORES_AT_ONCE = 64 * 1024 * 1024
CAUSAL_MASK = "causal"
ATTENTION_SCALE = 1.0
SHARED_SEGMENT_ID = 0
CAUSAL_PREFIX_MULTIPLIER = 2
SHARED_DOMINANCE_FACTOR = 2
KV_TENSOR_COUNT = 2


@dataclass(frozen=True)
class SequencePlan:
    """One packed sequence's block layout inside the pack: shared block ``[start, shared_end)`` and branches."""

    start: int
    shared_end: int
    end: int
    branches: tuple[tuple[int, int], ...]  # empty for a single-block sequence
    marker_start: int  # slice into the pack's marker list
    marker_end: int


@dataclass
class MLXBlockPlan:
    """Attention plan built once per pack from ``Pack`` on CPU, with per-pack mask caches shared across layers."""

    sequences: tuple[SequencePlan, ...]
    segments: np.ndarray  # (T,) int32 segment id per pack token
    markers: mx.array  # (M,) int32 marker rows in pack order
    images: ImageSpanPlan | None = None
    window_masks: dict[tuple[int, int, int, int], mx.array] = field(default_factory=dict)
    global_masks: dict[tuple[int, int, int, bool], mx.array] = field(default_factory=dict)
    marker_masks: dict[tuple[int, int, int], mx.array] = field(default_factory=dict)


def build_plan(pack: Any, window: int) -> MLXBlockPlan:
    """Validate ``pack``'s block layout via ``families.gemma.packed.block_plan`` and build ``MLXBlockPlan``."""
    # Reuse upstream block_plan validation (segment order, marker-at-block-end invariant).
    gemma_block_plan(pack, window)
    bounds = pack.cu_cpu.tolist()
    segments = pack.segment_ids_cpu.numpy().astype(np.int32, copy=False)
    markers_np = pack.markers.numpy().astype(np.int32, copy=False)

    sequences: list[SequencePlan] = []
    marker_cursor = 0
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        seg = segments[a:b]
        changes = (np.flatnonzero(seg[1:] != seg[:-1]) + 1).tolist()
        starts, ends = [0, *changes], [*changes, b - a]
        shared_end = a + ends[0]
        branches = tuple((a + s, a + e) for s, e in zip(starts[1:], ends[1:], strict=True))
        n_markers = len(branches) if branches else 1
        sequences.append(SequencePlan(a, shared_end, b, branches, marker_cursor, marker_cursor + n_markers))
        marker_cursor += n_markers
    return MLXBlockPlan(tuple(sequences), segments, mx.array(markers_np))


def _maybe_eval(part: mx.array, n_heads: int, cq: int, ck: int) -> None:
    if n_heads * cq * ck * part.dtype.size > SCORES_AT_ONCE:
        mx.eval(part)


def _window_mask(cq: int, ck: int, shift: int, window: int,
                 cache: dict[tuple[int, int, int, int], mx.array]) -> mx.array | str:
    """Chunk-local sliding window mask for ``cq`` queries aligned at the end of ``ck`` keys (``shift = ck - cq``)."""
    # Query r sees key j iff r + shift - (window - 1) <= j <= r + shift.
    # When ck <= window and queries are bottom-right aligned, every j >= 0 satisfies j > i - window,
    # so MLX's fused bottom-right ``"causal"`` SDPA kernel matches identically without allocating a bool mask.
    if ck <= window and shift == ck - cq:
        return CAUSAL_MASK
    key = (cq, ck, shift, window)
    cached = cache.get(key)
    if cached is not None:
        return cached
    i = mx.arange(cq, dtype=mx.int32)[:, None] + shift
    j = mx.arange(ck, dtype=mx.int32)[None, :]
    mask = (j <= i) & (j > i - window)
    mx.eval(mask)
    cache[key] = mask
    return mask


def _sliding_contiguous(query: mx.array, key: mx.array, value: mx.array, q_start: int, q_end: int,
                        k_floor: int, window: int,
                        cache: dict[tuple[int, int, int, int], mx.array]) -> list[mx.array]:
    """Chunked sliding-window SDPA for queries ``[q_start, q_end)`` whose valid keys start at ``k_floor``."""
    parts: list[mx.array] = []
    n_heads = query.shape[1]
    left = window - 1
    start = q_start
    # Fast path: the first up to min(window, 2 * SLIDING_CHUNK) tokens from k_floor fit inside a single
    # bottom-right causal SDPA call without constructing an explicit sliding boolean mask.
    if start == k_floor and start < q_end:
        prefix_end = min(q_end, k_floor + min(window, CAUSAL_PREFIX_MULTIPLIER * SLIDING_CHUNK))
        cq = prefix_end - start
        part = mx.fast.scaled_dot_product_attention(
            query[:, :, start:prefix_end, :], key[:, :, k_floor:prefix_end, :], value[:, :, k_floor:prefix_end, :],
            scale=ATTENTION_SCALE, mask=CAUSAL_MASK,
        )
        _maybe_eval(part, n_heads, cq, cq)
        parts.append(part)
        start = prefix_end
    for pos in range(start, q_end, SLIDING_CHUNK):
        end = min(pos + SLIDING_CHUNK, q_end)
        lo = max(k_floor, pos - left)
        hi = end
        cq, ck = end - pos, hi - lo
        mask = _window_mask(cq, ck, ck - cq, window, cache)
        part = mx.fast.scaled_dot_product_attention(
            query[:, :, pos:end, :], key[:, :, lo:hi, :], value[:, :, lo:hi, :], scale=ATTENTION_SCALE, mask=mask
        )
        _maybe_eval(part, n_heads, cq, ck)
        parts.append(part)
    return parts


def sliding_attend(query: mx.array, key: mx.array, value: mx.array, plan: MLXBlockPlan, window: int) -> mx.array:
    """Chunked sliding-window attention (``scale=1.0``) over ``plan``, plus ``see_whole`` for images."""
    if window < 1:
        raise ValueError(f"sliding window must be >= 1, got {window}")
    n_heads = query.shape[1]
    left = window - 1
    parts: list[mx.array] = []

    for seq in plan.sequences:
        # Shared block [start, shared_end) + branch 1 [shared_end, b1_end) form one contiguous causal run.
        first_end = seq.branches[0][1] if seq.branches else seq.end
        parts.extend(_sliding_contiguous(query, key, value, seq.start, first_end, seq.start, window, plan.window_masks))

        # Branches 2..K: only chunks within window-1 of branch start need the shared tail; later chunks are zero-copy.
        for b_start, b_end in seq.branches[1:]:
            b_len = b_end - b_start
            for offset in range(0, b_len, SLIDING_CHUNK):
                stop = min(offset + SLIDING_CHUNK, b_len)
                cq = stop - offset
                if offset >= left:
                    lo, hi = b_start + offset - left, b_start + stop
                    kk, vv = key[:, :, lo:hi, :], value[:, :, lo:hi, :]
                else:
                    need_tail = left - offset
                    tail_lo = max(seq.start, seq.shared_end - need_tail)
                    if tail_lo < seq.shared_end:
                        kk = mx.concatenate([key[:, :, tail_lo:seq.shared_end, :],
                                             key[:, :, b_start:b_start + stop, :]], axis=2)
                        vv = mx.concatenate([value[:, :, tail_lo:seq.shared_end, :],
                                             value[:, :, b_start:b_start + stop, :]], axis=2)
                    else:
                        kk = key[:, :, b_start:b_start + stop, :]
                        vv = value[:, :, b_start:b_start + stop, :]
                ck = kk.shape[2]
                mask = _window_mask(cq, ck, ck - cq, window, plan.window_masks)
                part = mx.fast.scaled_dot_product_attention(
                    query[:, :, b_start + offset:b_start + stop, :], kk, vv, scale=ATTENTION_SCALE, mask=mask
                )
                _maybe_eval(part, n_heads, cq, ck)
                parts.append(part)

    out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
    if plan.images is not None:
        out = see_whole(out, query, key, value, plan.images)
    return out


def _global_chunked(query: mx.array, key: mx.array, value: mx.array, causal: bool) -> list[mx.array]:
    """Chunked global SDPA for one virtual sequence: ``query`` ``(1, H, Lq, D)`` over ``(1, Kv, Lk, D)`` K/V."""
    lq, lk = query.shape[2], key.shape[2]
    if lq == 0:
        return []
    if causal and lk < lq:
        raise ValueError(f"global attention: {lq} causal queries over {lk} keys leaves queries without a key")
    n_heads = query.shape[1]
    shift = lk - lq
    parts: list[mx.array] = []
    for start in range(0, lq, GLOBAL_CHUNK):
        end = min(start + GLOBAL_CHUNK, lq)
        cq = end - start
        if causal:
            ck = end + shift
            part = mx.fast.scaled_dot_product_attention(
                query[:, :, start:end, :], key[:, :, :ck, :], value[:, :, :ck, :],
                scale=ATTENTION_SCALE, mask=CAUSAL_MASK,
            )
        else:
            ck = lk
            part = mx.fast.scaled_dot_product_attention(
                query[:, :, start:end, :], key, value, scale=ATTENTION_SCALE, mask=None
            )
        _maybe_eval(part, n_heads, cq, ck)
        parts.append(part)
    return parts


def global_attend(query: mx.array, key: mx.array, value: mx.array, plan: MLXBlockPlan, causal: bool) -> mx.array:
    """Chunked global attention (``scale=1.0``) over ``plan``, avoiding K-way shared-block K/V duplication."""
    n_heads = query.shape[1]
    parts: list[mx.array] = []

    for seq_idx, seq in enumerate(plan.sequences):
        # 1. Shared block [start, shared_end): zero-copy slice.
        parts.extend(_global_chunked(
            query[:, :, seq.start:seq.shared_end, :],
            key[:, :, seq.start:seq.shared_end, :],
            value[:, :, seq.start:seq.shared_end, :],
            causal,
        ))
        if not seq.branches:
            continue

        # 2. First branch [shared_end, b1_end): keys [start, b1_end) are contiguous -> zero-copy slice.
        b1_start, b1_end = seq.branches[0]
        parts.extend(_global_chunked(
            query[:, :, b1_start:b1_end, :],
            key[:, :, seq.start:b1_end, :],
            value[:, :, seq.start:b1_end, :],
            causal,
        ))
        if len(seq.branches) == 1:
            continue

        # 3. Branches 2..K: when shared dominates, chunk over zero-copy [start, end) with a chunk-local bool mask
        # (cached once per pack across all global layers); otherwise concat [shared, branch_k] one branch at a time.
        shared_len = seq.shared_end - seq.start
        max_branch = max(be - bs for bs, be in seq.branches[1:])
        seq_len = seq.end - seq.start
        if seq_len <= SHARED_DOMINANCE_FACTOR * (shared_len + max_branch):
            rem_start, rem_end = seq.branches[1][0], seq.end
            seq_segs = plan.segments[seq.start:seq.end]
            for q_lo in range(rem_start, rem_end, GLOBAL_CHUNK):
                q_hi = min(q_lo + GLOBAL_CHUNK, rem_end)
                k_hi = q_hi if causal else seq.end
                ck = k_hi - seq.start
                cq = q_hi - q_lo
                mkey = (seq_idx, q_lo, q_hi, causal)
                mask = plan.global_masks.get(mkey)
                if mask is None:
                    qs = plan.segments[q_lo:q_hi][:, None]
                    ks = seq_segs[:ck][None, :]
                    ok = (ks == SHARED_SEGMENT_ID) | (ks == qs)
                    if causal:
                        q_pos = np.arange(q_lo, q_hi, dtype=np.int32)[:, None]
                        k_pos = np.arange(seq.start, k_hi, dtype=np.int32)[None, :]
                        ok &= k_pos <= q_pos
                    mask = mx.array(ok)
                    mx.eval(mask)
                    plan.global_masks[mkey] = mask
                part = mx.fast.scaled_dot_product_attention(
                    query[:, :, q_lo:q_hi, :], key[:, :, seq.start:k_hi, :], value[:, :, seq.start:k_hi, :],
                    scale=ATTENTION_SCALE, mask=mask
                )
                _maybe_eval(part, n_heads, cq, ck)
                parts.append(part)
        else:
            k_shared = key[:, :, seq.start:seq.shared_end, :]
            v_shared = value[:, :, seq.start:seq.shared_end, :]
            for bs, be in seq.branches[1:]:
                kk = mx.concatenate([k_shared, key[:, :, bs:be, :]], axis=2)
                vv = mx.concatenate([v_shared, value[:, :, bs:be, :]], axis=2)
                branch_parts = _global_chunked(query[:, :, bs:be, :], kk, vv, causal)
                if kk.nbytes * KV_TENSOR_COUNT > SCORES_AT_ONCE:
                    mx.eval(*branch_parts)
                parts.extend(branch_parts)
                del kk, vv

    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)


def global_attend_markers(query_markers: mx.array, key: mx.array, value: mx.array, plan: MLXBlockPlan) -> mx.array:
    """Bidirectional last-layer attention at readout marker rows only, over zero-copy sequence K/V slices."""
    n_heads = query_markers.shape[1]
    parts: list[mx.array] = []

    for seq_idx, seq in enumerate(plan.sequences):
        m_lo, m_hi = seq.marker_start, seq.marker_end
        if not seq.branches:
            part = mx.fast.scaled_dot_product_attention(
                query_markers[:, :, m_lo:m_hi, :],
                key[:, :, seq.start:seq.end, :],
                value[:, :, seq.start:seq.end, :],
                scale=ATTENTION_SCALE,
                mask=None,
            )
            _maybe_eval(part, n_heads, m_hi - m_lo, seq.end - seq.start)
            parts.append(part)
            continue

        seq_len = seq.end - seq.start
        shared_len = seq.shared_end - seq.start
        k_seq = key[:, :, seq.start:seq.end, :]
        v_seq = value[:, :, seq.start:seq.end, :]
        n_markers = m_hi - m_lo
        for offset in range(0, n_markers, GLOBAL_CHUNK):
            stop = min(offset + GLOBAL_CHUNK, n_markers)
            cq = stop - offset
            mkey = (seq_idx, offset, stop)
            mask = plan.marker_masks.get(mkey)
            if mask is None:
                ok = np.zeros((cq, seq_len), dtype=bool)
                ok[:, :shared_len] = True
                for row, (bs, be) in enumerate(seq.branches[offset:stop]):
                    ok[row, bs - seq.start:be - seq.start] = True
                mask = mx.array(ok)
                mx.eval(mask)
                plan.marker_masks[mkey] = mask
            part = mx.fast.scaled_dot_product_attention(
                query_markers[:, :, m_lo + offset:m_lo + stop, :],
                k_seq,
                v_seq,
                scale=ATTENTION_SCALE,
                mask=mask,
            )
            _maybe_eval(part, n_heads, cq, seq_len)
            parts.append(part)

    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
