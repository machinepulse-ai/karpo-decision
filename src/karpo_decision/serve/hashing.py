"""Opt-in content-free salted request and prefix hashes for structured server request logs.

Activated only when ``KARPO_LOG_HASH_SALT`` is set to a non-empty, non-whitespace value; when unset, empty, or
whitespace-only, ``RequestHasher.from_env()`` returns ``None`` and no salt is generated, no hashes are computed, and
no hash fields are added to request logs.

When enabled, computes 64-bit (16 lowercase hex character) keyed BLAKE2b digests from encoded token sequences and raw
image bytes, using a 32-byte key derived via ``SHA-256(salt_bytes)`` so arbitrary salt lengths (including >64 bytes)
work safely, with per-field domain separation via BLAKE2b personalization. The exact UTF-8 bytes of
``KARPO_LOG_HASH_SALT`` are read once at server initialization so multiple replicas produce matching hashes; neither
the salt nor any request content is ever logged.

Fields returned for successful ``POST /v1/systemone`` requests when enabled (optional fields omitted when not
applicable, matching ``serve/server.py`` conventions):

- ``req_h``: full encoded ``input_ids`` across all sequences in the plan plus raw image digests and byte lengths,
  framed unambiguously with section tags, counts and per-item lengths.
- ``shared_h``: for block layouts (``karpo-blocks-v1``) with a distinct shared block (``segment_ids == 0`` with one or
  more branches ``segment_ids > 0``), all ``segment_ids == 0`` token IDs. When a multi-question block request overflows
  ``max_length`` into multiple sequences, ``BlockLayout.plan`` repeats the identical shared block in every sequence, so
  ``shared_h`` hashes ``plan[0]``'s ``segment_ids == 0`` tokens once. Omitted for single-question requests and
  non-block layouts (``karpo-joint-v1``, ``karpo-joint-preview-v1``).
- ``state_h``: tokenized ``state`` sequence from ``plan[0].state_span``.
- ``pfx_h``: mapping of prefix threshold strings (``"512"``, ``"1024"``, ``"2048"``, ``"4096"``) to incremental prefix
  hashes of the ``state`` token sequence for all thresholds ``<= len(state_tokens)``. Omitted when
  ``len(state_tokens) < 512``.
- ``img_h``: list of hashes of each image's raw bytes in request order (legacy screenshot, legacy ``images``, inline
  state images, inline branch images; shared-block images repeated across overflow sequences are not duplicated).
  Omitted when the request has no images.
"""

from __future__ import annotations

import hashlib
import os
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from ..encoding import Encoded, image_bytes
from ..protocol import IMAGE_DATA_URL, Request, images_of

#: Environment variable enabling opt-in request/prefix hash logging with a deployment-level shared salt (UTF-8).
#: Unset, empty, or whitespace-only disables hash logging completely.
LOG_HASH_SALT_ENV = "KARPO_LOG_HASH_SALT"
#: Token prefix thresholds hashed into ``pfx_h``.
PREFIX_THRESHOLDS = (512, 1024, 2048, 4096)
#: Output digest size in bytes (64 bits = 16 lowercase hex characters).
DIGEST_BYTES = 8
#: Bytes per serialized token ID (little-endian int64).
TOKEN_BYTES = 8

#: BLAKE2b personalization tags (<= 16 bytes each) for strict domain separation across fields.
DOMAIN_REQ = b"karpo.req.v1"
DOMAIN_SHARED = b"karpo.shared.v1"
DOMAIN_STATE = b"karpo.state.v1"
DOMAIN_PREFIX = b"karpo.pfx.v1"
DOMAIN_IMG = b"karpo.img.v1"

_U64 = struct.Struct("<Q")


def derive_key(salt: bytes | str) -> bytes:
    """Derive a 32-byte BLAKE2b key from a non-empty ``salt`` via SHA-256.

    Raises ``ValueError`` if ``salt`` is empty or whitespace-only (never falls back to a random salt) and
    ``TypeError`` for unsupported types. For ``str`` salts with non-whitespace content, the exact UTF-8 bytes are
    hashed verbatim.
    """
    if isinstance(salt, str):
        if not salt.strip():
            raise ValueError("hash salt must not be empty or whitespace-only")
        raw = salt.encode("utf-8")
    elif isinstance(salt, (bytes, bytearray, memoryview)):
        raw = bytes(salt)
        if not raw.strip():
            raise ValueError("hash salt must not be empty or whitespace-only")
    else:
        raise TypeError(f"hash salt must be bytes or str, got {type(salt).__name__}")
    return hashlib.sha256(raw).digest()


def _token_bytes(ids: torch.Tensor) -> memoryview:
    """Zero-copy little-endian int64 byte view of a 1-D CPU token ID tensor."""
    tensor = ids.detach().cpu().reshape(-1)
    if tensor.dtype != torch.int64:
        tensor = tensor.to(torch.int64)
    arr = tensor.contiguous().numpy()
    if sys.byteorder != "little":
        arr = arr.byteswap()
    return memoryview(arr).cast("B")


def _as_image_bytes(value: Any) -> bytes | memoryview:
    """Extract raw image bytes from a planned image value or request image source."""
    if isinstance(value, bytes):
        return value
    if isinstance(value, memoryview):
        return value.cast("B")
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, str):
        if value.startswith(IMAGE_DATA_URL):
            decoded = image_bytes(value)
            if isinstance(decoded, bytes):
                return decoded
        return Path(value).read_bytes()
    if isinstance(value, os.PathLike):
        return Path(value).read_bytes()
    # Direct Python API callers may pass a PIL Image; include mode and size so distinct images cannot collide.
    if hasattr(value, "tobytes") and hasattr(value, "mode") and hasattr(value, "size"):
        header = f"{value.mode}:{value.size[0]}x{value.size[1]}:".encode("ascii")
        return header + value.tobytes()
    raise TypeError(f"unsupported image value type: {type(value).__name__}")


def _extract_images(plan: Sequence[Encoded], request: Request | None) -> list[bytes | memoryview]:
    """Raw image payloads of the request in deterministic order without duplicating shared-block images on overflow."""
    if any(seq.images for seq in plan):
        out: list[bytes | memoryview] = []
        for index, seq in enumerate(plan):
            if not seq.images:
                continue
            start = seq.shared_images if index > 0 else 0
            for planned in seq.images[start:]:
                out.append(_as_image_bytes(getattr(planned, "value", planned)))
        return out
    if plan[0].image_sources is not None:
        return [_as_image_bytes(value) for value in plan[0].image_sources]
    if request is not None:
        _, legacy = images_of(request)
        if legacy:
            return [_as_image_bytes(value) for value in legacy]
    return []


def _shared_ids(plan: Sequence[Encoded]) -> torch.Tensor | None:
    """All ``segment_ids == 0`` token IDs when ``plan[0]`` has a distinct shared block with at least one branch."""
    first = plan[0]
    seg = first.segment_ids
    if seg is None:
        return None
    mask0 = seg == 0
    if not bool(mask0.any()) or not bool((seg > 0).any()):
        return None
    count = int(mask0.sum())
    if bool(mask0[:count].all()):
        return first.input_ids[:count]
    return first.input_ids[mask0]


class RequestHasher:
    """Opt-in salted, content-free request/prefix hasher bound to an explicit deployment salt."""

    def __init__(self, salt: bytes | str) -> None:
        self._key = derive_key(salt)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    @classmethod
    def from_env(cls, env_var: str = LOG_HASH_SALT_ENV) -> RequestHasher | None:
        """Build a hasher from ``env_var`` (exact UTF-8 bytes), or return ``None`` when unset, empty, or
        whitespace-only."""
        raw = os.environ.get(env_var)
        if raw is None or not raw.strip():
            return None
        return cls(raw)

    def hash_request(self, plan: Sequence[Any], request: Request | None = None, *,
                     image_payloads: Sequence[bytes | memoryview] | None = None) -> dict[str, Any]:
        """Return the content-free hash fields for ``plan`` (empty dict if ``plan`` holds non-``Encoded`` fakes)."""
        if not plan or not all(isinstance(seq, Encoded) for seq in plan):
            return {}

        images = list(image_payloads) if image_payloads is not None else _extract_images(plan, request)
        img_digests: list[tuple[int, bytes]] = []
        img_hashes: list[str] = []
        if images:
            seen: dict[int, tuple[int, bytes, str]] = {}
            for raw in images:
                obj_id = id(raw)
                cached = seen.get(obj_id)
                if cached is None:
                    digest = hashlib.blake2b(raw, digest_size=DIGEST_BYTES, key=self._key, person=DOMAIN_IMG).digest()
                    cached = (len(raw), digest, digest.hex())
                    seen[obj_id] = cached
                img_digests.append((cached[0], cached[1]))
                img_hashes.append(cached[2])

        req_h = hashlib.blake2b(digest_size=DIGEST_BYTES, key=self._key, person=DOMAIN_REQ)
        req_h.update(b"S")
        req_h.update(_U64.pack(len(plan)))
        for seq in plan:
            seq_bytes = _token_bytes(seq.input_ids)
            req_h.update(_U64.pack(int(seq.input_ids.numel())))
            req_h.update(seq_bytes)
        req_h.update(b"I")
        req_h.update(_U64.pack(len(img_digests)))
        for raw_len, digest in img_digests:
            req_h.update(_U64.pack(raw_len))
            req_h.update(_U64.pack(len(digest)))
            req_h.update(digest)

        fields: dict[str, Any] = {"req_h": req_h.hexdigest()}

        shared = _shared_ids(plan)
        if shared is not None:
            shared_h = hashlib.blake2b(digest_size=DIGEST_BYTES, key=self._key, person=DOMAIN_SHARED)
            shared_h.update(_U64.pack(int(shared.numel())))
            shared_h.update(_token_bytes(shared))
            fields["shared_h"] = shared_h.hexdigest()

        span = plan[0].state_span
        if span is not None:
            start, end = span
            if 0 <= start <= end <= int(plan[0].input_ids.numel()):
                state_ids = plan[0].input_ids[start:end]
                state_len = int(state_ids.numel())
                state_bytes = _token_bytes(state_ids)
                state_h = hashlib.blake2b(digest_size=DIGEST_BYTES, key=self._key, person=DOMAIN_STATE)
                state_h.update(_U64.pack(state_len))
                state_h.update(state_bytes)
                fields["state_h"] = state_h.hexdigest()

                if state_len >= PREFIX_THRESHOLDS[0]:
                    pfx_hasher = hashlib.blake2b(digest_size=DIGEST_BYTES, key=self._key, person=DOMAIN_PREFIX)
                    pfx: dict[str, str] = {}
                    prev = 0
                    for threshold in PREFIX_THRESHOLDS:
                        if state_len < threshold:
                            break
                        pfx_hasher.update(state_bytes[prev * TOKEN_BYTES:threshold * TOKEN_BYTES])
                        pfx[str(threshold)] = pfx_hasher.copy().hexdigest()
                        prev = threshold
                    fields["pfx_h"] = pfx

        if img_hashes:
            fields["img_h"] = img_hashes

        return fields
