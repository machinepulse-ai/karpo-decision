"""Answering System One requests with a checkpoint: encode, pack, one forward pass per pack, read out, answer.

>>> decider = Decider.from_pretrained("path/to/checkpoint", device="cuda")
>>> decider.decide({"state": "...", "questions": {"next": {"type": "choice", "criteria": {...}}}})

Off CUDA (CPU, Apple Silicon's MPS), a family with a reference forward pass (Qwen3.5) answers through it: the
unmodified Transformers backbone over one left-padded batch, the computation its packed CUDA pass reproduces.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch

from . import checkpoint as checkpoints
from . import prequantized
from .answers import answer
from .encoding import Encoded, Encoder
from .model.packed import pack
from .model.readout import per_question
from .protocol import Request
from .templates import template

#: The longest single sequence; a longer request is split into parts of its questions (each with the full state).
DEFAULT_MAX_LENGTH = 32_768
#: Tokens per packed forward pass. A sequence longer than this runs alone.
DEFAULT_TOKEN_BUDGET = 32_768
#: Supported inference backends for ``Decider.from_pretrained``.
BACKEND_TORCH = "torch"
BACKEND_MLX = "mlx"
BACKENDS = (BACKEND_TORCH, BACKEND_MLX)
#: Supported quantization bit widths and group sizes for ``backend="mlx"``.
MLX_QUANTIZE_BITS = (4, 8)
MLX_GROUP_SIZES = (32, 64, 128)
MLX_INSTALL_EXTRA = "karpo-decision[mlx]"


class Decider:
    #: The family's reference forward pass, used in place of the packed one off CUDA (None: the packed pass).
    reference: Callable[..., torch.Tensor] | None = None

    def __init__(self, ckpt: checkpoints.Checkpoint, max_length: int = DEFAULT_MAX_LENGTH,
                 token_budget: int = DEFAULT_TOKEN_BUDGET) -> None:
        self.ckpt = ckpt
        self.config = ckpt.config
        self.encoder = Encoder(ckpt.processor, ckpt.config.codes, template(ckpt.config.template), ckpt.config.marker)
        self.device = next(ckpt.backbone.parameters()).device
        self.reference = getattr(ckpt.family, "reference_hidden", None) if self.device.type != "cuda" else None
        if self.reference is not None:
            if ckpt.quantization:
                raise ValueError(f"a pre-quantized checkpoint ({ckpt.quantization}) runs the packed pass, on CUDA")
            pad = ckpt.processor.tokenizer.pad_token_id
            if pad is None:
                raise ValueError("the reference pass left-pads, and the tokenizer has no pad token")
            self.pad_id = pad
            self.model = None
            ckpt.backbone.eval()
        else:
            self.model = ckpt.family.Packed(ckpt.backbone, ckpt.config.attention).eval()
        #: ``prequantized.FP8``, ``NVFP4`` or ``MIXED``: a pre-quantized checkpoint, activations quantized in the fused
        #: ops.
        self.quantization = ckpt.quantization
        if self.quantization:
            prequantized.attach(self.model, self.quantization)
        self.readout = ckpt.readout.eval()
        self.backend = BACKEND_TORCH
        self.max_length = max_length
        self.token_budget = token_budget

    @classmethod
    def from_pretrained(cls, directory: str | Path, device: str = "cuda", *, backend: str = BACKEND_TORCH,
                        quantize_bits: int | None = None, group_size: int | None = None, **kwargs: Any) -> Decider:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        if backend == BACKEND_TORCH:
            if quantize_bits is not None or group_size is not None:
                raise ValueError(f"quantize_bits and group_size are only supported for backend={BACKEND_MLX!r}")
            return cls(checkpoints.load(directory, device), **kwargs)
        if quantize_bits is not None and quantize_bits not in MLX_QUANTIZE_BITS:
            raise ValueError(f"quantize_bits must be None or one of {MLX_QUANTIZE_BITS}, got {quantize_bits!r}")
        if group_size is not None and group_size not in MLX_GROUP_SIZES:
            raise ValueError(f"group_size must be None or one of {MLX_GROUP_SIZES}, got {group_size!r}")
        try:
            import mlx.core  # noqa: F401
        except ImportError as error:
            raise ImportError(f"backend={BACKEND_MLX!r} requires MLX on Apple Silicon; install with: "
                              f"pip install '{MLX_INSTALL_EXTRA}'") from error
        if prequantized.checkpoint_scheme(directory):
            raise ValueError(f"backend={BACKEND_MLX!r} reads bf16 checkpoints; pre-quantized ones run with "
                             f"backend={BACKEND_TORCH!r}")
        from .backends import mlx as mlx_backend

        return mlx_backend.load(directory, quantize_bits=quantize_bits, group_size=group_size, **kwargs)

    # ---------------------------------------------------------------- public API

    def plan(self, request: Request, *, max_images: int = 0, allow_remote_images: bool = True) -> list[Encoded]:
        """The sequences ``decide`` runs for a request: one, or parts of its questions when it is longer than
        ``max_length``. A nonzero ``max_images`` caps the image placements before splitting.
        Raises ``RequestError`` outside the contract and ``LengthError`` when a limit is exceeded."""
        return self.encoder.plan(request, self.max_length, max_images=max_images,
                                 allow_remote_images=allow_remote_images)

    def prepare(self, plan: list[Encoded]) -> list[Encoded]:
        """``plan`` with the pixels of the images its first pack reads (``Vision.read``), the rest left to their own
        packs: a server prepares one request's first pack while the GPU runs another."""
        vision = getattr(self.encoder.processor, "vision", None)
        if vision is None:
            return plan
        first = len(next(self._packs(list(enumerate(plan))), []))
        return vision.read(plan[:first]) + plan[first:]

    def decide(self, requests: Request | Sequence[Request],
               plans: Sequence[list[Encoded]] | None = None) -> dict[str, Any] | list[dict[str, Any]]:
        """One response per request (``{"answers": {...}, "usage": {...}}``), in input order. ``plans``, when given,
        are the requests' ``plan``, already made (by a caller that sorts or screens requests before answering)."""
        single = isinstance(requests, dict)
        batch = [requests] if single else list(requests)
        responses = []
        for request, logits, parts in self._run(batch, plans):
            answers = {}
            for key, question in request["questions"].items():
                scaled = logits[key] / self.config.temperatures[question["type"]]
                answers[key] = answer(question, scaled.softmax(-1).tolist())
            responses.append({"answers": answers,
                              "usage": {"input_tokens": sum(p.length for p in parts), "output_tokens": 0,
                                        "sequences": len(parts)}})
        return responses[0] if single else responses

    def question_logits(self, requests: Sequence[Request],
                        plans: Sequence[list[Encoded]] | None = None) -> list[dict[str, torch.Tensor]]:
        """Each question's raw logits over its options (before temperature), per request."""
        return [logits for _, logits, _ in self._run(list(requests), plans)]

    # ---------------------------------------------------------------- internals

    def _run(self, requests: list[Request], plans: Sequence[list[Encoded]] | None = None,
             ) -> Iterator[tuple[Request, dict[str, torch.Tensor], list[Encoded]]]:
        plans = [self.plan(request) for request in requests] if plans is None else list(plans)
        parts = [(index, part) for index, plan in enumerate(plans) for part in plan]
        results: dict[tuple[int, str], torch.Tensor] = {}
        for group in self._packs(parts):
            rows = self.logits([part for _, part in group])
            for (index, part), logits in zip(group, rows, strict=True):
                results.update({(index, key): row for key, row in zip(part.keys, logits, strict=True)})
        for index, (request, plan) in enumerate(zip(requests, plans, strict=True)):
            yield request, {key: results[index, key] for key in request["questions"]}, plan

    def _packs(self, parts: list[tuple[int, Encoded]]) -> Iterator[list[tuple[int, Encoded]]]:
        """Consecutive parts filling at most ``token_budget`` tokens per pack (always at least one part). The reference
        pass left-pads a pack to its longest part, so there a pack holds its part count times that length."""
        group: list[tuple[int, Encoded]] = []
        used = width = 0
        for item in parts:
            length = item[1].length
            tokens = (len(group) + 1) * max(width, length) if self.reference is not None else used + length
            if group and tokens > self.token_budget:
                yield group
                group, used, width = [], 0, 0
            group.append(item)
            used += length
            width = max(width, length)
        if group:
            yield group

    @torch.inference_mode()
    def logits(self, sequences: Sequence[Encoded]) -> list[list[torch.Tensor]]:
        """Per sequence, each question's logits over its options (CPU, float32). Planned images get their pixels here
        (``Vision.read``), for this pass only."""
        vision = getattr(self.encoder.processor, "vision", None)
        if vision is not None:
            sequences = vision.read(sequences)
        if self.reference is not None:
            hidden = self.reference(self.ckpt.backbone, sequences, self.config.attention, self.pad_id)
        else:
            hidden = self.model(pack(sequences, self.ckpt.backbone, self.device))
        flat = self.readout(hidden).cpu()
        out, cursor = [], 0
        for s in sequences:
            out.append(per_question(flat[cursor:cursor + len(s.keys)], s.counts))
            cursor += len(s.keys)
        return out
