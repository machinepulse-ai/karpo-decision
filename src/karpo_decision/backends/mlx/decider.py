"""MLX-backed ``Decider``: reuses ``Decider``'s encoding, planning, packing, softmax, and answer formatting while
running the Gemma 4 text and vision forward passes natively on Apple Silicon via ``mlx``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import torch

from ...config import DecisionConfig
from ...decider import BACKEND_MLX, DEFAULT_MAX_LENGTH, DEFAULT_TOKEN_BUDGET, Decider
from ...encoding import Encoded, Encoder
from ...families import gemma
from ...model.packed import pack
from ...model.readout import per_question
from ...templates import template
from .attention import build_plan
from .vision import plan_images
from .weights import PARTIAL_SUFFIX, TOKENIZER_FILE, is_mlx_directory, load_model


class MLXDecider(Decider):
    """``Decider`` running Gemma 4 (12B ``gemma4_unified`` and 31B ``gemma4``) natively in MLX."""

    def __init__(self, directory: str | Path, max_length: int = DEFAULT_MAX_LENGTH,
                 token_budget: int = DEFAULT_TOKEN_BUDGET, quantize_bits: int | None = None,
                 group_size: int | None = None) -> None:
        self.directory = Path(directory)
        if self.directory.name.endswith(PARTIAL_SUFFIX):
            raise ValueError(f"{self.directory} is an unfinished {PARTIAL_SUFFIX} conversion directory "
                             "and cannot be loaded")
        self.config = DecisionConfig.load(self.directory)
        if self.config.template not in gemma.TEMPLATES:
            raise ValueError(f"MLX backend supports Gemma block templates ({', '.join(gemma.TEMPLATES)}), "
                             f"not {self.config.template!r}")

        weights_dir = self.directory if is_mlx_directory(self.directory) else (
            Path(self.config.backbone) if self.config.backbone else self.directory
        )
        proc_dir = self.directory if (self.directory / TOKENIZER_FILE).exists() else weights_dir
        processor = gemma.load_processor(proc_dir, self.config.max_pixels)
        if processor.vision is None:
            # An untrained checkpoint's tokenizer directory may lack config.json; read vision config from weights_dir.
            processor.vision = gemma.vision_of(weights_dir)
        tokenizer = processor.tokenizer
        for code, token_id in zip(self.config.codes, self.config.token_ids, strict=True):
            if tokenizer.encode(code, add_special_tokens=False) != [token_id]:
                raise ValueError(f"code {code!r} is not token {token_id} of this tokenizer")

        self.encoder = Encoder(processor, self.config.codes, template(self.config.template), self.config.marker)
        self.text_model, self.vision_model, self.readout_weight, self.load_info = load_model(
            self.directory, self.config, quantize_bits=quantize_bits, group_size=group_size
        )
        self.logit_cap = self.text_model.config.final_logit_softcapping
        self.image_token_id: int | None = processor.vision.tokens.soft if processor.vision is not None else None
        self.backend = BACKEND_MLX
        self.device = BACKEND_MLX
        self.ckpt = None
        self.model = self.text_model
        self.readout = self.readout_weight
        self.max_length = max_length
        self.token_budget = token_budget

    def logits(self, sequences: Sequence[Encoded]) -> list[list[torch.Tensor]]:
        """Per sequence, each question's logits over its options (CPU, float32)."""
        vision = getattr(self.encoder.processor, "vision", None)
        if vision is not None:
            sequences = vision.read(sequences)
        if not sequences:
            return []
        p = pack(sequences, None, torch.device("cpu"))
        if p.cu_cpu is None or p.segment_ids_cpu is None:
            raise ValueError("the Gemma family reads block layouts (karpo-blocks-v1)")

        plan = build_plan(p, self.text_model.config.sliding_window)
        image_features: mx.array | None = None
        if p.pixel_values is not None:
            if self.config.attention == "causal":
                raise ValueError("images are supported on bidirectional checkpoints only, the ones the image path was "
                                 "validated on")
            if self.vision_model is None or self.image_token_id is None:
                raise ValueError("this checkpoint has no vision weights loaded")
            plan.images = plan_images(p.input_ids, p.cu_cpu.tolist(), p.segment_ids_cpu, p.seqpos,
                                      self.image_token_id, self.text_model.config.sliding_window)
            image_features = self.vision_model.embed(p.pixel_values.numpy(), p.image_position_ids.numpy())

        input_ids = mx.array(p.input_ids.numpy().astype(np.int32))
        positions = mx.array(p.seqpos.numpy().astype(np.int32))
        hidden = self.text_model.forward(input_ids, positions, plan, self.config.attention, image_features)
        if self.readout_weight.dtype == mx.float32:
            # Compute float32 readout on CPU stream to preserve full IEEE float32 precision on M5 NAX (TF32) GPUs.
            raw_logits = mx.matmul(hidden.astype(mx.float32), self.readout_weight.T, stream=mx.cpu)
        else:
            raw_logits = (hidden.astype(self.readout_weight.dtype) @ self.readout_weight.T).astype(mx.float32)
        if self.logit_cap is not None:
            raw_logits = self.logit_cap * mx.tanh(raw_logits / self.logit_cap)
        mx.eval(raw_logits)
        flat = torch.from_numpy(np.array(raw_logits, copy=True))

        # Free temporary Metal buffers between packs so varying sequence lengths do not accumulate gigabytes.
        del raw_logits, hidden, image_features, input_ids, positions, plan
        mx.clear_cache()

        out: list[list[torch.Tensor]] = []
        cursor = 0
        for s in sequences:
            out.append(per_question(flat[cursor:cursor + len(s.keys)], s.counts))
            cursor += len(s.keys)
        return out


def load(directory: str | Path, *, max_length: int = DEFAULT_MAX_LENGTH, token_budget: int = DEFAULT_TOKEN_BUDGET,
         quantize_bits: int | None = None, group_size: int | None = None, **_: Any) -> MLXDecider:
    """Create an ``MLXDecider`` from a Hugging Face or pre-quantized MLX checkpoint directory."""
    return MLXDecider(directory, max_length=max_length, token_budget=token_budget,
                      quantize_bits=quantize_bits, group_size=group_size)
