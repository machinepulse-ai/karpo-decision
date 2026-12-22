"""Requests as token sequences: the prompt a template lays out (a joint layout, or a block layout: ``blocks.py``),
tokenized with the checkpoint's processor, and the positions of the readout markers.

``Encoder.plan`` encodes a request as one sequence. When it is longer than ``max_length``, a joint layout splits its
questions in halves until every part fits, and a block layout repeats the whole shared block in each part; every part
keeps the full state and images, so splitting never truncates what a question can read. All parts are encoded before
any forward pass: a single question that does not fit fails the whole request instead of returning partial answers.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import pybase64
import torch

from .protocol import IMAGE_DATA_URL, Question, Request, describe, images_of, options, validate
from .remote_images import RemoteImages
from .templates import BLOCKS, Template

#: Fullwidth brackets that replace ``<`` and ``>`` of special and added tokens found in request text, so text can never
#: yield a marker, an image placeholder or a chat-template token.
_ESCAPED = ("\uff1c", "\uff1e")


class LengthError(ValueError):
    """One question, with the state and images, is longer than ``max_length`` tokens. Nothing is truncated."""


class TextOnlyError(ValueError):
    """The request has images; this checkpoint reads text only."""


class PlacementError(ValueError):
    """The request has inline images (``assets.py``) and this checkpoint's joint layout (Qwen3.5) reads images only
    before the text: the screenshot and ``images``."""


class ImageError(ValueError):
    """An image whose header reads (``image_size``) and whose pixels do not decode: truncated or corrupt data."""


def check_image_count(count: int, limit: int) -> None:
    if limit and count > limit:
        raise LengthError(f"the request needs {count} images; the limit is {limit}")


@dataclass(frozen=True)
class Encoded:
    """One tokenized sequence: a request, or a part of its questions. Tensors are 1-D over tokens, on CPU."""

    keys: tuple[str, ...]  # question ids, in readout order
    counts: tuple[int, ...]  # option count of each question
    input_ids: torch.Tensor
    markers: torch.Tensor  # readout positions, one per question
    #: Joint layouts with images: which tokens are image tokens (1) and which text (0).
    mm_token_type_ids: torch.Tensor | None = None
    #: With images, the processor's pixel values of every image: a joint layout's, or Gemma 4's (images, patches, 768)
    #: in a block layout.
    pixel_values: torch.Tensor | None = None
    #: Joint layouts with images: each image's (t, h, w) grid of patches.
    image_grid_thw: torch.Tensor | None = None
    #: Gemma 4: each image's patch positions (n, patches, 2), -1 on padding (``families/gemma/vision.py``).
    image_position_ids: torch.Tensor | None = None
    #: Each token's position in the block layout (``blocks.py``; branches restart after the shared block) and segment
    #: (0 the shared block, k the k-th branch). None: positions 0..n-1, one segment.
    positions: torch.Tensor | None = None
    segment_ids: torch.Tensor | None = None
    #: Gemma 4 block layouts with images: each image in row order (``vision.PlannedImage``), its pixels prepared at
    #: pack time (``Vision.read`` fills ``pixel_values`` and ``image_position_ids``).
    images: tuple[Any, ...] | None = None
    #: Half-open token span ``(start, end)`` of the request's ``state`` inside ``input_ids``, for content-free
    #: request/prefix hash logging (None when not recorded).
    state_span: tuple[int, int] | None = None
    #: With images: the prompt text, the state's character span in it and the image count, from which
    #: ``Encoder.with_state_span`` finds ``state_span`` when it is needed (tokenizing the text around the state again),
    #: off the request's path.
    state_text: tuple[str, int, int, int] | None = None
    #: Block layouts with images: leading entries of ``images`` belonging to the shared block (repeated in each
    #: sequence on overflow), so multi-sequence plans do not count shared images more than once.
    shared_images: int = 0
    #: Joint layouts with remote images: their sources in request order, with URLs replaced by the downloaded bytes.
    image_sources: tuple[Any, ...] | None = None

    @property
    def length(self) -> int:
        return int(self.input_ids.numel())


def image_bytes(value: Any) -> Any:
    """``value`` as a plan keeps it: a data URL as its bytes (its base64 read once), anything else unchanged."""
    if isinstance(value, str) and value.startswith(IMAGE_DATA_URL):
        return pybase64.b64decode(value.partition(",")[2], validate=True)
    return value


def image_size(value: Any) -> tuple[int, int]:
    """(width, height) of an image, image file bytes, a data URL or a file path, read from the header alone: no pixel
    is decoded. ``OSError`` for what is not an image, ``ValueError`` for a decompression bomb (as ``open_image``)."""
    from PIL import Image

    if isinstance(value, Image.Image):
        return value.size
    value = image_bytes(value)
    try:
        with Image.open(io.BytesIO(value) if isinstance(value, bytes) else value) as image:
            return image.size
    except Image.DecompressionBombError as error:
        raise ValueError(str(error)) from error


def open_image(value: Any) -> Any:
    """A PIL image from image file bytes, a data URL, a file path or an image; ValueError or OSError when it does not
    decode (PIL's decompression bomb error is neither, so it becomes a ValueError)."""
    from PIL import Image

    if isinstance(value, Image.Image):
        return value.convert("RGB")
    value = image_bytes(value)
    try:
        with Image.open(io.BytesIO(value) if isinstance(value, bytes) else value) as image:
            return image.convert("RGB")
    except Image.DecompressionBombError as error:
        raise ValueError(str(error)) from error


class Encoder:
    def __init__(self, processor: Any, codes: Sequence[str], template: Template, marker: str) -> None:
        tokenizer = processor.tokenizer
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != marker:
            raise ValueError(f"the readout marker {marker!r} must be a single existing token")
        self.processor = processor
        self.codes = tuple(codes)
        self.template = template
        self.marker = marker
        self.marker_id: int = ids[0]
        self.pad_id: int = tokenizer.pad_token_id
        # Every added token (``<think>``, ``<tool_call>``, the vision placeholders, ...), not only the named specials.
        self._specials = sorted({*tokenizer.all_special_tokens, *tokenizer.get_added_vocab(), marker}, key=len,
                                reverse=True)
        self.blocks = None
        if template.kind == BLOCKS:
            from .blocks import BlockLayout

            self.blocks = BlockLayout(self, template)

    def escape(self, text: str) -> str:
        for token in self._specials:
            text = text.replace(token, token.replace("<", _ESCAPED[0]).replace(">", _ESCAPED[1]))
        return text

    def text(self, state: Any, questions: Sequence[Question], images: int) -> str:
        messages = self.template.messages(describe(state), questions, self.codes, self.marker, images, self.escape)
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)

    def _prompt(self, state: Any, questions: Sequence[Question], images: int) -> tuple[str, int, int]:
        """The chat-templated prompt text and the character span ``(start, end)`` of the escaped state inside it."""
        prefix = self.template.state_prefix(questions, self.escape)
        escaped_state = self.escape(describe(state))
        messages = self.template._messages(prefix, escaped_state, questions, self.codes, self.marker, images,
                                           self.escape)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        user_text = messages[1]["content"][-1]["text"]
        user_start = text.find(user_text, len(self.template.system))
        if user_start < 0:
            user_start = text.find(user_text)
        if user_start < 0:
            return text, -1, -1
        char_start = user_start + len(prefix)
        char_end = char_start + len(escaped_state)
        if text[char_start:char_end] != escaped_state:
            return text, -1, -1
        return text, char_start, char_end

    def _state_span(self, text: str, char_start: int, char_end: int, batch: Any, ids: torch.Tensor,
                    mm: torch.Tensor | None, n_images: int) -> tuple[int, int] | None:
        if char_start < 0 or char_end < char_start:
            return None
        if char_start == char_end:
            return (0, 0)
        if batch is not None and getattr(batch, "encodings", None):
            start = batch.char_to_token(0, char_start)
            last = batch.char_to_token(0, char_end - 1)
            if start is not None and last is not None and start <= last:
                return (start, last + 1)
        tokenizer = self.processor.tokenizer
        prefix_ids = tokenizer.encode(text[:char_start], add_special_tokens=False)
        suffix_ids = tokenizer.encode(text[char_end:], add_special_tokens=False)
        total = int(ids.numel())
        bos = 1 if (prefix_ids and total > 1 and int(ids[0]) != prefix_ids[0] and int(ids[1]) == prefix_ids[0]) else 0
        eos = (1 if (suffix_ids and total > 1 and int(ids[-1]) != suffix_ids[-1] and int(ids[-2]) == suffix_ids[-1])
               else 0)
        delta = 0
        if n_images and mm is not None:
            img_tok_ids = getattr(self.processor, "image_token_ids", None)
            n_before = sum(1 for t in prefix_ids if t in img_tok_ids) if img_tok_ids else n_images
            delta = int((mm == 1).sum()) - n_before
        ts = bos + len(prefix_ids) + delta
        if not prefix_ids or (0 < ts <= total and int(ids[ts - 1]) == prefix_ids[-1]):
            prefix_ok = True
        elif 2 <= ts <= total and len(prefix_ids) >= 2 and int(ids[ts - 2]) == prefix_ids[-2]:
            ts -= 1
            prefix_ok = True
        else:
            prefix_ok = False
        end_idx = total - eos
        matched = 0
        while (matched < len(suffix_ids) and matched < end_idx
               and int(ids[end_idx - 1 - matched]) == suffix_ids[len(suffix_ids) - 1 - matched]):
            matched += 1
        te = end_idx - matched
        suffix_ok = not suffix_ids or matched >= len(suffix_ids) - 1
        if prefix_ok and suffix_ok and 0 <= ts <= te <= total:
            return (ts, te)
        return None

    def encode(self, request: Request, *, remote: RemoteImages | None = None) -> Encoded:
        """One (validated) request as a single sequence."""
        state, raw_images = images_of(request)
        remote = remote if remote is not None else RemoteImages()
        sources, images = [], []
        for value in raw_images:
            source, image = remote.open(value, open_image)
            images.append(image)
            sources.append(source)
        questions = list(request["questions"].values())
        text, char_start, char_end = self._prompt(state, questions, len(images))
        batch = None
        if images:
            inputs = self.processor(text=[text], images=images, return_tensors="pt")
        else:  # the processor's own result for text alone, without its image bookkeeping
            batch = self.processor.tokenizer(text, return_tensors="pt")
            ids = batch["input_ids"]
            inputs = {"input_ids": ids, "mm_token_type_ids": torch.zeros_like(ids)}
        ids = inputs["input_ids"][0]
        markers = (ids == self.marker_id).nonzero().flatten()
        if len(markers) != len(questions):
            raise ValueError("readout markers do not match the questions after tokenization")
        mm = inputs.get("mm_token_type_ids")
        mm_1d = None if mm is None else mm[0]
        # Text alone: the span from the tokenizer's offsets, at once. With images: later, if at all
        # (``with_state_span``).
        state_span = None if images else self._state_span(text, char_start, char_end, batch, ids, mm_1d, 0)
        return Encoded(keys=tuple(request["questions"]), counts=tuple(len(options(q)[0]) for q in questions),
                       input_ids=ids, markers=markers, mm_token_type_ids=mm_1d,
                       pixel_values=inputs.get("pixel_values"), image_grid_thw=inputs.get("image_grid_thw"),
                       state_span=state_span, state_text=(text, char_start, char_end, len(images)) if images else None,
                       image_sources=tuple(sources) if remote.downloads else None)

    def with_state_span(self, encoded: Encoded) -> Encoded:
        """``encoded`` with its ``state_span`` found, for one encoded with images (``Encoded.state_text``)."""
        if encoded.state_text is None:
            return encoded
        text, char_start, char_end, images = encoded.state_text
        span = self._state_span(text, char_start, char_end, None, encoded.input_ids, encoded.mm_token_type_ids, images)
        return replace(encoded, state_span=span, state_text=None)

    def plan(self, request: Request, max_length: int | None, *, max_images: int = 0,
             allow_remote_images: bool = True) -> list[Encoded]:
        """The request as one sequence, its questions halved until every part fits ``max_length`` (a block template's
        layout: ``blocks.BlockLayout.plan``)."""
        validate(request, len(self.codes))
        if self.blocks is not None:
            return self.blocks.plan(request, max_length, max_images=max_images, allow_remote_images=allow_remote_images)
        from .assets import places_images

        if places_images(request):
            raise PlacementError("this checkpoint reads images at state.viewport_screenshot and images only")

        if max_images:
            check_image_count(len(images_of(request)[1]), max_images)
        remote = RemoteImages(allow=allow_remote_images)

        def split(items: list[tuple[str, Question]]) -> list[Encoded]:
            encoded = self.encode({**request, "questions": dict(items)}, remote=remote)
            if max_length is None or encoded.length <= max_length:
                return [encoded]
            if len(items) == 1:
                raise LengthError(f"question {items[0][0]!r} needs {encoded.length} tokens with the state and images; "
                                  f"the limit is {max_length}")
            middle = len(items) // 2
            return split(items[:middle]) + split(items[middle:])

        return split(list(request["questions"].items()))
