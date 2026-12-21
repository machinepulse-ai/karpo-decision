"""The packed forward with images against Transformers' own text model on the same input embeddings, on a tiny random
Gemma 4 with a vision tower on CPU (float64): rule A's masks, and each image's soft tokens seeing their whole image in
the sliding layers (the window is longer than an image, as in the 31B). One block and branches, two images, text
before an image longer than the window, two sequences with images and a text-only one in one pack, an image at the start
of a sequence that follows another. Every picture is its own seeded noise, so a feature written at the wrong row or in
another sequence shows."""

import random

import pytest
import torch

pytest.importorskip("PIL")
pytest.importorskip("transformers.models.gemma4")
from PIL import Image  # noqa: E402
from test_gemma_blocks import rule_a, varlen_reference  # noqa: E402, F401  (varlen_reference: tests/gpu)
from test_gemma_vision import SMALL, TOKENS, tiny_backbone  # noqa: E402

from karpo_decision.encoding import Encoded  # noqa: E402
from karpo_decision.families.gemma import packed as gp  # noqa: E402
from karpo_decision.families.gemma import vision  # noqa: E402
from karpo_decision.model.packed import pack  # noqa: E402

WINDOW = 96  # longer than any image at 70 soft tokens
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def backbone():
    return tiny_backbone(WINDOW, types=("sliding_attention", "sliding_attention", "full_attention",
                                        "sliding_attention", "full_attention"))


def picture(seed: int, size=(640, 480)):
    """Seeded random pixels: each soft token of the image, and each picture, gets its own features (a solid picture
    gives every soft token the same one)."""
    width, height = size
    return Image.frombytes("RGB", size, random.Random(seed).randbytes(width * height * 3))


def images(*pictures):
    return vision.Vision(TOKENS, max_soft_tokens=SMALL).prepare(list(pictures))


def sequence(before: int, prepared, after: int, branches=(), vocab=280):
    """A block layout: ``before`` text tokens, each image as begin / soft x n / end, ``after`` text tokens, then the
    branches; one question when there are no branches."""
    torch.manual_seed(before + after + len(branches))
    ids = torch.randint(3, vocab, (before,)).tolist()
    for n in prepared.tokens:
        ids += [TOKENS.begin, *[TOKENS.soft] * n, TOKENS.end, int(torch.randint(3, vocab, (1,)))]
    ids += torch.randint(3, vocab, (after,)).tolist()
    shared = len(ids)
    pos, seg, markers = list(range(shared)), [0] * shared, []
    if not branches:
        markers = [shared - 1]
    for k, n in enumerate(branches, start=1):
        ids += torch.randint(3, vocab, (n,)).tolist()
        pos += range(shared, shared + n)
        seg += [k] * n
        markers.append(len(ids) - 1)
    keys = ("0",) if not branches else tuple(str(i) for i in range(len(branches)))
    return Encoded(keys=keys, counts=(2,) * len(keys), input_ids=torch.tensor(ids), markers=torch.tensor(markers),
                   positions=torch.tensor(pos), segment_ids=torch.tensor(seg, dtype=torch.int16),
                   pixel_values=prepared.pixel_values, image_position_ids=prepared.position_ids)


def layout(shared, branches=None, vocab=280):
    """A block layout from parts: an int is that many random text tokens, prepared images are each image as begin /
    soft x n / end and a text token; ``shared`` the shared block's parts, ``branches`` each branch's (None: one
    block)."""
    torch.manual_seed(len(shared) + len(branches or ()))
    pictures = []

    def ids_of(parts):
        ids = []
        for part in parts:
            if isinstance(part, int):
                ids += torch.randint(3, vocab, (part,)).tolist()
                continue
            pictures.append(part)
            for n in part.tokens:
                ids += [TOKENS.begin, *[TOKENS.soft] * n, TOKENS.end, int(torch.randint(3, vocab, (1,)))]
        return ids

    ids = ids_of(shared)
    n = len(ids)
    pos, seg = list(range(n)), [0] * n
    markers = [] if branches else [n - 1]
    for k, parts in enumerate(branches or (), start=1):
        more = ids_of(parts)
        ids += more
        pos += range(n, n + len(more))
        seg += [k] * len(more)
        markers.append(len(ids) - 1)
    joined = vision.Vision.join(pictures) if pictures else None
    return Encoded(keys=tuple(str(i) for i in range(len(markers))), counts=(2,) * len(markers),
                   input_ids=torch.tensor(ids), markers=torch.tensor(markers), positions=torch.tensor(pos),
                   segment_ids=torch.tensor(seg, dtype=torch.int16),
                   pixel_values=None if joined is None else joined.pixel_values,
                   image_position_ids=None if joined is None else joined.position_ids)


def text_only(n: int):
    torch.manual_seed(n)
    return Encoded(keys=("t",), counts=(2,), input_ids=torch.randint(3, 280, (n,)), markers=torch.tensor([n - 1]),
                   positions=torch.arange(n), segment_ids=torch.zeros(n, dtype=torch.int16))


def reference(model, seqs, bidir):
    """Transformers' text model, one sequence at a time, on input embeddings with the image features written in; rule
    A's masks, and in the sliding layers every soft token also sees its whole image."""
    lm, outs = model.language_model, []
    image_seqs = [s for s in seqs if s.pixel_values is not None]
    features = iter(())
    if image_seqs:
        # Vision pooling uses float32 even in this float64 model. Match the packed forward's image batch so
        # pooling roundoff does not enter the comparison of the two text forwards.
        pixels = torch.cat([s.pixel_values for s in image_seqs])
        positions = torch.cat([s.image_position_ids for s in image_seqs])
        counts = [(s.input_ids == TOKENS.soft).count_nonzero().item() for s in image_seqs]
        features = iter(vision.embed(model, pixels, positions).split(counts))
    for s in seqs:
        seg, pos, ids = s.segment_ids.long(), s.positions, s.input_ids
        soft = ids == TOKENS.soft
        h = lm.embed_tokens(torch.where(soft, torch.zeros_like(ids), ids))
        if s.pixel_values is not None:
            h[soft] = next(features).to(h.dtype)
        image = torch.cumsum((ids == TOKENS.begin).long(), 0).masked_fill(~soft, -1)
        same = (image[:, None] == image[None, :]) & (image[:, None] >= 0)
        masks = {"full_attention": rule_a(seg, pos, bidir=bidir),
                 "sliding_attention": rule_a(seg, pos, WINDOW) | same[None, None]}
        out = lm(inputs_embeds=h[None], position_ids=pos[None], attention_mask=masks, use_cache=False)
        outs.append(out.last_hidden_state[0, s.markers])
    return torch.cat(outs)


LAYOUTS = {
    "one-block": lambda: [sequence(12, images(picture(1)), 9)],
    "branches": lambda: [sequence(7, images(picture(2)), 5, branches=(6, 9, 4))],
    "two-images": lambda: [sequence(5, images(picture(3), picture(4, (300, 900))), 8, branches=(5,))],
    "text-past-the-window": lambda: [sequence(WINDOW + 30, images(picture(5, (500, 500))), 4)],
    "two-parts-and-text": lambda: [sequence(6, images(picture(6)), 3, branches=(5,)),
                                   sequence(8, images(picture(7)), 2, branches=(7,)), text_only(15)],
    "image-at-a-sequence-start": lambda: [sequence(9, images(picture(8, (300, 900))), 2, branches=(4, 3)),
                                          sequence(0, images(picture(9)), 6)],
    "image-in-a-branch": lambda: [layout([6], [[3, images(picture(20)), 4], [5]])],
    "images-in-the-shared-block-and-two-branches": lambda: [
        layout([5, images(picture(21)), 3], [[2, images(picture(22)), 2], [4, images(picture(23, (300, 900))), 3]])],
    "branch-image-within-a-window-of-the-shared-block": lambda: [
        layout([WINDOW + 10], [[7], [20, images(picture(24)), 5]])],
    "branch-image-past-a-window-of-the-shared-block": lambda: [
        layout([12], [[9], [WINDOW + 5, images(picture(25)), 2]])],
    "one-block-text-then-an-image": lambda: [layout([7, images(picture(26)), 6])],
    "branch-images-and-text-in-one-pack": lambda: [layout([4], [[images(picture(27)), 3]]), text_only(12),
                                                   layout([3, images(picture(28))], [[2], [images(picture(29)), 2]])],
}


@pytest.mark.parametrize("name", list(LAYOUTS))
def test_packed_images_match_transformers(backbone, name):
    seqs = LAYOUTS[name]()
    packed = gp.Packed(backbone, "bidirectional")
    with torch.inference_mode():
        ours = packed(pack(seqs, None, CPU))
        theirs = reference(backbone, seqs, bidir=True)
    torch.testing.assert_close(ours, theirs, atol=1e-10, rtol=1e-9)


def test_the_images_change_the_answer(backbone):
    """The soft tokens' rows carry the images: another picture of the same size gives another readout."""
    a = sequence(6, images(picture(10)), 4)
    other = images(picture(11))
    b = Encoded(**{**a.__dict__, "pixel_values": other.pixel_values, "image_position_ids": other.position_ids})
    packed = gp.Packed(backbone, "bidirectional")
    with torch.inference_mode():
        assert not torch.allclose(packed(pack([a], None, CPU)), packed(pack([b], None, CPU)))


def test_images_need_a_bidirectional_checkpoint(backbone):
    """Images are supported on bidirectional checkpoints only, the ones the image path was validated on."""
    with pytest.raises(ValueError, match="bidirectional"):
        gp.Packed(backbone, "causal")(pack([sequence(6, images(picture(12)), 4)], None, CPU))


def test_an_image_longer_than_the_window_is_refused():
    small = tiny_backbone(16)
    with pytest.raises(ValueError, match="sliding window"):
        gp.Packed(small, "bidirectional")(pack([sequence(3, images(picture(13)), 3)], None, CPU))


def test_soft_tokens_and_features_must_agree(backbone):
    s = sequence(6, images(picture(14)), 4)
    short = Encoded(**{**s.__dict__, "input_ids": torch.where(s.input_ids == TOKENS.soft, 5, s.input_ids)})
    short.input_ids[7] = TOKENS.soft
    with pytest.raises(ValueError, match="soft tokens"):
        gp.Packed(backbone, "bidirectional")(pack([short], None, CPU))


def test_images_without_soft_tokens_are_refused(backbone):
    s = sequence(6, images(picture(15)), 4)
    text = Encoded(**{**s.__dict__, "input_ids": torch.where(s.input_ids == TOKENS.soft, 5, s.input_ids)})
    with pytest.raises(ValueError, match="no image soft tokens"):
        gp.Packed(backbone, "bidirectional")(pack([text], None, CPU))


def test_a_branch_image_sees_the_shared_window_and_its_own_branch_only():
    s = layout([10], [[4], [3, images(picture(30)), 2]])
    plan = vision.plan_images(s.input_ids, [0, s.length], s.segment_ids.int(), s.positions, TOKENS.soft, WINDOW, CPU)
    ((start, end),) = plan.spans
    seen = plan.keys[0].tolist()
    assert seen == [*range(10), *range(14, end)]  # the shared block, then the second branch up to the image's end
    assert start == 14 + 3 + 1 and plan.masks[0].shape == (end - start, len(seen))
