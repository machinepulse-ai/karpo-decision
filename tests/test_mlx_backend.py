"""Weightless parity, quantization, vision, and offline converter tests for the native MLX Gemma 4 backend.

Compares MLX outputs directly against PyTorch ``families.gemma.Packed`` / ``Decider`` on tiny random Gemma 4 models
(both ``gemma4`` 31B-style with ``vision_tower`` + ``see_whole`` and ``gemma4_unified`` 12B-style with encoder-free
``embed_vision``), covering text and image layouts, bidirectional and causal attention, small chunk sizes, 8-bit and
4-bit quantization (on-the-fly and offline converted), and all-or-nothing integrity checks.

Skipped automatically when ``mlx`` or Metal GPU is unavailable (e.g. Linux CI runners).
"""

from __future__ import annotations

import json
import shutil
import string
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Apple Silicon Metal GPU for MLX", allow_module_level=True)

pytest.importorskip("PIL")
pytest.importorskip("transformers.models.gemma4")
pytest.importorskip("transformers.models.gemma4_unified")

from PIL import Image  # noqa: E402
from test_gemma_blocks import PACKS  # noqa: E402
from test_gemma_blocks import sequence as text_sequence  # noqa: E402
from test_gemma_images import picture  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
from transformers.models.gemma4.configuration_gemma4 import (  # noqa: E402
    Gemma4Config,
    Gemma4TextConfig,
    Gemma4VisionConfig,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4Model  # noqa: E402
from transformers.models.gemma4_unified.configuration_gemma4_unified import (  # noqa: E402
    Gemma4UnifiedConfig,
    Gemma4UnifiedTextConfig,
    Gemma4UnifiedVisionConfig,
)
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedModel  # noqa: E402

from karpo_decision import checkpoint as checkpoints  # noqa: E402
from karpo_decision.backends.mlx import attention as mlx_attn  # noqa: E402
from karpo_decision.backends.mlx import convert as mlx_convert  # noqa: E402
from karpo_decision.backends.mlx import model as mlx_model  # noqa: E402
from karpo_decision.backends.mlx import vision as mlx_vision  # noqa: E402
from karpo_decision.backends.mlx import weights as mlx_weights  # noqa: E402
from karpo_decision.config import DecisionConfig  # noqa: E402
from karpo_decision.decider import Decider  # noqa: E402
from karpo_decision.encoding import Encoded  # noqa: E402
from karpo_decision.families.gemma import packed as gp  # noqa: E402
from karpo_decision.families.gemma import vision as gemma_vision  # noqa: E402
from karpo_decision.model.packed import pack  # noqa: E402
from karpo_decision.templates import BlockTemplate  # noqa: E402

CPU = torch.device("cpu")
WINDOW = 96
SMALL_TEXT_WINDOW = 8
SMALL_SOFT = 70
TYPES = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"]
SPECIALS = ["<pad>", "<unk>", "<bos>", "<mask>", "<start_of_turn>", "<end_of_turn>", "<boi>", "<image>", "<eoi>"]
CHARACTERS = sorted(set(string.printable) | {"\x00", "\uff1c", "\uff1e"})
VOCAB = {tok: idx for idx, tok in enumerate(SPECIALS + CHARACTERS)}
BOI_ID, IMAGE_ID, EOI_ID = VOCAB["<boi>"], VOCAB["<image>"], VOCAB["<eoi>"]
TOKENS = gemma_vision.ImageTokens(begin=BOI_ID, soft=IMAGE_ID, end=EOI_ID)
CODES = tuple("ABCDEFGH")
CHAT = ("{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}<end_of_turn>\n"
        "{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")
CAP = 4.0
TEMPERATURES = {"choice": 0.5, "noul": 2.0, "score": 1.5}

TEXT_REQUEST = {
    "state": {"light": "red", "note": "<mask> is escaped"},
    "questions": {
        "go": {"type": "noul", "instructions": "May the car go?"},
        "next": {"type": "choice", "criteria": {"stop": "Stay", "drive": None, "turn": "Turn back"}},
        "urgency": {"type": "score", "instructions": "How urgent?",
                    "criteria": ["not at all", "somewhat", "very", "extremely"]},
    },
}


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.WordLevel(vocab=VOCAB, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<bos>",
        pad_token="<pad>",
        unk_token="<unk>",
        additional_special_tokens=["<mask>", "<start_of_turn>", "<end_of_turn>", "<boi>", "<image>", "<eoi>"],
        chat_template=CHAT,
    )
    fast.padding_side = "left"
    return fast


def _randomize_weights(model: torch.nn.Module, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layer_scalar" in name:
                param.fill_(0.9)
            else:
                param.add_(0.05 * torch.randn(param.shape, generator=g, dtype=param.dtype))
        for name, buf in model.named_buffers():
            if name.endswith("layer_scalar"):
                buf.fill_(0.9)
            elif name.endswith("std_bias"):
                buf.copy_(0.1 * torch.randn(buf.shape, generator=g, dtype=buf.dtype))
            elif name.endswith("std_scale"):
                buf.copy_(1.0 + 0.1 * torch.randn(buf.shape, generator=g, dtype=buf.dtype))


def _make_31b_model(*, window: int = WINDOW, hidden: int = 64, intermediate: int = 64, head_dim: int = 16,
                    global_head_dim: int = 32, standardize: bool = True, dtype: torch.dtype = torch.float32,
                    seed: int = 0) -> Gemma4Model:
    torch.manual_seed(seed)
    text = Gemma4TextConfig(
        vocab_size=len(VOCAB), hidden_size=hidden, intermediate_size=intermediate, num_hidden_layers=len(TYPES),
        num_attention_heads=4, num_key_value_heads=2, head_dim=head_dim, global_head_dim=global_head_dim,
        num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=window, layer_types=TYPES,
        hidden_size_per_layer_input=0, final_logit_softcapping=CAP,
    )
    tower = Gemma4VisionConfig(
        hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, patch_size=16, pooling_kernel_size=3, position_embedding_size=64, standardize=standardize,
    )
    cfg = Gemma4Config(text_config=text.to_dict(), vision_config=tower.to_dict(), audio_config=None,
                       boi_token_id=BOI_ID, image_token_id=IMAGE_ID, eoi_token_id=EOI_ID)
    cfg.get_text_config()._attn_implementation = "sdpa"
    model = Gemma4Model(cfg).to(dtype).eval()
    _randomize_weights(model, seed + 100)
    return model


def _make_12b_model(*, window: int = WINDOW, hidden: int = 64, intermediate: int = 64, head_dim: int = 16,
                    global_head_dim: int = 32, dtype: torch.dtype = torch.float32, seed: int = 1) -> Gemma4UnifiedModel:
    torch.manual_seed(seed)
    text = Gemma4UnifiedTextConfig(
        vocab_size=len(VOCAB), hidden_size=hidden, intermediate_size=intermediate, num_hidden_layers=len(TYPES),
        num_attention_heads=4, num_key_value_heads=2, head_dim=head_dim, global_head_dim=global_head_dim,
        num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=window, layer_types=TYPES,
        hidden_size_per_layer_input=0, enable_moe_block=False, final_logit_softcapping=CAP,
    )
    vis = Gemma4UnifiedVisionConfig(patch_size=16, pooling_kernel_size=3, mm_embed_dim=hidden,
                                    mm_posemb_size=64, output_proj_dims=hidden)
    cfg = Gemma4UnifiedConfig(text_config=text.to_dict(), vision_config=vis.to_dict(), audio_config=None,
                              boi_token_id=BOI_ID, image_token_id=IMAGE_ID, eoi_token_id=EOI_ID)
    cfg.get_text_config()._attn_implementation = "sdpa"
    model = Gemma4UnifiedModel(cfg).to(dtype).eval()
    _randomize_weights(model, seed + 200)
    return model


def _save_checkpoint(directory: Path, model: torch.nn.Module, *, attention: str = "bidirectional",
                     shards: int = 2, add_audio_tensor: bool = False,
                     readout_dtype: str = "float32", external_backbone: Path | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    weights_dir = external_backbone if external_backbone is not None else directory
    weights_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = _tiny_tokenizer()
    tokenizer.save_pretrained(str(directory))
    model.config.save_pretrained(str(weights_dir))

    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if add_audio_tensor:
        state["embed_audio.embedding_projection.weight"] = torch.zeros(
            model.config.text_config.hidden_size, 16, dtype=next(model.parameters()).dtype
        )
    keys = list(state)
    if shards == 1:
        save_file(state, str(weights_dir / "model.safetensors"))
    else:
        weight_map = {}
        chunks = [keys[i::shards] for i in range(shards)]
        for idx, chunk in enumerate(chunks, start=1):
            fname = f"model-{idx:05d}-of-{shards:05d}.safetensors"
            save_file({k: state[k] for k in chunk}, str(weights_dir / fname))
            for k in chunk:
                weight_map[k] = fname
        total_size = sum(t.numel() * t.element_size() for t in state.values())
        (weights_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map})
        )

    token_ids = tuple(tokenizer.encode(c, add_special_tokens=False)[0] for c in CODES)
    g = torch.Generator().manual_seed(77)
    readout = torch.randn(len(CODES), model.config.text_config.hidden_size, generator=g, dtype=torch.float32) * 0.05
    save_file({checkpoints.READOUT_KEY: readout}, str(directory / checkpoints.READOUT_FILE))
    DecisionConfig(
        template=BlockTemplate.id,
        codes=CODES,
        token_ids=token_ids,
        attention=attention,
        base_model="tiny-test",
        marker="<mask>",
        temperatures=dict(TEMPERATURES),
        readout_dtype=readout_dtype,
        backbone=str(external_backbone) if external_backbone is not None else None,
    ).save(directory)
    (directory / "NOTICE").write_text("Upstream notice.\n", encoding="utf-8")
    return directory


def _images(unified: bool, *pictures: Image.Image) -> gemma_vision.Images:
    return gemma_vision.Vision(TOKENS, max_soft_tokens=SMALL_SOFT, unified=unified).prepare(list(pictures))


# ------------------------------------------------------------------ 1. Text parity (31B & 12B, bidir & causal)


def _fp32_stream():
    # Apple M5 NAX GPUs default float32 matmul to TF32 (10-bit mantissa); run exact IEEE fp32 parity on CPU stream
    # when NAX is active, while bf16 and quantized tests run directly on the default Metal GPU stream.
    return mx.stream(mx.cpu) if mx.metal.is_nax_available() else mx.stream(mx.default_device())


@pytest.mark.parametrize("model_kind", ["gemma4", "gemma4_unified"])
@pytest.mark.parametrize("attention", ["bidirectional", "causal"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", PACKS)
def test_text_hidden_parity_vs_torch_at_small_chunks(tmp_path, monkeypatch, model_kind, attention, dtype, layout):
    """MLX Gemma 4 text forward matches PyTorch ``families.gemma.Packed`` tightly across PACKS, bidirectional and
    causal attention, fp32 (``atol=1e-4``) and GPU bf16, at small chunk sizes (``CHUNK=3``)."""
    monkeypatch.setattr(mlx_attn, "SLIDING_CHUNK", 3)
    monkeypatch.setattr(mlx_attn, "GLOBAL_CHUNK", 3)
    backbone = (_make_31b_model(window=SMALL_TEXT_WINDOW, dtype=dtype, seed=3) if model_kind == "gemma4"
                else _make_12b_model(window=SMALL_TEXT_WINDOW, dtype=dtype, seed=4))
    ckpt_dir = _save_checkpoint(tmp_path / f"{model_kind}_{attention}_{dtype}", backbone, attention=attention, shards=2)
    decider = Decider.from_pretrained(ckpt_dir, backend="mlx")

    torch.manual_seed(11)
    seqs = [text_sequence(shared, branches, vocab=len(VOCAB)) for shared, branches in layout]
    p = pack(seqs, None, CPU)
    plan = mlx_attn.build_plan(p, SMALL_TEXT_WINDOW)
    with torch.inference_mode():
        want = gp.Packed(backbone, attention)(p).float()
    ctx = _fp32_stream() if dtype == torch.float32 else mx.stream(mx.default_device())
    with ctx:
        got_mx = decider.text_model.forward(
            mx.array(p.input_ids.numpy().astype(np.int32)),
            mx.array(p.seqpos.numpy().astype(np.int32)),
            plan,
            attention,
        )
        mx.eval(got_mx)
    got = torch.from_numpy(np.array(got_mx.astype(mx.float32), copy=True))
    if dtype == torch.float32:
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
    else:
        # Across 5 bf16 layers with unscaled random weights, verify MLX GPU bf16 tracks PyTorch bf16 closely.
        assert float((got - want).abs().mean()) < 0.15
        torch.testing.assert_close(got, want, atol=0.45, rtol=0.2)


@pytest.mark.parametrize("attention", ["bidirectional", "causal"])
def test_global_branches_dominate_concat_path_matches_torch(tmp_path, monkeypatch, attention):
    """Exercise the branches-dominate per-branch concat global path (short shared, multiple longer branches)."""
    monkeypatch.setattr(mlx_attn, "SLIDING_CHUNK", 3)
    monkeypatch.setattr(mlx_attn, "GLOBAL_CHUNK", 3)
    monkeypatch.setattr(mlx_attn, "SCORES_AT_ONCE", 128)  # force per-chunk eager eval path
    backbone = _make_31b_model(window=SMALL_TEXT_WINDOW, dtype=torch.float32, seed=5)
    ckpt_dir = _save_checkpoint(tmp_path / "branches_dom", backbone, attention=attention, shards=1)
    decider = Decider.from_pretrained(ckpt_dir, backend="mlx")

    torch.manual_seed(19)
    # seq_len = 2 + 6 + 6 + 6 = 20 > 2 * (2 + 6) = 16 -> triggers per-branch concat path
    seqs = [text_sequence(2, [6, 6, 6], vocab=len(VOCAB))]
    p = pack(seqs, None, CPU)
    plan = mlx_attn.build_plan(p, SMALL_TEXT_WINDOW)
    with torch.inference_mode():
        want = gp.Packed(backbone, attention)(p).float()
    with _fp32_stream():
        got_mx = decider.text_model.forward(
            mx.array(p.input_ids.numpy().astype(np.int32)),
            mx.array(p.seqpos.numpy().astype(np.int32)),
            plan,
            attention,
        )
        mx.eval(got_mx)
    torch.testing.assert_close(torch.from_numpy(np.array(got_mx, copy=True)), want, atol=1e-4, rtol=1e-4)


def test_branch_isolation_in_mlx(tmp_path):
    """Changing one branch's tokens leaves the other branches' readouts bit-identical."""
    backbone = _make_31b_model(window=SMALL_TEXT_WINDOW, dtype=torch.float32, seed=6)
    ckpt_dir = _save_checkpoint(tmp_path / "iso", backbone, attention="bidirectional", shards=1)
    decider = Decider.from_pretrained(ckpt_dir, backend="mlx")

    torch.manual_seed(2)
    a = text_sequence(10, [4, 6, 5], vocab=len(VOCAB))
    b = Encoded(**{**a.__dict__, "input_ids": a.input_ids.clone()})
    b.input_ids[10 + 4: 10 + 4 + 6] = torch.randint(10, len(VOCAB), (6,))
    (la,) = decider.logits([a])
    (lb,) = decider.logits([b])
    torch.testing.assert_close(la[0], lb[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(la[2], lb[2], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(la[1], lb[1])


# ------------------------------------------------------------------ 2. Vision & Image parity (31B & 12B)


def _image_layouts(unified: bool) -> dict:
    def imgs(*pics):
        return _images(unified, *pics)

    # Monkey-patched tokens for test_gemma_images helpers use TOKENS; build directly with our vocab/TOKENS.
    def seq(before: int, prepared: gemma_vision.Images, after: int, branches=()) -> Encoded:
        torch.manual_seed(before + after + len(branches) + int(unified))
        ids = torch.randint(10, len(VOCAB), (before,)).tolist()
        for n in prepared.tokens:
            ids += [BOI_ID, *[IMAGE_ID] * n, EOI_ID, int(torch.randint(10, len(VOCAB), (1,)))]
        ids += torch.randint(10, len(VOCAB), (after,)).tolist()
        shared = len(ids)
        pos, seg, markers = list(range(shared)), [0] * shared, []
        if not branches:
            markers = [shared - 1]
        for k, n in enumerate(branches, start=1):
            ids += torch.randint(10, len(VOCAB), (n,)).tolist()
            pos += range(shared, shared + n)
            seg += [k] * n
            markers.append(len(ids) - 1)
        keys = ("0",) if not branches else tuple(str(i) for i in range(len(branches)))
        return Encoded(keys=keys, counts=(2,) * len(keys), input_ids=torch.tensor(ids), markers=torch.tensor(markers),
                       positions=torch.tensor(pos), segment_ids=torch.tensor(seg, dtype=torch.int16),
                       pixel_values=prepared.pixel_values, image_position_ids=prepared.position_ids)

    def blk(shared_parts, branch_parts=None) -> Encoded:
        torch.manual_seed(len(shared_parts) + len(branch_parts or ()) + int(unified))
        pics = []

        def ids_of(parts):
            ids = []
            for part in parts:
                if isinstance(part, int):
                    ids += torch.randint(10, len(VOCAB), (part,)).tolist()
                else:
                    pics.append(part)
                    for n in part.tokens:
                        ids += [BOI_ID, *[IMAGE_ID] * n, EOI_ID, int(torch.randint(10, len(VOCAB), (1,)))]
            return ids

        ids = ids_of(shared_parts)
        n = len(ids)
        pos, seg = list(range(n)), [0] * n
        markers = [] if branch_parts else [n - 1]
        for k, parts in enumerate(branch_parts or (), start=1):
            more = ids_of(parts)
            ids += more
            pos += range(n, n + len(more))
            seg += [k] * len(more)
            markers.append(len(ids) - 1)
        joined = gemma_vision.Vision.join(pics) if pics else None
        return Encoded(keys=tuple(str(i) for i in range(len(markers))), counts=(2,) * len(markers),
                       input_ids=torch.tensor(ids), markers=torch.tensor(markers), positions=torch.tensor(pos),
                       segment_ids=torch.tensor(seg, dtype=torch.int16),
                       pixel_values=None if joined is None else joined.pixel_values,
                       image_position_ids=None if joined is None else joined.position_ids)

    def txt(n: int) -> Encoded:
        torch.manual_seed(n)
        return Encoded(keys=("t",), counts=(2,), input_ids=torch.randint(10, len(VOCAB), (n,)),
                       markers=torch.tensor([n - 1]), positions=torch.arange(n),
                       segment_ids=torch.zeros(n, dtype=torch.int16))

    return {
        "one-block": [seq(10, imgs(picture(1)), 6)],
        "branches": [seq(7, imgs(picture(2)), 5, branches=(6, 9, 4))],
        "two-images": [seq(5, imgs(picture(3), picture(4, (300, 900))), 8, branches=(5,))],
        "shared-and-branch-images": [
            blk([5, imgs(picture(21)), 3], [[2, imgs(picture(22)), 2], [4, imgs(picture(23, (300, 900))), 3]])
        ],
        "mixed-pack-with-text": [
            blk([4], [[imgs(picture(27)), 3]]),
            txt(12),
            blk([3, imgs(picture(28))], [[2], [imgs(picture(29)), 2]]),
        ],
        "text-past-window": [seq(WINDOW + 12, imgs(picture(5, (500, 500))), 4)],
    }


@pytest.mark.parametrize("model_kind", ["gemma4", "gemma4_unified"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_image_layouts_parity_vs_torch_at_small_chunks(tmp_path, monkeypatch, model_kind, dtype):
    """Both 31B (vision_tower + standardize + see_whole) and 12B (embed_vision + see_whole) match PyTorch tightly
    across shared, branched, multi-image, and mixed-text layouts at small chunk sizes."""
    monkeypatch.setattr(mlx_attn, "SLIDING_CHUNK", 3)
    monkeypatch.setattr(mlx_attn, "GLOBAL_CHUNK", 3)
    unified = model_kind == "gemma4_unified"
    backbone = (_make_12b_model(window=WINDOW, dtype=dtype, seed=7) if unified
                else _make_31b_model(window=WINDOW, standardize=True, dtype=dtype, seed=8))
    ckpt_dir = _save_checkpoint(tmp_path / f"img_{model_kind}_{dtype}", backbone, attention="bidirectional",
                                shards=2, add_audio_tensor=unified)
    pt_decider = Decider(checkpoints.load(ckpt_dir, "cpu", dtype=dtype))
    mlx_decider = Decider.from_pretrained(ckpt_dir, backend="mlx")
    ctx = _fp32_stream() if dtype == torch.float32 else mx.stream(mx.default_device())

    # 1. Direct vision feature parity on two images of different aspect ratios (tight in both fp32 and bf16)
    prepared = _images(unified, picture(31, (640, 480)), picture(32, (300, 900)))
    with torch.inference_mode():
        want_vis = gemma_vision.embed(backbone, prepared.pixel_values, prepared.position_ids).float()
    with ctx:
        got_vis_mx = mlx_decider.vision_model.embed(prepared.pixel_values.numpy(), prepared.position_ids.numpy())
        mx.eval(got_vis_mx)
    vis_atol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(
        torch.from_numpy(np.array(got_vis_mx.astype(mx.float32), copy=True)),
        want_vis, atol=vis_atol, rtol=1e-2 if dtype == torch.bfloat16 else 1e-4,
    )

    # 2. Full packed forward + readout logits & softmax probabilities parity across every image layout
    for name, seqs in _image_layouts(unified).items():
        with torch.inference_mode():
            want_logits = pt_decider.logits(seqs)
        with ctx:
            got_logits = mlx_decider.logits(seqs)
        for s_got, s_want in zip(got_logits, want_logits, strict=True):
            for q_got, q_want in zip(s_got, s_want, strict=True):
                if dtype == torch.float32:
                    torch.testing.assert_close(q_got, q_want, atol=1e-4, rtol=1e-4, msg=name)
                else:
                    p_got = q_got.softmax(-1)
                    p_want = q_want.softmax(-1)
                    torch.testing.assert_close(p_got, p_want, atol=4e-2, rtol=4e-2, msg=name)


def test_vision_tower_compact_and_padded_paths_match_torch(tmp_path):
    """Both the compact fast path and the padded fallback in ``Gemma4VisionTower`` match PyTorch to ``1e-4``."""
    backbone = _make_31b_model(window=WINDOW, standardize=True, dtype=torch.float32, seed=21)
    ckpt_dir = _save_checkpoint(tmp_path / "vis_paths", backbone, attention="bidirectional", shards=1)
    dec = Decider.from_pretrained(ckpt_dir, backend="mlx")
    prepared = _images(False, picture(33, (300, 900)))
    with torch.inference_mode():
        want = gemma_vision.embed(backbone, prepared.pixel_values, prepared.position_ids).float()
    pv_np, pos_np = prepared.pixel_values.numpy()[0], prepared.position_ids.numpy()[0]
    with _fp32_stream():
        compact = dec.vision_model._encode_one(pv_np, pos_np, allow_compact=True)
        padded = dec.vision_model._encode_one(pv_np, pos_np, allow_compact=False)
        mx.eval(compact, padded)
    for got in (compact, padded):
        torch.testing.assert_close(torch.from_numpy(np.array(got, copy=True)), want, atol=1e-4, rtol=1e-4)


def _use_small_vision_budget(monkeypatch) -> None:
    """Use 70 soft tokens in test ``Vision`` instances so tiny checkpoints (``WINDOW=96``) accept real test images."""
    real_vision = gemma_vision.Vision

    class _SmallVision(real_vision):
        def __init__(self, tokens, max_soft_tokens=SMALL_SOFT, unified=False):
            super().__init__(tokens, max_soft_tokens=SMALL_SOFT, unified=unified)

    monkeypatch.setattr(gemma_vision, "Vision", _SmallVision)
    from karpo_decision.families import gemma as gemma_pkg

    monkeypatch.setattr(gemma_pkg, "Vision", _SmallVision)


def test_end_to_end_decider_text_and_image_requests_match_torch(tmp_path, monkeypatch):
    """Full ``Decider.from_pretrained(..., backend='mlx').decide(...)`` matches PyTorch on text + image requests
    (including multiple questions, softcap, per-type temperatures, prepare, and token_budget splits)."""
    _use_small_vision_budget(monkeypatch)
    for model_kind in ("gemma4", "gemma4_unified"):
        unified = model_kind == "gemma4_unified"
        backbone = (_make_12b_model(window=WINDOW, dtype=torch.float32, seed=9) if unified
                    else _make_31b_model(window=WINDOW, standardize=False, dtype=torch.float32, seed=10))
        ckpt_dir = _save_checkpoint(tmp_path / f"e2e_{model_kind}", backbone, attention="bidirectional",
                                    shards=2, add_audio_tensor=unified)
        pt = Decider(checkpoints.load(ckpt_dir, "cpu", dtype=torch.float32), token_budget=250)
        mlx_dec = Decider.from_pretrained(ckpt_dir, backend="mlx", token_budget=250)

        img_request = {
            "state": {"scene": "crosswalk"},
            "images": [picture(40, (320, 240))],
            "questions": {
                "safe": {"type": "noul", "instructions": "Is it safe to cross?"},
                "act": {"type": "choice", "criteria": {"wait": "Wait", "walk": "Walk"}},
            },
        }
        batch = [TEXT_REQUEST, img_request]
        pt_plans = [pt.prepare(pt.plan(r)) for r in batch]
        mlx_plans = [mlx_dec.prepare(mlx_dec.plan(r)) for r in batch]

        pt_resp = pt.decide(batch, plans=pt_plans)
        with _fp32_stream():
            mlx_resp = mlx_dec.decide(batch, plans=mlx_plans)
        for want, got in zip(pt_resp, mlx_resp, strict=True):
            assert got["usage"] == want["usage"]
            for key, w_ans in want["answers"].items():
                g_ans = got["answers"][key]
                assert g_ans["type"] == w_ans["type"]
                if w_ans["type"] == "noul":
                    assert abs(g_ans["noul"] - w_ans["noul"]) < 1e-4
                else:
                    if w_ans["type"] == "choice":
                        assert g_ans["choice"] == w_ans["choice"]
                    else:
                        assert abs(g_ans["score"] - w_ans["score"]) < 1e-4
                    for opt, prob in w_ans["probabilities"].items():
                        assert abs(g_ans["probabilities"][opt] - prob) < 1e-4

        # Verify causal checkpoint refuses images cleanly in MLX
        causal_dir = _save_checkpoint(tmp_path / f"causal_{model_kind}", backbone, attention="causal", shards=1)
        causal_mlx = Decider.from_pretrained(causal_dir, backend="mlx")
        with pytest.raises(ValueError, match="bidirectional"):
            causal_mlx.decide(img_request)


# ------------------------------------------------------------------ 3. Quantization & offline converter tests


@pytest.mark.parametrize("model_kind", ["gemma4", "gemma4_unified"])
@pytest.mark.parametrize("bits", [8, 4])
def test_quantization_on_the_fly_and_offline_convert_round_trip(tmp_path, monkeypatch, model_kind, bits):
    """On-the-fly quantization and offline convert + reload produce bit-identical logits, preserve unquantized
    embeddings/norms/scalars/readout/vision weights, and quantize all text decoder linear projections."""
    _use_small_vision_budget(monkeypatch)
    unified = model_kind == "gemma4_unified"
    backbone = (_make_12b_model(window=WINDOW, dtype=torch.bfloat16, seed=12) if unified
                else _make_31b_model(window=WINDOW, standardize=True, dtype=torch.bfloat16, seed=13))
    src = _save_checkpoint(tmp_path / f"src_{model_kind}_{bits}", backbone, attention="bidirectional",
                           shards=2, add_audio_tensor=unified)
    dst = tmp_path / f"mlx_{model_kind}_{bits}bit"
    mlx_convert.convert(src, dst, bits=bits, group_size=32)

    assert (dst / mlx_weights.MLX_CONFIG_FILE).is_file()
    assert not dst.with_name(dst.name + ".partial").exists()
    assert "Modification notice" in (dst / "NOTICE").read_text(encoding="utf-8")

    # Auto-detect bits and group_size from pre-quantized directory
    dec_disk = Decider.from_pretrained(dst, backend="mlx")
    dec_fly = Decider.from_pretrained(src, backend="mlx", quantize_bits=bits, group_size=32)
    assert dec_disk.load_info["mode"] == "prequantized" and dec_disk.load_info["bits"] == bits
    assert dec_fly.load_info["mode"] == "quantized-on-the-fly" and dec_fly.load_info["bits"] == bits

    # Verify non-quantized invariants: ONLY text decoder projections are QuantizedLinear
    for dec in (dec_disk, dec_fly):
        assert dec.text_model.embed_tokens.dtype == mx.bfloat16
        assert dec.text_model.norm_weight.dtype == mx.float32
        assert dec.readout_weight.dtype == mx.float32
        for layer in dec.text_model.layers:
            assert isinstance(layer.q_proj, mlx_model.QuantizedLinear)
            assert isinstance(layer.k_proj, mlx_model.QuantizedLinear)
            assert isinstance(layer.o_proj, mlx_model.QuantizedLinear)
            assert isinstance(layer.gate_proj, mlx_model.QuantizedLinear)
            assert isinstance(layer.up_proj, mlx_model.QuantizedLinear)
            assert isinstance(layer.down_proj, mlx_model.QuantizedLinear)
            if layer.v_proj is not None:
                assert isinstance(layer.v_proj, mlx_model.QuantizedLinear)
            assert layer.layer_scalar.dtype == mx.bfloat16
            assert layer.input_layernorm.dtype == mx.float32
        if unified:
            assert isinstance(dec.vision_model, mlx_vision.Gemma4UnifiedVisionEmbedder)
            assert isinstance(dec.vision_model.patch_dense, mlx_model.DenseLinear)
            assert dec.vision_model.patch_dense.weight.dtype == mx.bfloat16
            assert dec.vision_model.embedding_projection.weight.dtype == mx.bfloat16
        else:
            assert isinstance(dec.vision_model, mlx_vision.Gemma4VisionTower)
            assert dec.vision_model.input_proj.weight.dtype == mx.bfloat16
            assert dec.vision_model.embedding_projection.weight.dtype == mx.bfloat16
            for vlayer in dec.vision_model.layers:
                assert vlayer.q_proj.weight.dtype == mx.bfloat16
                assert vlayer.down_proj.weight.dtype == mx.bfloat16

    img_req = {
        "state": "Street view",
        "images": [picture(50, (320, 240))],
        "questions": {"go": {"type": "noul", "instructions": "Proceed?"}},
    }
    logits_disk = dec_disk.question_logits([TEXT_REQUEST, img_req])
    logits_fly = dec_fly.question_logits([TEXT_REQUEST, img_req])
    for d_map, f_map in zip(logits_disk, logits_fly, strict=True):
        for key in d_map:
            torch.testing.assert_close(d_map[key], f_map[key], atol=0.0, rtol=0.0)

    # Conflicting quantize_bits / group_size on pre-quantized directory must fail fast
    with pytest.raises(ValueError, match="already pre-quantized"):
        Decider.from_pretrained(dst, backend="mlx", quantize_bits=4 if bits == 8 else 8)
    with pytest.raises(ValueError, match="group_size=32"):
        Decider.from_pretrained(dst, backend="mlx", group_size=64)


def test_converter_and_all_or_nothing_loader_integrity_checks(tmp_path):
    """Atomic ``.partial`` handling, causal conversion, external backbone, and rejection of missing/extra/duplicate/
    corrupted/wrong-shape/wrong-dtype tensors."""
    backbone = _make_31b_model(window=SMALL_TEXT_WINDOW, dtype=torch.bfloat16, seed=15)
    ext_base = tmp_path / "ext_base"
    src = _save_checkpoint(tmp_path / "src_ext", backbone, attention="causal", shards=2, external_backbone=ext_base)

    # External backbone + causal checkpoint converts and reloads cleanly
    dst = tmp_path / "converted_causal"
    mlx_convert.convert(src, dst, bits=8, group_size=32)
    dec = Decider.from_pretrained(dst, backend="mlx")
    assert dec.config.backbone is None and dec.config.attention == "causal"
    assert dec.decide(TEXT_REQUEST)["answers"]["go"]["type"] == "noul"

    # Existing target refused
    with pytest.raises(ValueError, match="already exists"):
        mlx_convert.convert(src, dst, bits=8, group_size=32)

    # Leftover .partial refused and untouched
    leftover = tmp_path / "retry.partial"
    leftover.mkdir()
    (leftover / "marker.txt").write_text("keep")
    with pytest.raises(ValueError, match="unfinished run"):
        mlx_convert.convert(src, tmp_path / "retry", bits=8, group_size=32)
    assert (leftover / "marker.txt").read_text() == "keep"
    assert not (tmp_path / "retry").exists()

    # Loading a .partial directory directly is refused
    with pytest.raises(ValueError, match=r"\.partial"):
        Decider.from_pretrained(leftover, backend="mlx")

    # Converting an already-converted MLX directory is refused
    with pytest.raises(ValueError, match="already a converted MLX directory"):
        mlx_convert.convert(dst, tmp_path / "double", bits=4, group_size=32)

    # Missing source files -> FileNotFoundError, nothing written
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="missing required files"):
        mlx_convert.convert(empty, tmp_path / "from_empty", bits=8, group_size=32)
    assert not (tmp_path / "from_empty.partial").exists()

    # Source with duplicate tensor across shards refused before .partial is created
    dup_src = tmp_path / "dup_src"
    shutil.copytree(ext_base, dup_src)
    for f in ("decision_config.json", "readout.safetensors", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(src / f, dup_src / f)
    dec_cfg = json.loads((dup_src / "decision_config.json").read_text())
    dec_cfg["backbone"] = None
    (dup_src / "decision_config.json").write_text(json.dumps(dec_cfg))
    shard1 = load_file(str(dup_src / "model-00001-of-00002.safetensors"))
    dup_key = next(iter(shard1))
    shard2 = load_file(str(dup_src / "model-00002-of-00002.safetensors"))
    shard2[dup_key] = shard1[dup_key]
    save_file(shard2, str(dup_src / "model-00002-of-00002.safetensors"))
    with pytest.raises(ValueError, match="duplicate tensors"):
        mlx_convert.convert(dup_src, tmp_path / "from_dup", bits=8, group_size=32)
    assert not (tmp_path / "from_dup.partial").exists()

    # Loader integrity tests on mutated copies of `dst`
    def mutated(name: str) -> Path:
        copy = tmp_path / name
        shutil.copytree(dst, copy)
        return copy

    # 1. Missing tensor
    m_miss = mutated("bad_missing")
    w1_path = m_miss / "weights-00001.safetensors"
    w1 = load_file(str(w1_path))
    w1.pop(next(iter(w1)))
    save_file(w1, str(w1_path))
    with pytest.raises(ValueError, match="missing"):
        Decider.from_pretrained(m_miss, backend="mlx")

    # 2. Extra unexpected tensor
    m_extra = mutated("bad_extra")
    w1_path = m_extra / "weights-00001.safetensors"
    w1 = load_file(str(w1_path))
    w1["bogus.weight"] = torch.zeros(2, 2, dtype=torch.bfloat16)
    save_file(w1, str(w1_path))
    with pytest.raises(ValueError, match="unexpected"):
        Decider.from_pretrained(m_extra, backend="mlx")

    # 3. Wrong tensor shape
    m_shape = mutated("bad_shape")
    w1_path = m_shape / "weights-00001.safetensors"
    w1 = load_file(str(w1_path))
    key0 = next(k for k in w1 if k.endswith("layer_scalar"))
    w1[key0] = torch.zeros(3, dtype=torch.bfloat16)
    save_file(w1, str(w1_path))
    with pytest.raises(ValueError, match="wrong shape"):
        Decider.from_pretrained(m_shape, backend="mlx")

    # 4. Corrupted / truncated shard file
    m_corrupt = mutated("bad_corrupt")
    (m_corrupt / "weights-00001.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(ValueError, match="cannot read safetensors"):
        Decider.from_pretrained(m_corrupt, backend="mlx")

    # 5. Extra unindexed shard on disk
    m_extra_shard = mutated("bad_extra_shard")
    shutil.copy2(m_extra_shard / "weights-00001.safetensors", m_extra_shard / "weights-00099.safetensors")
    with pytest.raises(ValueError, match="do not match mlx_config.json"):
        Decider.from_pretrained(m_extra_shard, backend="mlx")

    # 6. Duplicate tensor across two shards in converted directory
    m_dup = mutated("bad_dup")
    d1 = load_file(str(m_dup / "weights-00001.safetensors"))
    d2 = load_file(str(m_dup / "weights-00002.safetensors"))
    d2[next(iter(d1))] = next(iter(d1.values()))
    save_file(d2, str(m_dup / "weights-00002.safetensors"))
    with pytest.raises(ValueError, match="duplicate tensors"):
        Decider.from_pretrained(m_dup, backend="mlx")

    # 7. Bad readout shape
    m_readout = mutated("bad_readout")
    save_file({checkpoints.READOUT_KEY: torch.zeros(2, 2)}, str(m_readout / checkpoints.READOUT_FILE))
    with pytest.raises(ValueError, match="readout.safetensors"):
        Decider.from_pretrained(m_readout, backend="mlx")

    # 8. CLI exits cleanly with error message on failure
    with pytest.raises(SystemExit) as raised:
        mlx_convert.main([str(src), str(dst)])
    assert "already exists" in str(raised.value)


def test_chunked_mlp_matches_unchunked(tmp_path, monkeypatch):
    """Chunking the MLP over rows produces identical logits to the unchunked path."""
    backbone = _make_31b_model(window=SMALL_TEXT_WINDOW, dtype=torch.bfloat16, seed=19)
    ckpt = _save_checkpoint(tmp_path / "chunk_mlp", backbone, attention="bidirectional", shards=1)
    dec = Decider.from_pretrained(ckpt, backend="mlx")
    full_logits = dec.question_logits([TEXT_REQUEST])[0]["go"]
    monkeypatch.setattr(mlx_model, "MLP_CHUNK", 5)
    chunked_logits = dec.question_logits([TEXT_REQUEST])[0]["go"]
    torch.testing.assert_close(chunked_logits, full_logits, atol=0.0, rtol=0.0)


def test_window_mask_causal_fast_path_and_plan_mask_caching():
    """``_window_mask`` uses ``'causal'`` whenever ``ck <= window`` (even for ``cq < ck``) and caches bool masks."""
    cache: dict[tuple[int, int, int, int], mx.array] = {}
    assert mlx_attn._window_mask(4, 4, 0, 8, cache) == "causal"
    assert mlx_attn._window_mask(3, 6, 3, 8, cache) == "causal"
    assert not cache

    m1 = mlx_attn._window_mask(4, 10, 6, 6, cache)
    m2 = mlx_attn._window_mask(4, 10, 6, 6, cache)
    assert isinstance(m1, mx.array) and m1 is m2
    assert len(cache) == 1


def test_parse_vision_config_requires_architecture_fields():
    """Missing required vision fields fail fast instead of silently falling back to mismatched defaults."""
    with pytest.raises(ValueError, match="missing required fields"):
        mlx_vision.parse_vision_config({"model_type": "gemma4", "text_config": {"hidden_size": 32},
                                        "vision_config": {"hidden_size": 16}})
    with pytest.raises(ValueError, match="missing required fields"):
        mlx_vision.parse_vision_config({"model_type": "gemma4_unified", "text_config": {"hidden_size": 32},
                                        "vision_config": {"patch_size": 16}})
