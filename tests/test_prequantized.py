"""Pre-quantized checkpoints without a GPU: a tiny random Gemma 4 decision checkpoint written to disk, quantized by
``karpo_decision.quantize`` and read back by ``prequantized`` / ``checkpoint.load``.

- NVFP4 values: e2m1 codes round to nearest with ties to the even code and saturate at 6; two codes pack per byte, the
  first in the low half; group scales follow compressed-tensors (448 * 6 / tensor maximum per tensor, group maximum / 6
  in its units per group); dequantized groups stay within a code step; the cuBLASLt scale layout is the 128x4 tiling.
- ``scheme`` reads the compressed-tensors configs ``config_of`` writes and refuses others.
- An NVFP4 copy (calibrated on a few requests): the config, every non-projection tensor unchanged, each projection's
  four tensors, siblings sharing their per-tensor scales; ``checkpoint.load`` builds the backbone from them without the
  bf16 projections (``Nvfp4Linear``, emulated off Blackwell), every other tensor as Transformers loads it, and the
  decider answers on CPU, its fused activation quantization reading what each projection would quantize on its own
  (a random tiny model amplifies 4-bit rounding too much to compare it with bf16).
- An FP8 copy holds exactly the e4m3 weights and scales ``serve.fp8`` makes at load (loading it needs FP8 tensor
  cores: refused on CPU).
- NVFP4 options: saved calibration statistics give the calibrated copy again; least-squares group scales never raise a
  group's error; clipping reads the percentile of the group maxima; smoothing leaves the bf16 function as it was and
  changes only the norms it folds into; the copies load and answer.
- A mixed copy: its config names each unit in one group, its FP8 units hold what ``fp8`` writes and the rest what
  ``nvfp4`` writes; the mixed hooks answer as the NVFP4 hooks over an NVFP4 copy and as the plain ones over bf16, and
  quantize a norm's output only for NVFP4 readers.
- The serving paths: ``fp8`` and the MLX backend are refused for a pre-quantized checkpoint; path names.
"""

import json
import string
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

pytest.importorskip("transformers.models.gemma4")
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
from transformers.models.gemma4.configuration_gemma4 import (  # noqa: E402
    Gemma4Config,
    Gemma4TextConfig,
    Gemma4VisionConfig,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4Model  # noqa: E402

from karpo_decision import checkpoint as checkpoints  # noqa: E402
from karpo_decision import prequantized, quantize  # noqa: E402
from karpo_decision.config import DecisionConfig  # noqa: E402
from karpo_decision.decider import Decider  # noqa: E402
from karpo_decision.families.gemma import fused as gemma_fused  # noqa: E402
from karpo_decision.serve import fp8, mixed, nvfp4, paths  # noqa: E402
from karpo_decision.templates import BlockTemplate  # noqa: E402

TYPES = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"]
SPECIALS = ["<pad>", "<unk>", "<bos>", "<mask>", "<start_of_turn>", "<end_of_turn>", "<boi>", "<image>", "<eoi>"]
VOCAB = {tok: idx for idx, tok in enumerate(SPECIALS + sorted(set(string.printable)))}
CODES = tuple("ABCDEFGH")
CHAT = ("{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}<end_of_turn>\n"
        "{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")
REQUESTS = [
    {"state": {"light": "red", "queue": 3}, "questions": {
        "go": {"type": "noul", "instructions": "May the car go?"},
        "next": {"type": "choice", "criteria": {"stop": "Stay", "drive": "Drive on", "turn": "Turn back"}}}},
    {"state": "A customer asks for a refund after 45 days.", "questions": {
        "refund": {"type": "noul", "instructions": "Refund it?"},
        "tone": {"type": "score", "instructions": "How firm?", "criteria": ["soft", "neutral", "firm"]}}},
    {"request": {"state": {"page": {"title": "Checkout", "items": 2}},
                 "questions": {"pay": {"type": "choice", "criteria": {"card": "Card", "cash": "Cash"}}}}},
]


def tokenizer() -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.WordLevel(vocab=VOCAB, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    return PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<bos>", pad_token="<pad>", unk_token="<unk>",
                                   additional_special_tokens=SPECIALS[3:], chat_template=CHAT)


def write_checkpoint(directory: Path) -> Path:
    """A tiny bf16 Gemma 4 decision checkpoint with a vision tower, in two shards (widths multiples of 16)."""
    torch.manual_seed(0)
    text = Gemma4TextConfig(vocab_size=len(VOCAB), hidden_size=64, intermediate_size=96, num_hidden_layers=len(TYPES),
                            num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32,
                            num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=96, layer_types=TYPES,
                            hidden_size_per_layer_input=0, final_logit_softcapping=4.0)
    tower = Gemma4VisionConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
                               num_key_value_heads=2, head_dim=16, patch_size=16, pooling_kernel_size=3,
                               position_embedding_size=64)
    config = Gemma4Config(text_config=text.to_dict(), vision_config=tower.to_dict(), audio_config=None,
                          boi_token_id=VOCAB["<boi>"], image_token_id=VOCAB["<image>"], eoi_token_id=VOCAB["<eoi>"])
    model = Gemma4Model(config).to(torch.bfloat16)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(0.05 * torch.randn_like(param))
        for layer in model.language_model.layers:
            layer.layer_scalar.fill_(0.9)
    directory.mkdir(parents=True)
    tok = tokenizer()
    tok.save_pretrained(str(directory))
    model.config.save_pretrained(str(directory))
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    keys = sorted(state)
    weight_map = {}
    for index, chunk in enumerate((keys[0::2], keys[1::2]), start=1):
        name = f"model-{index:05d}-of-00002.safetensors"
        save_file({k: state[k] for k in chunk}, str(directory / name), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(chunk, name))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    token_ids = tuple(tok.encode(c, add_special_tokens=False)[0] for c in CODES)
    save_file({checkpoints.READOUT_KEY: 0.05 * torch.randn(len(CODES), 64)}, str(directory / checkpoints.READOUT_FILE))
    DecisionConfig(template=BlockTemplate.id, codes=CODES, token_ids=token_ids, attention="bidirectional",
                   base_model="tiny", marker="<mask>").save(directory)
    (directory / "NOTICE").write_text("Upstream notice.\n")
    return directory


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return write_checkpoint(tmp_path_factory.mktemp("tiny") / "bf16")


@pytest.fixture(scope="module")
def calibration(tmp_path_factory):
    path = tmp_path_factory.mktemp("calibration") / "requests.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in REQUESTS))
    return path


@pytest.fixture(scope="module")
def nvfp4_copy(source, calibration, tmp_path_factory):
    target = tmp_path_factory.mktemp("nvfp4") / "tiny-nvfp4"
    summary = quantize.quantize(source, target, prequantized.NVFP4, calibration, device="cpu")
    assert summary["calibration"]["requests"] == len(REQUESTS)
    return target


@pytest.fixture(scope="module")
def statistics(source, calibration, tmp_path_factory):
    path = tmp_path_factory.mktemp("statistics") / "statistics.pt"
    quantize.calibrate(source, calibration, torch.device("cpu")).save(path)
    return path


def tensors(directory: Path) -> dict[str, torch.Tensor]:
    out = {}
    for path in prequantized.weight_files(directory):
        with safe_open(str(path), "pt") as shard:
            out.update({name: shard.get_tensor(name) for name in shard.keys()})  # noqa: SIM118
    return out


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit for bit, whatever the dtype."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


# ---------------------------------------------------------------- NVFP4 values


def test_e2m1_codes_round_to_nearest_even_and_saturate():
    q = torch.tensor([0.0, 0.25, 0.26, 0.75, 1.25, 1.26, 1.75, 2.5, 2.6, 3.5, 5.0, 5.1, 6.0, 9.0, -0.25, -1.0, -7.0])
    want = [0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 7, 8, 10, 15]  # code 8 is -0
    assert nvfp4._codes(q).tolist() == want


def test_codes_pack_two_per_byte_first_in_the_low_half():
    x = torch.tensor([[0.5, 6.0] + [0.0] * 14])  # one group, maximum 6: scale 448 * 6 / 6 * 6 / 6 -> codes 1 and 7
    packed, scales = nvfp4._quantize(x, nvfp4.global_scale(torch.tensor(6.0)))
    assert packed.shape == (1, 8) and scales.shape == (1, 1) and packed[0, 0].item() == 0x71
    assert nvfp4.dequantize(packed, scales, nvfp4.global_scale(torch.tensor(6.0)))[0, :2].tolist() == [0.5, 6.0]


def test_group_scales_follow_compressed_tensors():
    torch.manual_seed(0)
    x = torch.randn(3, 64) * torch.tensor([1.0, 10.0, 0.01])[:, None]
    scale = nvfp4.global_scale(x.abs().amax())
    assert torch.allclose(scale, torch.tensor([448 * 6 / x.abs().amax()]))
    _, scales = nvfp4._quantize(x, scale)
    want = (x.reshape(3, 4, 16).abs().amax(-1) * scale / 6).to(torch.float8_e4m3fn)
    assert torch.equal(scales.view(torch.uint8), want.view(torch.uint8))


def test_dequantized_groups_stay_within_a_code_step():
    torch.manual_seed(0)
    x = torch.randn(8, 128)
    scale = nvfp4.global_scale(x.abs().amax())
    packed, scales = nvfp4._quantize(x, scale)
    back = nvfp4.dequantize(packed, scales, scale)
    step = scales.float().repeat_interleave(16, dim=1) / scale  # the group's unit: codes are at most 2 units apart
    assert ((back - x).abs() <= step * 1.0 + 1e-6).all()
    assert ((back - x).norm() / x.norm()) < 0.12
    zeros = torch.zeros(2, 32)
    packed, scales = nvfp4._quantize(zeros, scale)
    assert not packed.any() and not nvfp4.dequantize(packed, scales, scale).any()


def test_swizzle_is_the_128_by_4_tiling():
    rows, cols = 130, 6
    scales = torch.arange(rows * cols, dtype=torch.int32).reshape(rows, cols)
    flat = nvfp4.swizzle((scales % 251).to(torch.uint8).view(torch.float8_e4m3fn)).view(torch.uint8)
    assert flat.numel() == 256 * 8
    for r, c in ((0, 0), (1, 0), (31, 3), (32, 0), (127, 5), (128, 1), (129, 5)):
        tile = (r // 128) * 2 + c // 4
        offset = tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4
        assert flat[offset].item() == scales[r, c].item() % 251


def test_emulated_linear_matches_the_dequantized_product():
    torch.manual_seed(0)
    w, x = torch.randn(32, 64) * 0.1, torch.randn(1, 5, 64)
    w_scale, x_scale = nvfp4.global_scale(w.abs().amax()), nvfp4.global_scale(x.abs().amax())
    linear = nvfp4.Nvfp4Linear(*nvfp4._quantize(w, w_scale), w_scale, x_scale, fp4_gemm=False)
    got = linear(x.to(torch.bfloat16)).float()
    xq = nvfp4.dequantize(*nvfp4.quantize(x.to(torch.bfloat16), x_scale), x_scale)
    want = xq @ nvfp4.dequantize(linear.weight, linear.weight_scales, w_scale).t()
    assert got.shape == (1, 5, 32) and ((got[0] - want).norm() / want.norm()) < 1e-2


# ---------------------------------------------------------------- configs


@pytest.mark.parametrize("scheme", prequantized.SCHEMES)
def test_scheme_reads_the_config_it_writes(tmp_path, scheme):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4",
                                                      "quantization_config": prequantized.config_of(scheme)}))
    assert prequantized.scheme(tmp_path) == scheme


@pytest.mark.parametrize("change", [
    {"quant_method": "gptq"},
    {"format": "pack-quantized"},
    {"kv_cache_scheme": {"num_bits": 8}},
])
def test_scheme_refuses_other_configs(tmp_path, change):
    config = {**prequantized.config_of(prequantized.NVFP4), **change}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4", "quantization_config": config}))
    with pytest.raises(ValueError, match="quantization_config"):
        prequantized.scheme(tmp_path)


def test_scheme_refuses_other_arguments(tmp_path):
    config = prequantized.config_of(prequantized.NVFP4)
    config["config_groups"]["group_0"]["input_activations"]["dynamic"] = True  # W4A4 with dynamic per-tensor scales
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4", "quantization_config": config}))
    with pytest.raises(ValueError, match="input_activations"):
        prequantized.scheme(tmp_path)


def test_an_unquantized_checkpoint_has_no_scheme(source):
    assert prequantized.scheme(source) is None and prequantized.checkpoint_scheme(source) is None


# ---------------------------------------------------------------- written checkpoints


def test_nvfp4_copy_keeps_every_other_tensor(source, nvfp4_copy):
    assert prequantized.scheme(nvfp4_copy) == prequantized.NVFP4
    before, after = tensors(source), tensors(nvfp4_copy)
    projections = {name for name in before if quantize.projection(name)}
    assert len(projections) == 5 * 6 + 3  # three sliding layers have their own value projection
    for name, tensor in before.items():
        if name in projections:
            module = name.removesuffix(".weight")
            assert name not in after and all(f"{module}.{s}" in after for s in prequantized.TENSORS["nvfp4"])
            out, width = tensor.shape
            assert after[f"{module}.weight_packed"].shape == (out, width // 2)
            assert after[f"{module}.weight_scale"].shape == (out, width // 16)
            assert after[f"{module}.weight_scale"].dtype == torch.float8_e4m3fn
        else:
            assert torch.equal(after[name].view(torch.uint8), tensor.view(torch.uint8)), name
    layer = "language_model.layers.0"
    for group in (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("mlp.gate_proj", "mlp.up_proj")):
        for suffix in ("weight_global_scale", "input_global_scale"):
            first = after[f"{layer}.{group[0]}.{suffix}"]
            assert all(torch.equal(after[f"{layer}.{g}.{suffix}"], first) for g in group[1:])
    for name in ("readout.safetensors", "tokenizer.json", "decision_config.json"):
        assert (nvfp4_copy / name).exists()
    assert "Modification notice" in (nvfp4_copy / "NOTICE").read_text()


def test_nvfp4_copy_loads_without_bf16_projections(source, nvfp4_copy):
    ckpt = checkpoints.load(nvfp4_copy, "cpu")
    assert ckpt.quantization == prequantized.NVFP4
    linears = [m for m in ckpt.backbone.language_model.modules() if isinstance(m, torch.nn.Linear)]
    assert not linears and prequantized.kernels(ckpt.backbone) == ["fp4-emulated"]
    plain = checkpoints.load(source, "cpu")
    quantized_tensors = {n for n, _ in ckpt.backbone.named_parameters()}
    for name, param in plain.backbone.named_parameters():
        if quantize.projection(name) is None:
            assert name in quantized_tensors
            assert torch.equal(ckpt.backbone.get_parameter(name), param), name
    for name, buffer in plain.backbone.named_buffers():
        assert torch.equal(ckpt.backbone.get_buffer(name), buffer), name
    decider = Decider(ckpt)
    assert decider.quantization == prequantized.NVFP4
    assert decider.model.norm_input is nvfp4.norm and decider.model.mlp is nvfp4.mlp
    requests = [r.get("request", r) for r in REQUESTS]
    fused = decider.question_logits(requests)

    def mlp(module, x):  # the compiled gelu_mul's math (float32, one rounding), eagerly
        gate, up = module.gate_proj(x), module.up_proj(x)
        return module.down_proj(gemma_fused._gelu_mul(gate.float(), up.float()).to(gate.dtype))

    # Each projection quantizing its own input reads the same values: the hooks only share the quantization.
    decider.model.norm_input, decider.model.mlp = gemma_fused.norm, mlp
    alone = decider.question_logits(requests)
    for got, want in zip(fused, alone, strict=True):
        for key in want:
            assert torch.isfinite(got[key]).all() and torch.equal(got[key], want[key]), key
    assert decider.decide(requests[0])["answers"].keys() == requests[0]["questions"].keys()


def test_projections_with_their_own_input_scales_quantize_their_input_themselves(nvfp4_copy):
    ckpt = checkpoints.load(nvfp4_copy, "cpu")
    k_proj = ckpt.backbone.language_model.layers[0].self_attn.k_proj
    k_proj.input_scale = k_proj.input_scale * 2  # unlike q's and v's: no shared quantization for their norm
    k_proj.input_factor = 1.0 / k_proj.input_scale
    decider = Decider(ckpt)
    layer = decider.model.layers[0]
    assert not hasattr(layer.input_layernorm, nvfp4.INPUT_SCALE)
    assert hasattr(layer.pre_feedforward_layernorm, nvfp4.INPUT_SCALE)
    logits = decider.question_logits([REQUESTS[0]])[0]
    assert all(torch.isfinite(row).all() for row in logits.values())


def test_names_saved_from_the_generation_model_load_too(nvfp4_copy, tmp_path):
    import shutil

    copy = tmp_path / "prefixed"
    shutil.copytree(nvfp4_copy, copy)
    index = json.loads((copy / prequantized.WEIGHTS_INDEX).read_text())
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(str(copy / shard), "pt") as f:
            tensors = {prequantized.GENERATION_PREFIX + k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        save_file(tensors, str(copy / shard))
    index["weight_map"] = {prequantized.GENERATION_PREFIX + k: v for k, v in index["weight_map"].items()}
    (copy / prequantized.WEIGHTS_INDEX).write_text(json.dumps(index))
    want = checkpoints.load(nvfp4_copy, "cpu").backbone.state_dict()
    got = checkpoints.load(copy, "cpu").backbone.state_dict()
    assert want.keys() == got.keys() and all(torch.equal(want[k], got[k]) for k in want)


def test_a_copy_missing_a_tensor_is_refused(nvfp4_copy, tmp_path):
    import shutil

    copy = tmp_path / "missing"
    shutil.copytree(nvfp4_copy, copy)
    index = json.loads((copy / prequantized.WEIGHTS_INDEX).read_text())
    name = "language_model.layers.1.layer_scalar"  # a persistent buffer: no parameter check would see it
    shard = copy / index["weight_map"][name]
    with safe_open(str(shard), "pt") as f:
        kept = {k: f.get_tensor(k) for k in f.keys() if k != name}  # noqa: SIM118
    save_file(kept, str(shard))
    with pytest.raises(ValueError, match="lacks 1 tensors.*layer_scalar"):
        checkpoints.load(copy, "cpu")


def test_fp8_copy_holds_the_weights_fp8_makes_at_load(source, tmp_path):
    target = quantize.quantize(source, tmp_path / "tiny-fp8", prequantized.FP8, device="cpu")["target"]
    assert prequantized.scheme(target) == prequantized.FP8
    before, after = tensors(source), tensors(Path(target))
    for name, tensor in before.items():
        module = quantize.projection(name)
        if module is None:
            assert torch.equal(after[name].view(torch.uint8), tensor.view(torch.uint8)), name
            continue
        weight, scale = fp8._to_e4m3(tensor)
        assert torch.equal(after[f"{module}.weight"].view(torch.uint8), weight.view(torch.uint8))
        assert torch.equal(after[f"{module}.weight_scale"], scale) and scale.dtype == torch.float32
        stored = fp8.Fp8Linear.stored(after[f"{module}.weight"], after[f"{module}.weight_scale"])
        assert torch.equal(stored.scale, scale.t()) and (stored.out_features, stored.in_features) == tensor.shape
    with pytest.raises(ValueError, match="FP8 tensor cores"):
        checkpoints.load(target, "cpu")


def test_quantize_refuses_what_it_cannot_write(source, nvfp4_copy, calibration, tmp_path):
    with pytest.raises(ValueError, match="already exists"):
        quantize.quantize(source, nvfp4_copy, prequantized.NVFP4, calibration, device="cpu")
    with pytest.raises(ValueError, match="calibration"):
        quantize.quantize(source, tmp_path / "x", prequantized.NVFP4, device="cpu")
    with pytest.raises(ValueError, match="already quantized"):
        quantize.quantize(nvfp4_copy, tmp_path / "y", prequantized.FP8, device="cpu")
    (tmp_path / "z.partial").mkdir()
    with pytest.raises(ValueError, match="unfinished"):
        quantize.quantize(source, tmp_path / "z", prequantized.FP8, device="cpu")


# ---------------------------------------------------------------- NVFP4 options


def test_statistics_give_the_calibrated_copy_again(source, nvfp4_copy, statistics, tmp_path):
    summary = quantize.quantize(source, tmp_path / "again", prequantized.NVFP4, statistics=statistics, device="cpu")
    assert summary["calibration"]["requests"] == len(REQUESTS)
    want, got = tensors(nvfp4_copy), tensors(tmp_path / "again")
    assert want.keys() == got.keys() and all(same(got[name], want[name]) for name in want)


def test_least_squares_group_scales_never_raise_a_groups_error():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * torch.linspace(0.1, 3, 256)
    w[::7, ::13] *= 20  # outliers
    scale = nvfp4.global_scale(w.abs().amax())

    def errors(packed, scales):
        return (nvfp4.dequantize(packed, scales, scale) - w).square().reshape(64, 16, 16).sum(-1)

    plain, searched = errors(*nvfp4._quantize(w, scale)), errors(*quantize.quantize_mse(w, scale))
    assert (searched <= plain * (1 + 1e-6)).all() and searched.sum() < 0.97 * plain.sum()


def test_clipping_reads_the_percentile_of_the_group_maxima():
    peaks = torch.cat([torch.full((990,), 1.0), torch.full((10,), 1000.0)])
    histogram = torch.bincount(quantize._bins(peaks), minlength=quantize.BINS)
    step = 2 ** (1 / quantize.BINS_PER_OCTAVE)  # a bin's width
    assert 1.0 < quantize.clipped_peak(histogram, 99.0) <= step
    assert 1000.0 < quantize.clipped_peak(histogram, 100.0) <= 1000.0 * step


def test_smoothing_leaves_the_bf16_function(source, statistics):
    state = tensors(source)
    modules = {m for m in map(quantize.projection, state) if m is not None}
    factors = quantize.smoothing(prequantized.weight_files(source), quantize.Statistics.load(statistics), 0.5,
                                 torch.device("cpu"), modules)
    layer = "language_model.layers.0"
    assert {f"{layer}.input_layernorm", f"{layer}.pre_feedforward_layernorm", f"{layer}.mlp_down"} <= factors.keys()
    o_proj = state[f"{layer}.self_attn.o_proj.weight"]
    assert quantize.smooth(f"{layer}.self_attn.o_proj.weight", o_proj, factors) is o_proj
    torch.manual_seed(0)
    x = torch.randn(7, 64)
    normed = x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()

    def outputs(smoothed):
        def t(name):
            name = f"{layer}.{name}.weight"
            return (quantize.smooth(name, state[name], factors) if smoothed else state[name]).float()

        query = normed * t("input_layernorm") @ t("self_attn.q_proj").t()
        h = normed * t("pre_feedforward_layernorm")
        gate, up = h @ t("mlp.gate_proj").t(), h @ t("mlp.up_proj").t()
        return query, (torch.nn.functional.gelu(gate, approximate="tanh") * up) @ t("mlp.down_proj").t()

    for got, want in zip(outputs(True), outputs(False), strict=True):
        assert torch.allclose(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("options", [{"weight_scales": quantize.MSE, "smoothing_alpha": 0.5}, {"clip": 99.0}])
def test_copies_with_options_load_and_answer(source, statistics, tmp_path, options):
    summary = quantize.quantize(source, tmp_path / "copy", prequantized.NVFP4, statistics=statistics, device="cpu",
                                **options)
    assert summary["options"] == {"weight_scales": quantize.ABSMAX, "clip": None, "smoothing_alpha": None,
                                  "fp8_units": [], **options}
    before, after = tensors(source), tensors(tmp_path / "copy")
    changed = {n for n, t in before.items() if quantize.projection(n) is None and not same(after[n], t)}
    smoothed = {f"language_model.layers.{i}.{norm}.weight" for i in range(len(TYPES))
                for norm in ("input_layernorm", "pre_feedforward_layernorm")}
    assert changed == (smoothed if "smoothing_alpha" in options else set())
    notice = (tmp_path / "copy" / "NOTICE").read_text()
    assert ("With SmoothQuant (alpha 0.5)" in notice) == ("smoothing_alpha" in options)
    logits = Decider(checkpoints.load(tmp_path / "copy", "cpu")).question_logits([REQUESTS[0]])[0]
    assert all(torch.isfinite(row).all() for row in logits.values())


def test_quantize_refuses_options_it_cannot_apply(source, statistics, tmp_path):
    with pytest.raises(ValueError, match="without smoothing"):
        quantize.quantize(source, tmp_path / "a", prequantized.NVFP4, statistics=statistics, clip=99.0,
                          smoothing_alpha=0.5, device="cpu")
    with pytest.raises(ValueError, match="NVFP4 options"):
        quantize.quantize(source, tmp_path / "b", prequantized.FP8, weight_scales=quantize.MSE, device="cpu")
    with pytest.raises(ValueError, match="no such units"):
        quantize.quantize(source, tmp_path / "c", prequantized.NVFP4, statistics=statistics, fp8_units=["9.attn"],
                          device="cpu")


# ---------------------------------------------------------------- mixed copies


def test_a_mixed_config_names_each_unit_in_one_group(tmp_path):
    fp8_modules = ["language_model.layers.1.self_attn.q_proj", "language_model.layers.1.self_attn.o_proj"]
    nvfp4_modules = ["language_model.layers.12.self_attn.q_proj", "language_model.layers.1.mlp.up_proj"]
    config = prequantized.config_of(prequantized.MIXED, fp8_modules, nvfp4_modules)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4", "quantization_config": config}))
    assert prequantized.scheme(tmp_path) == prequantized.MIXED
    of = prequantized.module_schemes(tmp_path, prequantized.MIXED)
    assert {of(m) for m in fp8_modules} == {prequantized.FP8} and {of(m) for m in nvfp4_modules} == {prequantized.NVFP4}
    assert of("language_model.layers.1.self_attn.k_proj") == prequantized.FP8  # the rest of the unit
    assert of("language_model.layers.12.self_attn.v_proj") == prequantized.NVFP4
    with pytest.raises(ValueError, match="in 0 config groups"):
        of("language_model.layers.2.mlp.up_proj")
    groups = config["config_groups"]
    groups["group_1"] = {**groups["group_1"], "format": groups["group_0"]["format"]}  # two FP8 groups
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4", "quantization_config": config}))
    with pytest.raises(ValueError, match="mixed-precision"):
        prequantized.scheme(tmp_path)


def test_a_mixed_copy_keeps_its_fp8_units(source, nvfp4_copy, statistics, tmp_path):
    units = {"0.attn", "2.mlp"}
    summary = quantize.quantize(source, tmp_path / "mixed", prequantized.NVFP4, statistics=statistics, device="cpu",
                                fp8_units=sorted(units))
    assert summary["written"] == prequantized.MIXED and summary["fp8_projections"] == 4 + 3
    assert prequantized.scheme(tmp_path / "mixed") == prequantized.MIXED
    of = prequantized.module_schemes(tmp_path / "mixed", prequantized.MIXED)
    before, after, nvfp4_only = tensors(source), tensors(tmp_path / "mixed"), tensors(nvfp4_copy)
    for name, tensor in before.items():
        module = quantize.projection(name)
        if module is None:
            assert same(after[name], tensor), name
        elif quantize.unit(module) in units:
            weight, scale = fp8._to_e4m3(tensor)
            assert of(module) == prequantized.FP8
            assert same(after[f"{module}.weight"], weight) and same(after[f"{module}.weight_scale"], scale)
        else:
            assert of(module) == prequantized.NVFP4
            assert all(same(after[f"{module}.{s}"], nvfp4_only[f"{module}.{s}"]) for s in prequantized.TENSORS["nvfp4"])
    with pytest.raises(ValueError, match="FP8 tensor cores"):
        checkpoints.load(tmp_path / "mixed", "cpu")


def test_mixed_hooks_answer_as_each_schemes_hooks(source, nvfp4_copy):
    requests = [r.get("request", r) for r in REQUESTS]
    quantized = Decider(checkpoints.load(nvfp4_copy, "cpu"))
    want = quantized.question_logits(requests)
    mixed.attach(quantized.model)
    assert quantized.model.norm_input is mixed.norm and quantized.model.mlp is mixed.mlp
    for got_rows, want_rows in zip(quantized.question_logits(requests), want, strict=True):
        assert all(torch.equal(got_rows[k], want_rows[k]) for k in want_rows)
    plain = Decider(checkpoints.load(source, "cpu"))
    want = plain.question_logits(requests)
    mixed.attach(plain.model)
    for got_rows, want_rows in zip(plain.question_logits(requests), want, strict=True):
        assert all(torch.equal(got_rows[k], want_rows[k]) for k in want_rows)
    # One NVFP4 unit in the bf16 model: only the norm feeding it quantizes.
    plain.model.layers[0].self_attn = quantized.model.layers[0].self_attn
    mixed.attach(plain.model)
    norms = [(layer.input_layernorm, layer.pre_feedforward_layernorm) for layer in plain.model.layers]
    assert [hasattr(n, nvfp4.INPUT_SCALE) for pair in norms for n in pair] == [True] + [False] * (2 * len(TYPES) - 1)
    assert not any(getattr(n, mixed.FP8_FEED) for pair in norms for n in pair)
    logits = plain.question_logits(requests)
    assert all(torch.isfinite(row).all() for rows in logits for row in rows.values())


# ---------------------------------------------------------------- serving paths


def test_paths_refuse_fp8_and_mlx_for_a_prequantized_checkpoint(nvfp4_copy):
    assert paths.require(nvfp4_copy) == paths.GEMMA_PATHS
    with pytest.raises(ValueError, match="already nvfp4"):
        paths.require(nvfp4_copy, fp8=True)
    with pytest.raises(ValueError, match="bf16 checkpoints"):
        paths.require(nvfp4_copy, backend=paths.BACKEND_MLX)


def test_the_mlx_backend_refuses_a_prequantized_checkpoint(nvfp4_copy):
    pytest.importorskip("mlx.core")
    with pytest.raises(ValueError, match="bf16 checkpoints"):
        Decider.from_pretrained(nvfp4_copy, backend="mlx")


@pytest.mark.parametrize(("fp8_flag", "captured", "quantization", "name"), [
    (False, False, None, "plain"), (True, True, None, "fp8-graphs"), (False, False, "fp8", "fp8"),
    (False, True, "fp8", "fp8-graphs"), (False, False, "nvfp4", "nvfp4"), (False, True, "nvfp4", "nvfp4-graphs"),
    (False, False, "nvfp4-fp8", "nvfp4-fp8"), (False, True, "nvfp4-fp8", "nvfp4-fp8-graphs")])
def test_path_names(fp8_flag, captured, quantization, name):
    assert paths.path_name(fp8_flag, captured, quantization) == name
