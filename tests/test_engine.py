"""The Decision Index engine's path: plain by default, nothing answered at load; FP8 projections with ``fp8=true``,
then the graphs' warmup request answered; CUDA graphs with ``graphs=true`` where they apply; a non-boolean ``fp8``,
``graphs`` or ``triton_attention`` is refused before loading. No GPU and no weights: the loader, the quantization and
the capture are replaced. ``triton_attention`` enables the Triton global attention, for the decider's ``max_length``,
after the quantization and before the warmup. A Qwen3.5 checkpoint quantizes and captures with its own modules (no
warm-up decide first)."""

import sys
import types

import pytest

pytest.importorskip("decision_index")
from karpo_decision.assets import AssetError  # noqa: E402
from karpo_decision.encoding import ImageError, PlacementError, TextOnlyError  # noqa: E402
from karpo_decision.serve import engine, paths  # noqa: E402

GEMMA, QWEN = "gemma4", "qwen3_5"


@pytest.fixture(autouse=True)
def gemma_backbone(monkeypatch):
    monkeypatch.setattr(engine, "backbone_type", lambda checkpoint: GEMMA)


def decider():
    return types.SimpleNamespace(config=types.SimpleNamespace(template="karpo-blocks-v1", attention="bidirectional"),
                                 max_length=32768, model="packed", quantization=None,
                                 encoder=types.SimpleNamespace(processor=types.SimpleNamespace(vision=None)))


@pytest.mark.parametrize(
    ("options", "applies", "path", "called", "kernels"),
    [({"fp8": False}, True, "plain", [], []),
     ({"graphs": True}, True, "graphs", ["fast"], []),
     ({"graphs": True}, False, "plain", ["fast"], []),
     ({"fp8": True}, True, "fp8", ["quantize", "decide"], []),
     ({"fp8": True, "graphs": True}, True, "fp8-graphs", ["quantize", "decide", "fast"], []),
     ({"fp8": True, "graphs": True}, False, "fp8", ["quantize", "decide", "fast"], []),
     ({"triton_attention": True}, True, "plain", ["attention"], ["triton-attention"]),
     ({"fp8": True, "triton_attention": True}, True, "fp8", ["quantize", "attention", "decide"], ["triton-attention"]),
     ({"graphs": True, "triton_attention": True}, True, "graphs", ["attention", "fast"], ["triton-attention"]),
     ({"fp8": True, "graphs": True, "triton_attention": True}, True, "fp8-graphs",
      ["quantize", "attention", "decide", "fast"], ["triton-attention"])],
    ids=["bf16", "graphs", "graphs-not-applicable", "fp8", "fp8-graphs", "fp8-graphs-not-applicable",
         "bf16-triton-attention", "fp8-triton-attention", "graphs-triton-attention", "fp8-graphs-triton-attention"])
def test_engine_path(monkeypatch, options, applies, path, called, kernels):
    monkeypatch.setattr(engine, "require", lambda checkpoint, **_: frozenset({"fp8", "graphs", "triton_attention"}))
    calls, loaded = [], decider()
    loaded.decide = lambda request: calls.append(("decide", request))
    monkeypatch.setattr(engine.Decider, "from_pretrained", classmethod(lambda cls, directory, **_: loaded))
    monkeypatch.setattr(engine, "quantize", lambda model: calls.append(("quantize", model)))
    monkeypatch.setattr(engine, "enable_attention",
                        lambda model, max_length: calls.append(("attention", (model, max_length))))
    monkeypatch.setattr(engine.graphs, "fast", lambda d: calls.append(("fast", d)) or applies)
    monkeypatch.setattr(engine.torch.cuda, "get_device_name", lambda *_: "test-gpu")
    e = engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu", **options)
    received = {"quantize": loaded.model, "attention": (loaded.model, loaded.max_length),
                "decide": engine.graphs.WARMUP_REQUEST, "fast": loaded}
    assert e.path == path and e.provenance["path"] == path and calls == [(name, received[name]) for name in called]
    assert e.kernels == kernels and e.provenance["kernels"] == kernels and e.runtime()["kernels"] == kernels


def test_engine_refuses_a_non_boolean_fp8(monkeypatch):
    monkeypatch.setattr(engine.Decider, "from_pretrained",
                        classmethod(lambda cls, directory, **_: pytest.fail("loaded")))
    with pytest.raises(ValueError, match="fp8"):
        engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu", fp8="False")


def test_engine_refuses_a_non_boolean_triton_attention(monkeypatch):
    monkeypatch.setattr(engine.Decider, "from_pretrained",
                        classmethod(lambda cls, directory, **_: pytest.fail("loaded")))
    with pytest.raises(ValueError, match="triton_attention"):
        engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu", triton_attention="true")


def test_engine_refuses_a_path_the_backbone_does_not_run(monkeypatch):
    def refuse(checkpoint, **_):
        raise ValueError("fp8 is not supported for qwen3_5 checkpoints")

    monkeypatch.setattr(engine, "require", refuse)
    monkeypatch.setattr(engine.Decider, "from_pretrained",
                        classmethod(lambda cls, directory, **_: pytest.fail("loaded")))
    with pytest.raises(ValueError, match="not supported"):
        engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu", fp8=True)


def test_engine_asks_require_for_every_opt_in_path(monkeypatch):
    asked = []

    def refuse(checkpoint, **options):
        asked.append(options)
        raise ValueError("graphs is not supported for llama checkpoints")

    monkeypatch.setattr(engine, "require", refuse)
    monkeypatch.setattr(engine.Decider, "from_pretrained",
                        classmethod(lambda cls, directory, **_: pytest.fail("loaded")))
    with pytest.raises(ValueError, match="graphs is not supported"):
        engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu", fp8=True, graphs=True)
    assert asked == [{"fp8": True, "triton_attention": False, "graphs": True, "device": "cpu"}]


def vision_decider(tokens=63, unified=False):
    loaded = decider()
    loaded.encoder = types.SimpleNamespace(processor=types.SimpleNamespace(
        vision=types.SimpleNamespace(summary=lambda images: ([1_000_000], tokens), unified=unified)))
    loaded.plans = []

    def plan(request):
        loaded.plans.append(request)
        if request.get("images") == ["broken"]:
            raise OSError("cannot identify image file")
        return [types.SimpleNamespace(images=("planned",) if request.get("images") else None)]

    loaded.plan = plan
    loaded.decide = lambda readings, plans: [{"answers": {"q": {"choice": "a"}}, "usage": {"input_tokens": 1}}
                                             for _ in readings]
    return loaded


@pytest.mark.parametrize(("unified", "reader"), [(False, "vision tower"), (True, "image embedder")])
def test_engine_names_what_reads_the_images(monkeypatch, unified, reader):
    """The 31B reads images with its vision tower, the 12B (``unified``) with its image embedder."""
    loaded = vision_decider(unified=unified)
    monkeypatch.setattr(engine, "require", lambda checkpoint, **_: frozenset())
    monkeypatch.setattr(engine.Decider, "from_pretrained", classmethod(lambda cls, directory, **_: loaded))
    e = engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu")
    assert f"the backbone's {reader};" in e.provenance["images"]


def test_engine_reads_the_kits_images_and_reports_them(monkeypatch):
    loaded = vision_decider()
    monkeypatch.setattr(engine, "require", lambda checkpoint, **_: frozenset())
    monkeypatch.setattr(engine.Decider, "from_pretrained", classmethod(lambda cls, directory, **_: loaded))
    images_module = types.SimpleNamespace(MAX_PIXELS=1_638_400, pil=lambda ref, root, cap: f"{root}/{ref}@{cap}")
    monkeypatch.setitem(sys.modules, "decision_index.vision.images", images_module)
    monkeypatch.setitem(sys.modules, "decision_index.vision", types.SimpleNamespace(images=images_module))
    e = engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu", image_root="suite")
    response, meta = e({}, {"q": {"type": "noul", "instructions": "Blank?"}}, images=["img/0.jpg"])
    assert loaded.plans[0]["images"] == ["suite/img/0.jpg@1638400"]
    assert meta == {"image_pixels": [1_000_000], "image_tokens": 63}
    _, text_meta = e({}, {"q": {"type": "noul", "instructions": "Blank?"}})
    assert text_meta is None


def test_engine_answers_unsupported_for_an_image_it_cannot_read(monkeypatch):
    loaded = vision_decider()
    monkeypatch.setattr(engine, "require", lambda checkpoint, **_: frozenset())
    monkeypatch.setattr(engine.Decider, "from_pretrained", classmethod(lambda cls, directory, **_: loaded))
    images_module = types.SimpleNamespace(MAX_PIXELS=1_638_400, pil=lambda ref, root, cap: ref)
    monkeypatch.setitem(sys.modules, "decision_index.vision.images", images_module)
    monkeypatch.setitem(sys.modules, "decision_index.vision", types.SimpleNamespace(images=images_module))
    e = engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu")
    with pytest.raises(engine.Unsupported):
        e({}, {"q": {"type": "noul", "instructions": "Blank?"}}, images=["broken"])


def test_engine_answers_unsupported_for_an_image_whose_pixels_do_not_decode(monkeypatch):
    loaded = vision_decider()

    def decide(readings, plans):
        raise ImageError("an image does not decode: image file is truncated")

    loaded.decide = decide
    monkeypatch.setattr(engine, "require", lambda checkpoint, **_: frozenset())
    monkeypatch.setattr(engine.Decider, "from_pretrained", classmethod(lambda cls, directory, **_: loaded))
    images_module = types.SimpleNamespace(MAX_PIXELS=1_638_400, pil=lambda ref, root, cap: ref)
    monkeypatch.setitem(sys.modules, "decision_index.vision.images", images_module)
    monkeypatch.setitem(sys.modules, "decision_index.vision", types.SimpleNamespace(images=images_module))
    e = engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu")
    with pytest.raises(engine.Unsupported, match="ImageError"):
        e({}, {"q": {"type": "noul", "instructions": "Blank?"}}, images=["img/0.png"])


def test_engine_answers_unsupported_for_images_on_a_checkpoint_without_vision(monkeypatch):
    """A checkpoint that reads text only (``vision`` None): its plan refuses images with ``TextOnlyError``."""
    loaded = decider()

    def plan(request):
        if request.get("images"):
            raise TextOnlyError("this checkpoint reads text only")
        return [types.SimpleNamespace(images=None)]

    loaded.plan = plan
    monkeypatch.setattr(engine, "require", lambda checkpoint, **_: frozenset())
    monkeypatch.setattr(engine.Decider, "from_pretrained", classmethod(lambda cls, directory, **_: loaded))
    images_module = types.SimpleNamespace(MAX_PIXELS=1_638_400, pil=lambda ref, root, cap: ref)
    monkeypatch.setitem(sys.modules, "decision_index.vision.images", images_module)
    monkeypatch.setitem(sys.modules, "decision_index.vision", types.SimpleNamespace(images=images_module))
    e = engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu")
    with pytest.raises(engine.Unsupported, match="TextOnlyError"):
        e({}, {"q": {"type": "noul", "instructions": "Blank?"}}, images=["img/0.jpg"])


@pytest.mark.parametrize(("options", "path", "called"),
                         [({"graphs": True}, "graphs", ["fast"]),
                          ({"fp8": True}, "fp8", ["quantize"]),
                          ({"fp8": True, "graphs": True}, "fp8-graphs", ["quantize", "fast"]),
                          ({}, "plain", [])],
                         ids=["graphs", "fp8", "fp8-graphs", "bf16"])
def test_qwen_engine_path(monkeypatch, options, path, called):
    opt_in = frozenset({paths.FP8, paths.GRAPHS})
    monkeypatch.setattr(engine, "require", lambda checkpoint, **_: opt_in)
    monkeypatch.setattr(engine, "backbone_type", lambda checkpoint: QWEN)
    calls, loaded = [], decider()
    loaded.decide = lambda request: pytest.fail("warm-up decide")
    monkeypatch.setattr(engine.Decider, "from_pretrained", classmethod(lambda cls, directory, **_: loaded))
    monkeypatch.setattr(engine.qwen_fp8, "quantize", lambda model: calls.append(("quantize", model)))
    monkeypatch.setattr(engine.qwen_graphs, "fast", lambda d: calls.append(("fast", d)) or True)
    monkeypatch.setattr(engine, "quantize", lambda model: pytest.fail("Gemma FP8"))
    monkeypatch.setattr(engine.graphs, "fast", lambda d: pytest.fail("Gemma graphs"))
    monkeypatch.setattr(engine.torch.cuda, "get_device_name", lambda *_: "test-gpu")
    e = engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu", **options)
    received = {"quantize": loaded.model, "fast": loaded}
    assert e.path == path and e.provenance["path"] == path and calls == [(name, received[name]) for name in called]


def test_engine_refuses_a_non_boolean_graphs(monkeypatch):
    monkeypatch.setattr(engine.Decider, "from_pretrained",
                        classmethod(lambda cls, directory, **_: pytest.fail("loaded")))
    with pytest.raises(ValueError, match="graphs"):
        engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu", graphs="true")


@pytest.mark.parametrize("error", [AssetError("an image part's URL must be a data:image/... URL"),
                                   PlacementError("this checkpoint reads images at state.viewport_screenshot")])
def test_engine_answers_unsupported_for_images_that_break_a_rule(monkeypatch, error):
    loaded = decider()

    def plan(request):
        raise error

    loaded.plan = plan
    monkeypatch.setattr(engine, "require", lambda checkpoint, **_: frozenset())
    monkeypatch.setattr(engine.Decider, "from_pretrained", classmethod(lambda cls, directory, **_: loaded))
    e = engine.DecisionIndexEngine(checkpoint="ckpt", device="cpu")
    with pytest.raises(engine.Unsupported, match=type(error).__name__):
        e({"page": {"shot": "x"}}, {"q": {"type": "noul", "instructions": "Blank?"}})
