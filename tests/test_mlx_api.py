"""Pure-Python tests for the MLX backend API surface, lazy imports, and serve/paths fail-fast rules.

These tests never import ``mlx`` and always run on every platform (including Linux / CUDA environments without MLX).
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from karpo_decision.config import DecisionConfig
from karpo_decision.decider import Decider
from karpo_decision.serve import paths, server


def _checkpoint(directory, model_type: str, template: str = "karpo-blocks-v1") -> str:
    DecisionConfig(template=template, codes=("A",), token_ids=(1,), attention="bidirectional",
                   base_model="base").save(directory)
    (directory / "config.json").write_text(json.dumps({"model_type": model_type}))
    return str(directory)


def test_default_imports_do_not_import_mlx():
    """Importing core decider and serve modules must never eagerly import mlx or backends.mlx."""
    code = (
        "import sys; "
        "import karpo_decision.decider, karpo_decision.serve.paths, karpo_decision.serve.server; "
        "assert 'mlx' not in sys.modules and 'karpo_decision.backends.mlx' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_missing_mlx_raises_clear_import_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    with pytest.raises(ImportError, match=r"karpo-decision\[mlx\]"):
        Decider.from_pretrained(tmp_path, backend="mlx")


def test_invalid_backend_and_quantization_options_are_refused(tmp_path):
    with pytest.raises(ValueError, match="backend must be one of"):
        Decider.from_pretrained(tmp_path, backend="jax")
    with pytest.raises(ValueError, match="only supported for backend='mlx'"):
        Decider.from_pretrained(tmp_path, backend="torch", quantize_bits=4)
    with pytest.raises(ValueError, match="only supported for backend='mlx'"):
        Decider.from_pretrained(tmp_path, backend="torch", group_size=64)
    with pytest.raises(ValueError, match="quantize_bits"):
        Decider.from_pretrained(tmp_path, backend="mlx", quantize_bits=3)
    with pytest.raises(ValueError, match="group_size"):
        Decider.from_pretrained(tmp_path, backend="mlx", group_size=17)


@pytest.mark.parametrize("model_type", ["gemma4", "gemma4_unified"])
def test_serve_paths_accepts_gemma_on_mlx_and_rejects_cuda_opt_in_flags(tmp_path, model_type):
    path = _checkpoint(tmp_path, model_type)
    assert paths.require(path, backend="mlx") == frozenset()
    for flag in ("fp8", "graphs", "triton_attention"):
        with pytest.raises(ValueError, match=f"{flag} is not supported for backend='mlx'"):
            paths.require(path, backend="mlx", **{flag: True})


def test_serve_paths_rejects_qwen_and_unknown_backend(tmp_path):
    qwen_path = _checkpoint(tmp_path, "qwen3_5", template="karpo-joint-preview-v1")
    with pytest.raises(ValueError, match="backend='mlx' is not supported for qwen3_5 checkpoints"):
        paths.require(qwen_path, backend="mlx")
    with pytest.raises(ValueError, match="backend must be one of"):
        paths.require(qwen_path, backend="unknown")


@pytest.mark.parametrize("flag", ["fp8", "graphs", "triton_attention"])
def test_server_load_decider_rejects_cuda_flags_on_mlx_before_loading(tmp_path, monkeypatch, flag):
    path = _checkpoint(tmp_path, "gemma4")
    monkeypatch.setattr(server.Decider, "from_pretrained", classmethod(lambda *_, **__: pytest.fail("loaded")))
    with pytest.raises(ValueError, match=f"{flag} is not supported for backend='mlx'"):
        server.load_decider(path, None, backend="mlx", **{flag: True})


def test_server_cli_arguments_and_load_decider_forward_mlx_options(tmp_path, monkeypatch):
    args = server.arguments(["--checkpoint", "c", "--backend", "mlx", "--quantize-bits", "4", "--group-size", "64"])
    assert args.backend == "mlx" and args.quantize_bits == 4 and args.group_size == 64

    path = _checkpoint(tmp_path, "gemma4_unified")
    captured = []
    monkeypatch.setattr(
        server.Decider,
        "from_pretrained",
        classmethod(lambda cls, directory, device="cuda", **kw: captured.append((directory, device, kw)) or "mlx-dec"),
    )
    decider, warmup = server.load_decider(path, None, max_length=8192, backend="mlx", quantize_bits=4, group_size=64)
    assert decider == "mlx-dec"
    assert warmup is server.graphs.WARMUP_REQUEST
    assert captured == [(path, "mlx", {"max_length": 8192, "backend": "mlx", "quantize_bits": 4, "group_size": 64})]

    with pytest.raises(ValueError, match="backend='mlx'"):
        server.load_decider(path, "cuda:0", backend="torch", quantize_bits=4)
