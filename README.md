# karpo-decision

The inference code of Karpo's decision model: a System One request in, typed decisions out, read by a trained
readout from a Gemma 4 or Qwen3.5 backbone. It answers through `karpo_decision.decider.Decider`, serves over HTTP with
`karpo_decision.serve.server` (`POST /v1/systemone`, `GET /healthz`), and runs the
[Decision Index](https://github.com/apolinario/decision-index) kit's suite with
`karpo_decision.serve.engine:DecisionIndexEngine` (the kit installed separately).

Hosted API: [platform.karpo.ai](https://platform.karpo.ai).

karpo-decision-31B has the highest Full score on the
[Decision Index board](https://huggingface.co/spaces/multimodalart/jev-decision-index) (November 12, 2026):

![Decision Index, Full score: karpo-decision-31B first](docs/decision-index-full.png)

Models:

| Model | Backbone | Reads |
|---|---|---|
| [karpo-decision-31B](https://huggingface.co/MachinePulseAI/karpo-decision-31B) | Gemma 4 31B | text, images |
| [karpo-decision-31B-FP8](https://huggingface.co/MachinePulseAI/karpo-decision-31B-FP8) | Gemma 4 31B, FP8 | text, images |
| [karpo-decision-31B-NVFP4](https://huggingface.co/MachinePulseAI/karpo-decision-31B-NVFP4) | Gemma 4 31B, NVFP4 | text, images |
| [karpo-decision-12B](https://huggingface.co/MachinePulseAI/karpo-decision-12B) | Gemma 4 12B | text, images |
| [karpo-decision-9B](https://huggingface.co/MachinePulseAI/karpo-decision-9B) | Qwen3.5 9B | text, images |
| [karpo-decision-4B](https://huggingface.co/MachinePulseAI/karpo-decision-4B) | Qwen3.5 4B | text, images |
| [karpo-decision-2B](https://huggingface.co/MachinePulseAI/karpo-decision-2B) | Qwen3.5 2B | text, images |
| [karpo-decision-0.8B](https://huggingface.co/MachinePulseAI/karpo-decision-0.8B) | Qwen3.5 0.8B | text, images |

![Score vs. size on the Decision Index public suite](docs/score-vs-size.png)

## Install

```bash
pip install karpo-decision
```

Optional extras:

- Qwen3.5 checkpoints on CUDA (linear-attention kernels):

  ```bash
  pip install "karpo-decision[qwen]"
  ```

- Apple Silicon Macs (native MLX backend for Gemma 4 12B and 31B, text and images, BF16 or 8-bit/4-bit quantization):

  ```bash
  pip install "karpo-decision[mlx]"
  ```

- Blackwell GPUs (faster attention kernels for Gemma):

  ```bash
  pip install "karpo-decision[blackwell]"
  ```

With `uv`, replace `pip install` with `uv pip install` (or `uv add karpo-decision`).

To install the latest development version from `main` instead of PyPI:

```bash
pip install "karpo-decision @ git+https://github.com/machinepulse-ai/karpo-decision.git"
```

## Use

```python
from huggingface_hub import snapshot_download
from karpo_decision.decider import Decider

decider = Decider.from_pretrained(snapshot_download("MachinePulseAI/karpo-decision-31B"), device="cuda")
response = decider.decide({
    "state": "Order 1182: the customer asks to return a blender bought 45 days ago. Policy: returns within 30 days.",
    "questions": {
        "eligible": {"type": "noul", "instructions": "Is the return eligible under the policy?"},
        "action": {"type": "choice", "instructions": "What should the agent do?",
                   "criteria": {"refund": "Issue a full refund", "decline": "Politely decline the return",
                                "escalate": "Escalate to a supervisor"}},
    },
})
print(response["answers"])
```

Every checkpoint reads a screenshot at `state.viewport_screenshot` as an `image_url` part with a
`data:image/...` or HTTP(S) URL. The `images` list accepts both URL types, plus PIL images or file paths in Python.
Start the HTTP server with `--allow-remote-images` to use hosted images through the HTTP API.
The Gemma checkpoints also read images placed where the state or a question refers to them (see TypeSafe System One
compatibility). Each Gemma image takes up to 560 tokens of `--max-length` plus a few markers.

```json
{
  "state": {
    "viewport_screenshot": {
      "type": "image_url",
      "image_url": {"url": "https://example.com/images/checkout.png"}
    }
  },
  "questions": {"checkout": {"type": "noul", "instructions": "Is the checkout button visible?"}}
}
```

### Apple Silicon (MLX)

On Apple Silicon, pass `backend="mlx"` to `Decider.from_pretrained` for Gemma 4 checkpoints (`karpo-decision-12B` and
`karpo-decision-31B`, text and images):

```python
# Direct BF16 load, or on-the-fly 8-bit / 4-bit quantization of decoder projections (vision/embeddings/readout stay unquantized)
decider = Decider.from_pretrained(checkpoint_dir, backend="mlx", quantize_bits=4)
```

To pre-quantize a checkpoint offline for faster startup and lower disk usage:

```bash
python -m karpo_decision.backends.mlx.convert path/to/karpo-decision-31B path/to/karpo-decision-31B-mlx-4bit --bits 4
```

Pre-quantized MLX directories are auto-detected by `Decider.from_pretrained(mlx_dir, backend="mlx")`. Serving over HTTP
runs single-process with `python -m karpo_decision.serve.server --checkpoint <dir> --backend mlx [--quantize-bits 4]`.

### Qwen3.5 on CPU and MPS (PyTorch)

The Qwen3.5 checkpoints (`karpo-decision-0.8B` to `karpo-decision-9B`) run on CPU and Apple Silicon (MPS) with
the default PyTorch backend. The base install is enough.

```python
decider = Decider.from_pretrained(checkpoint_dir, device="mps")  # or device="cpu"
```

If your environment also includes `flash-linear-attention` (from the `qwen` extra) or `causal-conv1d`, use
`transformers>=5.25.0`. Earlier versions can send CPU and MPS tensors to GPU kernels. With those versions,
use a separate environment with just the base install.

On CPU and MPS, `Decider` runs the Transformers backbone on a left-padded batch. This reference pass is slower
than the packed CUDA pass. FP8 and pre-quantized checkpoints require CUDA for Qwen3.5.

## Serving

```bash
torchrun --standalone --nproc_per_node 1 -m karpo_decision.serve.server --checkpoint <checkpoint dir> --port 18440
```

It listens on `127.0.0.1` by default and has no authentication or TLS of its own.
`--nproc_per_node N` loads the checkpoint on N GPUs and runs each request on the one with the fewest in flight; the
server keeps its one port.
An image is read from its header when a request is planned and decoded once, when its pack runs; one that does not
decode answers 400 (in a request split into several packs, possibly after the earlier packs ran).
`--fp8` and `--graphs` run on every checkpoint, alone or together; `--triton-attention` on the Gemma checkpoints.
`--fp8` runs the decoder projections in FP8 (answers move by more than bf16 noise); without `--graphs` it is slower
than the plain path on the Qwen3.5 checkpoints. On compute capability 10.x the Gemma projections run as MXFP8 (e4m3
with a power-of-two scale per 32 inputs, quantized inside the norm and gelu kernels), faster there than row scales;
other GPUs keep one scale per row.
`--graphs` replays CUDA graphs captured at startup (2-7 minutes; the layers are compiled first on Qwen3.5). Gemma:
single-question text-only requests up to the Gemma graphs' limit, not with the `blackwell` extra's kernels. Qwen3.5:
any request read as one sequence (several questions or a screenshot included) up to min(`--max-length`, 65,536)
tokens. Other passes run without the graphs.
With Qwen3.5, use `--graphs --graph-buckets 4096` to capture only the 4,096-token bucket at startup. Requests whose
length rounds to that bucket replay it. Other lengths run eagerly and can still use the full `--max-length`.
To capture several buckets, list their sizes separated by spaces. By default `--graphs` captures all supported
buckets up to `--max-length`.
`--triton-attention` runs the global layers' attention in one Triton kernel on sm_120 GPUs, twice as fast; requests of
16k-32k tokens take 1.2-1.4x less time (answers move by bf16 noise).

`--max-length` sets the longest sequence in tokens (default 32,768; with `--triton-attention` the limit depends on the
checkpoint, 131,072 tokens for the 31B); a question that does not fit gets HTTP 422. A longer request is split into
sequences of its questions, each with the whole state and images. `KARPO_MAX_REQUEST_TOKENS` limits the tokens of a
request over all its sequences (unset: 120,000; `0`: no limit), and `KARPO_MAX_REQUEST_IMAGES` the images they read,
each sequence's copies counted (unset: 64; `0`: no limit); a request past either gets HTTP 422 before it waits for a
GPU. A request whose client has closed or reset the connection by the time the request gets a GPU does not run.

With Docker:

```bash
docker build -t karpo-decision .
docker run --gpus all -v <checkpoint dir>:/checkpoint -p 18440:18440 karpo-decision \
    torchrun --standalone --nproc_per_node 1 -m karpo_decision.serve.server --checkpoint /checkpoint --host 0.0.0.0
```

`deploy/31b/` builds a serving image for the 31B: the checkpoint downloaded from Hugging Face at start, FP8 and the
Triton attention kernel, and nginx on port 8000 in front of the server, buffering each request body. nginx gives up on
a request `PROXY_READ_TIMEOUT` seconds after handing it to the server (65 by default, just above a 60 s client
timeout), and the server then drops it if it is still waiting for the GPU:

```bash
docker build --platform linux/amd64 -f deploy/31b/Dockerfile -t karpo-decision-31b .
```

### Opt-in paths by checkpoint

Same top answer as the plain path, and latency per request once the kernels are compiled (median / mean), one request
at a time on one GPU, over 2,215 Decision Index requests:

| Checkpoint | Plain | `--graphs` | `--fp8` | `--fp8 --graphs` | `--triton-attention` |
|---|---|---|---|---|---|
| 31B | 114 / 510 ms | 100.0%, 114 / 509 ms | 99.4%, 82 / 367 ms | 99.4%, 77 / 354 ms | 99.8%, 114 / 460 ms |
| 12B | 57 / 214 ms | 99.9%, 46 / 204 ms | 99.1%, 61 / 166 ms | 99.1%, 31 / 147 ms | 99.9%, 54 / 190 ms |
| 9B | 71 / 155 ms | 99.9%, 31 / 130 ms | 99.6%, 106 / 192 ms | 99.5%, 21 / 93 ms | |
| 4B | 72 / 123 ms | 99.9%, 19 / 87 ms | 99.5%, 108 / 166 ms | 99.5%, 14 / 68 ms | |
| 2B | 52 / 72 ms | 99.9%, 11 / 41 ms | 99.2%, 82 / 105 ms | 99.3%, 9 / 34 ms | |
| 0.8B | 53 / 65 ms | 99.9%, 8 / 31 ms | 99.1%, 79 / 93 ms | 99.0%, 8 / 27 ms | |

On the Qwen3.5 checkpoints kernels compile on first use: in a first pass over these requests the mean latency was up
to 2.7x higher.

### Pre-quantized checkpoints (FP8, NVFP4)

`karpo_decision.quantize` writes a copy of a Gemma 4 checkpoint (31B, 12B) whose text decoder projections are stored
in FP8 or NVFP4; the vision tower, token embeddings, norms and the float32 readout stay as they are. The copy is a
standard [compressed-tensors](https://github.com/neuralmagic/compressed-tensors) checkpoint (`quantization_config` in
`config.json`, the format llm-compressor writes). `Decider.from_pretrained`, the server and the Decision Index engine
read the scheme from the checkpoint and load the quantized projections straight onto the GPU, without a flag:

```bash
python -m karpo_decision.quantize path/to/karpo-decision-31B path/to/karpo-decision-31B-FP8 --scheme fp8
python -m karpo_decision.quantize path/to/karpo-decision-31B path/to/karpo-decision-31B-NVFP4 --scheme nvfp4 \
    --calibration requests.jsonl
torchrun --standalone --nproc_per_node 1 -m karpo_decision.serve.server --checkpoint path/to/karpo-decision-31B-NVFP4
```

- `fp8`: e4m3 weights with one scale per output row, activations scaled per row as they arrive: the projections
  `--fp8` makes at load, so a pre-quantized FP8 checkpoint answers as `--fp8` does (same weights and scales, bit for
  bit), except on compute capability 10.x, where `--fp8` runs MXFP8 and the checkpoint keeps its row scales. It needs a GPU with FP8 tensor cores (compute capability 8.9 or later) and refuses to load elsewhere.
- `nvfp4`: W4A4, weights and activations in FP4 (e2m1) groups of 16 with e4m3 group scales and a float32 scale per
  tensor; weights rounded to nearest (no GPTQ). The activations' per-tensor scales are calibrated on requests like the
  ones the model will answer (`--calibration`: one System One request body per line, or `{"request": body}`), read
  the way the server reads them. On Blackwell (compute capability 10.x or 12.x) the projections run as FP4 GEMMs
  (PyTorch's `scaled_mm`, cuBLASLt); elsewhere (other GPUs, CPU, Apple Silicon's MPS) they are emulated with the same
  4-bit values: the weights stay packed and are expanded one projection at a call, so they take about the same
  memory. The emulated products are summed in another order, and quantizing every activation to 4 bits turns some of
  those last-bit differences into different codes: on 300 Decision Index requests on one Blackwell GPU, 98.2% of the
  fields kept the FP4 GEMM's top answer (96.3% of the requests every field), and the emulation took about 17 times as
  long.
- NVFP4 options, all off by default: `--weight-scales mse` (each group's e4m3 scale searched for the least squared
  error), `--clip P` (activation scales at the P-th percentile of the inputs' 16-value group maxima), `--smooth ALPHA`
  (SmoothQuant: per-channel factors folded into the norms before q/k/v and gate/up and into up_proj's rows, so the
  bf16 function is unchanged) and `--fp8-units 12.attn,30.mlp` (those units, a layer's attention or MLP projections,
  kept in FP8 as `fp8` stores them; the copy is compressed-tensors `mixed-precision`, one group of each, and loads the
  same way). `--statistics FILE` keeps what calibration measured, so later copies skip the bf16 passes.
  `benchmarks/sensitivity.py` measures how far each unit alone in NVFP4 moves the answers on training requests and
  picks the units to keep in FP8 within a memory budget.

The 31B copies below are published as
[karpo-decision-31B-FP8](https://huggingface.co/MachinePulseAI/karpo-decision-31B-FP8) and
[karpo-decision-31B-NVFP4](https://huggingface.co/MachinePulseAI/karpo-decision-31B-NVFP4).

Measured on one RTX PRO 6000 Blackwell (96 GB) on the full Decision Index 0.3 public suite (140,178 scored requests),
paired with the published bf16 run (95% intervals, case groups resampled within each benchmark); NVFP4 made with
`--smooth 0.5`:

| Checkpoint | Public index | Knowledge & Reasoning | Requests with every top answer unchanged | Fields changed |
|---|---|---|---|---|
| bf16 | 75.05 | 65.46 | | |
| FP8 | 75.12 (+0.07, −0.05 to +0.21) | 65.74 (+0.28) | 97.87% | 0.99% |
| NVFP4 | 74.66 (−0.39, −0.63 to −0.13) | 64.55 (−0.91) | 95.38% | 2.17% |

FP8 scores as bf16 does. NVFP4 is below both: −0.46 on the public index and −1.19 on Knowledge & Reasoning against FP8.
Without `--smooth` (round to nearest only), NVFP4 kept every top answer in 94.7% of the requests of a 1,850-request
sample of the suite, against 95.2% with it. Packed passes over that sample ran 1.35 times as fast in NVFP4 as in FP8.
NVFP4 answers also depend on the fused-kernel configurations `torch.compile` picks by timing on each machine: two
machines with the same GPU answered about 4% of the requests differently until they shared the compiler cache
(`/tmp/torchinductor_<user>`), and then answered bit for bit alike. The server, over 800 requests on its plain path
(latency with one client, throughput with eight):

| Checkpoint | On disk | Latency (median / mean) | Throughput |
|---|---|---|---|
| bf16 | 62.6 GB | 121 / 609 ms | 4,807 tokens/s |
| FP8 | 33.3 GB | 92 / 417 ms | 6,994 tokens/s |
| NVFP4 | 20.5 GB | 85 / 326 ms | 9,007 tokens/s |

An NVFP4 31B fits a 24 GB card for shorter requests: its weights take 19.4 GiB, and with the GPU memory capped at
23 GiB (24 GiB) passes of up to 13,602 (18,428) tokens ran. The server packs up to 32,768 tokens per pass, so on such a
card both the longest sequence and the tokens per pass have to stay under that (`--max-length`, and `Decider`'s
`token_budget`).

`--fp8` is refused for a pre-quantized checkpoint, and so is `backend="mlx"`; `--graphs` and `--triton-attention` run
on top of either scheme. `GET /healthz` gives the path (`fp8`, `nvfp4`, `nvfp4-fp8`, with `-graphs` when captured),
the stored `weights` (`bf16`, `fp8`, `nvfp4` or `nvfp4-fp8`) and, for NVFP4, the GEMM in `kernels` (`fp4-gemm` or
`fp4-emulated`).

## TypeSafe System One compatibility

The server reads requests the way TypeSafe's System One API takes them, those of its Python SDK (`typesafe-sdk`)
included:

- Define images in `assets` by key, as in `{"<key>": {"type": "image", "format": "png", "data_base64": "..."}}`.
  Reference the key in the state or in a question's `instructions` or `criteria`. For a hosted image, use
  `{"<key>": {"type": "image", "url": "https://example.com/image.png"}}`. In a
  `multipart/form-data` body (RFC 7578: CRLF line breaks, no Content-Transfer-Encoding) the `request` JSON part comes
  first and each asset names its part, `{"type": "image", "part": "asset-0"}`.
- `image_url` parts with a `data:image/...` or HTTP(S) URL anywhere in the state, the instructions or the criteria.
- The HTTP server fetches hosted images only when started with `--allow-remote-images`. Downloads use public IP
  addresses on ports 80 and 443, including after redirects. Each request has a combined download limit of 32 MiB
  and a 15-second deadline starting at the first fetch. The server checks the image count before fetching and again
  after splitting. A failed download returns HTTP 400.
- An image sits where it is referenced: in the state text, or in its question's branch, where the shared list of
  questions shows `[image]`; each reference is one copy. `state.viewport_screenshot` (unless it holds an asset key)
  and `images` still come before the state text.
- Bodies of up to 32 MiB, compressed and decompressed, with one `Content-Encoding`: `gzip`, `x-gzip` or `zstd`.
- 422 for a request outside the contract (a `box` question included) or too long; 400 for a body, image or asset it
  cannot read or an asset rule it breaks (an unreferenced asset, an unclaimed part); 413 for a larger body; 415 for
  another encoding.

Unlike TypeSafe's API, image sizes are not checked (each image is scaled to up to 560 tokens) and there are no `box`
questions. Placed images need a Gemma checkpoint (31B, 12B): the Qwen3.5 checkpoints read only the screenshot and
`images` (400). In Python, `Decider.decide` accepts the same image parts and `assets` with `data_base64`, `url`, or
`data` as bytes.

## Decision Index

```bash
python -m decision_index run --engine karpo_decision.serve.engine:DecisionIndexEngine \
    --option checkpoint=<checkpoint dir> --out runs/karpo-decision-31B
```

`--option fp8=true` is `--fp8` (refused for a pre-quantized checkpoint, which runs its own FP8 or NVFP4 path).
`--option triton_attention=true` is `--triton-attention`.
`--option graphs=true` is `--graphs`.
`--option image_root=<dir>` is the directory the vision suite's image references are relative to.

## Layout

```
src/karpo_decision/
  protocol.py answers.py   the System One request contract and the answer shapes
  assets.py                the images a request places in its text (TypeSafe's assets, image parts)
  config.py codes.py       a checkpoint's decision config and its answer codes
  templates.py blocks.py   how a request becomes text: one sequence (Qwen) or a shared block and branches (Gemma)
  encoding.py              tokens, segments and plans of a request
  checkpoint.py            a decision checkpoint on disk: config, processor, backbone, readout
  prequantized.py          checkpoints stored in FP8, NVFP4 or both: detection and loading
  quantize.py              writing an FP8 or NVFP4 copy of a checkpoint (calibration included)
  decider.py               answering: encode, pack, one forward pass per pack, read out
  views.py                 other readings of a request (single, reversed) and how their answers join
  model/ families/         the packed forward pass and the readout; the Gemma 4 and Qwen3.5 backbones (families/)
  backends/mlx/            native Apple Silicon MLX backend for Gemma 4 12B/31B (text + images, BF16 / 8-bit / 4-bit)
  serve/                   the HTTP server and its request bodies, the Decision Index kit's engine, the FP8,
                           NVFP4 and mixed projections and the CUDA graphs
benchmarks/                comparing Decision Index runs, serving latency and throughput, memory limits, NVFP4
                           sensitivity
```

## Tests

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -e '.[dev]'
.venv/bin/python -m pytest -q          # GPU, Gemma-base, KARPO_TOKENIZER (Qwen3.5) and KARPO_GEMMA_TOKENIZER (a
                                       # directory with the 31B's tokenizer and configs) tests skip without them
.venv/bin/ruff check src tests
```

## Contributing

See the [contribution guide](CONTRIBUTING.md) for how to report a bug, test a change, and submit a pull request.

## License

Copyright 2026 MachinePulse Pte. Ltd.

The code in this repository is licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)).

The model weights are not part of this repository. They are licensed separately, under the Apache License,
Version 2.0, in each model's Hugging Face repository (for the 31B:
[LICENSE](https://huggingface.co/MachinePulseAI/karpo-decision-31B/blob/main/LICENSE)).

### Attribution

If your product or service uses this library, we appreciate a link to the project.

> [Powered by karpo-decision (MachinePulse)](https://github.com/machinepulse-ai/karpo-decision)

This credit is optional. See [ATTRIBUTION](ATTRIBUTION) for third-party credits and redistribution guidance.
