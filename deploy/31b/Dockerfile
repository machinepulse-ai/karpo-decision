# syntax=docker/dockerfile:1.7
FROM docker.io/pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime

# Triton builds its kernel launchers with the system C compiler at run time:
# torch.compile of the pointwise work (families/*/fused.py) needs gcc + libc6-dev.
# nginx buffers client request bodies so chunked POSTs become Content-Length for server.py.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        gcc \
        libc6-dev \
        curl \
        nginx \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -c "import sys; assert sys.version_info >= (3, 12), sys.version"

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/karpo-decision

# Non-torch serving dependencies pinned to match requirements-serve.txt
# (torch==2.14.1+cu130, torchvision==0.29.1+cu130, triton==3.8.0, CUDA 13.0, cuDNN 9.24 are in base image)
RUN pip install \
    accelerate==1.15.0 \
    backports-zstd==1.8.0 \
    hf-xet==1.8.0 \
    huggingface-hub==2.8.0 \
    kernels==0.19.3 \
    pillow==13.0.0 \
    pybase64==1.5.2 \
    safetensors==0.8.0 \
    transformers==5.25.0 \
    && python3 -c "import torch, torchvision, triton; assert torch.__version__ == '2.14.1+cu130', torch.__version__"

COPY LICENSE pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps . \
    && python3 -c "import karpo_decision, karpo_decision.serve.server, torch, torchvision, triton"

COPY deploy/31b/nginx.conf.template /opt/karpo-decision/nginx.conf.template
COPY deploy/31b/entrypoint.sh /opt/karpo-decision/entrypoint.sh
RUN chmod +x /opt/karpo-decision/entrypoint.sh

ENV MODEL_ID=MachinePulseAI/karpo-decision-31B \
    MODEL_REV=1058445af377a288a9f0100adae06bd577ef9ce2 \
    HF_HOME=/tmp/hf_cache \
    HF_HUB_DISABLE_XET=1 \
    TRITON_CACHE_DIR=/tmp/triton \
    TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    MODEL_NAME=karpo-decision-31b \
    MAX_LENGTH=32768 \
    EXTRA_ARGS="--fp8 --triton-attention" \
    PORT=8000 \
    INTERNAL_PORT=18440 \
    PROXY_READ_TIMEOUT=65 \
    HF_DOWNLOAD_WORKERS=4

EXPOSE 8000

ENTRYPOINT ["/opt/karpo-decision/entrypoint.sh"]
