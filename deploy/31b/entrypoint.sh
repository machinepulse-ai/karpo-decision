#!/usr/bin/env bash
set -euo pipefail

export MODEL_ID="${MODEL_ID:-MachinePulseAI/karpo-decision-31B}"
export MODEL_REV="${MODEL_REV:-1058445af377a288a9f0100adae06bd577ef9ce2}"
export HF_HOME="${HF_HOME:-/tmp/hf_cache}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inductor}"
export MODEL_NAME="${MODEL_NAME:-karpo-decision-31b}"
export MAX_LENGTH="${MAX_LENGTH:-32768}"
export EXTRA_ARGS="${EXTRA_ARGS---fp8 --triton-attention}"
export PORT="${PORT:-8000}"
export INTERNAL_PORT="${INTERNAL_PORT:-18440}"
export HF_DOWNLOAD_WORKERS="${HF_DOWNLOAD_WORKERS:-4}"
# Seconds nginx waits for the server's response: just above a 60 s caller timeout, so a request is given up only
# once its caller has left; the server then drops it if it has not reached the GPU yet.
export PROXY_READ_TIMEOUT="${PROXY_READ_TIMEOUT:-65}"
if [[ ! "${PROXY_READ_TIMEOUT}" =~ ^[0-9]+$ ]] || (( 10#${PROXY_READ_TIMEOUT} == 0 )); then
    echo "PROXY_READ_TIMEOUT must be a positive whole number of seconds, not '${PROXY_READ_TIMEOUT}'" >&2
    exit 1
fi
PROXY_READ_TIMEOUT=$((10#${PROXY_READ_TIMEOUT}))

echo "=== [entrypoint] startup diagnostics ==="
date -u
uname -a
nvidia-smi || true
df -h
free -h
python3 --version
python3 -c 'import torch; avail = torch.cuda.is_available(); cap = torch.cuda.get_device_capability() if avail else None; print(f"torch={torch.__version__} cuda_available={avail} capability={cap}")' || true

mkdir -p "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" \
    /tmp/nginx_body /tmp/nginx_proxy /tmp/nginx_fastcgi /tmp/nginx_uwsgi /tmp/nginx_scgi

echo "=== [entrypoint] rendering and starting nginx on port ${PORT} -> 127.0.0.1:${INTERNAL_PORT}" \
    "(read timeout ${PROXY_READ_TIMEOUT}s) ==="
sed -e "s/__PORT__/${PORT}/g" -e "s/__INTERNAL_PORT__/${INTERNAL_PORT}/g" \
    -e "s/__PROXY_READ_TIMEOUT__/${PROXY_READ_TIMEOUT}/g" \
    /opt/karpo-decision/nginx.conf.template > /tmp/nginx.conf
nginx -t -c /tmp/nginx.conf
nginx -c /tmp/nginx.conf

if [ -z "${CHECKPOINT_DIR:-}" ]; then
    echo "=== [entrypoint] downloading ${MODEL_ID} @ ${MODEL_REV} into single-copy HF cache (${HF_HOME}, HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET}, workers=${HF_DOWNLOAD_WORKERS}) ==="
    python3 -c '
import os, time
from huggingface_hub import snapshot_download

t0 = time.monotonic()
path = snapshot_download(
    os.environ["MODEL_ID"],
    revision=os.environ["MODEL_REV"],
    ignore_patterns=["assets/*", "*.png", "*.jpg"],
    max_workers=int(os.environ.get("HF_DOWNLOAD_WORKERS", "4")),
)
elapsed = time.monotonic() - t0
print(f"[entrypoint] snapshot_download completed in {elapsed:.1f}s -> {path}", flush=True)
with open("/tmp/checkpoint_dir.txt", "w", encoding="utf-8") as fh:
    fh.write(path)
'
    CHECKPOINT_DIR="$(cat /tmp/checkpoint_dir.txt)"
    export CHECKPOINT_DIR
    echo "=== [entrypoint] disk usage after download ==="
    df -h
else
    echo "=== [entrypoint] using preconfigured CHECKPOINT_DIR=${CHECKPOINT_DIR} ==="
fi

set -f
# shellcheck disable=SC2206
extra_args=(${EXTRA_ARGS})
set +f

echo "=== [entrypoint] launching karpo_decision.serve.server ==="
echo "checkpoint=${CHECKPOINT_DIR} port=${INTERNAL_PORT} name=${MODEL_NAME} max_length=${MAX_LENGTH} extra_args=${EXTRA_ARGS}"

exec torchrun --standalone --nproc_per_node 1 -m karpo_decision.serve.server \
    --checkpoint "${CHECKPOINT_DIR}" \
    --host 127.0.0.1 \
    --port "${INTERNAL_PORT}" \
    --name "${MODEL_NAME}" \
    --max-length "${MAX_LENGTH}" \
    ${extra_args[@]+"${extra_args[@]}"}
