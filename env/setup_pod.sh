#!/usr/bin/env bash
# Pod environment setup: two isolated venvs, because vLLM pins its own torch.
# Usage: bash env/setup_pod.sh [WORKDIR]   (default /workspace)
set -euo pipefail

WORKDIR="${1:-/workspace}"
PY="${PYTHON:-python3}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENVS="$WORKDIR/venvs"
STAMP="$(date +%Y%m%d)"
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '-')"

mkdir -p "$VENVS" "$REPO_DIR/env/lockfiles"

# hf venv: quantization ladder plus the CUDA extension build
"$PY" -m venv "$VENVS/hf"
"$VENVS/hf/bin/pip" install --upgrade pip
"$VENVS/hf/bin/pip" install -r "$REPO_DIR/env/requirements-hf.txt"
"$VENVS/hf/bin/pip" install -e "$REPO_DIR"
"$VENVS/hf/bin/pip" freeze > "$REPO_DIR/env/lockfiles/${GPU}-${STAMP}-hf.txt"

# vllm venv: serving-performance stack, llmperf installed without its deps
"$PY" -m venv "$VENVS/vllm"
"$VENVS/vllm/bin/pip" install --upgrade pip
"$VENVS/vllm/bin/pip" install -r "$REPO_DIR/env/requirements-vllm.txt"
LLMPERF_SKIP_CUDA=1 "$VENVS/vllm/bin/pip" install -e "$REPO_DIR" --no-deps
"$VENVS/vllm/bin/pip" freeze > "$REPO_DIR/env/lockfiles/${GPU}-${STAMP}-vllm.txt"

echo "venvs ready:"
echo "  $VENVS/hf"
echo "  $VENVS/vllm"
echo "lockfiles written to $REPO_DIR/env/lockfiles/"
