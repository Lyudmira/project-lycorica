#!/usr/bin/env bash
# Third venv: same FastAPI stack as app + PyTorch (cu130) + qwen-asr.
# Use when ASR_ENGINE=qwen3 (see SETUP_ENVS.md). Avoids mixing vLLM into this env.

set -euo pipefail
cd "$(dirname "$0")/.." || exit 1

TORCH_IDX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"

UV_PYTHON="${UV_PYTHON:-python3.11}"
uv venv --python 3.11 .venv-asr

uv pip sync requirements-app.lock.txt --python .venv-asr/bin/python

uv pip install \
  "torch==2.11.0+cu130" "torchvision==0.26.0+cu130" "torchaudio==2.11.0+cu130" \
  --python .venv-asr/bin/python \
  --extra-index-url "$TORCH_IDX"

uv pip install "qwen-asr==0.0.6" --python .venv-asr/bin/python

echo "Done. Run: ASR_ENGINE=qwen3 QWEN_ASR_MODEL=Qwen/Qwen3-ASR-1.7B bash scripts/run_dev.sh"
