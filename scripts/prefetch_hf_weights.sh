#!/usr/bin/env bash
# Download Hugging Face model snapshots into the local cache used by `vllm serve`.
# Mirrors the one-off `python -c snapshot_download(...)` snippets from README.
#
#   bash scripts/prefetch_hf_weights.sh   # uses .venv-dflash
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}" || exit 1

exec .venv-dflash/bin/python <<'PY'
from huggingface_hub import snapshot_download as s

s("Qwen/Qwen3.5-4B")
s("z-lab/Qwen3.5-4B-DFlash")
s("QuantTrio/Qwen3.5-4B-AWQ")
print("snapshot_download finished for three model IDs")
PY
