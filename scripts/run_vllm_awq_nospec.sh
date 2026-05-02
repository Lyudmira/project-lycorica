#!/usr/bin/env bash
# Same AWQ main as run_vllm_dflash_awq.sh but NO speculative / DFlash draft — for A/B perf or narrow VRAM.
# Does not run patch_vllm_qwen3_dflash_dtype.py (draft path unused).
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_awq_nospec.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}" || exit 1

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

eager_extra=()
if [[ "${VLLM_ENFORCE_EAGER:-0}" == "1" ]]; then
  eager_extra+=(--enforce-eager)
fi

MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEM_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-0.96}"

exec .venv-dflash/bin/vllm serve QuantTrio/Qwen3.5-4B-AWQ \
  --language-model-only \
  "${eager_extra[@]}" \
  --dtype half \
  --attention-backend flash_attn \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --trust-remote-code \
  --host "${HOST}" \
  --port "${PORT}"
