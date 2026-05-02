#!/usr/bin/env bash
# Qwen3.5-4B AWQ (community) + z-lab DFlash drafter — targets vLLM 0.20.x (PyPI release stack).
# Main weights: AWQ 4-bit (Marlin); draft: BF16 z-lab/Qwen3.5-4B-DFlash (unchanged from model card).
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh
#
# OpenAI base: http://${VLLM_HOST:-0.0.0.0}:${VLLM_PORT:-8000}/v1
# Use served name in clients: QuantTrio/Qwen3.5-4B-AWQ (see test_translate.py --model).
#
# Defaults prioritize speed on GPUs with headroom (high KV / speculative budgets; CUDA
# graphs enabled). Set VLLM_ENFORCE_EAGER=1 to trade throughput for tighter VRAM (~12GiB cards).
# DFlash always on; one idempotent patch before serve aligns AWQ+DFlash dtypes:
#   scripts/patch_vllm_qwen3_dflash_dtype.py

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}" || exit 1

eager_extra=()
if [[ "${VLLM_ENFORCE_EAGER:-0}" == "1" ]]; then
  eager_extra+=(--enforce-eager)
fi

# If Hugging Face cache lives next to repo (common in workspace setups), reuse it automatically.
if [[ -z "${HF_HOME:-}" ]] && [[ -d "${ROOT}/../.hf_home" ]]; then
  export HF_HOME="${ROOT}/../.hf_home"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"

# Reduce allocator fragmentation during KV / profiling (safe default; override if needed).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-8192}"
MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEM_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-0.96}"
NUM_SPEC_TOKENS="${VLLM_NUM_SPECULATIVE_TOKENS:-16}"

SPEC_CONFIG="$(printf '{"method": "dflash", "model": "z-lab/Qwen3.5-4B-DFlash", "num_speculative_tokens": %s}' "${NUM_SPEC_TOKENS}")"

.venv-dflash/bin/python "${ROOT}/scripts/patch_vllm_qwen3_dflash_dtype.py"

# Text-only: same as Qwen README / vLLM Qwen3.5 recipes (--language-model-only).
# --dtype half: recommended for AWQ per vLLM help text.
exec .venv-dflash/bin/vllm serve QuantTrio/Qwen3.5-4B-AWQ \
  --language-model-only \
  "${eager_extra[@]}" \
  --dtype half \
  --speculative-config "${SPEC_CONFIG}" \
  --attention-backend flash_attn \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --trust-remote-code \
  --host "${HOST}" \
  --port "${PORT}"
