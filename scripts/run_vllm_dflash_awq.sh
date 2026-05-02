#!/usr/bin/env bash
# Qwen3.5-4B AWQ (community) + z-lab DFlash drafter — targets vLLM 0.20.x (PyPI release stack).
# Main weights: AWQ 4-bit (Marlin); draft: BF16 z-lab/Qwen3.5-4B-DFlash (unchanged from model card).
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh
#
# OpenAI base: http://${VLLM_HOST:-0.0.0.0}:${VLLM_PORT:-8000}/v1
# Use served name in clients: QuantTrio/Qwen3.5-4B-AWQ (see test_translate.py --model).
#
# Defaults target ~12GB GPUs (e.g. RTX 3080 Ti): OOM after torch.compile was fixed by
# --enforce-eager (skip CUDA graph capture), lower max-model-len / batched tokens, and
# fewer speculative tokens. DFlash is always on; AWQ+Qwen+DFlash needs a tiny in-venv patch
# (scripts/patch_vllm_qwen3_dflash_dtype.py) for fc matmul dtype — run once before serve.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}" || exit 1

# If Hugging Face cache lives next to repo (common in workspace setups), reuse it automatically.
if [[ -z "${HF_HOME:-}" ]] && [[ -d "${ROOT}/../.hf_home" ]]; then
  export HF_HOME="${ROOT}/../.hf_home"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"

# Reduce allocator fragmentation during KV / profiling (safe default; override if needed).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${VLLM_GPU_MEMORY_UTILIZATION:-0.82}"
NUM_SPEC_TOKENS="${VLLM_NUM_SPECULATIVE_TOKENS:-8}"

SPEC_CONFIG="$(printf '{"method": "dflash", "model": "z-lab/Qwen3.5-4B-DFlash", "num_speculative_tokens": %s}' "${NUM_SPEC_TOKENS}")"

.venv-dflash/bin/python "${ROOT}/scripts/patch_vllm_qwen3_dflash_dtype.py"

# Text-only: same as Qwen README / vLLM Qwen3.5 recipes (--language-model-only).
# --enforce-eager avoids large CUDA graph + profiling memory that tripped OOM on 12GB after compile.
# --dtype half: recommended for AWQ per vLLM help text.
exec .venv-dflash/bin/vllm serve QuantTrio/Qwen3.5-4B-AWQ \
  --language-model-only \
  --enforce-eager \
  --dtype half \
  --speculative-config "${SPEC_CONFIG}" \
  --attention-backend flash_attn \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --trust-remote-code \
  --host "${HOST}" \
  --port "${PORT}"
