#!/usr/bin/env bash
# Qwen3.5-4B AWQ (community) + z-lab DFlash drafter — empirically loads on vLLM 0.20.x nightly.
# Main weights: AWQ 4-bit (Marlin); draft: BF16 z-lab/Qwen3.5-4B-DFlash (unchanged from model card).
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh
#
# OpenAI base: http://${VLLM_HOST:-0.0.0.0}:${VLLM_PORT:-8000}/v1
# Use served name in clients: QuantTrio/Qwen3.5-4B-AWQ (see test_translate.py --model).

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}" || exit 1

# Match run_vllm_dflash.sh: workspace Hugging Face cache sibling to repo root.
if [[ -z "${HF_HOME:-}" ]] && [[ -d "${ROOT}/../.hf_home" ]]; then
  export HF_HOME="${ROOT}/../.hf_home"
fi

# AWQ+DFlash combine_hidden_states fp32/fp16 mismatch workaround (scripts/patch_vllm_dflash_awq_dtype.py).
if [[ -x "${ROOT}/.venv-dflash/bin/python" ]]; then
  "${ROOT}/.venv-dflash/bin/python" "${ROOT}/scripts/patch_vllm_dflash_awq_dtype.py" || true
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"

# Text-only: same as Qwen README / vLLM Qwen3.5 recipes (--language-model-only).
# Tuned for ~12GB cards; raise max-model-len if you have headroom.
exec .venv-dflash/bin/vllm serve QuantTrio/Qwen3.5-4B-AWQ \
  --language-model-only \
  --speculative-config '{"method": "dflash", "model": "z-lab/Qwen3.5-4B-DFlash", "num_speculative_tokens": 15}' \
  --attention-backend flash_attn \
  --max-num-batched-tokens 8192 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.88 \
  --trust-remote-code \
  --host "${HOST}" \
  --port "${PORT}"
