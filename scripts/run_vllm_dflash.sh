#!/usr/bin/env bash
# Qwen3.5-4B + z-lab DFlash drafter (vLLM). Keep app/backend on port 8080 separate.
#
# Usage (e.g. in tmux):
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash.sh
#
# OpenAI-compatible: http://${VLLM_HOST:-0.0.0.0}:${VLLM_PORT:-8000}/v1
# Lower VRAM: scripts/run_vllm_dflash_awq.sh (AWQ base + unchanged z-lab/Qwen3.5-4B-DFlash draft).
# Text-only (skip vision encoder / mm profiling, more room for KV): Qwen HF README + https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html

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

exec .venv-dflash/bin/vllm serve Qwen/Qwen3.5-4B \
  --language-model-only \
  --speculative-config '{"method": "dflash", "model": "z-lab/Qwen3.5-4B-DFlash", "num_speculative_tokens": 15}' \
  --attention-backend flash_attn \
  --max-num-batched-tokens 32768 \
  --host "${HOST}" \
  --port "${PORT}"
