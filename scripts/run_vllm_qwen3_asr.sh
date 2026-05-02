#!/usr/bin/env bash
# Qwen3-ASR via vLLM (same .venv-dflash as translation + DFlash).
# Default gpu-memory-utilization is aggressive (0.95); lower VLLM_ASR_GPU_MEMORY_UTILIZATION on shared GPUs.
# Uses OpenAI-compatible HTTP API: chat + audio_url or audio.transcriptions.
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_qwen3_asr.sh
#
# Default port **8001** so it does not collide with translation on **8000**.
# Override: VLLM_ASR_HOST, VLLM_ASR_PORT, and standard vLLM tuning env vars if you add flags below.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}" || exit 1

if [[ -z "${HF_HOME:-}" ]] && [[ -d "${ROOT}/../.hf_home" ]]; then
  export HF_HOME="${ROOT}/../.hf_home"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
HOST="${VLLM_ASR_HOST:-0.0.0.0}"
PORT="${VLLM_ASR_PORT:-8001}"
GPU_MEM="${VLLM_ASR_GPU_MEMORY_UTILIZATION:-0.95}"

exec .venv-dflash/bin/vllm serve Qwen/Qwen3-ASR-1.7B \
  --host "${HOST}" \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_MEM}" \
  --trust-remote-code \
  "$@"
