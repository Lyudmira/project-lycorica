#!/usr/bin/env bash
# One-shot diagnostics we used during bring-up: process list, listener, OpenAI-compatible health,
# quick GPU snapshot. Does not restart services.
#
#   VLLM_PORT=8000 bash scripts/diag_vllm.sh
#
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"
BASE="${VLLM_BASE_URL:-http://${HOST}:${PORT}}"

echo "--- vLLM-related processes ---"
pgrep -af 'vllm serve|VLLM::Engine' 2>/dev/null || echo "(none)"

echo
echo "--- LISTEN:${PORT} ---"
ss -tlnp 2>/dev/null | grep ":${PORT}" || echo "(nothing listening)"

echo
echo "--- ${BASE}/v1/models ---"
if curl -sS --connect-timeout "${CURL_CONNECT_TIMEOUT:-5}" "${BASE}/v1/models"; then
  echo
else
  echo "curl failed exit:$?"
fi

echo
echo "--- nvidia-smi (summary) ---"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory \
    --format=csv,noheader
else
  echo "nvidia-smi not available"
fi
