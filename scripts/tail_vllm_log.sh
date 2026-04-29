#!/usr/bin/env bash
# Tail the most common redirected vLLM log path (override with VLLM_LOG).
#
#   bash scripts/tail_vllm_log.sh        # prints last N lines only
#   VLLM_LOG=/tmp/other.log bash scripts/tail_vllm_log.sh 120
#
set -eu
LINES="${1:-80}"
LOG="${VLLM_LOG:-/tmp/vllm_restart.log}"
echo ">>> tail -n ${LINES} ${LOG}" >&2
if [[ ! -f "${LOG}" ]]; then
  echo "missing: ${LOG}" >&2
  exit 1
fi
exec tail -n "${LINES}" "${LOG}"
