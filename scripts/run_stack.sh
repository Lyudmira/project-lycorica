#!/usr/bin/env bash
# One-shot stack: translation vLLM (8000) + ASR vLLM (8001) + FastAPI (8082).
#
#   bash scripts/run_stack.sh
#
# Requires `.venv-dflash` (or symlink from conda install). Two GPUs recommended:
#   STACK_TRL_CUDA=0 STACK_ASR_CUDA=1 (defaults).
# Logs: logs/stack/vllm_8000.log, vllm_8001.log (under repo; directory is gitignored).
#
# Env:
#   STACK_WAIT_SEC     max seconds to poll /v1/models before starting the app (default 600)
#   STACK_TRL_CUDA     CUDA_VISIBLE_DEVICES for translation (default 0)
#   STACK_ASR_CUDA     for ASR (default 1)
#   STACK_LOG_DIR      override log directory
#   STACK_SKIP_WAIT    if 1, do not poll vLLM (start web app immediately)
#   PORT               passed through to run_dev.sh (default 8082)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

VENV_PY="${ROOT}/.venv-dflash/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "run_stack.sh: missing $VENV_PY — run install.sh or SETUP_ENVS §1" >&2
  exit 1
fi

LOGDIR="${STACK_LOG_DIR:-${ROOT}/logs/stack}"
mkdir -p "$LOGDIR"

STACK_TRL_CUDA="${STACK_TRL_CUDA:-0}"
STACK_ASR_CUDA="${STACK_ASR_CUDA:-1}"
STACK_WAIT_SEC="${STACK_WAIT_SEC:-600}"

TRL_URL="${STACK_TRL_HEALTH_URL:-http://127.0.0.1:8000/v1/models}"
ASR_URL="${STACK_ASR_HEALTH_URL:-http://127.0.0.1:8001/v1/models}"

children=()
cleanup() {
  local ec=$?
  trap - EXIT INT TERM
  if [[ ${#children[@]} -gt 0 ]]; then
    echo "run_stack.sh: stopping vLLM PIDs ${children[*]}" >&2
    kill "${children[@]}" 2>/dev/null || true
    wait "${children[@]}" 2>/dev/null || true
  fi
  exit "$ec"
}
trap 'cleanup' EXIT INT TERM

echo "run_stack.sh: starting translation vLLM (CUDA $STACK_TRL_CUDA) -> ${LOGDIR}/vllm_8000.log"
CUDA_VISIBLE_DEVICES="${STACK_TRL_CUDA}" bash "${ROOT}/scripts/run_vllm_dflash_awq.sh" \
  >>"${LOGDIR}/vllm_8000.log" 2>&1 &
children+=($!)

echo "run_stack.sh: starting ASR vLLM (CUDA $STACK_ASR_CUDA) -> ${LOGDIR}/vllm_8001.log"
CUDA_VISIBLE_DEVICES="${STACK_ASR_CUDA}" bash "${ROOT}/scripts/run_vllm_qwen3_asr.sh" \
  >>"${LOGDIR}/vllm_8001.log" 2>&1 &
children+=($!)

deadline=$(( $(date +%s) + ${STACK_WAIT_SEC} ))
if [[ "${STACK_SKIP_WAIT:-0}" == "1" ]]; then
  echo "run_stack.sh: STACK_SKIP_WAIT=1 — not polling vLLM; starting web app."
elif command -v curl >/dev/null 2>&1; then
  echo "run_stack.sh: waiting for ${TRL_URL} and ${ASR_URL} (timeout ${STACK_WAIT_SEC}s)..."
  while (( $(date +%s) < deadline )); do
    if curl -sf "$TRL_URL" >/dev/null 2>&1 && curl -sf "$ASR_URL" >/dev/null 2>&1; then
      echo "run_stack.sh: both vLLM endpoints responded; starting web app."
      break
    fi
    sleep 3
  done
  if ! curl -sf "$TRL_URL" >/dev/null 2>&1 || ! curl -sf "$ASR_URL" >/dev/null 2>&1; then
    echo "run_stack.sh: warning — vLLM not fully up yet; check ${LOGDIR}. Starting app anyway." >&2
  fi
else
  echo "run_stack.sh: curl not found; sleep 20s then start app (install curl or set STACK_SKIP_WAIT=1)" >&2
  sleep 20
fi

bash "${ROOT}/scripts/run_dev.sh"
