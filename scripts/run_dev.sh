#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
_kind="${ASR_ENGINE:-fake}"
if [[ "$_kind" == qwen3 || "$_kind" == qwen3-asr || "$_kind" == qwen ]]; then
  _py=.venv-asr/bin/python
  if [[ ! -x "$_py" ]]; then
    echo "ASR_ENGINE=${ASR_ENGINE:-} needs .venv-asr (run scripts/bootstrap_asr_venv.sh)" >&2
    exit 1
  fi
else
  _py=.venv-app/bin/python
fi
exec "$_py" -m uvicorn backend.main:app --host 0.0.0.0 --port 8080
