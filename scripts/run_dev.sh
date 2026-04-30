#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
PY=.venv-dflash/bin/python 
if [[ ! -x "$PY" ]]; then
  echo "missing .venv-dflash; see SETUP_ENVS.md" >&2
  exit 1
fi
# Single env: app + vLLM stack share .venv-dflash (port 8080 vs 8000 are separate processes).
exec "$PY" -m uvicorn backend.main:app --host 0.0.0.0 --port 8080
