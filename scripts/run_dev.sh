#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
PY=.venv-dflash/bin/python 
if [[ ! -x "$PY" ]]; then
  echo "missing .venv-dflash; see SETUP_ENVS.md" >&2
  exit 1
fi
# Single env: app + vLLM stack share .venv-dflash. Port defaults to 8082 so Jupyter etc. can keep 8080.
PORT="${PORT:-8082}"
exec "$PY" -m uvicorn backend.main:app --host 0.0.0.0 --port "$PORT"
