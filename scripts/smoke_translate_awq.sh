#!/usr/bin/env bash
# Minimal translation smoke vs local vLLM (same defaults as iterative debugging).
#
#   bash scripts/smoke_translate_awq.sh [-- extra args passed to test_translate.py ]
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}" || exit 1

exec .venv-dflash/bin/python scripts/test_translate.py \
  --model QuantTrio/Qwen3.5-4B-AWQ \
  "$@"
