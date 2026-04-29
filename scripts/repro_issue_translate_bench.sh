#!/usr/bin/env bash
# Canonical repro used when investigating throughput / latency / GPU telemetry vs speculative decode.
# Requires local vLLM already listening (run_vllm_dflash_awq.sh / run_vllm_awq_nospec.sh) and `.venv-dflash`.
#
#   bash scripts/repro_issue_translate_bench.sh
#   bash scripts/repro_issue_translate_bench.sh --json | tee bench.json
#   bash scripts/repro_issue_translate_bench.sh --dry-gpu
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}" || exit 1

exec .venv-dflash/bin/python scripts/bench_translate_nvsmi.py "$@"
