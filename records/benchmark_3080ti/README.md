# Baseline benchmark logs (committed)

Plain-text outputs from **`bench_translate_nvsmi.py`** / **`scripts/repro_issue_translate_bench.sh`** (machine-specific; for comparison only).

**Important:** Repo root **`logs/`** is gitignored. **Versioned artefacts live here**, not under **`logs/`**.

The bench defaults to **one warmup** stream before the timed sample (**`--warmup-rounds 1`**); logs captured before that change may reflect a cold first request.

To append new runs:

```bash
bash scripts/repro_issue_translate_bench.sh --json | tee "records/benchmark_3080ti/$(date -u +%Y%m%dT%H%MZ)-<tag>.log"
```

Add a YAML-style header (`---` block) naming **launcher**, **commit**, **`VLLM_*` overrides**, **`diag_vllm.sh` driver line**.
