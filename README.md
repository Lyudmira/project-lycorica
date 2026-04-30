# silent-terminal-demo (Project Lycorica test bench)

Operational notes & environment setup: **`note.md`**, **`SETUP_ENVS.md`** (strict), **`MACHINE_SNAPSHOT.txt`**, **`requirements-app.lock.txt`**, **`requirements-dflash.lock.txt`**. Committed benchmark artefacts (3080 Ti baseline): **`records/benchmark_3080ti/`**.

Thin **FastAPI** backend plus **static frontend** for validating a future real-time pipeline: **WebSocket fake stream** → optional **WAV replay** → **ASR adapter** (`FakeASR` by default, or **`ASR_ENGINE=qwen3`** via `qwen-asr` / **Qwen3-ASR**) → **`vLLM` (Qwen + DFlash speculative decoding)** → **translation**. There is no single canonical Hugging Face id named ``qwen3-asr-1.7b-awq-q8``; use **`QWEN_ASR_MODEL`** for BF16 (**`Qwen/Qwen3-ASR-1.7B`**) or a **local/community** checkpoint if **`Qwen3ASRModel.from_pretrained`** accepts it. Speculative draft text in the UI remains a placeholder on the full chain.

Separate virtualenvs keep the app light and `vLLM`/CUDA heavy deps isolated:

| Venv | Purpose |
|------|---------|
| `.venv-app` | FastAPI, Uvicorn, `openai`, static serving |
| `.venv-dflash` | `vllm` nightly, PyTorch, CUDA — used only to run the inference server |
| `.venv-asr` | Optional: `qwen-asr` + PyTorch (cu130) + app deps when **`ASR_ENGINE=qwen3`** (see **`SETUP_ENVS.md`** §2b) |

This repository expects those paths (see `scripts/run_dev.sh`, `scripts/run_vllm_dflash*.sh`).

---

## Layout

| Path | Role |
|------|------|
| `backend/main.py` | FastAPI: `/`, `/ws/session`, replay + translation paths |
| `backend/fake_asr.py` | Placeholder ASR |
| `backend/qwen3_asr_engine.py` | Real ASR path: **`qwen-asr`** transformers backend (chunked partials + final) |
| `backend/asr_factory.py` | **`ASR_ENGINE`** dispatch (`fake` / `qwen3`) |
| `frontend/index.html` | UI and WebSocket client |
| `scripts/run_dev.sh` | Uvicorn for the app on **port 8080** |
| `scripts/run_vllm_dflash.sh` | BF16 `Qwen/Qwen3.5-4B` + DFlash drafter on **port 8000** |
| `scripts/run_vllm_dflash_awq.sh` | `QuantTrio/Qwen3.5-4B-AWQ` + same DFlash draft (tighter VRAM) |
| `scripts/run_vllm_awq_nospec.sh` | Same AWQ **without** speculative decoding (A/B vs DFlash, less VRAM) |
| `scripts/patch_vllm_qwen3_dflash_dtype.py` | Idempotent vLLM fix for AWQ+DFlash `fc` dtype (run by AWQ launcher) |
| `scripts/test_translate.py` | OpenAI client smoke test against local `vLLM` |
| `scripts/bootstrap_asr_venv.sh` | Create **`.venv-asr`** (app lock + **cu130** torch + **`qwen-asr`**) |
| `scripts/test_qwen_asr_wav.py` | Offline one-file ASR smoke (**`.venv-asr`**) |

The app’s OpenAI client defaults to `http://127.0.0.1:8000/v1`; keep **8080** (app) and **8000** (`vLLM`) distinct.

---

## Quick start (conceptual)

Create both venvs and **`uv pip sync`** the **checked-in lockfiles** — see **`SETUP_ENVS.md`** (app only needs PyPI; **dflash requires** **`https://download.pytorch.org/whl/cu130`** plus `pypi`). Baseline **`MACHINE_SNAPSHOT.txt`** records driver/Python.

Then:

```bash
# Terminal A — API + static UI
bash scripts/run_dev.sh
# → http://0.0.0.0:8080

# Terminal B — vLLM OpenAI-compatible API (GPU)
CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh
# → http://0.0.0.0:8000/v1  (override with VLLM_HOST / VLLM_PORT)
```

Smoke translation (with `vLLM` already up):

```bash
.venv-dflash/bin/python scripts/test_translate.py --model QuantTrio/Qwen3.5-4B-AWQ
```

Default `test_translate.py` model id is `Qwen/Qwen3.5-4B` — use `--model` when you use the AWQ launcher.

---

## Hugging Face weights

Models are loaded by id from the Hub (and cache). For offline or rate limits, you can prefetch with the Hub API, e.g.:

```bash
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3.5-4B'); s('z-lab/Qwen3.5-4B-DFlash'); s('QuantTrio/Qwen3.5-4B-AWQ')"
```

Set `HF_TOKEN` if Hub warns about unauthenticated downloads.

---

## Other scripts

| Script | Use |
|--------|-----|
| `scripts/check_audio.py` | Validate generated / sample audio |
| `scripts/gen_placeholder_audio.sh` | Build placeholder WAV (optional `DURATION_SECONDS`, default long run) |
| `scripts/verify_step4_audio.py` | Step check for audio path |
| `scripts/smoke_step2_ws.py` | WebSocket smoke |
| `scripts/smoke_step5_replay_ws.py` | Replay + WS smoke |
| `scripts/repro_issue_translate_bench.sh` | Issue repro (**`bench_translate_nvsmi`** entrypoint) |
| `scripts/diag_vllm.sh` | Diagnostics used during bring-up (see reproduction section below) |
| `scripts/smoke_translate_awq.sh` | **`test_translate.py`** with **`QuantTrio/.../AWQ`** defaults |
| `scripts/prefetch_hf_weights.sh` | HF **`snapshot_download`** for three repos |
| `scripts/tail_vllm_log.sh` | Tail **`${VLLM_LOG:-/tmp/vllm_restart.log}`** |
| `scripts/bench_translate_nvsmi.py` | Python regression (invoked via **`repro_issue_translate_bench.sh`**) |
| `scripts/sweep_vllm_bench_params.py` | Restart **`vllm serve`** over **`--grid default|factorial|no_eager_matrix`**; **`--cuda-devices 0,1`** round-robins cells across GPUs (**`--port`**, **`--port+1`**, …) in parallel; CSV **tok/s**; free ports first |

---

## vLLM launcher flags (current)

Both `run_vllm_dflash.sh` and `run_vllm_dflash_awq.sh` pass **`--language-model-only`** so Qwen3.5 runs in **text-only** mode (skip vision encoder), per Qwen README and [vLLM Qwen3.5 recipes](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html).

The AWQ launcher (`scripts/run_vllm_dflash_awq.sh`) uses conservative defaults for **~12GB** cards: **`--enforce-eager`**, **`max-model-len` 4096**, **`num_speculative_tokens` 8**, **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`**, and **always enables DFlash** (`--speculative-config`). On startup it runs **`scripts/patch_vllm_qwen3_dflash_dtype.py`** once (idempotent) to align `hidden_states` dtype with the draft `fc` layer on AWQ main models — a small fix for current vLLM nightlies where matmul could otherwise fail with `float != Half`. Tune upward if you have VRAM headroom:

| Env (optional) | Meaning |
|----------------|--------|
| `VLLM_MAX_MODEL_LEN` | Default `4096`; raise toward `8192` on larger GPUs. |
| `VLLM_MAX_NUM_BATCHED_TOKENS` | Default `4096`; match prefill chunking to `max-model-len` / workload. |
| `VLLM_GPU_MEMORY_UTILIZATION` | Default `0.82`; vLLM fraction of total VRAM (leave margin on tight cards). |
| `VLLM_NUM_SPECULATIVE_TOKENS` | Default `8`; lower reduces draft pressure, higher improves acceptance (more VRAM). |

---

## Reproducing issues (baseline shell wrappers)

After **`SETUP_ENVS`** and a running **`vllm serve`** (e.g. `run_vllm_dflash_awq.sh`), use:

| Goal | Command |
|------|---------|
| Regression benchmark (**wall**, **tok/s**, **`nvidia-smi`**) | **`bash scripts/repro_issue_translate_bench.sh`** — by default **one warmup** stream (same prompt) precedes the timed run; **`--warmup-rounds 0`** for cold capture; save with **`tee records/benchmark_3080ti/…`**; **`--json`** optional; **`--dry-gpu`** skips GPU polling |
| Diagnostics (**pgrep**, **ss**, **`curl /v1/models`**, **`nvidia-smi`**) | **`bash scripts/diag_vllm.sh`** (`VLLM_PORT` default **8000**) |
| Translation smoke (**AWQ** served id) | **`bash scripts/smoke_translate_awq.sh`** |
| HF **`snapshot_download`** for three repos | **`bash scripts/prefetch_hf_weights.sh`** |
| Tail default log (**`/tmp/vllm_restart.log`**) | **`bash scripts/tail_vllm_log.sh`** — set **`VLLM_LOG`**, optional first arg **line count** |

---

## Operations: how to know `vLLM` is really up

VRAM usage alone is **not** sufficient: loading, `torch.compile`, CUDA graph capture, and warmup can hold several GiB **before** HTTP is ready.

Prefer:

```bash
curl -sS http://127.0.0.1:8000/v1/models
```

and/or log lines such as **`Uvicorn running`** / application startup complete on the process `stdout`/`stderr`.

**Log quirk:** You may see `Port 8000 is already in use, trying port 8001` from the **engine** process — that line refers to **internal distributed / NCCL binding** (e.g. `tcp://...:8001`), **not** the OpenAI HTTP port. The HTTP server is still `--port` you passed to `vllm serve` (default **8000** for the API).

---

## Failure mode we hit: CUDA OOM after compile (12 GiB class GPU)

On one run, `EngineCore` **failed after** backbone + `eagle_head` `torch.compile` and warmup succeeded. The process then died during **KV cache initialization** / **`profile_cudagraph_memory`** with `torch.OutOfMemoryError` (e.g. needing ~1.16 GiB while only tens of MiB were free). The API process exited with `RuntimeError: Engine core initialization failed`, so **nothing listened on 8000**.

**Mitigation in repo:** `run_vllm_dflash_awq.sh` enables **`--enforce-eager`**, lowers **`max-model-len` / batched-token caps**, trims **speculative token count**, sets **`expandable_segments`** by default, and applies the **DFlash dtype patch** above. If OOM persists, reduce **`VLLM_MAX_MODEL_LEN`** further or **`VLLM_NUM_SPECULATIVE_TOKENS`**.

---

## Commands used during bring-up and debugging (reference)

These are the shell-level checks that were used to confirm process state, ports, and GPU memory. Paths and PIDs are examples; adjust to your machine.

```bash
# Process list (vLLM parent + engine)
pgrep -af 'vllm serve|VLLM::Engine'

# TCP listeners (API should show LISTEN on chosen port, e.g. 8000)
ss -tlnp | grep ':8000'

# OpenAI-compatible health
curl -sS http://127.0.0.1:8000/v1/models

# GPU memory snapshot
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# If you redirect server logs to a file (example)
tail -40 /tmp/vllm_restart.log
```

---

## License / upstream

Model licenses and terms follow **Hugging Face** model cards for `Qwen`, `z-lab/Qwen3.5-4B-DFlash`, `QuantTrio/Qwen3.5-4B-AWQ`, and **vLLM**’s own license.
