# silent-terminal-demo (Project Lycorica test bench)

Operational notes & environment setup: **`note.md`**, **`SETUP_ENVS.md`**, **`install.sh`** + **`environment.yml`** (Miniconda bootstrap), **`requirements-dflash.lock.txt`**, **`requirements-dflash.txt`**. (`requirements-app.lock.txt` is legacy — **do not** sync it into **`.venv-dflash`**.) Benchmark artefacts: **`records/benchmark_3080ti/`**.

Thin **FastAPI** backend plus **static frontend** for a real-time pipeline test bench: **WebSocket fake stream** → **WAV replay** → **ASR** (**`FakeASR`** in-process; real ASR shape = second **`vllm serve`** for **Qwen3-ASR**, **`scripts/run_vllm_qwen3_asr.sh`**, over HTTP — see **`SETUP_ENVS.md`**) → **`vllm` translation** (**Qwen3.5 AWQ + DFlash** on **8000**) → **translation**. Draft speculative UI is still placeholder on the full chain.

**Single Python env (`.venv-dflash`):** **8082** app (override with **`PORT`**; see **`scripts/run_dev.sh`**), **8000** translation **`vllm`**, **8001** ASR **`vllm`** by default — three **processes**, one **interpreter** tree.

---

## Layout

| Path | Role |
|------|------|
| `backend/main.py` | FastAPI: `/`, `/ws/session`, replay + translation paths |
| `backend/fake_asr.py` | Placeholder ASR |
| `backend/qwen3_asr_engine.py` | **Unused** reference: in-process **`qwen-asr`** (superseded by **`vllm serve` ASR**) |
| `backend/asr_factory.py` | **`ASR_ENGINE`** dispatch (`fake` / `qwen3`) |
| `frontend/index.html` | UI and WebSocket client |
| `install.sh` | Miniconda (if needed) + **`environment.yml`** + **`uv pip sync`** lock |
| `environment.yml` | Conda layer: Python 3.12, **ffmpeg**, **uv** (`conda-forge`) |
| `scripts/run_stack.sh` | **All-in-one:** AWQ+DFlash (:8000) + Qwen3-ASR (:8001) + **`run_dev.sh`** (:8082) |
| `scripts/run_dev.sh` | Uvicorn for the app (default **port 8082**, `PORT` env) |
| `scripts/run_vllm_dflash.sh` | BF16 `Qwen/Qwen3.5-4B` + DFlash drafter on **port 8000** |
| `scripts/run_vllm_dflash_awq.sh` | `QuantTrio/Qwen3.5-4B-AWQ` + same DFlash draft (tighter VRAM) |
| `scripts/run_vllm_awq_nospec.sh` | Same AWQ **without** speculative decoding (A/B vs DFlash, less VRAM) |
| `scripts/run_vllm_qwen3_asr.sh` | **Qwen3-ASR** via **`vllm serve`** (default **port 8001**; same **`.venv-dflash`**) |
| `scripts/pipeline_french_mp3_asr_translate.py` | **Chunk ASR (8001) → translate AWQ+DFlash (8000)** for a media file (default `French_example.mp3`) |
| `scripts/patch_vllm_qwen3_dflash_dtype.py` | Idempotent vLLM fix for AWQ+DFlash `fc` dtype (run by AWQ launcher) |
| `scripts/test_translate.py` | OpenAI client smoke test against local `vLLM` |
| `scripts/test_qwen_asr_wav.py` | **Legacy** `qwen-asr` script — prefer **`run_vllm_qwen3_asr.sh`** + HTTP API |

The app’s OpenAI client defaults to `http://127.0.0.1:8000/v1` for translation; keep the **app** port (default **8082**), **8000** (LLM), **8001** (ASR server default) distinct.

---

## Quick start (conceptual)

**Fresh machine (conda):** `bash install.sh` — see **`SETUP_ENVS.md`** (Miniconda → **`environment.yml`** → same **`uv pip sync`** as below).

**One command (2× GPU recommended):** from repo root, `bash scripts/run_stack.sh` — starts translation vLLM (:8000), ASR vLLM (:8001), then the web app (:8082). Logs under **`logs/stack/`**. Stop with Ctrl+C (tears down both vLLM workers). Override GPUs: **`STACK_TRL_CUDA`**, **`STACK_ASR_CUDA`**.

**Manual venv:** create **`.venv-dflash`** and **`uv pip sync`** **`requirements-dflash.lock.txt`** with **PyPI + PyTorch cu130** extra indexes (**`install.sh`** wires the same flags). If the lock goes stale, **`SETUP_ENVS.md`** §**1b** bootstraps **`vllm[audio]`**, then maintainers can re-freeze. The lock remains a **best-effort pin**.

Then (separate terminals **or** `bash scripts/run_stack.sh` for all-in-one):

```bash
# Terminal A — API + static UI only (if you started vLLM separately)
bash scripts/run_dev.sh
# → http://0.0.0.0:8082 (or $PORT)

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

The AWQ launcher (`scripts/run_vllm_dflash_awq.sh`) defaults to **speed / VRAM-heavy** tuning: DFlash **always on**, **`max-model-len` 8192**, **`max-num-batched-tokens` 8192**, **`gpu-memory-utilization` 0.96**, **`num_speculative_tokens` 16**, CUDA graphs **on**, and **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`**. **`--enforce-eager`** is **off** unless you set **`VLLM_ENFORCE_EAGER=1`** (recommended on ~12GiB GPUs or when KV profiling OOMs). On startup it runs **`scripts/patch_vllm_qwen3_dflash_dtype.py`** once (idempotent) to align `hidden_states` dtype with the draft `fc` layer on AWQ main models.

| Env (optional) | Meaning |
|----------------|--------|
| `VLLM_MAX_MODEL_LEN` | Default **`8192`**; lower first if KV OOM before toggling eager. |
| `VLLM_MAX_NUM_BATCHED_TOKENS` | Default **`8192`**; match workload / `max-model-len`. |
| `VLLM_GPU_MEMORY_UTILIZATION` | Default **`0.96`** (aggressive allocator share). |
| `VLLM_NUM_SPECULATIVE_TOKENS` | Default **`16`**; lower if draft VRAM dominates. |
| `VLLM_ENFORCE_EAGER` | Set **`1`** to disable CUDAGraph-heavy paths (tighter VRAM, often slower). |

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

**Mitigation in repo historical note:** tightening **`max-model-len` / speculative tokens**, raising **`expandable_segments`**, **`VLLM_ENFORCE_EAGER=1`** (drops eager-off graph capture), **`VLLM_GPU_MEMORY_UTILIZATION`**, plus the **DFlash dtype patch** above. Prefer lowering **`VLLM_MAX_MODEL_LEN`** / speculative count before starving the allocator unless you deliberately run on small GPUs.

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
