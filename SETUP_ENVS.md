# Reproduce baseline environments (**required** lockfiles — no substitutions)

Baseline machine snapshot: **`MACHINE_SNAPSHOT.txt`**.

This project expects **`.venv-app`** and **`.venv-dflash`** for the baseline demo; **`.venv-asr`** is optional when **`ASR_ENGINE=qwen3`** (see §2b):

| Path | Purpose |
|------|---------|
| `.venv-app` | FastAPI / `run_dev.sh` (port **8080**) |
| `.venv-dflash` | **`vllm serve`**, smoke tests, benchmarks (port **8000**) |
| `.venv-asr` | Optional **Qwen3-ASR** (``qwen-asr`` + PyTorch **cu130** + same app deps as **8080**) when `ASR_ENGINE=qwen3` |

**Authoritative installs** live in **`requirements-app.lock.txt`** and **`requirements-dflash.lock.txt`**. Those files are produced with **`uv pip freeze`** tied to **`Python 3.11.15`** on Linux with **CUDA 13.x / driver 590.y** tier (see **`MACHINE_SNAPSHOT.txt`**). Do **not** hand-edit pinned lines unless upgrading intentionally.

Install **`uv`** at the pinned minor if you can: **`uv 0.11.1`** (see `uv --version`). Newer minors usually work but are outside the reproduced matrix.

---

## 1. App environment (`.venv-app`)

From repository root:

```bash
UV_PYTHON=python3.11 uv venv --python 3.11 .venv-app
UV_EXTRA_INDEX="" \
  uv pip sync requirements-app.lock.txt --python .venv-app/bin/python
```

If `UV_EXTRA_INDEX` is empty, PyPI suffices for **`requirements-app.lock.txt`** (no `torch`/`+cu` wheels there).

Smoke:

```bash
./.venv-app/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8080
```

---

## 2. Inference / vLLM environment (`.venv-dflash`)

**You must supply the PyTorch `cu130` wheel index**, otherwise lines like **`torch==2.11.0+cu130`** do not resolve:

```bash
UV_PYTHON=python3.11 uv venv --python 3.11 .venv-dflash

uv pip sync requirements-dflash.lock.txt \
  --python .venv-dflash/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple
```

If resolution still fails, **copy the baseline machine**: install Torch stack first from **`https://download.pytorch.org/whl/cu130`** for **Python 3.11**, then rerun **`sync`** with the strict lock unchanged.

Then **apply** the drafted dtype shim before serving AWQ+DFlash (**idempotent**, safe repeats):

```bash
./.venv-dflash/bin/python scripts/patch_vllm_qwen3_dflash_dtype.py
```

Serve (example AWQ+DFlash):

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh
```

---

## 2b. ASR-only environment (`.venv-asr`, optional)

Use when running the **8080** app with **`ASR_ENGINE=qwen3`**. Keep this venv separate from **`.venv-dflash`**: `qwen-asr` pins **transformers** and optional **vllm** extras that must not fight your translator **vllm** pin.

```bash
bash scripts/bootstrap_asr_venv.sh
```

Smoke (downloads weights on first run):

```bash
./.venv-asr/bin/python scripts/test_qwen_asr_wav.py data/audio/zh_clear.wav
```

Run the app with real ASR (same shell as **GPU 0** unless you split devices):

```bash
export ASR_ENGINE=qwen3
# Optional: local or community quantized tree if it loads via Qwen3ASRModel.from_pretrained
export QWEN_ASR_MODEL="${QWEN_ASR_MODEL:-Qwen/Qwen3-ASR-1.7B}"
CUDA_VISIBLE_DEVICES=0 bash scripts/run_dev.sh
```

**VRAM:** translator **vLLM** and **Qwen3-ASR** on one GPU is often tight; use a second GPU (`CUDA_VISIBLE_DEVICES=1` for one service) or run translation on another machine for experiments.

---

## 3. Hugging Face cache auth

Heavy downloads rely on **`huggingface_hub`**. Optionally:

```bash
export HF_TOKEN=...
```

Caches default to **`~/.cache/huggingface`**.

---

## 4. When “same lock” refuses to install

1. **`vllm==0.20.1rc1.dev71+g4a42aba38`**: reinstall from matching **upstream commit** / nightly index your baseline used (`MACHINE_SNAPSHOT.txt`), **then run** `patch_vllm_qwen3_dflash_dtype.py`.
2. **Driver too old**: **590.x / CUDA runtime 13.1 tier** baseline; older drivers may refuse `+cu130` wheels entirely.
3. **Python≠3.11**: out of baseline — recreate with **exact** `python3.11` / **`uv`** environments.

Never “upgrade” Torch or vLLM ad hoc while asserting environment parity unless you regenerate **both lockfiles from the canonical machine**.

---

## 5. Regenerating lockfiles (maintainers after intentional upgrades)

Exactly from checked tree:

```bash
uv pip freeze --python .venv-app/bin/python \
  | grep -v '^Using Python' > requirements-app.lock.txt

uv pip freeze --python .venv-dflash/bin/python \
  | grep -v '^Using Python' > requirements-dflash.lock.txt
```

Commit **`MACHINE_SNAPSHOT.txt`** updates when driver / Python / CUDA channel changes.

---

## 6. Reproduce investigation commands (frozen shell wrappers)

After **`CUDA_VISIBLE_DEVICES=… bash scripts/run_vllm_dflash_awq.sh`** (or **`run_vllm_awq_nospec.sh`**) exposes **`http://127.0.0.1:8000/v1`**:

**`bench_translate_nvsmi.py`** (via **`repro_issue_translate_bench.sh`**) drains **one warmup** streaming completion (same prompt) before the timed run by default; use **`--warmup-rounds 0`** only when you intentionally want a cold sample.

```bash
bash scripts/diag_vllm.sh
bash scripts/repro_issue_translate_bench.sh
bash scripts/repro_issue_translate_bench.sh --json | tee "records/benchmark_3080ti/manual-$(date -u +%Y%m%dT%H%MZ).json"
```

Commit significant JSON/text under **`records/benchmark_3080ti/`** (not under gitignored **`logs/`**) — see **`records/benchmark_3080ti/README.md`**.

Smokes / HF prefetch: **`smoke_translate_awq.sh`**, **`prefetch_hf_weights.sh`** (see **`README.md`** table).
