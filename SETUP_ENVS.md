# Reproduce baseline environment (**required** lockfile — `requirements-dflash.lock.txt`)

Baseline machine snapshot: **`MACHINE_SNAPSHOT.txt`**.

The repo uses **one** Python virtualenv (**.venv-dflash**) for **both**:

- **`vllm serve`** and translation smokes (default **port 8000**)
- **FastAPI / uvicorn** for the demo UI (default **port 8080** via **`scripts/run_dev.sh`**)

`fastapi`, `uvicorn`, `openai`, and the rest of the inference stack are already pinned together in **`requirements-dflash.lock.txt`**. **`requirements-app.lock.txt`** is kept only as a **historical minimal** reference (CI / diff); new work should **sync from `requirements-dflash.lock.txt`** only.

| Path | Purpose |
|------|---------|
| `.venv-dflash` | **All** Python: app + vLLM + PyTorch **cu130** |

Install **`uv`** at the pinned minor if you can: **`uv 0.11.1`** (see `uv --version`). Newer minors usually work but are outside the reproduced matrix.

---

## 1. Create or refresh `.venv-dflash`

**You must supply the PyTorch `cu130` wheel index**, otherwise lines like **`torch==2.11.0+cu130`** do not resolve:

```bash
UV_PYTHON=python3.11 uv venv --python 3.11 .venv-dflash

uv pip sync requirements-dflash.lock.txt \
  --python .venv-dflash/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match
```

If **`charset-normalizer`** (or similar) fails resolution because it appeared first on the Torch index at a different version, **`unsafe-best-match`** (above) is the usual fix. For the **exact** **`vllm==…+g…`** line in the lockfile you may need the **same nightly / git wheel index** your **`MACHINE_SNAPSHOT.txt`** machine used.

Python **3.11** is the documented baseline; **3.12** may work on your machine but is outside the frozen matrix until **`MACHINE_SNAPSHOT.txt`** / lock are regenerated there.

---

## 2. vLLM dtype shim (AWQ + DFlash)

Before serving AWQ+DFlash (**idempotent**, safe repeats):

```bash
./.venv-dflash/bin/python scripts/patch_vllm_qwen3_dflash_dtype.py
```

Serve (example AWQ+DFlash):

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh
```

---

## 3. FastAPI demo (same interpreter)

```bash
bash scripts/run_dev.sh
# → http://0.0.0.0:8080
```

---

## 4. In-process Qwen3-ASR (`qwen-asr`) — **not supported** in this layout

The **`qwen-asr`** package pins **`transformers`** versions that **conflict** with this repo’s **vLLM** stack. Use **`ASR_ENGINE=fake`** for the bundled test bench, or plan a **separate `vllm serve` ASR** process / HTTP client (not wired in-tree). **`backend/qwen3_asr_engine.py`** remains as reference code only.

---

## 5. Hugging Face cache auth

Heavy downloads rely on **`huggingface_hub`**. Optionally:

```bash
export HF_TOKEN=...
```

Caches default to **`~/.cache/huggingface`** (or **`HF_HOME`** if set).

---

## 6. When “same lock” refuses to install

1. **`vllm==0.20.1rc1.dev71+g4a42aba38`**: reinstall from matching **upstream commit** / nightly index your baseline used (`MACHINE_SNAPSHOT.txt`), **then run** `patch_vllm_qwen3_dflash_dtype.py`.
2. **Driver too old**: **590.x / CUDA runtime 13.1 tier** baseline; older drivers may refuse `+cu130` wheels entirely.
3. **Python drift**: out of baseline — recreate with the **exact** Python **/ `uv`** pair you froze the lock against.

Never “upgrade” Torch or vLLM ad hoc while asserting environment parity unless you regenerate **`requirements-dflash.lock.txt`** from the canonical machine.

---

## 7. Regenerating lockfiles (maintainers after intentional upgrades)

```bash
uv pip freeze --python .venv-dflash/bin/python \
  | grep -v '^Using Python' > requirements-dflash.lock.txt
```

**Never** run **`uv pip sync requirements-app.lock.txt --python .venv-dflash/bin/python`** — that file is a **tiny** subset and will **strip** the inference stack from `.venv-dflash`. Use **`requirements-dflash.lock.txt`** only for that venv.

---

## 8. Reproduce investigation commands (frozen shell wrappers)

After **`CUDA_VISIBLE_DEVICES=… bash scripts/run_vllm_dflash_awq.sh`** (or **`run_vllm_awq_nospec.sh`**) exposes **`http://127.0.0.1:8000/v1`**:

```bash
bash scripts/diag_vllm.sh
bash scripts/repro_issue_translate_bench.sh
```

Commit significant JSON/text under **`records/benchmark_3080ti/`** (not under gitignored **`logs/`**) — see **`records/benchmark_3080ti/README.md`**.

Smokes / HF prefetch: **`smoke_translate_awq.sh`**, **`prefetch_hf_weights.sh`** (see **`README.md`** table).
