# Reproduce baseline environment (**required** lockfile — `requirements-dflash.lock.txt`)

Snapshot & tuning notes: **`MACHINE_SNAPSHOT.txt`**.

The repo uses **one** Python virtualenv (**.venv-dflash**) for:

- **`vllm serve`** — **translation** (Qwen3.5 AWQ + **DFlash**, port **8000**) and/or **ASR** (**Qwen3-ASR**, default port **8001** via **`scripts/run_vllm_qwen3_asr.sh`**)
- **FastAPI / uvicorn** demo UI (port **8080**, **`scripts/run_dev.sh`**)

Everything is pinned in **`requirements-dflash.lock.txt`** (`vllm[audio]` stack for **Qwen3-ASR** per upstream recipes). **`requirements-app.lock.txt`** is **not** for syncing into `.venv-dflash` (see §7).

| Path | Purpose |
|------|---------|
| `.venv-dflash` | **All** Python: app + **vLLM** + **PyTorch cu130** + audio extras |

Install **`uv`** if needed (**`uv 0.11.1`** in **`MACHINE_SNAPSHOT.txt`**).

---

## 1. Create or refresh `.venv-dflash`

Nightly **`vllm`** wheels **expire**; if **`uv pip sync requirements-dflash.lock.txt`** fails on the **`vllm==…+g…`** line, use **bootstrap** first, then **re-freeze**.

### 1a. Preferred: sync from the lock (when wheels still match)

```bash
UV_PYTHON=python3.12 uv venv --python 3.12 .venv-dflash

uv pip sync requirements-dflash.lock.txt \
  --python .venv-dflash/bin/python \
  --extra-index-url https://wheels.vllm.ai/nightly \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match
```

Always pass **`https://wheels.vllm.ai/nightly`** when the lock contains a **pre-release / dev** `vllm` build.

### 1b. Bootstrap (when sync cannot resolve `vllm`)

```bash
UV_PYTHON=python3.12 uv venv --python 3.12 .venv-dflash

uv pip install "vllm[audio]" --prerelease allow \
  --python .venv-dflash/bin/python \
  --extra-index-url https://wheels.vllm.ai/nightly \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match
```

Then install any demo-only pins missing from your tree (compare with the lock), and **maintainers** run:

```bash
uv pip freeze --python .venv-dflash/bin/python \
  | grep -v '^Using Python' > requirements-dflash.lock.txt
```

**Python:** **`MACHINE_SNAPSHOT.txt`** documents **3.12.3** for the current freeze; **3.11** may still work but is not what this lock was generated from.

---

## 2. vLLM dtype shim (AWQ + DFlash)

Before serving AWQ+DFlash (**idempotent**, safe repeats):

```bash
./.venv-dflash/bin/python scripts/patch_vllm_qwen3_dflash_dtype.py
```

Serve **translation** (AWQ + DFlash):

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh
```

---

## 3. Qwen3-ASR (second `vllm` process, same venv)

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/run_vllm_qwen3_asr.sh
# → http://0.0.0.0:8001/v1 by default
```

Wire clients (e.g. FastAPI) to **`VLLM_ASR_PORT`**; keep translation on **8000**.

---

## 4. FastAPI demo (same interpreter)

```bash
bash scripts/run_dev.sh
# → http://0.0.0.0:8080
```

---

## 5. In-process `qwen-asr` PyPI package — **not used**

The **`qwen-asr`** library pins **`transformers`** versions incompatible with **vLLM** here. ASR is expected via **`vllm serve Qwen/Qwen3-ASR-1.7B`** (see §3). **`backend/qwen3_asr_engine.py`** remains as **unused** reference code. **`ASR_ENGINE=fake`** is the bundled replay default until HTTP ASR is wired into **`backend/main.py`**.

---

## 6. Hugging Face cache auth

```bash
export HF_TOKEN=...
```

Caches default to **`~/.cache/huggingface`** (or **`HF_HOME`** if set).

---

## 7. When “same lock” refuses to install

1. **Retired `vllm` nightly wheel**: use §**1b** bootstrap, then re-freeze (§**8**).
2. **Driver too old**: **590.x / CUDA 13.1** tier baseline; older drivers may refuse **`+cu130`** wheels.
3. **Python drift**: recreate **`.venv-dflash`** at **3.12** (or regenerate the lock from your chosen Python).

---

## 8. Regenerating `requirements-dflash.lock.txt`

```bash
uv pip freeze --python .venv-dflash/bin/python \
  | grep -v '^Using Python' > requirements-dflash.lock.txt
```

**Never** run **`uv pip sync requirements-app.lock.txt --python .venv-dflash/bin/python`** — it **strips** the inference stack.

---

## 9. Reproduce investigation commands (frozen shell wrappers)

After **`run_vllm_dflash_awq.sh`** exposes **`http://127.0.0.1:8000/v1`**:

```bash
bash scripts/diag_vllm.sh
bash scripts/repro_issue_translate_bench.sh
```

Smokes / HF prefetch: **`smoke_translate_awq.sh`**, **`prefetch_hf_weights.sh`** (see **`README.md`**).
