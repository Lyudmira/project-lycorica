# Environment (**`.venv-dflash`**, lockfile `requirements-dflash.lock.txt`)

## Conda bootstrap (fresh machine)

```bash
bash install.sh
```

Installs Miniconda to **`$HOME/miniconda3`** (override **`MINICONDA_DIR`**) if `conda` is missing; **`install.sh`** accepts the **Anaconda `defaults`/`r`** channel Terms of Service non‑interactively (see **`conda tos accept`** calls there) so fresh machines do not abort with **`CondaToSNonInteractiveError`**; creates/updates env **`lycorica`** from **`environment.yml`** (`conda-forge`: Python 3.12, **ffmpeg**, **uv**); then runs **`uv pip sync requirements-dflash.lock.txt`** with the **PyPI + PyTorch cu130** index URLs from §**1a** (release **`vllm`** from PyPI; CUDA **PyTorch** wheels from the cu130 index). By default symlinks **`.venv-dflash` → `$MINICONDA_DIR/envs/lycorica`** so existing **`scripts/*.sh`** keep working; set **`LINK_VENV_DFLASH=0`** to skip. **Runtime:** `bash scripts/run_stack.sh` starts translation + ASR + web (see **`README.md`**).

---

The repo uses **one** Python virtualenv (**.venv-dflash**) for:

- **`vllm serve`** — **translation** (Qwen3.5 AWQ + **DFlash**, port **8000**) and/or **ASR** (**Qwen3-ASR**, default port **8001** via **`scripts/run_vllm_qwen3_asr.sh`**)
- **FastAPI / uvicorn** demo UI (**`scripts/run_dev.sh`**, default port **8082**; override with **`PORT`**)

Everything is pinned in **`requirements-dflash.lock.txt`** (`vllm[audio]` stack for **Qwen3-ASR** per upstream recipes). **`requirements-app.lock.txt`** is **not** for syncing into `.venv-dflash` (see §7).

| Path | Purpose |
|------|---------|
| `.venv-dflash` | **All** Python: app + **vLLM** + **PyTorch cu130** + audio extras |

Install **`uv`** if needed (any recent **`uv`** that supports `uv pip sync` is fine).

---

## 1. Create or refresh `.venv-dflash`

If **`uv pip sync requirements-dflash.lock.txt`** fails (**`vllm`** / **`torch`** pins removed from PyPI/cu130 mirrors, or version skew), use **bootstrap** (§**1b**) first, then **re-freeze** (§**8**).

### 1a. Preferred: sync from the lock (when wheels still match)

```bash
UV_PYTHON=python3.12 uv venv --python 3.12 .venv-dflash

uv pip sync requirements-dflash.lock.txt \
  --python .venv-dflash/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match
```

**`vllm`** resolves from **PyPI**; **`torch*+cu130`** packages need the **cu130** extra index above.

### 1b. Bootstrap (when sync cannot resolve `vllm` or `torch`)

```bash
UV_PYTHON=python3.12 uv venv --python 3.12 .venv-dflash

uv pip install "vllm[audio]" \
  --python .venv-dflash/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match
```

If you deliberately track a **pre-release** `vllm` wheel, add **`--prerelease allow`** (and any extra index URLs upstream documents for that build).

Then install any demo-only pins missing from your tree (compare with the lock), and **maintainers** run:

```bash
uv pip freeze --python .venv-dflash/bin/python \
  | grep -v '^Using Python' > requirements-dflash.lock.txt
```

**Python:** use **3.12** to match the lock; **3.11** may work but is untested against this file.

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
# → http://0.0.0.0:8082 (or PORT if set)
```

---

## 5. In-process `qwen-asr` PyPI package — **not used**

The **`qwen-asr`** library pins **`transformers`** versions incompatible with **vLLM** here. ASR for real workloads is via **`vllm serve Qwen/Qwen3-ASR-1.7B`** (see §3) and the OpenAI-compatible HTTP API. **`backend/qwen3_asr_engine.py`** remains **unused** reference code. **`ASR_ENGINE=fake`** still applies to **local WAV replay** helpers; the **file / media pipeline** in **`backend/main.py`** calls HTTP ASR on **`VLLM_ASR_OPENAI_BASE`** (default **8001**).

---

## 6. Hugging Face cache auth

```bash
export HF_TOKEN=...
```

Caches default to **`~/.cache/huggingface`** (or **`HF_HOME`** if set).

---

## 7. When “same lock” refuses to install

1. **Stale `vllm` / PyTorch pins**: use §**1b** bootstrap, then re-freeze (§**8**).
2. **Driver too old / wrong user‑space CUDA**: **`+cu130`** PyTorch builds need a recent enough NVIDIA stack; upgrade the driver if installs fail.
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
