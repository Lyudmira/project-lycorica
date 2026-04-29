# Reproduce the two Python environments (.venv-app vs .venv-dflash)

Two virtualenvs are intentional: **`uvicorn`/FastAPI** stay slim; **`vLLM` + Torch + CUDA** stay isolated under `.venv-dflash`. Paths assumed by scripts:

| Venv           | Scripts using it                                                           |
|----------------|---------------------------------------------------------------------------|
| `.venv-app`    | `run_dev.sh` — backend on port **8080**                                   |
| `.venv-dflash` | `run_vllm_dflash.sh`, `run_vllm_dflash_awq.sh`, `run_vllm_awq_nospec.sh`, benchmarks |

**Prerequisite on all machines**: Python **≥3.11** (match what `vLLM` wheels expect), a **recent NVIDIA driver**, and CUDA capability appropriate for installing **Torch** binaries for inference. Exact CUDA wheel lines change often—always follow **[PyTorch get-started](https://pytorch.org/get-started/locally/)** for *your* driver.

---

## 1. Repo root and isolation

From the repo root (where `backend/` lives):

```bash
cd silent-terminal-demo   # or your clone path
```

Use absolute paths below if helpful.

---

## 2. App environment (`.venv-app`)

Used for **`bash scripts/run_dev.sh`** (FastAPI).

```bash
python3.11 -m venv .venv-app
./.venv-app/bin/python -m ensurepip --upgrade  # if pip missing

./.venv-app/bin/python -m pip install -U pip setuptools wheel
./.venv-app/bin/python -m pip install -r requirements-app.txt
```

**Optional smoke deps** (websocket scripts): included in `requirements-app.txt`; install before `smoke_step2_ws.py` / `smoke_step5_replay_ws.py`.

Smoke run example:

```bash
./.venv-app/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8080
```

---

## 3. Inference / vLLM environment (`.venv-dflash`)

Used for **`vllm serve`**, **`test_translate.py`**, **`bench_translate_nvsmi.py`**.

### 3.1 Torch (CUDA build)

Pick **one** install line from PyTorch docs for Linux + CUDA. Example pattern (do **not** copy verbatim without checking the site):

```bash
python3.11 -m venv .venv-dflash
./.venv-dflash/bin/python -m ensurepip --upgrade

./.venv-dflash/bin/python -m pip install -U pip setuptools wheel
# Then install PyTorch CUDA build from pytorch.org selector, e.g.
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

Substitute **`cuXXX`** after verifying compatibility with **[vLLM](https://docs.vllm.ai/)** docs for your `vLLM` version.

### 3.2 vLLM / FlashAttention / OpenAI client

Versions in this repo were exercised with **`vLLM` 0.20.x nightlies**; pin explicitly if you want bit-for-bit reproduce:

```bash
./.venv-dflash/bin/python -m pip install vllm==<pin> \
  --extra-index-url https://pypi.org/simple
```

If launch scripts use **`--attention-backend flash_attn`**, ensure **FlashAttention 2** is available for your Torch/CUDA pairing (often `pip install flash-attn`; build requirements are strict—see upstream FlashAttention README).

**OpenAI-compatible client** used by benchmarks and optional app-side calls:

```bash
./.venv-dflash/bin/python -m pip install openai
```

Alternatively install from **`requirements-dflash.in`** comments + lockfile if you introduce one locally.

### 3.4 AWQ + DFlash dtype patch

`run_vllm_dflash_awq.sh` runs **`scripts/patch_vllm_qwen3_dflash_dtype.py`** before `serve` once per environment; **idempotent** (safe repeat). Re-run after reinstalling/upgrading **`vLLM`** in `.venv-dflash`.

### 3.5 Hugging Face models

Caches default to **`~/.cache/huggingface`**. Optionally:

```bash
export HF_TOKEN=...
```

Prefetch (optional):

```bash
python -c "from huggingface_hub import snapshot_download as s;\
  s('QuantTrio/Qwen3.5-4B-AWQ');\
  s('z-lab/Qwen3.5-4B-DFlash')"
```

---

## 4. Quick verification

```bash
# Inference API (requires GPU + .venv-dflash serve already running elsewhere)
CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_awq_nospec.sh   # simpler path
curl -sS http://127.0.0.1:8000/v1/models

# App UI
bash scripts/run_dev.sh
curl -sS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/
```

Benchmark (see `scripts/bench_translate_nvsmi.py`):

```bash
./.venv-dflash/bin/python scripts/bench_translate_nvsmi.py
```

---

Pinning discipline: **`requirements-app.txt`** is checked in as the minimum app deps. **`requirements-dflash`** is deliberately **not fully pinned here**—Torch CUDA index and `vLLM` nightly wheels are machine-dependent; document your chosen **`pip freeze`** in a personal lockfile or internal wiki if CI needs byte reproducibility.
