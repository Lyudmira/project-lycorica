#!/usr/bin/env python3
"""Restart vLLM (AWQ + DFlash) under several flag combinations and benchmark each.

The OpenAI client script only measures whatever server is up; changing vLLM throughput
requires a new ``vllm serve`` process. This driver:

  1. Runs the idempotent dtype patch (same as ``run_vllm_dflash_awq.sh``).
  2. Starts ``vllm serve`` with a concrete argv (no shell) for one grid cell.
  3. Waits until ``GET /v1/models`` returns 200.
  4. Calls ``run_bench`` from ``bench_translate_nvsmi.py`` (same text + warmup defaults).
  5. Terminates the server and moves on.

Usage (stop any other vLLM on the chosen port first):

  .venv-dflash/bin/python scripts/sweep_vllm_bench_params.py
  .venv-dflash/bin/python scripts/sweep_vllm_bench_params.py --grid factorial --output /tmp/sweep.csv

``--grid default`` runs a small one-at-a-time ablation plus a combined \"fast\" profile.
``--grid factorial`` crosses eager × (4096 vs 8192 ctx) × (spec 8 vs 15) = 8 starts.

Depends on the same venv as ``run_vllm_dflash_awq.sh`` and on ``requests`` only for the
health probe uses stdlib ``urllib``.

Comments in English per repo convention.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
VENV_BIN = ROOT / ".venv-dflash" / "bin"
VENV_PY = VENV_BIN / "python"
VENV_VLLM = VENV_BIN / "vllm"
PATCH_SCRIPT = ROOT / "scripts" / "patch_vllm_qwen3_dflash_dtype.py"
SERVED_MODEL = "QuantTrio/Qwen3.5-4B-AWQ"


@dataclasses.dataclass
class VllmDflashConfigs:
    name: str
    enforce_eager: bool
    max_model_len: int
    max_num_batched_tokens: int
    num_speculative_tokens: int
    gpu_memory_utilization: float


def _load_bench_module():
    path = ROOT / "scripts" / "bench_translate_nvsmi.py"
    name = "_bench_translate_nvsmi_sweep"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _maybe_hf_home(env: dict[str, str]) -> None:
    if env.get("HF_HOME"):
        return
    sibling = ROOT.parent / ".hf_home"
    if sibling.is_dir():
        env["HF_HOME"] = str(sibling.resolve())


def _run_patch() -> None:
    subprocess.run(
        [str(VENV_PY), str(PATCH_SCRIPT)],
        cwd=str(ROOT),
        check=False,
    )


def _build_argv(cfg: VllmDflashConfigs, host: str, port: int) -> list[str]:
    spec = json.dumps(
        {
            "method": "dflash",
            "model": "z-lab/Qwen3.5-4B-DFlash",
            "num_speculative_tokens": cfg.num_speculative_tokens,
        },
        separators=(",", ":"),
    )
    cmd: list[str] = [
        str(VENV_VLLM),
        "serve",
        SERVED_MODEL,
        "--language-model-only",
    ]
    if cfg.enforce_eager:
        cmd.append("--enforce-eager")
    cmd.extend(
        [
            "--dtype",
            "half",
            "--speculative-config",
            spec,
            "--attention-backend",
            "flash_attn",
            "--max-num-batched-tokens",
            str(cfg.max_num_batched_tokens),
            "--max-model-len",
            str(cfg.max_model_len),
            "--gpu-memory-utilization",
            str(cfg.gpu_memory_utilization),
            "--trust-remote-code",
            "--host",
            host,
            "--port",
            str(port),
        ]
    )
    return cmd


def _wait_ready(base: str, timeout_sec: float, interval: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    url = base.rstrip("/") + "/models"
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(interval)
    return False


def _terminate_tree(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()


def default_grid() -> list[VllmDflashConfigs]:
    b = VllmDflashConfigs(
        name="baseline_default_shell_like",
        enforce_eager=True,
        max_model_len=4096,
        max_num_batched_tokens=4096,
        num_speculative_tokens=8,
        gpu_memory_utilization=0.82,
    )
    return [
        b,
        dataclasses.replace(b, name="ablate_no_enforce_eager", enforce_eager=False),
        dataclasses.replace(
            b,
            name="ablate_ctx8192_batch8192",
            max_model_len=8192,
            max_num_batched_tokens=8192,
        ),
        dataclasses.replace(b, name="ablate_spec15", num_speculative_tokens=15),
        dataclasses.replace(b, name="ablate_gpu_util_0_88", gpu_memory_utilization=0.88),
        VllmDflashConfigs(
            name="combo_fast_profile",
            enforce_eager=False,
            max_model_len=8192,
            max_num_batched_tokens=8192,
            num_speculative_tokens=15,
            gpu_memory_utilization=0.88,
        ),
    ]


def factorial_grid() -> list[VllmDflashConfigs]:
    out: list[VllmDflashConfigs] = []
    for eager in (True, False):
        for mlen, btok in ((4096, 4096), (8192, 8192)):
            for spec in (8, 15):
                out.append(
                    VllmDflashConfigs(
                        name=f"eager_{eager}_ctx_{mlen}_bat_{btok}_spec_{spec}",
                        enforce_eager=eager,
                        max_model_len=mlen,
                        max_num_batched_tokens=btok,
                        num_speculative_tokens=spec,
                        gpu_memory_utilization=0.82,
                    )
                )
    return out


def _row_dict(
    cfg: VllmDflashConfigs,
    report: dict[str, Any] | None,
    error: str | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": cfg.name,
        "enforce_eager": cfg.enforce_eager,
        "max_model_len": cfg.max_model_len,
        "max_num_batched_tokens": cfg.max_num_batched_tokens,
        "num_speculative_tokens": cfg.num_speculative_tokens,
        "gpu_memory_utilization": cfg.gpu_memory_utilization,
        "error": error or "",
    }
    if report:
        row["wall_total_sec"] = f'{report["wall_total_sec"]:.4f}'
        row["ttft_sec"] = (
            f'{report["ttft_sec"]:.4f}' if report.get("ttft_sec") is not None else ""
        )
        row["completion_tokens"] = report.get("completion_tokens", "")
        e2e = report.get("completion_tokens_per_sec_e2e")
        dec = report.get("completion_tokens_per_sec_decode_phase")
        row["tok_s_e2e"] = f"{e2e:.2f}" if e2e is not None else ""
        row["tok_s_decode"] = f"{dec:.2f}" if dec is not None else ""
    else:
        row["wall_total_sec"] = ""
        row["ttft_sec"] = ""
        row["completion_tokens"] = ""
        row["tok_s_e2e"] = ""
        row["tok_s_decode"] = ""
    return row


def run_one(
    cfg: VllmDflashConfigs,
    *,
    bind_host: str,
    port: int,
    ready_timeout: float,
    dry_gpu: bool,
    max_tokens: int,
    warmup_rounds: int,
    bench_mod: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    env = os.environ.copy()
    _maybe_hf_home(env)
    env.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    env.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
    )

    _run_patch()
    argv = _build_argv(cfg, bind_host, port)
    proc = subprocess.Popen(
        argv,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{port}/v1"
    try:
        if not _wait_ready(base_url, ready_timeout):
            return None, "server did not become ready (timeout)"
        try:
            report = dict(
                bench_mod.run_bench(
                    base_url=base_url,
                    model=SERVED_MODEL,
                    text=bench_mod.DEFAULT_BENCH_TEXT,
                    gpu_index=0,
                    poll_interval_sec=0.1,
                    max_tokens=max_tokens,
                    dry_gpu=dry_gpu,
                    warmup_rounds=warmup_rounds,
                )
            )
        except Exception as ex:  # noqa: BLE001
            return None, f"bench failed: {ex}"
        return report, None
    finally:
        _terminate_tree(proc)


def main() -> int:
    p = argparse.ArgumentParser(description="Sweep vLLM DFlash+AWQ flags and run bench_translate_nvsmi.")
    p.add_argument("--grid", choices=("default", "factorial"), default="default")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--bind-host",
        default="0.0.0.0",
        help="vLLM --host (health check uses 127.0.0.1:port).",
    )
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--warmup-rounds", type=int, default=1)
    p.add_argument(
        "--nvsmi",
        action="store_true",
        help="Poll nvidia-smi during the timed bench (slower; off by default).",
    )
    p.add_argument("-o", "--output", type=Path, help="Write CSV results here.")
    args = p.parse_args()

    if not VENV_PY.is_file():
        print("missing .venv-dflash; run SETUP_ENVS first", file=sys.stderr)
        return 1

    if args.grid == "default":
        grids: Sequence[VllmDflashConfigs] = default_grid()
    else:
        grids = factorial_grid()

    bench_mod = _load_bench_module()
    dry_gpu = not args.nvsmi
    fieldnames = [
        "name",
        "enforce_eager",
        "max_model_len",
        "max_num_batched_tokens",
        "num_speculative_tokens",
        "gpu_memory_utilization",
        "wall_total_sec",
        "ttft_sec",
        "completion_tokens",
        "tok_s_e2e",
        "tok_s_decode",
        "error",
    ]
    rows: list[dict[str, Any]] = []

    for cfg in grids:
        print(f"\n=== {cfg.name} ===", flush=True)
        report, err = run_one(
            cfg,
            bind_host=args.bind_host,
            port=args.port,
            ready_timeout=args.ready_timeout,
            dry_gpu=dry_gpu,
            max_tokens=args.max_tokens,
            warmup_rounds=args.warmup_rounds,
            bench_mod=bench_mod,
        )
        row = _row_dict(cfg, report, err)
        rows.append(row)
        if err:
            print(f"ERROR: {err}", file=sys.stderr, flush=True)
        else:
            print(
                f"wall={row['wall_total_sec']} ttft={row['ttft_sec']} "
                f"tok_s_e2e={row['tok_s_e2e']} tok_s_decode={row['tok_s_decode']}",
                flush=True,
            )

    w = sys.stdout
    close_out: Any = None
    if args.output:
        close_out = open(args.output, "w", newline="", encoding="utf-8")
        w = close_out
    try:
        wr = csv.DictWriter(w, fieldnames=fieldnames)
        wr.writeheader()
        wr.writerows(rows)
    finally:
        if close_out is not None:
            close_out.close()

    if args.output:
        print(f"\nWrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
