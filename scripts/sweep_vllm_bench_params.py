#!/usr/bin/env python3
"""Restart vLLM (AWQ + DFlash) under several flag combinations and benchmark each.

The OpenAI client script only measures whatever server is up; changing vLLM throughput
requires a new ``vllm serve`` process. This driver:

  1. Runs the idempotent dtype patch (same as ``run_vllm_dflash_awq.sh``).
  2. Starts ``vllm serve`` with a concrete argv (no shell) for one grid cell.
  3. Waits until ``GET /v1/models`` returns 200.
  4. Calls ``run_bench`` from ``bench_translate_nvsmi.py`` (same text + warmup defaults).
  5. Terminates the server and moves on.

Usage (ensure ``--port`` … ``--port+N-1`` are free for ``N`` GPUs; unset tight ``CUDA_VISIBLE_DEVICES`` unless you mean to hide GPUs from the host):

  .venv-dflash/bin/python scripts/sweep_vllm_bench_params.py
  .venv-dflash/bin/python scripts/sweep_vllm_bench_params.py --grid factorial --output /tmp/sweep.csv
  .venv-dflash/bin/python scripts/sweep_vllm_bench_params.py \\
    --grid no_eager_matrix --cuda-devices 0,1 --port 8000 -o /tmp/sweep.csv

``--cuda-devices 0,1`` runs two worker threads: configs at indices 0,2,4,... use GPU 0 and
``--port``, indices 1,3,5,... use GPU 1 and ``--port+1`` (each server still sees a single
GPU in its child process). More than two devices are round-robin across
``port, port+1, ...``.

``--grid default`` runs a small one-at-a-time ablation plus a combined \"fast\" profile.
``--grid factorial`` crosses eager × (4096 vs 8192 ctx) × (spec 8 vs 15) = 8 starts.
``--grid no_eager_matrix`` runs seven **all-no-eager** cells (ctx × spec × util) with vLLM
default ``max_num_seqs`` to see which combinations boot without extra flags.

Without ``--enforce-eager``, vLLM may enable CUDA graph capture; on Qwen3.5 + DFlash the
engine then needs enough **Mamba cache** slots for ``max_num_seqs`` (default 256). At
``--gpu-memory-utilization 0.82`` this can **fail immediately** with
``ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (...)`` — the API
never comes up, so a naïve health loop looks like a \"timeout\". The sweep lowers
``--max-num-seqs`` for those cells when needed (see ``VllmDflashConfigs.max_num_seqs``).
Each server start logs stdout/stderr under ``/tmp/vllm_sweep_<name>.log``.

Depends on the same venv as ``run_vllm_dflash_awq.sh``; health probe uses stdlib ``urllib``.

Comments in English per repo convention.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import importlib.util
import json
import os
import re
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
# When CUDA graphs are on, vLLM ties max_num_seqs to Mamba cache blocks; low gpu util can cap blocks < 256.
# Error seen: max_num_seqs (256) exceeds available Mamba cache blocks (235).
NO_EAGER_SAFE_MAX_NUM_SEQS = 235


@dataclasses.dataclass
class VllmDflashConfigs:
    name: str
    enforce_eager: bool
    max_model_len: int
    max_num_batched_tokens: int
    num_speculative_tokens: int
    gpu_memory_utilization: float
    # If set, passed as --max-num-seqs (required for some no-eager + low gpu util combos).
    max_num_seqs: int | None = None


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
        ]
    )
    if cfg.max_num_seqs is not None:
        cmd.extend(["--max-num-seqs", str(cfg.max_num_seqs)])
    cmd.extend(
        [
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


def _log_stem(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)[:120]


def _read_tail(path: Path, max_bytes: int = 16000) -> str:
    if not path.is_file():
        return ""
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    return data.decode("utf-8", errors="replace")


def _parse_cuda_devices(s: str) -> list[int]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        return [0]
    return [int(p, 10) for p in parts]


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
        dataclasses.replace(
            b,
            name="ablate_no_enforce_eager",
            enforce_eager=False,
            max_num_seqs=NO_EAGER_SAFE_MAX_NUM_SEQS,
        ),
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
                        max_num_seqs=NO_EAGER_SAFE_MAX_NUM_SEQS if not eager else None,
                    )
                )
    return out


def no_eager_matrix_grid() -> list[VllmDflashConfigs]:
    """No ``--enforce-eager``; ``max_num_seqs`` left at vLLM default (typically 256).

    Seven user-specified cells; ``max_num_seqs`` is unset (vLLM default). Rows at util
    0.82 may crash with ``max_num_seqs exceeds ... Mamba cache blocks`` before HTTP ready.
    """

    def ne(
        name: str, mlen: int, spec: int, util: float
    ) -> VllmDflashConfigs:
        return VllmDflashConfigs(
            name=name,
            enforce_eager=False,
            max_model_len=mlen,
            max_num_batched_tokens=mlen,
            num_speculative_tokens=spec,
            gpu_memory_utilization=util,
            max_num_seqs=None,
        )

    return [
        ne("ne_8192_spec15_util088", 8192, 15, 0.88),
        ne("ne_4096_spec15_util088", 4096, 15, 0.88),
        ne("ne_8192_spec8_util088", 8192, 8, 0.88),
        ne("ne_8192_spec15_util082", 8192, 15, 0.82),
        ne("ne_4096_spec8_util088", 4096, 8, 0.88),
        ne("ne_4096_spec15_util082", 4096, 15, 0.82),
        ne("ne_8192_spec8_util082", 8192, 8, 0.82),
    ]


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
        "max_num_seqs": "" if cfg.max_num_seqs is None else cfg.max_num_seqs,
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
    log_dir: Path,
    cuda_visible_devices: str | None = None,
    nvsmi_physical_gpu_index: int | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    env = os.environ.copy()
    _maybe_hf_home(env)
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    else:
        env.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    env.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
    )

    _run_patch()
    argv = _build_argv(cfg, bind_host, port)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"vllm_sweep_{_log_stem(cfg.name)}.log"
    log_fp = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        argv,
        cwd=str(ROOT),
        env=env,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
    )
    base_url = f"http://127.0.0.1:{port}/v1"
    if nvsmi_physical_gpu_index is not None:
        nvsmi_i = nvsmi_physical_gpu_index
    else:
        cvd = env.get("CUDA_VISIBLE_DEVICES", "0")
        nvsmi_i = int(str(cvd).split(",")[0].strip())
    try:
        if not _wait_ready(base_url, ready_timeout):
            log_fp.flush()
            tail = _read_tail(log_path)
            code = proc.poll()
            if code is not None:
                return (
                    None,
                    f"vLLM exited before ready (exit {code}). Log: {log_path}\n--- tail ---\n{tail}",
                )
            return (
                None,
                f"server did not become ready (timeout). Log: {log_path}\n--- tail ---\n{tail}",
            )
        try:
            report = dict(
                bench_mod.run_bench(
                    base_url=base_url,
                    model=SERVED_MODEL,
                    text=bench_mod.DEFAULT_BENCH_TEXT,
                    gpu_index=nvsmi_i,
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
        log_fp.flush()
        log_fp.close()


def main() -> int:
    p = argparse.ArgumentParser(description="Sweep vLLM DFlash+AWQ flags and run bench_translate_nvsmi.")
    p.add_argument(
        "--grid",
        choices=("default", "factorial", "no_eager_matrix"),
        default="default",
    )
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
    p.add_argument(
        "--log-dir",
        type=Path,
        default=Path("/tmp"),
        help="Per-cell vLLM stdout/stderr (default /tmp).",
    )
    p.add_argument(
        "--cuda-devices",
        default="0",
        help="Comma-separated physical GPU indices. Multiple values run workers in parallel "
        "(round-robin configs); vLLM uses port, port+1, ... per GPU.",
    )
    args = p.parse_args()

    try:
        cuda_devs = _parse_cuda_devices(args.cuda_devices)
    except ValueError:
        print("invalid --cuda-devices (expect comma-separated ints)", file=sys.stderr)
        return 2

    if not VENV_PY.is_file():
        print("missing .venv-dflash; run SETUP_ENVS first", file=sys.stderr)
        return 1

    if args.grid == "default":
        grids: Sequence[VllmDflashConfigs] = default_grid()
    elif args.grid == "factorial":
        grids = factorial_grid()
    else:
        grids = no_eager_matrix_grid()

    bench_mod = _load_bench_module()
    dry_gpu = not args.nvsmi
    fieldnames = [
        "name",
        "enforce_eager",
        "max_model_len",
        "max_num_batched_tokens",
        "num_speculative_tokens",
        "gpu_memory_utilization",
        "max_num_seqs",
        "wall_total_sec",
        "ttft_sec",
        "completion_tokens",
        "tok_s_e2e",
        "tok_s_decode",
        "error",
    ]
    rows: list[dict[str, Any]] = []

    def run_cell(
        order_idx: int,
        cfg: VllmDflashConfigs,
        phys_gpu: int,
        port: int,
    ) -> tuple[int, dict[str, Any]]:
        print(
            f"\n=== [cuda:{phys_gpu} :{port}] {cfg.name} "
            f"(cell {order_idx + 1}/{len(grids)}) ===",
            flush=True,
        )
        report, err = run_one(
            cfg,
            bind_host=args.bind_host,
            port=port,
            ready_timeout=args.ready_timeout,
            dry_gpu=dry_gpu,
            max_tokens=args.max_tokens,
            warmup_rounds=args.warmup_rounds,
            bench_mod=bench_mod,
            log_dir=args.log_dir,
            cuda_visible_devices=str(phys_gpu),
            nvsmi_physical_gpu_index=phys_gpu,
        )
        row = _row_dict(cfg, report, err)
        if err:
            print(f"ERROR [cuda:{phys_gpu}] {cfg.name}: {err}", file=sys.stderr, flush=True)
        else:
            print(
                f"[cuda:{phys_gpu}] wall={row['wall_total_sec']} ttft={row['ttft_sec']} "
                f"tok_s_e2e={row['tok_s_e2e']} tok_s_decode={row['tok_s_decode']}",
                flush=True,
            )
        return order_idx, row

    if len(cuda_devs) == 1:
        for i, cfg in enumerate(grids):
            _, row = run_cell(i, cfg, cuda_devs[0], args.port)
            rows.append(row)
    else:
        buckets: dict[int, list[tuple[int, VllmDflashConfigs]]] = {d: [] for d in cuda_devs}
        for i, cfg in enumerate(grids):
            gpu_assign = cuda_devs[i % len(cuda_devs)]
            buckets[gpu_assign].append((i, cfg))

        def worker(
            phys: int, work: list[tuple[int, VllmDflashConfigs]], port: int
        ) -> list[tuple[int, dict[str, Any]]]:
            acc: list[tuple[int, dict[str, Any]]] = []
            for order_idx, cfg in work:
                acc.append(run_cell(order_idx, cfg, phys, port))
            return acc

        merged: dict[int, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(cuda_devs)) as pool:
            futs = []
            for j, dev in enumerate(cuda_devs):
                p = args.port + j
                futs.append(pool.submit(worker, dev, buckets[dev], p))
            for fut in concurrent.futures.as_completed(futs):
                for order_idx, row in fut.result():
                    merged[order_idx] = row
        rows = [merged[i] for i in range(len(grids))]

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
