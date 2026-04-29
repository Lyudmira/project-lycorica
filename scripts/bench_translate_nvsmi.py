#!/usr/bin/env python3
"""
Reproducible translation + wall-clock time and GPU telemetry (polling nvidia-smi).

Run local vLLM first, e.g.:
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh

Then:
  .venv-dflash/bin/python scripts/bench_translate_nvsmi.py
  .venv-dflash/bin/python scripts/bench_translate_nvsmi.py --text-path my.txt

Metrics:
  - Wall time: total request, time to first streaming token (TTFT).
  - GPU (per sample): utilization.gpu (SM activity %), utilization.memory
    (memory controller busy %; correlates with DRAM bandwidth use on many drivers),
    memory.used MiB.

By default one **warmup** completion (same prompt as the timed run) is drained first so the
recorded sample is not the process's first real generation (JIT, kernels, caches). Use
``--warmup-rounds 0`` for an explicit cold capture.

Depends: ``openai``; ``nvidia-smi`` on PATH for sampling (skipped if unavailable).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "QuantTrio/Qwen3.5-4B-AWQ"

DEFAULT_BENCH_TEXT = """Prime Minister, I've had another word with her. To put it simply, Prime Minister, certain informal discussions took place involving a full and frank exchange of views out of which there arose a series of proposals which on examination proved to indicate certain promising lines of inquiry which when pursued led to the realization that the alternative courses of action might in fact in certain circumstances be susceptible of discreet modification leading to a reappraisal of the original areas of difference and pointing the way to encouraging possibilities of compromise and cooperation which if bilaterally implemented with appropriate give and take on both sides might if the climate were right have a reasonable possibility at the end of the day of leading rightly or wrongly to a mutually satisfactory resolution"""


@dataclass
class GpuSampleRow:
    t_rel_sec: float
    sm_util_pct: float | None
    memory_ctrl_util_pct: float | None
    mem_used_mib: float | None


def _parse_nvsmi_csv_line(line: str) -> tuple[float | None, float | None, float | None]:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        return None, None, None

    def fnum(s: str) -> float | None:
        s = re.sub(r"\s+[KMG]?iB\s*$", "", s, flags=re.I)
        if not s or s.upper() == "[N/A]":
            return None
        m = re.search(r"-?\d+(\.\d+)?", s)
        return float(m.group()) if m else None

    return fnum(parts[0]), fnum(parts[1]), fnum(parts[2])


def nvsmi_snapshot(gpu_index: int) -> tuple[float | None, float | None, float | None]:
    cp = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used",
            "-i",
            str(gpu_index),
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if cp.returncode != 0 or not (cp.stdout or "").strip():
        return None, None, None
    line = cp.stdout.strip().splitlines()[0]
    return _parse_nvsmi_csv_line(line)


def _stats(xs: list[float]) -> dict[str, float]:
    return {
        "min": min(xs),
        "max": max(xs),
        "mean": float(statistics.mean(xs)),
    }


class GpuPoller:
    """Background interval sampling; ``t_rel_sec`` is seconds since ``start()``."""

    def __init__(self, gpu_index: int, interval_sec: float) -> None:
        self._gpu_index = gpu_index
        self._interval_sec = interval_sec
        self._stop = threading.Event()
        self.rows: list[GpuSampleRow] = []
        self._t0 = 0.0
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            t_iter0 = time.perf_counter()
            gu, mc, mm = nvsmi_snapshot(self._gpu_index)
            self.rows.append(
                GpuSampleRow(
                    t_rel_sec=time.perf_counter() - self._t0,
                    sm_util_pct=gu,
                    memory_ctrl_util_pct=mc,
                    mem_used_mib=mm,
                )
            )
            elapsed = time.perf_counter() - t_iter0
            wait = max(0.0, self._interval_sec - elapsed)
            self._stop.wait(timeout=wait)

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self, join_timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)

    def aggregate(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "poll_interval_sec": self._interval_sec,
            "sample_count": len(self.rows),
        }
        for name, attr in (
            ("sm_util_pct", "sm_util_pct"),
            ("memory_ctrl_util_pct", "memory_ctrl_util_pct"),
            ("mem_used_mib", "mem_used_mib"),
        ):
            xs = [float(getattr(r, attr)) for r in self.rows if getattr(r, attr) is not None]
            if xs:
                out[name] = _stats(xs)
            else:
                out[name] = None
        out["samples_last5"] = [asdict(r) for r in self.rows[-5:]]
        return out


def _open_chat_stream(client: Any, *, model: str, prompt: str, max_tokens: int) -> Any:
    try:
        return client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    except TypeError:
        return client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=max_tokens,
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )


def _drain_chat_stream(stream: Any) -> None:
    for _ev in stream:
        pass


def run_bench(
    *,
    base_url: str,
    model: str,
    text: str,
    gpu_index: int,
    poll_interval_sec: float,
    max_tokens: int,
    dry_gpu: bool,
    warmup_rounds: int,
) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key="EMPTY")
    prompt = (
        "Translate the following English into natural, fluent Chinese. "
        "Output only the Chinese translation, no explanation or thinking.\n\n"
        + text
    )

    for _ in range(max(0, warmup_rounds)):
        _drain_chat_stream(_open_chat_stream(client, model=model, prompt=prompt, max_tokens=max_tokens))

    poller: GpuPoller | None = None
    if not dry_gpu:
        poller = GpuPoller(gpu_index, poll_interval_sec)
        poller.start()

    t_wall0 = time.perf_counter()
    first_tt: float | None = None
    acc = ""

    usage_last: dict[str, int] | None = None

    stream = _open_chat_stream(client, model=model, prompt=prompt, max_tokens=max_tokens)

    for ev in stream:
        u = getattr(ev, "usage", None)
        if u is not None:
            try:
                usage_last = {
                    "prompt_tokens": int(u.prompt_tokens),
                    "completion_tokens": int(u.completion_tokens),
                    "total_tokens": int(u.total_tokens),
                }
            except (AttributeError, TypeError, ValueError):
                usage_last = None
        delta = ""
        try:
            ch = ev.choices[0].delta.content
            if ch:
                delta = ch
        except (AttributeError, IndexError):
            pass
        if first_tt is None and delta:
            first_tt = time.perf_counter()
        acc += delta

    t_wall1 = time.perf_counter()

    wall = t_wall1 - t_wall0
    ttft = (first_tt - t_wall0) if first_tt is not None else None

    if poller is not None:
        poller.stop()

    gpu_block: dict[str, Any]
    if poller is None:
        gpu_block = {"skipped": True, "reason": "--dry-gpu"}
    elif not poller.rows:
        gpu_block = {"skipped": True, "reason": "no samples"}
    else:
        gpu_block = poller.aggregate()
        gpu_block["skipped"] = False

    ct = usage_last["completion_tokens"] if usage_last else None
    pt = usage_last["prompt_tokens"] if usage_last else None
    decode_wall = wall - ttft if ttft is not None else None
    tokens_per_sec_e2e = (ct / wall) if (ct is not None and wall > 0) else None
    tokens_per_sec_decode = (
        (ct / decode_wall)
        if (ct is not None and decode_wall is not None and decode_wall > 0)
        else None
    )

    result: dict[str, Any] = {
        "wall_total_sec": wall,
        "ttft_sec": ttft,
        "output_chars": len(acc),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": usage_last["total_tokens"] if usage_last else None,
        "completion_tokens_per_sec_e2e": tokens_per_sec_e2e,
        "completion_tokens_per_sec_decode_phase": tokens_per_sec_decode,
        "gpu_index": gpu_index,
        **gpu_block,
        "benchmark": {
            "base_url": base_url,
            "model": model,
            "prompt_chars": len(prompt),
            "max_tokens": max_tokens,
            "thinking_disabled": True,
            "warmup_rounds": warmup_rounds,
        },
    }
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Bench translation latency + GPU telemetry.")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--text-path", type=Path, help="Optional UTF-8 file; overrides embedded default text.")
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument(
        "--poll-interval-ms",
        type=float,
        default=100.0,
        help="nvidia-smi sampling cadence.",
    )
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument(
        "--warmup-rounds",
        type=int,
        default=1,
        help="Drain this many streaming completions (same prompt) before the timed run; 0 = cold.",
    )
    p.add_argument("--dry-gpu", action="store_true", help="Skip nvidia-smi polling.")
    p.add_argument("--json", action="store_true", help="Print JSON only.")
    args = p.parse_args()

    text = args.text_path.read_text(encoding="utf-8").strip() if args.text_path else DEFAULT_BENCH_TEXT
    interval = max(0.02, args.poll_interval_ms / 1000.0)

    try:
        report = run_bench(
            base_url=args.base_url,
            model=args.model,
            text=text,
            gpu_index=args.gpu_index,
            poll_interval_sec=interval,
            max_tokens=args.max_tokens,
            dry_gpu=args.dry_gpu,
            warmup_rounds=args.warmup_rounds,
        )
    except Exception as ex:  # noqa: BLE001
        print(ex, file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("--- benchmark (local OpenAI-compatible) ---")
    wr = (report.get("benchmark") or {}).get("warmup_rounds")
    if wr is not None:
        print(f"warmup_rounds:  {wr}")
    print(f"wall_total_sec: {report['wall_total_sec']:.4f}")
    if report.get("ttft_sec") is not None:
        print(f"ttft_sec:       {report['ttft_sec']:.4f}")
    print(f"output_chars:   {report['output_chars']}")
    if report.get("completion_tokens") is not None:
        print(
            f"tokens(prompt/completion/total): {report.get('prompt_tokens')}/"
            f"{report.get('completion_tokens')}/{report.get('total_tokens')}"
        )
        e2e = report.get("completion_tokens_per_sec_e2e")
        dec = report.get("completion_tokens_per_sec_decode_phase")
        if e2e is not None:
            print(f"completion_tokens/s (end-to-end): {e2e:.2f}")
        if dec is not None:
            print(
                "completion_tokens/s (decode phase, after first streamed token delta): "
                f"{dec:.2f}"
            )

    gpu = report
    print("--- gpu (polling nvidia-smi) ---")
    if gpu.get("skipped"):
        print(f"skipped: {gpu.get('reason')}")
    else:
        print(f"samples:        {gpu.get('sample_count')}")
        print(f"interval_sec:   {gpu.get('poll_interval_sec')}")
        print("Note: utilization.gpu ~= SM kernels; utilization.memory ~= DRAM controller busy %.")
        sm = gpu.get("sm_util_pct")
        mc = gpu.get("memory_ctrl_util_pct")
        mem = gpu.get("mem_used_mib")
        if sm:
            print(f"sm_pct    min/max/mean: {sm['min']:.1f} / {sm['max']:.1f} / {sm['mean']:.1f}")
        else:
            print("sm_pct:        (no usable samples)")
        if mc:
            print(f"dram_pct  min/max/mean: {mc['min']:.1f} / {mc['max']:.1f} / {mc['mean']:.1f}")
        else:
            print("dram_pct:      (no usable samples)")
        if mem:
            print(f"mem_MiB   min/max/mean: {mem['min']:.0f} / {mem['max']:.0f} / {mem['mean']:.0f}")


if __name__ == "__main__":
    main()
