#!/usr/bin/env python3
"""
Chunk French_example.mp3 at repo root (or any media): each chunk -> Qwen3-ASR (vLLM)
-> AWQ Qwen3.5 + DFlash (vLLM) English translation.

Requires two running servers:
  - ASR:  scripts/run_vllm_qwen3_asr.sh   (default http://127.0.0.1:8001/v1)
  - Text: scripts/run_vllm_dflash_awq.sh (default http://127.0.0.1:8000/v1)

Example:
  CUDA_VISIBLE_DEVICES=1 bash scripts/run_vllm_qwen3_asr.sh &
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh &
  .venv-dflash/bin/python scripts/pipeline_french_mp3_asr_translate.py \\
    --input ./French_example.mp3 --chunk-seconds 30
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
def media_duration_seconds(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    )
    return float(out.strip())


def extract_wav_chunk(path: Path, start_sec: float, duration_sec: float) -> bytes:
    return subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            str(start_sec),
            "-i",
            str(path),
            "-t",
            str(duration_sec),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-f",
            "wav",
            "pipe:1",
        ]
    )


def wait_models(url: str, name: str, timeout: float = 600.0) -> None:
    import urllib.error
    import urllib.request

    deadline = time.monotonic() + timeout
    # noqa: S310 — local vLLM health check only
    req_url = url.replace("/v1", "/v1/models") if url.endswith("/v1") else url.rstrip("/") + "/models"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(req_url, timeout=3) as r:
                if r.status == 200:
                    print(f"[ok] {name} {req_url}", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(3.0)
    print(f"[fail] {name} not ready: {req_url}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=REPO_ROOT / "French_example.mp3")
    p.add_argument("--chunk-seconds", type=float, default=30.0)
    p.add_argument("--asr-base-url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--trl-base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--asr-model", default="Qwen/Qwen3-ASR-1.7B")
    p.add_argument(
        "--trl-model",
        default="QuantTrio/Qwen3.5-4B-AWQ",
        help="Must match run_vllm_dflash_awq.sh served id",
    )
    p.add_argument(
        "--max-chunks",
        type=int,
        default=0,
        help="0 = all chunks; else stop after N (smoke test)",
    )
    p.add_argument("--skip-wait", action="store_true", help="Do not poll /v1/models")
    args = p.parse_args()

    if not args.input.is_file():
        print(f"missing input: {args.input}", file=sys.stderr)
        sys.exit(1)

    if not args.skip_wait:
        wait_models(args.asr_base_url, "asr")
        wait_models(args.trl_base_url, "translate")

    asr = OpenAI(base_url=args.asr_base_url, api_key="EMPTY")
    trl = OpenAI(base_url=args.trl_base_url, api_key="EMPTY")

    total_dur = media_duration_seconds(args.input)
    print(
        json.dumps(
            {
                "input": str(args.input),
                "duration_sec": round(total_dur, 2),
                "chunk_sec": args.chunk_seconds,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    idx = 0
    t_off = 0.0
    while t_off < total_dur - 1e-3:
        dur = min(args.chunk_seconds, total_dur - t_off)
        t0 = time.perf_counter()
        wav = extract_wav_chunk(args.input, t_off, dur)
        bio = BytesIO(wav)
        bio.name = f"chunk_{idx:04d}.wav"

        tr_asr0 = time.perf_counter()
        tr = asr.audio.transcriptions.create(model=args.asr_model, file=bio)
        tr_asr1 = time.perf_counter()
        asr_text = (tr.text or "").strip()

        if not asr_text:
            print(f"[chunk {idx}] empty ASR at {t_off:.1f}s, skipping translate", flush=True)
        else:
            prompt = f"""Translate the following French text into natural English.
Only output the translation, no explanation.

French:
{asr_text}

English:"""
            tr_tr0 = time.perf_counter()
            comp = trl.chat.completions.create(
                model=args.trl_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=512,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            tr_tr1 = time.perf_counter()
            en = (comp.choices[0].message.content or "").strip()
            print(
                json.dumps(
                    {
                        "chunk": idx,
                        "start_sec": round(t_off, 2),
                        "asr_ms": round((tr_asr1 - tr_asr0) * 1000, 1),
                        "trl_ms": round((tr_tr1 - tr_tr0) * 1000, 1),
                        "ffmpeg_extract_ms": round((tr_asr0 - t0) * 1000, 1),
                        "asr_text": asr_text,
                        "english": en,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

        idx += 1
        t_off += args.chunk_seconds
        if args.max_chunks and idx >= args.max_chunks:
            break

    print(f"[done] chunks_processed={idx}", flush=True)


if __name__ == "__main__":
    main()
