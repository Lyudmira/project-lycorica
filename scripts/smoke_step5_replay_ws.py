#!/usr/bin/env python3
"""
Plan Step 5: replay emits audio_chunk_tick ticks in real time (+ start/finish envelopes).

Creates a ~2 second silent WAV under data/audio/__smoke_replay.wav (gitignored pattern)
unless --use-existing PATH is passed, then verifies seq monotonic and audio_replay_finished.

Usage:
  uvicorn backend.main:app --host 127.0.0.1 --port 8080 &
  python scripts/smoke_step5_replay_ws.py --port 8080
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parent.parent
SMOKE_NAME = "__smoke_replay.wav"


def ensure_smoke_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono",
        "-t",
        "2",
        "-acodec",
        "pcm_s16le",
        str(path),
    ]
    subprocess.run(cmd, check=True)


async def smoke(host: str, port: int, wav_rel: str) -> int:
    uri = f"ws://{host}:{port}/ws/session"
    seq_prev = -1
    saw_finished = False
    file_name = wav_rel.split("/")[-1]

    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps({"type": "start_replay", "file": file_name}))
        deadline = asyncio.get_running_loop().time() + 30.0
        while asyncio.get_running_loop().time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
            except asyncio.TimeoutError:
                print("FAIL recv timeout mid-stream", file=sys.stderr)
                return 4
            msg = json.loads(raw)
            t = msg.get("type")
            if t == "audio_replay_started":
                continue
            if t == "audio_chunk_tick":
                seq = msg.get("seq")
                if not isinstance(seq, int):
                    print("FAIL bad seq:", msg, file=sys.stderr)
                    return 3
                if seq_prev >= 0 and seq != seq_prev + 1:
                    print("FAIL seq gap", seq_prev, seq, file=sys.stderr)
                    return 2
                seq_prev = seq
            elif t == "audio_replay_finished":
                saw_finished = True
                chunks = msg.get("chunks")
                if chunks is not None and seq_prev >= 0 and chunks != seq_prev + 1:
                    print(
                        "WARN chunks field vs last seq:",
                        chunks,
                        seq_prev,
                    )
                break
            elif t == "error":
                print("FAIL server error:", msg, file=sys.stderr)
                return 5

        if seq_prev < 0:
            print("FAIL never saw chunk ticks", file=sys.stderr)
            return 6
        if not saw_finished:
            print("FAIL never saw audio_replay_finished", file=sys.stderr)
            return 7

    print("OK step5 replay clock (ticks + finished)")
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument(
        "--use-existing",
        help="Reuse this existing wav under data/audio/ (basename only)",
    )
    args = p.parse_args()

    if args.use_existing:
        rel_name = Path(args.use_existing).name
    else:
        path = ROOT / "data/audio" / SMOKE_NAME
        ensure_smoke_wav(path)
        rel_name = SMOKE_NAME

    code = asyncio.run(smoke(args.host, args.port, rel_name))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
