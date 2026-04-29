#!/usr/bin/env python3
"""
Step 4 acceptance (plan): channels=1, 16 kHz, 16-bit PCM, duration within 30–60 s.

Usage:
  python scripts/verify_step4_audio.py data/audio/zh_clear.wav ...
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path


EXPECTED_CHANNELS = 1
EXPECTED_SR = 16000
EXPECTED_SAMPWIDTH = 2
DURATION_MIN = 30.0
DURATION_MAX = 60.0


def check(path: Path) -> tuple[bool, str]:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        frames = w.getnframes()
        dur = frames / sr if sr else 0.0
    if ch != EXPECTED_CHANNELS:
        return False, f"channels {ch}, want {EXPECTED_CHANNELS}"
    if sr != EXPECTED_SR:
        return False, f"sample_rate {sr}, want {EXPECTED_SR}"
    if sw != EXPECTED_SAMPWIDTH:
        return False, f"sample_width {sw}, want {EXPECTED_SAMPWIDTH}"
    if dur < DURATION_MIN or dur > DURATION_MAX:
        return (
            False,
            f"duration_sec {dur:.2f}, want [{DURATION_MIN}, {DURATION_MAX}]",
        )
    return True, f"{path.name}: ok ({dur:.1f}s, {sr}Hz, mono, s16)"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("wav", nargs="+", help="PCM WAV paths")
    args = p.parse_args()
    failed = False
    for wav in args.wav:
        path = Path(wav)
        if not path.is_file():
            print(f"missing file: {path}", file=sys.stderr)
            failed = True
            continue
        ok, msg = check(path)
        print(msg if ok else f"{path}: FAIL {msg}")
        if not ok:
            failed = True
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
