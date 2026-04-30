"""FFmpeg helpers for chunked media → 16 kHz mono WAV bytes (vLLM ASR input)."""

from __future__ import annotations

import subprocess
from pathlib import Path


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
