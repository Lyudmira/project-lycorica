#!/usr/bin/env python3
"""Offline ASR experiment using `qwen-asr` (not installable alongside this repo's vLLM pins)."""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import soundfile as sf


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("wav", help="16k mono int16 WAV (or resampled by soundfile -> model SR expectations)")
    p.add_argument(
        "--model",
        default=os.environ.get("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B"),
    )
    p.add_argument("--device", default=os.environ.get("QWEN_ASR_DEVICE_MAP", "cuda:0"))
    p.add_argument("--language", default=os.environ.get("QWEN_ASR_LANGUAGE", ""))
    args = p.parse_args()

    import torch
    from qwen_asr import Qwen3ASRModel

    lang = args.language.strip() or None

    t0 = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=args.device,
        max_inference_batch_size=1,
        max_new_tokens=512,
        trust_remote_code=True,
    )
    t1 = time.perf_counter()
    pcm, sr = sf.read(args.wav, dtype="float32", always_2d=False)
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    if sr != 16000:
        print(f"warning: sample rate is {sr}, Qwen3-ASR examples use 16k; resample for production.")
    t2 = time.perf_counter()
    results = model.transcribe(audio=(pcm.astype(np.float32), int(sr)), language=lang)
    t3 = time.perf_counter()
    print("language:", getattr(results[0], "language", "?"))
    print("text:", results[0].text)
    print(f"load_s: {t1 - t0:.2f} read_s: {t2 - t1:.3f} asr_s: {t3 - t2:.2f}")


if __name__ == "__main__":
    main()
