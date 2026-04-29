#!/usr/bin/env python3
"""
Step 6: smoke-test streamed translation against local vLLM OpenAI API.

Run vLLM first, e.g.:
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash.sh

AWQ main + same DFlash draft (often fits 12GB when BF16 does not):
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_vllm_dflash_awq.sh
  # Optional: VLLM_MAX_MODEL_LEN=8192 VLLM_NUM_SPECULATIVE_TOKENS=15 ... if VRAM allows
  .venv-dflash/bin/python scripts/test_translate.py --model QuantTrio/Qwen3.5-4B-AWQ

Then:
  .venv-dflash/bin/python scripts/test_translate.py
"""

from __future__ import annotations

import argparse
import time

from openai import OpenAI


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="vLLM OpenAI-compatible endpoint",
    )
    p.add_argument(
        "--model",
        default="Qwen/Qwen3.5-4B",
        help=(
            "OpenAI model id = vLLM served name; use QuantTrio/Qwen3.5-4B-AWQ with run_vllm_dflash_awq.sh"
        ),
    )
    args = p.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")

    prompt = """Translate the following Chinese sentence into natural English.
Only output the translation, no explanation.

Chinese: 我想咨询一下学校的支持服务和可以申请的资源。
English:"""

    t0 = time.perf_counter()
    first_time: float | None = None
    chunks: list[str] = []

    stream = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=128,
        stream=True,
    )

    for event in stream:
        delta = ""
        choices = getattr(event.choices[0], "delta", None)
        if choices is not None:
            delta = getattr(choices, "content", None) or ""
        if delta:
            if first_time is None:
                first_time = time.perf_counter()
            chunks.append(delta)
            print(delta, end="", flush=True)

    t1 = time.perf_counter()
    print("\n---")
    print(
        "first_token_ms:",
        None if first_time is None else round((first_time - t0) * 1000, 1),
    )
    print("total_ms:", round((t1 - t0) * 1000, 1))
    print("chars:", len("".join(chunks)))


if __name__ == "__main__":
    main()
