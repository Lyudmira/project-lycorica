#!/usr/bin/env python3
"""
Acceptance for plan Step 2 + Step 3 (protocol + frontend contract).
Expects uvicorn listening; hits /ws/session with start_fake, then ping.

Example:
  uv run / .venv-app/bin/python -m uvicorn backend.main:app --port 8080 &
  python scripts/smoke_step2_ws.py --port 8080
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

import websockets


# fake_session emits (order must hold for MVP debugging):
EXPECTED_FAKE_SEQUENCE = (
    "status",
    "asr_partial",
    "translation_partial",
    "draft_preview",
    "draft_commit",
    "translation_final",
    "metrics",
)


async def main_async(host: str, port: int) -> int:
    uri = f"ws://{host}:{port}/ws/session"
    types: list[str] = []

    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps({"type": "start_fake"}))

        deadline = asyncio.get_running_loop().time() + 8.0
        while asyncio.get_running_loop().time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.5)
            except asyncio.TimeoutError:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                continue
            t = payload.get("type")
            if isinstance(t, str):
                types.append(t)
            if len(types) >= len(EXPECTED_FAKE_SEQUENCE):
                break

        if types[: len(EXPECTED_FAKE_SEQUENCE)] != list(EXPECTED_FAKE_SEQUENCE):
            print(
                "FAIL fake stream types:",
                types,
                "expected prefix",
                list(EXPECTED_FAKE_SEQUENCE),
                file=sys.stderr,
            )
            return 2

        await ws.send(json.dumps({"type": "ping"}))
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
        except asyncio.TimeoutError:
            print("FAIL pong timeout", file=sys.stderr)
            return 3
        pong = json.loads(raw)
        if pong.get("type") != "pong":
            print("FAIL pong payload:", pong, file=sys.stderr)
            return 4

    print("OK step2/step3 websocket contract (fake prefix + pong)")
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()
    code = asyncio.run(main_async(args.host, args.port))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
