from __future__ import annotations

"""
Backend entry (plan Step 2): FastAPI serves ``frontend/index.html`` and exposes
``/ws/session`` JSON events for ASR / translation / draft preview (fake stream).

Later steps reuse the same socket; vLLM ASR (8001) + AWQ+DFlash (8000) file
pipeline: ``start_vllm_media_pipeline``.
"""
import asyncio
import json
import os
import time
import wave
from pathlib import Path
from typing import Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

try:
    from openai import AsyncOpenAI, OpenAI

    _trl_base = os.environ.get("VLLM_OPENAI_BASE", "http://127.0.0.1:8000/v1")
    llm_client = AsyncOpenAI(base_url=_trl_base, api_key="EMPTY")
    _asr_base = os.environ.get("VLLM_ASR_OPENAI_BASE", "http://127.0.0.1:8001/v1")
    asr_sync_client = OpenAI(base_url=_asr_base, api_key="EMPTY")
except ImportError:  # optional until app deps installed
    llm_client = None  # type: ignore[misc]
    asr_sync_client = None  # type: ignore[misc]

from backend.asr_factory import create_asr_engine
from backend.media_ffmpeg import extract_wav_chunk, media_duration_seconds

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"

app = FastAPI()
app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(FRONTEND / "index.html"))


def now_ms() -> int:
    return int(time.time() * 1000)


# --- Plan Step 2: thin backend, fake WS events only (no WAV / LLM).


async def emit(ws: WebSocket, payload: dict, send_lock: asyncio.Lock) -> None:
    payload.setdefault("server_ts_ms", now_ms())
    async with send_lock:
        await ws.send_json(payload)


async def fake_session(ws: WebSocket, send_lock: asyncio.Lock, session_id: str) -> None:
    await emit(
        ws,
        {
            "type": "status",
            "session_id": session_id,
            "stage": "session_started",
            "message": "fake event stream started",
        },
        send_lock,
    )

    await asyncio.sleep(0.4)
    await emit(
        ws,
        {
            "type": "asr_partial",
            "session_id": session_id,
            "utterance_id": "u1",
            "text": "我想咨询一下学校的支持服务",
            "stable": False,
        },
        send_lock,
    )

    await asyncio.sleep(0.5)
    await emit(
        ws,
        {
            "type": "translation_partial",
            "session_id": session_id,
            "utterance_id": "u1",
            "text": "I would like to ask about the school's support services",
            "stable": False,
        },
        send_lock,
    )

    await asyncio.sleep(0.2)
    # Draft from speculative decoding: real pipeline wiring is deferred (placeholder UX only).
    await emit(
        ws,
        {
            "type": "draft_preview",
            "session_id": session_id,
            "utterance_id": "u1",
            "block_id": 1,
            "base_token_index": 9,
            "text": " and available resources",
        },
        send_lock,
    )

    await asyncio.sleep(0.25)
    await emit(
        ws,
        {
            "type": "draft_commit",
            "session_id": session_id,
            "utterance_id": "u1",
            "block_id": 1,
            "accepted": 3,
        },
        send_lock,
    )

    await asyncio.sleep(0.2)
    await emit(
        ws,
        {
            "type": "translation_final",
            "session_id": session_id,
            "utterance_id": "u1",
            "text": "I would like to ask about the school's support services and available resources.",
        },
        send_lock,
    )

    await emit(
        ws,
        {
            "type": "metrics",
            "session_id": session_id,
            "first_asr_ms": 400,
            "first_translation_ms": 900,
            "draft_visible_ms": 1100,
            "stable_translation_ms": 1350,
        },
        send_lock,
    )




# --- Plan Step 5: replay clock (WAV → chunk ticks; no ASR yet).


async def replay_audio_clock(
    ws: WebSocket,
    wav_path: Path,
    send_lock: asyncio.Lock,
    chunk_ms: int = 100,
) -> None:
    session_id = f"s-{now_ms()}"
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        frames_per_chunk = int(sr * chunk_ms / 1000)

        await emit(
            ws,
            {
                "type": "audio_replay_started",
                "session_id": session_id,
                "file": wav_path.name,
                "sample_rate": sr,
                "channels": channels,
                "sample_width": sampwidth,
                "chunk_ms": chunk_ms,
            },
            send_lock,
        )

        seq = 0
        while True:
            data = w.readframes(frames_per_chunk)
            if not data:
                break

            await emit(
                ws,
                {
                    "type": "audio_chunk_tick",
                    "session_id": session_id,
                    "seq": seq,
                    "bytes": len(data),
                    "audio_ts_ms": seq * chunk_ms,
                },
                send_lock,
            )

            seq += 1
            await asyncio.sleep(chunk_ms / 1000)

        await emit(
            ws,
            {
                "type": "audio_replay_finished",
                "session_id": session_id,
                "chunks": seq,
            },
            send_lock,
        )


# --- Plan Step 7: OpenAI-compatible translator. Step 8: replay_with_asr (FakeASR + parallel translate).


async def translate_stream(
    ws: WebSocket,
    send_lock: asyncio.Lock,
    text: str,
    utterance_id: str,
    session_id: str,
) -> None:
    if llm_client is None:
        await emit(
            ws,
            {"type": "error", "message": "openai client not installed; pip install openai"},
            send_lock,
        )
        return

    prompt = f"""Translate the following Chinese sentence into natural English.
Only output the translation, no explanation.

Chinese: {text}
English:"""

    started = now_ms()
    first: int | None = None
    acc = ""

    try:
        stream = await llm_client.chat.completions.create(
            model="Qwen/Qwen3.5-4B",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=128,
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        async for event in stream:
            delta = event.choices[0].delta.content or ""
            if not delta:
                continue
            if first is None:
                first = now_ms()
                await emit(
                    ws,
                    {
                        "type": "metric",
                        "name": "translation_first_token_ms",
                        "session_id": session_id,
                        "value": first - started,
                    },
                    send_lock,
                )
            acc += delta
            await emit(
                ws,
                {
                    "type": "translation_partial",
                    "session_id": session_id,
                    "utterance_id": utterance_id,
                    "text": acc,
                    "stable": False,
                },
                send_lock,
            )

        await emit(
            ws,
            {
                "type": "translation_final",
                "session_id": session_id,
                "utterance_id": utterance_id,
                "text": acc,
            },
            send_lock,
        )
    except Exception as exc:  # noqa: BLE001 — surface any LLM/transport failure in debug UI
        await emit(
            ws,
            {
                "type": "error",
                "session_id": session_id,
                "message": (
                    "translation failed (is vLLM up on :8000?): "
                    f"{type(exc).__name__}: {exc}"
                ),
            },
            send_lock,
        )


def resolve_media_path_for_pipeline(raw: str) -> Path | None:
    p = Path(raw).expanduser()
    try:
        r = p.resolve()
    except OSError:
        return None
    if not r.is_file():
        return None
    workspace = Path("/workspace").resolve()
    repo_root = ROOT.resolve()
    try:
        ok = r.is_relative_to(workspace) or r.is_relative_to(repo_root)
    except ValueError:
        ok = False
    return r if ok else None


def _transcribe_wav_chunk_sync(wav_bytes: bytes, model: str) -> str:
    if asr_sync_client is None:
        raise RuntimeError("ASR client not available")
    from io import BytesIO

    bio = BytesIO(wav_bytes)
    bio.name = "chunk.wav"
    tr = asr_sync_client.audio.transcriptions.create(model=model, file=bio)
    return (tr.text or "").strip()


async def translate_stream_french_en(
    ws: WebSocket,
    send_lock: asyncio.Lock,
    text: str,
    utterance_id: str,
    session_id: str,
    model: str | None = None,
) -> str:
    if llm_client is None:
        await emit(
            ws,
            {"type": "error", "message": "openai client not installed; pip install openai"},
            send_lock,
        )
        return ""

    mid = model or os.environ.get("VLLM_TRANSLATE_MODEL", "QuantTrio/Qwen3.5-4B-AWQ")
    prompt = f"""Translate the following French text into natural English.
Only output the translation, no explanation.

French:
{text}

English:"""

    started = now_ms()
    first: int | None = None
    acc = ""

    try:
        stream = await llm_client.chat.completions.create(
            model=mid,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=512,
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        async for event in stream:
            delta = event.choices[0].delta.content or ""
            if not delta:
                continue
            if first is None:
                first = now_ms()
                await emit(
                    ws,
                    {
                        "type": "metric",
                        "name": "translation_first_token_ms",
                        "session_id": session_id,
                        "utterance_id": utterance_id,
                        "value": first - started,
                    },
                    send_lock,
                )
            acc += delta
            await emit(
                ws,
                {
                    "type": "translation_partial",
                    "session_id": session_id,
                    "utterance_id": utterance_id,
                    "text": acc,
                    "stable": False,
                },
                send_lock,
            )

        await emit(
            ws,
            {
                "type": "translation_final",
                "session_id": session_id,
                "utterance_id": utterance_id,
                "text": acc,
            },
            send_lock,
        )
        return acc
    except Exception as exc:  # noqa: BLE001
        await emit(
            ws,
            {
                "type": "error",
                "session_id": session_id,
                "message": (
                    "French→EN translation failed (vLLM on VLLM_OPENAI_BASE?): "
                    f"{type(exc).__name__}: {exc}"
                ),
            },
            send_lock,
        )
        return ""


async def vllm_media_pipeline_fr_en(
    ws: WebSocket,
    send_lock: asyncio.Lock,
    media_path: Path,
    *,
    chunk_seconds: float,
    session_id: str,
    asr_model: str | None = None,
    translate_model: str | None = None,
) -> None:
    asr_mid = asr_model or os.environ.get("VLLM_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
    if asr_sync_client is None:
        await emit(
            ws,
            {"type": "error", "message": "openai/asr client missing; pip install openai"},
            send_lock,
        )
        return

    total = media_duration_seconds(media_path)
    await emit(
        ws,
        {
            "type": "pipeline_started",
            "session_id": session_id,
            "stage": "pipeline_started",
            "file": media_path.name,
            "path": str(media_path),
            "duration_sec": round(total, 3),
            "chunk_sec": chunk_seconds,
        },
        send_lock,
    )

    t_off = 0.0
    idx = 0
    while t_off < total - 1e-3:
        dur = min(chunk_seconds, total - t_off)
        utterance_id = f"u-{idx}"
        await emit(
            ws,
            {
                "type": "pipeline_chunk",
                "session_id": session_id,
                "chunk": idx,
                "start_sec": round(t_off, 3),
                "duration_sec": round(dur, 3),
            },
            send_lock,
        )

        try:
            wav = await asyncio.to_thread(extract_wav_chunk, media_path, t_off, dur)
        except Exception as exc:  # noqa: BLE001
            await emit(
                ws,
                {
                    "type": "error",
                    "session_id": session_id,
                    "message": f"ffmpeg chunk failed: {type(exc).__name__}: {exc}",
                },
                send_lock,
            )
            break

        try:
            asr_text = await asyncio.to_thread(_transcribe_wav_chunk_sync, wav, asr_mid)
        except Exception as exc:  # noqa: BLE001
            await emit(
                ws,
                {
                    "type": "error",
                    "session_id": session_id,
                    "message": f"ASR failed: {type(exc).__name__}: {exc}",
                },
                send_lock,
            )
            break

        if asr_text:
            await emit(
                ws,
                {
                    "type": "asr_partial",
                    "session_id": session_id,
                    "utterance_id": utterance_id,
                    "text": asr_text,
                    "stable": True,
                    "start_sec": round(t_off, 3),
                },
                send_lock,
            )
            en = await translate_stream_french_en(
                ws,
                send_lock,
                asr_text,
                utterance_id,
                session_id,
                model=translate_model,
            )
            await emit(
                ws,
                {
                    "type": "transcript_line",
                    "session_id": session_id,
                    "chunk": idx,
                    "french": asr_text,
                    "english": en,
                },
                send_lock,
            )
        else:
            await emit(
                ws,
                {
                    "type": "status",
                    "session_id": session_id,
                    "stage": "asr_empty",
                    "chunk": idx,
                },
                send_lock,
            )

        idx += 1
        t_off += chunk_seconds

    await emit(
        ws,
        {
            "type": "pipeline_finished",
            "session_id": session_id,
            "chunks": idx,
        },
        send_lock,
    )


def _schedule_translate(
    ws: WebSocket,
    send_lock: asyncio.Lock,
    pending: Set[asyncio.Task],
    text: str,
    utterance_id: str,
    session_id: str,
) -> None:
    async def _runner() -> None:
        await translate_stream(ws, send_lock, text, utterance_id, session_id)

    task = asyncio.create_task(_runner())
    pending.add(task)

    def _done(t: asyncio.Task) -> None:
        pending.discard(t)

    task.add_done_callback(_done)


async def replay_with_asr(
    ws: WebSocket,
    wav_path: Path,
    send_lock: asyncio.Lock,
    pending_translations: Set[asyncio.Task],
    chunk_ms: int = 100,
) -> None:
    asr = create_asr_engine()
    await asr.start()

    session_id = f"s-{now_ms()}"
    utterance_id = "u1"
    replay_t0 = now_ms()
    saw_first_asr = False

    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        frames_per_chunk = int(sr * chunk_ms / 1000)
        seq = 0

        await emit(
            ws,
            {
                "type": "audio_replay_started",
                "session_id": session_id,
                "file": wav_path.name,
                "sample_rate": sr,
                "channels": channels,
                "sample_width": sampwidth,
                "chunk_ms": chunk_ms,
            },
            send_lock,
        )

        while True:
            data = w.readframes(frames_per_chunk)
            if not data:
                break

            audio_ts_ms = seq * chunk_ms
            events = await asr.accept_audio_chunk(data, sr, audio_ts_ms)

            for e in events:
                if not saw_first_asr:
                    saw_first_asr = True
                    await emit(
                        ws,
                        {
                            "type": "metrics",
                            "session_id": session_id,
                            "first_asr_ms": now_ms() - replay_t0,
                        },
                        send_lock,
                    )
                await emit(
                    ws,
                    {
                        "type": "asr_partial",
                        "session_id": session_id,
                        "utterance_id": utterance_id,
                        "text": e.text,
                        "stable": e.stable,
                        "audio_ts_ms": audio_ts_ms,
                    },
                    send_lock,
                )

                # MVP: replay clock keeps advancing; translation runs concurrently.
                if e.stable:
                    _schedule_translate(
                        ws,
                        send_lock,
                        pending_translations,
                        e.text,
                        utterance_id,
                        session_id,
                    )

            seq += 1
            await asyncio.sleep(chunk_ms / 1000)

    final_extra = await asr.finish()
    for e in final_extra:
        await emit(
            ws,
            {
                "type": "asr_partial",
                "session_id": session_id,
                "utterance_id": utterance_id,
                "text": e.text,
                "stable": e.stable,
                "audio_ts_ms": seq * chunk_ms,
            },
            send_lock,
        )
        if e.stable:
            _schedule_translate(
                ws,
                send_lock,
                pending_translations,
                e.text,
                utterance_id,
                session_id,
            )

    await emit(
        ws,
        {
            "type": "audio_replay_finished",
            "session_id": session_id,
            "chunks": seq,
        },
        send_lock,
    )


@app.websocket("/ws/session")
async def websocket_session(ws: WebSocket) -> None:
    await ws.accept()
    send_lock = asyncio.Lock()
    pending_translations: Set[asyncio.Task] = set()
    pending_pipeline: Set[asyncio.Task] = set()

    async def cancel_pending() -> None:
        for t in list(pending_translations):
            t.cancel()
        for t in list(pending_pipeline):
            t.cancel()

    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "start_fake":
                session_id = f"s-{now_ms()}"
                await fake_session(ws, send_lock, session_id)
            elif msg.get("type") == "start_replay":
                file = msg.get("file", "French_example.wav")
                wav_path = ROOT / "data" / "audio" / file
                if not wav_path.exists():
                    await emit(
                        ws,
                        {"type": "error", "message": f"missing wav: {wav_path}"},
                        send_lock,
                    )
                else:
                    await replay_audio_clock(ws, wav_path, send_lock)
            elif msg.get("type") == "start_replay_asr":
                file = msg.get("file", "French_example.wav")
                wav_path = ROOT / "data" / "audio" / file
                if not wav_path.exists():
                    await emit(
                        ws,
                        {"type": "error", "message": f"missing wav: {wav_path}"},
                        send_lock,
                    )
                else:
                    await replay_with_asr(
                        ws, wav_path, send_lock, pending_translations
                    )
            elif msg.get("type") == "translate_text":
                _schedule_translate(
                    ws,
                    send_lock,
                    pending_translations,
                    msg.get("text", "我想咨询一下学校的支持服务。"),
                    msg.get("utterance_id", "u-text"),
                    f"s-{now_ms()}",
                )
            elif msg.get("type") == "start_vllm_media_pipeline":
                raw_path = msg.get("path", "")
                chunk_seconds = float(msg.get("chunk_seconds", 30.0))
                media_path = resolve_media_path_for_pipeline(str(raw_path))
                if media_path is None:
                    await emit(
                        ws,
                        {
                            "type": "error",
                            "message": f"invalid or disallowed path: {raw_path!r}",
                        },
                        send_lock,
                    )
                else:
                    for t in list(pending_pipeline):
                        t.cancel()
                    sid = f"s-{now_ms()}"
                    cs = max(1.0, chunk_seconds)

                    async def _runner() -> None:
                        await vllm_media_pipeline_fr_en(
                            ws,
                            send_lock,
                            media_path,
                            chunk_seconds=cs,
                            session_id=sid,
                        )

                    task = asyncio.create_task(_runner())
                    pending_pipeline.add(task)

                    def _done(t: asyncio.Task) -> None:
                        pending_pipeline.discard(t)

                    task.add_done_callback(_done)
            elif msg.get("type") == "ping":
                await emit(ws, {"type": "pong"}, send_lock)
            else:
                await emit(
                    ws,
                    {"type": "error", "message": f"unknown command: {json.dumps(msg)}"},
                    send_lock,
                )
    except WebSocketDisconnect:
        await cancel_pending()
        return
    except Exception:
        await cancel_pending()
        raise

