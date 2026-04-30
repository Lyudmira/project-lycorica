"""
Streaming-shaped ASR using official ``qwen-asr`` (transformers backend).

Not used in the default **single `.venv-dflash`** workflow: installing ``qwen-asr``
conflicts with this repository's **vLLM** ``transformers`` pins. Kept as reference
if you run a **separate** interpreter or upstream changes alignment.

This is a test-bench adapter: partials re-transcribe a trailing audio window on a
fixed audio-timeline cadence; ``finish`` runs one full-buffer pass and emits
``stable=True``. For true token streaming, use the upstream vLLM streaming demo
instead — it cannot share one GPU trivially with a separate translator vLLM.

``QWEN_ASR_MODEL`` may be a Hugging Face id (e.g. ``Qwen/Qwen3-ASR-1.7B``) or a
local path. If you have a community AWQ / int8 build that remains compatible
with ``Qwen3ASRModel.from_pretrained``, point this env var there; there is no
single canonical ``*-AWQ-Q8`` id on the Hub as of this commit.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import numpy as np

from backend.asr_adapter import ASREvent

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


class Qwen3ASRChunkEngine:
    """Accumulates PCM16 mono chunks; periodic partial transcribe + final at ``finish``."""

    def __init__(self) -> None:
        self._model_id = os.environ.get(
            "QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B"
        ).strip()
        self._device = os.environ.get("QWEN_ASR_DEVICE_MAP", "cuda:0").strip()
        lang = os.environ.get("QWEN_ASR_LANGUAGE", "").strip()
        self._language: str | None = lang if lang else None
        self._partial_interval_ms = _env_int("QWEN_ASR_PARTIAL_INTERVAL_MS", 1200)
        self._partial_window_s = _env_float("QWEN_ASR_PARTIAL_MAX_SEC", 12.0)
        self._min_partial_ms = _env_int("QWEN_ASR_MIN_PARTIAL_AUDIO_MS", 400)
        self._sr = 16000
        self._model: Any = None
        self._load_lock = asyncio.Lock()
        self._acc = bytearray()
        self._last_partial_threshold_ms = -1
        self._last_partial_text: str | None = None

    async def start(self) -> None:
        self._acc.clear()
        self._last_partial_threshold_ms = -1
        self._last_partial_text = None

    async def _ensure_model_async(self) -> None:
        if self._model is not None:
            return
        async with self._load_lock:
            if self._model is None:
                logger.warning(
                    "Loading Qwen3-ASR model %r on %r (first chunk may be slow).",
                    self._model_id,
                    self._device,
                )
                self._model = await asyncio.to_thread(self._load_model_sync)

    def _load_model_sync(self) -> Any:
        import torch
        from qwen_asr import Qwen3ASRModel

        kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "device_map": self._device,
            "max_inference_batch_size": _env_int("QWEN_ASR_MAX_BATCH", 1),
            "max_new_tokens": _env_int("QWEN_ASR_MAX_NEW_TOKENS", 512),
            "trust_remote_code": True,
        }
        return Qwen3ASRModel.from_pretrained(self._model_id, **kwargs)

    def _bytes_to_pcm_f32(self, buf: bytearray) -> np.ndarray:
        if not buf:
            return np.array([], dtype=np.float32)
        return np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0

    def _transcribe_pcm(self, pcm: np.ndarray) -> str:
        assert self._model is not None
        if pcm.size == 0:
            return ""
        audio_in = (pcm, self._sr)
        results = self._model.transcribe(
            audio=audio_in,
            language=self._language,
        )
        return (results[0].text or "").strip()

    def _pcm_tail_for_partial(self) -> np.ndarray:
        full = self._bytes_to_pcm_f32(self._acc)
        max_samples = int(self._sr * self._partial_window_s)
        if full.size > max_samples:
            return full[-max_samples:]
        return full

    async def accept_audio_chunk(
        self, pcm_bytes: bytes, sample_rate: int, audio_ts_ms: int
    ) -> list[ASREvent]:
        await self._ensure_model_async()
        if sample_rate != self._sr:
            logger.warning(
                "Qwen3ASRChunkEngine expects %s Hz mono PCM; got %s Hz — "
                "results may be wrong. Resample upstream.",
                self._sr,
                sample_rate,
            )
        self._acc.extend(pcm_bytes)
        min_samples = int(self._sr * (self._min_partial_ms / 1000.0))
        if len(self._acc) < min_samples * 2:
            return []

        # Fire partial when audio timeline crosses a new interval bucket.
        bucket = (audio_ts_ms // self._partial_interval_ms) * self._partial_interval_ms
        if bucket <= self._last_partial_threshold_ms:
            return []
        self._last_partial_threshold_ms = bucket

        pcm = self._pcm_tail_for_partial()

        def _run() -> str:
            return self._transcribe_pcm(pcm)

        text = await asyncio.to_thread(_run)
        if not text or text == self._last_partial_text:
            return []
        self._last_partial_text = text
        return [ASREvent(text, stable=False)]

    async def finish(self) -> list[ASREvent]:
        if not self._acc:
            return []
        await self._ensure_model_async()
        pcm = self._bytes_to_pcm_f32(self._acc)

        def _run() -> str:
            return self._transcribe_pcm(pcm)

        text = await asyncio.to_thread(_run)
        text = text.strip()
        if not text:
            return []
        return [ASREvent(text, stable=True)]
