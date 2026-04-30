"""Select ASR implementation via ``ASR_ENGINE`` (see README / SETUP_ENVS)."""

from __future__ import annotations

import os

from backend.fake_asr import FakeASR


def create_asr_engine():
    kind = os.environ.get("ASR_ENGINE", "fake").lower().strip()
    if kind in ("fake", ""):
        return FakeASR()
    if kind in ("qwen3", "qwen3-asr", "qwen"):
        try:
            import qwen_asr  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "ASR_ENGINE=qwen3 expected `qwen-asr` in-process, which is not part of this "
                "unified stack. Use ASR_ENGINE=fake, or start Qwen3-ASR with "
                "`scripts/run_vllm_qwen3_asr.sh` and point an HTTP client at that server "
                "(wiring into backend/main.py is still TODO)."
            ) from exc
        from backend.qwen3_asr_engine import Qwen3ASRChunkEngine

        return Qwen3ASRChunkEngine()
    raise ValueError(
        f"Unknown ASR_ENGINE={kind!r}; use fake | qwen3"
    )
