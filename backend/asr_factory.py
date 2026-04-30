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
                "ASR_ENGINE=qwen3 requires the `qwen-asr` package. "
                "Use `.venv-asr` (see `scripts/bootstrap_asr_venv.sh`) or "
                "`./.venv-asr/bin/python -m uvicorn …`."
            ) from exc
        from backend.qwen3_asr_engine import Qwen3ASRChunkEngine

        return Qwen3ASRChunkEngine()
    raise ValueError(
        f"Unknown ASR_ENGINE={kind!r}; use fake | qwen3"
    )
