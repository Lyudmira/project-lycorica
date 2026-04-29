#!/usr/bin/env python3
"""Idempotent fix: DFlash draft combine_hidden_states matmul dtype (float vs half).

When the main model uses AWQ/Marlin weights in half but hidden_states are fp32,
torch.nn.functional.linear fails inside self.model.fc(...). Align activations to
fc weight dtype before the forward. Safe to re-run; no-op if already patched.
"""
from __future__ import annotations

import pathlib
import sys


def main() -> int:
    try:
        import vllm  # type: ignore
    except ImportError as e:
        print("patch: vllm not installed in this interpreter", file=sys.stderr)
        return 1

    root = pathlib.Path(vllm.__file__).resolve().parent
    path = root / "model_executor" / "models" / "qwen3_dflash.py"
    if not path.is_file():
        print(f"patch: missing {path}", file=sys.stderr)
        return 1

    text = path.read_text(encoding="utf-8")
    marker = "hidden_states.to(dtype=wdtype)"
    if marker in text:
        return 0
    # Newer vLLM nightlies ship this fix inside qwen3_dflash (see combine_hidden_states).
    if "AWQ main model can yield FP32 aux hidden states" in text:
        print(
            "patch: upstream qwen3_dflash already aligns fc dtype; skipping",
            file=sys.stderr,
        )
        return 0

    old = "        result = self.model.fc(hidden_states)\n"
    new = (
        "        wdtype = self.model.fc.weight.dtype\n"
        "        result = self.model.fc(hidden_states.to(dtype=wdtype))\n"
    )
    if old not in text:
        print(
            "patch: expected snippet not found; vLLM version may differ "
            "(see combine_hidden_states in qwen3_dflash.py)",
            file=sys.stderr,
        )
        return 1

    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"patch: applied DFlash fc dtype alignment in {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
