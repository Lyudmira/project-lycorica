#!/usr/bin/env python3
"""
Idempotent hotfix: AWQ target + DFlash draft can mix FP32 hidden states with FP16 fc
weights in vLLM (RuntimeError: mat1 float vs mat2 half in combine_hidden_states).

Run after `pip install vllm` (same venv as run_vllm_dflash_awq.sh):

  .venv-dflash/bin/python scripts/patch_vllm_dflash_awq_dtype.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


OLD = """        if needs_squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        result = self.model.fc(hidden_states)"""

NEW = """        if needs_squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        # AWQ main model can yield FP32 aux hidden states while draft fc stays FP16.
        fc = self.model.fc
        w = getattr(fc, "weight", None)
        if w is not None and hidden_states.dtype != w.dtype:
            hidden_states = hidden_states.to(dtype=w.dtype)
        result = fc(hidden_states)"""


def main() -> int:
    spec = importlib.util.find_spec("vllm.model_executor.models.qwen3_dflash")
    if spec is None or not spec.origin:
        print("vllm qwen3_dflash module not found; install vllm first", file=sys.stderr)
        return 1
    p = Path(spec.origin)
    text = p.read_text(encoding="utf-8")
    if NEW in text:
        print("patch already applied:", p)
        return 0
    if OLD not in text:
        print("unexpected qwen3_dflash.py contents; refusing to patch:", p, file=sys.stderr)
        return 1
    p.write_text(text.replace(OLD, NEW, 1), encoding="utf-8")
    print("patched:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
