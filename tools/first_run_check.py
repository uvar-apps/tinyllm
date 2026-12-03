#!/usr/bin/env python3
"""A session's first run of a prompt gives the logits of its later runs, bit for bit.

    DEV=KFD+AMD uv run python tools/first_run_check.py [model.gguf] [--chunk 128] [--context 3072]

One session runs a 200-token prompt (tinyllm's own source) three times: a prefill in calls of `chunk` tokens (a
full chunk on its fixed-length program, the rest on the symbolic one) and 16 tokens fed after it, in logits mode.
The first run makes every program's first call, the second captures them, the third replays them. All 17 rows of
logits of the three runs must be equal, and no layer may have had tinygrad's fp16 kernel turned off
(`use_custom_quant`, tinyllm.tg.kernels.hook): on Qwen3.8-Flash-Next the first symbolic call used to do that to its
DeltaNet alpha/beta projections, and the first run then differed from the later ones (mean KL 1.7e-2,
docs/04-qwen3.8-flash-next.md, "A session's first prompt"). Exits non-zero on a failure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
STEPS = 16


def kl(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    """KL(p || q) of two logit rows."""
    p = p_logits.astype(np.float64) - p_logits.max()
    q = q_logits.astype(np.float64) - q_logits.max()
    lp, lq = p - np.log(np.exp(p).sum()), q - np.log(np.exp(q).sum())
    return float((np.exp(lp) * (lp - lq)).sum())


def run(session: Any, prompt: list[int]) -> list[np.ndarray]:
    session.reset()
    rows = [np.array(session.prefill(prompt)[0], dtype=np.float32)]
    for t in prompt[:STEPS]:
        rows.append(np.array(session.step([t])[0], dtype=np.float32))
    return rows


def turned_off(session: Any) -> list[str]:
    """The layers of tinygrad's kernel path on which `use_custom_quant` was set to False."""
    from tinygrad.llm.kernels import amd

    found: list[str] = []
    seen: set[int] = set()

    def visit(obj: Any, path: str) -> None:
        if id(obj) in seen or obj is None:
            return
        seen.add(id(obj))
        if isinstance(obj, (amd.Linear, amd.ExpertWeights)):
            if obj.__dict__.get("use_custom_quant") is False:
                found.append(path)
            return
        if isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                visit(v, f"{path}[{i}]")
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(("tinygrad.llm", "tinyllm")):
            for k, v in vars(obj).items():
                visit(v, f"{path}.{k}")

    visit(session.model, "model")
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None, help="default: the dev model (tests/conftest.py)")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--context", type=int, default=3072)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    from tinyllm.tg.upstream import UpstreamSession
    from tinyllm.weights.resolve import find_model

    path = find_model(args.model or "Qwen3.5-0.8B-Q8_0.gguf")
    session = UpstreamSession(path, args.context, chunk=args.chunk, logits=True)
    tokens = session.tokenizer().encode((REPO / "src/tinyllm/tg/programs.py").read_text())
    prompt = [int(t) for t in tokens][:200]
    assert len(prompt) == 200, "the source file is too short for the prompt"
    runs = [run(session, prompt) for _ in range(3)]
    failures = 0
    for i in (1, 2):
        same = [np.array_equal(a, b) for a, b in zip(runs[0], runs[i], strict=True)]
        worst = max(float(np.max(np.abs(a - b))) for a, b in zip(runs[0], runs[i], strict=True))
        divergence = float(np.mean([kl(a, b) for a, b in zip(runs[0], runs[i], strict=True)]))
        ok = all(same)
        failures += not ok
        print(
            f"{'ok  ' if ok else 'FAIL'} run {i + 1} against run 1: {sum(same)}/{len(same)} rows bit for bit, "
            f"mean KL {divergence:.2e}, largest logit difference {worst:.4f}"
        )
    off = turned_off(session)
    failures += bool(off)
    print(f"{'ok  ' if not off else 'FAIL'} layers with tinygrad's kernel turned off: {len(off)} {off[:4]}")
    print(f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
