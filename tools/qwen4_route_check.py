#!/usr/bin/env python3
"""Qwen4-35B-A3B runs its own copies of the kernel paths it changed (tinyllm.qwen4), never the originals.

A Qwen4 runner is built as `tinyllm serve` builds it (tinyllm.qwen4.serve) and warmed up with no saved programs, so
every program is traced here: prefill chunks, the partial and fixed-length calls, decoding, draft-and-verify cycles,
longer chains, the copied block, the restores and the padded calls. Then a prompt of a few chunks, decoding,
draft-and-verify cycles and a copied block at its end. Throughout:

- the functions of `tinyllm.tg.kernels` that Qwen4 has copies of raise if they are called: the sparse attention's
  (`qsa._attention`, `qsa.select`), the gated residual's prefill mix (`hc.mix`), the DeltaNet prefill
  (`deltafuse.prefill`), the grouped experts (`moe_mm.moe_forward`, `moe_mm.grouped_linear`), and the tiled gemm's
  choice and call (`gemm.tiled_type`, `gemm.takes_blocked`, `gemm.blocked_linear`) for a BF16 or F16 layer;
- Qwen4's copies are counted, and each must have been called;
- afterwards no module of the model keeps one of the classes Qwen4 replaces (`tinyllm.qwen4.tg.kernels.hook.CLASSES`)
  and no BF16 or F16 layer the hook's own "dense" kernel.

Exits non-zero on a failure.

    DEV=KFD+AMD uv run python tools/qwen4_route_check.py [MODEL]
"""

from __future__ import annotations

import argparse
import collections
import functools
import sys
import time
from typing import Any

QWEN4 = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default=QWEN4)
    ap.add_argument("--ctx", type=int, default=None, help="context (default: the model's native one)")
    ap.add_argument("--chunks", type=float, default=3.4, help="the prompt's length in prefill chunks")
    args = ap.parse_args()

    from tinyllm import device

    device.configure("amd")
    import numpy as np

    from tinyllm import qwen4
    from tinyllm.qwen4 import serve as q4_serve
    from tinyllm.qwen4.runner import Qwen4Runner
    from tinyllm.qwen4.tg.kernels import deltafuse as q4_deltafuse
    from tinyllm.qwen4.tg.kernels import gemm as q4_gemm
    from tinyllm.qwen4.tg.kernels import hc as q4_hc
    from tinyllm.qwen4.tg.kernels import hook as q4_hook
    from tinyllm.qwen4.tg.kernels import moe_mm as q4_moe_mm
    from tinyllm.qwen4.tg.kernels import qsa as q4_qsa
    from tinyllm.tg import synchronize
    from tinyllm.tg.kernels import deltafuse, gemm, hc, moe_mm, qsa
    from tinyllm.weights import gguf
    from tinyllm.weights.resolve import find_model

    path = find_model(args.model)
    if not qwen4.handles(path):
        raise SystemExit(f"{path.name} is not a Qwen4-35B-A3B file")
    kv = gguf.read(path, header_only=True).kv
    arch = str(kv["general.architecture"])
    context = args.ctx or int(kv[f"{arch}.context_length"])

    leaks: list[str] = []
    calls: collections.Counter[str] = collections.Counter()

    def dense_layer(layer: Any, *_: Any, **__: Any) -> bool:  # a BF16 or F16 layer (`dense.find_dense` found it)
        return layer.__dict__.get("_tinyllm_dense") is not None

    def forbid(module: Any, name: str, when: Any = None) -> None:
        original = getattr(module, name)

        @functools.wraps(original)
        def wrapper(*a: Any, **k: Any) -> Any:
            if when is None or when(*a, **k):
                leaks.append(f"{module.__name__}.{name}")
                raise AssertionError(f"Qwen4 reached {module.__name__}.{name}")
            return original(*a, **k)

        setattr(module, name, wrapper)

    def count(module: Any, name: str) -> None:
        original = getattr(module, name)

        @functools.wraps(original)
        def wrapper(*a: Any, **k: Any) -> Any:
            calls[f"{module.__name__}.{name}"] += 1
            return original(*a, **k)

        setattr(module, name, wrapper)

    for module, name in ((qsa, "_attention"), (qsa, "select"), (hc, "mix"), (deltafuse, "prefill")):
        forbid(module, name)
    for name in ("moe_forward", "grouped_linear"):
        forbid(moe_mm, name)
    for name in ("tiled_type", "takes_blocked", "blocked_linear"):
        forbid(gemm, name, dense_layer)
    required = [
        (q4_hook, "_dense"),
        (q4_gemm, "tiled_type"),
        (q4_gemm, "blocked_linear"),
        (q4_qsa, "_attention"),
        (q4_qsa, "select"),
        (q4_hc, "call"),
        (q4_hc, "mix"),
        (q4_deltafuse, "prefill"),
        (q4_moe_mm, "grouped_linear"),
    ]
    for module, name in [*required, (q4_moe_mm, "moe_forward")]:
        count(module, name)

    start = time.perf_counter()
    runner = Qwen4Runner(
        path,
        context,
        chunk=q4_serve.CHUNK,
        speculative=q4_serve.DRAFTS,
        copy=q4_serve.COPY,
        programs=None,
        extend=q4_serve.EXTEND,
    )
    session = runner.session
    print(f"loaded {path.name} at {context:,} positions in {time.perf_counter() - start:.0f}s: {session.adopted}")
    start = time.perf_counter()
    runner.warmup()
    print(f"warmed up in {time.perf_counter() - start:.0f}s: {', '.join(runner.warmup_stages)}")

    rng = np.random.default_rng(0)
    prompt = [int(t) for t in rng.integers(1000, 100_000, int(args.chunks * runner.chunk))]
    runner.begin(prompt)
    token = int(np.argmax(runner.feed(prompt)))
    for _ in range(8):
        token = int(np.argmax(runner.feed([token])))
    rows = [[0.0, 1, 1.0, 0.0, 0.5]] * runner.speculative_rows  # greedy
    drafted = []
    for _ in range(8):
        out, n = runner.feed_speculative(token, rows)
        token, drafted = int(out[n, 0]), [*drafted, runner.last_drafted]
    out, n = runner.feed_speculative(token, rows, prompt[: runner.copy])
    synchronize()
    print(f"prompt of {len(prompt)}, 8 decoded, 8 cycles (drafts {drafted}), a copied block ({runner.last_copied})")

    failed = bool(leaks)
    print(f"originals reached: {sorted(set(leaks)) or 'none'}")
    for module, name in required:
        key = f"{module.__name__}.{name}"
        print(f"  {key}: {calls[key]} calls{'  FAIL' if not calls[key] else ''}")
        failed |= not calls[key]
    key = f"{q4_moe_mm.__name__}.moe_forward"
    print(f"  {key}: {calls[key]} calls (the fused experts' path, only where it is on: {bool(moe_mm._fused)})")
    failed |= bool(moe_mm._fused) and not calls[key]

    seen: set[int] = set()
    kept: collections.Counter[str] = collections.Counter()
    blocks: collections.Counter[str] = collections.Counter()

    def visit(obj: Any) -> None:
        if id(obj) in seen or obj is None or type(obj).__module__.startswith("tinygrad.tensor"):
            return
        seen.add(id(obj))
        if isinstance(obj, (list, tuple)):
            for item in obj:
                visit(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                visit(item)
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(("tinygrad.llm", "tinyllm")):
            blocks[type(obj).__name__] += 1
            if type(obj) in q4_hook.CLASSES:
                kept[f"class {type(obj).__name__}"] += 1
            if obj.__dict__.get("_tinyllm_dense") is not None and obj.__dict__.get("_tinyllm_kernel") == "dense":
                kept["dense kernel"] += 1
            for item in list(vars(obj).values()):
                visit(item)

    visit(session.model)
    visit(session.mtp)
    print(f"modules: {dict(sorted(blocks.items()))}")
    print(f"left on the originals: {dict(kept) or 'none'}")
    failed |= bool(kept)
    attention = sum(1 for b in session.model.blk if isinstance(b, q4_hook.Attention))
    recurrent = sum(1 for b in session.model.blk if isinstance(b, q4_hook.Delta))
    print(f"blocks: {attention} attention, {recurrent} DeltaNet of {len(session.model.blk)}")
    failed |= attention + recurrent != len(session.model.blk) or not attention or not recurrent
    print(f"tinyllm qwen4 route check: {'FAIL' if failed else 'all ok'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
