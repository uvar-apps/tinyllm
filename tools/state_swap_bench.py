#!/usr/bin/env python3
"""Qwen4-35B-A3B: what moving one sequence's recurrent state out of the session and back costs (docs/07, C0).

    DEV=KFD+AMD uv run python tools/state_swap_bench.py <Qwen4-35B-A3B-...-00001-of-00002.gguf> [--programs DIR]

Sessions that take turns on one set of programs (docs/07, C1) can keep each sequence's recurrent state (the
DeltaNet blocks' recurrent and convolution states and the n-gram convolution state) in a slot of its own and copy
it in and out of the session at each switch, as prompt reuse already does with its checkpoints
(`save_state`, `load_state`). This times those copies on the real session.

The runner is built as `tinyllm serve` builds Qwen4's (`tinyllm.qwen4.serve`: its chunk, BEAM, drafts, copied
blocks, chain extension, checkpoints and context), so a saved program set for those settings loads: pass
--programs a directory holding a copy of one, never the directory the server uses. A short prompt runs first so
the state exists; then each copy runs --repeat times, timed to its end with polling waits.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen4-35B-A3B")
    ap.add_argument("--programs", type=Path, default=None, help="a directory of saved programs (a copy)")
    ap.add_argument("--ctx", type=int, default=None, help="context (default: the model's native one)")
    ap.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args()

    from tinyllm.qwen4 import serve as q4_serve

    os.environ.setdefault("JITBEAM", str(q4_serve.BEAM))  # as the server sets it, for the programs' key
    from tinyllm import device

    device.configure("amd")
    from tinyllm.qwen4.runner import Qwen4Runner
    from tinyllm.qwen4.tg.tokenizer import Qwen4Tokenizer
    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.tg import set_wait, synchronize
    from tinyllm.weights import gguf

    kv = gguf.read(args.model, header_only=True).kv
    context = args.ctx or int(kv[f"{kv['general.architecture']}.context_length"])
    start = time.perf_counter()
    runner = Qwen4Runner(
        args.model,
        context,
        chunk=q4_serve.CHUNK,
        speculative=q4_serve.DRAFTS,
        checkpoints=CHECKPOINTS,
        copy=q4_serve.COPY,
        programs=args.programs,
        extend=q4_serve.EXTEND,
    )
    session = runner.session
    saved = session.programs
    print(f"loaded in {time.perf_counter() - start:.1f}s; programs: {'loaded' if saved.restored else saved.note}")
    runner.warmup()
    print(f"warm-up {runner.warmup_seconds:.1f}s")

    text = Path(__file__).read_text() * 4
    ids = Qwen4Tokenizer(runner.kv).encode(text)[:3000]
    pos = runner.begin(ids)
    runner.feed(ids[pos:])
    synchronize()
    set_wait("poll")  # time each copy to its end (gpu-timing note: tinygrad's sleep rounds waits)

    states = session._state_tensors()
    total = sum(int(t.nbytes()) for t in states)
    print(
        f"state: {len(states)} tensors, {total / 2**20:.1f} MiB "
        f"(checkpoint_bytes {session.checkpoint_bytes / 2**20:.1f})"
    )

    def timed(fn: object) -> list[float]:
        out = []
        for _ in range(args.repeat):
            synchronize()
            t0 = time.perf_counter()
            fn()  # type: ignore[operator]
            synchronize()
            out.append((time.perf_counter() - t0) * 1e3)
        return out

    held = len(runner.tokens)
    save = timed(lambda: session.save_state(1))
    load = timed(lambda: session.load_state(1, held, ids[:held]))
    for name, ms in (("save_state", save), ("load_state", load)):
        rate = total / (statistics.median(ms) / 1e3) / 1e9
        print(f"{name}: median {statistics.median(ms):.3f} ms, min {min(ms):.3f}, max {max(ms):.3f} ({rate:.0f} GB/s)")
    swap = statistics.median(save) + statistics.median(load)
    print(f"a switch (save one sequence, load another): about {swap:.2f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
