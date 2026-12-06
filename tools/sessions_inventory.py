"""The buffers Qwen4-35B-A3B's programs hold, by their place in the session: what a second session needs of its own.

    DEV=KFD+AMD uv run python tools/sessions_inventory.py <first shard of Qwen4-35B-A3B> --programs DIR

The runner is built as `tinyllm serve` builds it, so a saved program set loads: pass --programs a copy of one
(`tinyllm.tg.programs` keeps only a few sets in a directory). After the warm-up, the buffers each captured program
holds (`CapturedJit._jit_bufs`: a compiled program holds them, only its inputs are slots) are named by their place
among the session's objects. A buffer no object holds is the program's own.

Printed: the buffers no object holds and the programs that hold them; counts and sizes by the name of the attribute
that holds them; and the places not named like weights, with block numbers folded and the programs that hold them,
for review (`tinyllm.sessions.qwen4` classifies them).
"""

from __future__ import annotations

import argparse
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

WEIGHTS = re.compile(r"(weight|bias|_tinyllm_(f16|q8r|dense|q4)|scale|\.packed|freqs|_rope|norm|table|output|embd)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen4-35B-A3B")
    ap.add_argument("--programs", type=Path, default=None, help="a directory of saved programs (a copy)")
    args = ap.parse_args()

    from tinyllm import qwen4

    if not qwen4.handles(args.model):
        raise SystemExit(f"{args.model} is not Qwen4-35B-A3B")
    from tinyllm.qwen4 import serve as q4_serve

    if q4_serve.BEAM:
        os.environ.setdefault("JITBEAM", str(q4_serve.BEAM))  # as the server sets it, for the programs' key
    from tinyllm import device

    device.configure("amd")

    from tinyllm.qwen4.runner import Qwen4Runner
    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.tg import programs as tl_programs
    from tinyllm.weights import gguf

    kv = gguf.read(args.model, header_only=True).kv
    start = time.perf_counter()
    runner = Qwen4Runner(
        args.model,
        int(kv["qwen4exp.context_length"]),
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

    snapshot = tl_programs._Snapshot.of(session)
    place: dict[Any, str] = {}
    for u, (path, i) in snapshot.buffers.items():
        place[u] = tl_programs._show(path) + (f"#{i}" if i else "")

    # a captured program holds its buffers in the command buffers it was lowered into; only its inputs are slots
    touched: dict[Any, set[str]] = defaultdict(set)
    inputs: dict[str, int] = {}
    for name, jit in saved.jits.items():
        captured = jit.captured
        if captured is None:
            continue
        inputs[name] = len(captured.expected_input_info)
        for u in captured._jit_bufs:
            if u.arg.buffer is not None:
                touched[u].add(name)

    def fold(text: str) -> str:
        return re.sub(r"(blk\.|\[)\d+(\]?)", r"\1N\2", text)

    def last(text: str) -> str:
        return re.split(r"[.\[]", text.split("#")[0])[-1].rstrip("]'")

    groups: dict[str, list[Any]] = defaultdict(list)
    names: dict[str, list[Any]] = defaultdict(list)
    own = [u for u in touched if u not in place]
    for u in touched:
        if u in place:
            groups[fold(place[u])].append(u)
            names[last(place[u])].append(u)

    def size(us: list[Any]) -> float:
        return sum(int(u.arg.buffer.nbytes) for u in us) / 2**20

    print(f"\nprograms: {len(inputs)}; inputs per program: {inputs}")
    print(
        f"buffers the programs hold: {len(touched)}; held by no object of the session: {len(own)} ({size(own):.1f} MiB)"
    )
    print("held by no object (a program's own unless more than one program holds it):")
    for u in sorted(own, key=lambda u: -int(u.arg.buffer.nbytes)):
        progs = sorted(touched[u])
        print(f"  {int(u.arg.buffer.nbytes) / 2**20:10.2f} MiB {u.arg.dtype}  in {len(progs)}: {', '.join(progs[:6])}")
    print("\nby the name of the attribute that holds them (count, MiB):")
    for key in sorted(names, key=lambda k: -size(names[k])):
        print(f"  {len(names[key]):5d} {size(names[key]):12.1f}  {key}")
    print("\nnot named like weights, by place:")
    for key in sorted(groups):
        if WEIGHTS.search(key):
            continue
        us = groups[key]
        progs = sorted(set().union(*(touched[u] for u in us)))
        shown = ", ".join(progs[:5]) + (f" and {len(progs) - 5} more" if len(progs) > 5 else "")
        print(f"  {len(us):4d} {size(us):12.1f} MiB  {key}  [{shown}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
