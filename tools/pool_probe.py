#!/usr/bin/env python3
"""The sessions' pool of positions when memory runs short, on the GPU (`tinyllm.sessions`, docs/07 14.5).

    DEV=KFD+AMD uv run python tools/pool_probe.py <first shard of Qwen4-35B-A3B> --programs DIR

Two sessions over Qwen4, their caches backed on demand (`tinyllm.sessions.qwen4.build`), run greedy requests of code
through the sessions' engine, which backs 64 generated tokens when a request starts. Then the pool's budget is
lowered to three steps of 16,384 positions:

0. References: each request alone, on sessions that hold nothing, with the budget as made.
1. The oldest takes a younger request's memory. A (a prompt that, with what a call can reach, just fits two steps)
   starts, then B (one step). A's decoding reaches into a third step: B must end with an error ("its session's
   memory went to an older request") and A must give its reference's tokens. B's tokens up to then must be its
   reference's first tokens.
2. An idle session gives its positions up. A's session is idle, holding three steps. D (two steps) starts on the
   other session: A's session must be reclaimed (A forgotten), and D must give its reference's tokens.
3. A forgotten conversation starts from nothing. A again, on the session it lost: D's idle session gives its
   positions up, and A must give its reference's tokens.

Prints the engine's log of backing and giving positions up, and the machine's free memory against the pool's held
bytes. Exits non-zero when a check fails. Run it with nothing else holding /dev/kfd.
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import sessions_bench


def mem_available() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen4-35B-A3B")
    ap.add_argument("--programs", type=Path, default=None, help="a directory of saved programs (a copy)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="    %(name)s: %(message)s", stream=sys.stdout)

    from tinyllm import qwen4

    if not qwen4.handles(args.model):
        raise SystemExit(f"{args.model} is not Qwen4-35B-A3B")
    from tinyllm.qwen4 import serve as q4_serve

    if q4_serve.BEAM:
        os.environ.setdefault("JITBEAM", str(q4_serve.BEAM))  # as the server sets it, for the programs' key
    from tinyllm import device

    device.configure("amd")
    from tinyllm.engine.core import EngineRequest, FinishEvent, TokenEvent
    from tinyllm.engine.sampling import SamplingParams
    from tinyllm.qwen4.runner import Qwen4Runner
    from tinyllm.qwen4.tg.tokenizer import Qwen4Tokenizer
    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.sessions import qwen4 as s_qwen4
    from tinyllm.sessions.engine import Engine
    from tinyllm.weights import gguf

    kv = gguf.read(args.model, header_only=True).kv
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
    runner.warmup()
    contexts, runners = s_qwen4.build(runner, 2)
    pool = contexts.pool
    assert pool is not None
    step, call, reserve = pool.step, runner.chunk, 64
    step_bytes = step * pool.per_position
    print(f"built: budget {pool.budget / 2**30:.1f} GiB, available {mem_available():.1f} GiB", flush=True)

    tok = Qwen4Tokenizer(runner.kv)

    def prompt(seed: int, n: int) -> list[int]:
        out = tok.encode(sessions_bench.code(seed, n + 2000))[:n]
        assert len(out) == n, (len(out), n)
        return out

    # A with its reach (64 tokens, two calls) ends 100 positions short of two steps; its decoding then reaches on
    a = prompt(0, 2 * step - 2 * call - reserve - 100)
    b, d = prompt(1, 6000), prompt(2, 20000)
    tokens_of = {"A": 400, "B": 2000, "D": 64}
    print(f"prompts: A {len(a)}, B {len(b)}, D {len(d)} tokens; {tokens_of} generated", flush=True)
    greedy = SamplingParams(temperature=0)
    engine = Engine(runners, call=call, pool=pool, reserve=reserve)
    thread = threading.Thread(target=engine.run, daemon=True)
    thread.start()

    def submit(name: str, p: list[int], tag: str) -> queue.Queue[Any]:
        events: queue.Queue[Any] = queue.Queue()
        assert engine.submit(EngineRequest(f"{name}-{tag}", p, greedy, max_tokens=tokens_of[name]), events.put)
        return events

    def collect(events: queue.Queue[Any]) -> tuple[list[int], Any]:
        out: list[int] = []
        while True:
            e = events.get(timeout=900)
            if isinstance(e, TokenEvent):
                out.append(e.token)
            elif isinstance(e, FinishEvent):
                return out, e

    def state(label: str) -> None:
        held = [pool.backed(i) for i in range(len(runners))]
        print(
            f"  {label}: backed {held}, {pool.used() / 2**30:.2f} GiB held; available {mem_available():.1f} GiB",
            flush=True,
        )

    def empty() -> None:
        for i, r in enumerate(runners):
            r.forget()
            pool.release(i)

    ok = True

    def check(what: str, good: bool) -> None:
        nonlocal ok
        print(f"  {what}: {'ok' if good else 'WRONG'}", flush=True)
        ok &= good

    print("0. references, each alone on sessions that hold nothing", flush=True)
    ref: dict[str, list[int]] = {}
    for name, p in (("A", a), ("B", b), ("D", d)):
        empty()
        ref[name], fin = collect(submit(name, p, "ref"))
        print(f"  {name}: {len(ref[name])} tokens, {fin.reason}", flush=True)
    empty()
    pool.budget = 3 * step_bytes
    state(f"budget lowered to 3 steps ({pool.budget / 2**30:.2f} GiB)")

    print("1. the oldest request takes a younger one's memory", flush=True)
    ea = submit("A", a, "1")
    time.sleep(0.5)
    eb = submit("B", b, "1")
    (ta, fa), (tb, fb) = collect(ea), collect(eb)
    state("after")
    print(f"  A: {fa.reason}, {len(ta)} tokens; B: {fb.reason} ({fb.error}), {len(tb)} tokens", flush=True)
    check("B ended with the error", fb.reason == "error" and "older request" in str(fb.error))
    check("A gave its reference's tokens", fa.reason == "length" and ta == ref["A"])
    check(f"B's {len(tb)} tokens are its reference's first", 0 < len(tb) < len(ref["B"]) and tb == ref["B"][: len(tb)])

    print("2. an idle session gives its positions up", flush=True)
    td, fd = collect(submit("D", d, "2"))
    state("after")
    check("D gave its reference's tokens", fd.reason == "length" and td == ref["D"])
    check("A's session gave its positions up and forgot A", not any(r.tokens[: len(a)] == a for r in runners))

    print("3. the forgotten conversation from nothing", flush=True)
    ta3, fa3 = collect(submit("A", a, "3"))
    state("after")
    check(f"A ran from nothing (reused {fa3.cached_tokens})", fa3.cached_tokens == 0)
    check("A gave its reference's tokens again", fa3.reason == "length" and ta3 == ref["A"])

    engine.stop()
    thread.join(timeout=30)
    print("PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
