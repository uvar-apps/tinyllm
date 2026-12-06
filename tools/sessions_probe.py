"""Two sessions taking turns on Qwen4-35B-A3B give each the tokens it gets alone (`tinyllm.sessions`).

    DEV=KFD+AMD uv run python tools/sessions_probe.py <first shard of Qwen4-35B-A3B> --programs DIR

The runner is built and warmed up as `tinyllm serve` builds it (pass --programs a copy of a saved set), then a
second session is made (`tinyllm.sessions.qwen4.build`): the time its copies of the programs take to link and the
memory it takes are printed. Two requests run as the engine runs them (prompt slices of four prefill calls, then
draft-and-verify cycles; A greedy, B sampled with a seed), first each alone on the first session, then taking turns
step by step on the two sessions, then a follow-up turn of each (its reply and a new line, which must reuse the
state of the turn before). The turns' tokens must be those of the runs alone, and each follow-up must run only its
new tokens. A last run of A alone on the second session checks that both sessions give the same tokens.

Also printed: the session object's attributes outside `HOST` and the session's tensors that changed while the
sessions took turns (they must be scratch), and what a switch costs.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

FOLLOW_UP = "\n\n# The same, written again with comments:\n"


def mem_available() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen4-35B-A3B")
    ap.add_argument("--programs", type=Path, default=None, help="a directory of saved programs (a copy)")
    ap.add_argument("--tokens", type=int, default=160, help="tokens each request generates")
    args = ap.parse_args()

    from tinyllm import qwen4

    if not qwen4.handles(args.model):
        raise SystemExit(f"{args.model} is not Qwen4-35B-A3B")
    from tinyllm.qwen4 import serve as q4_serve

    if q4_serve.BEAM:
        os.environ.setdefault("JITBEAM", str(q4_serve.BEAM))  # as the server sets it, for the programs' key
    from tinyllm import device

    device.configure("amd")
    from tinyllm.engine.sampling import Sampler, SamplingParams
    from tinyllm.qwen4.runner import Qwen4Runner
    from tinyllm.qwen4.tg.tokenizer import Qwen4Tokenizer
    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.sessions import qwen4 as s_qwen4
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
    loaded = "loaded" if session.programs.restored else session.programs.note
    print(f"loaded in {time.perf_counter() - start:.1f}s; programs: {loaded}")
    runner.warmup()
    print(f"warm-up {runner.warmup_seconds:.1f}s; available {mem_available():.1f} GiB")

    before = mem_available()
    t = time.perf_counter()
    contexts, runners = s_qwen4.build(runner, 1)  # the first session's programs linked to their shared arenas
    print(f"first session relinked in {time.perf_counter() - t:.1f}s; available {mem_available():.1f} GiB")
    contexts.add(s_qwen4.fresh(session))
    runners.append(s_qwen4.SessionRunner(runner, contexts, 1))
    from tinygrad import Device

    from tinyllm.tg import default_device

    Device[default_device()].allocator.free_cache()
    stages = ", ".join(f"{k} {v:.2f}s" for k, v in contexts.seconds.items())
    print(
        f"second session in {time.perf_counter() - t:.1f}s ({stages});"
        f" {len(contexts.places)} tensors, {contexts.bytes(1) / 2**30:.2f} GiB;"
        f" arenas {contexts.arena_bytes / 2**30:.2f} GiB; available {before:.1f} -> {mem_available():.1f} GiB"
    )

    tok = Qwen4Tokenizer(runner.kv)
    root = Path(__file__).resolve().parent.parent / "src" / "tinyllm"
    text_a = (root / "tg" / "upstream.py").read_text()[:18000]
    text_b = (root / "runner" / "upstream.py").read_text()[:11000]
    prompt_a, prompt_b = tok.encode(text_a), tok.encode(text_b)
    extra = tok.encode(FOLLOW_UP)
    print(f"prompts: A {len(prompt_a)} tokens, B {len(prompt_b)} tokens; {args.tokens} generated each")
    greedy = SamplingParams(temperature=0.0)
    sampled = SamplingParams(temperature=0.7, top_p=0.95, seed=1)
    slice_ = runner.chunk * 4
    rows_n = runner.speculative_rows

    def run(r: Any, prompt: list[int], params: SamplingParams, out: list[int], info: dict[str, Any]) -> Iterator[None]:
        """The engine's steps for one request (`Engine.step`), yielding after each."""
        info["fed_from"] = r.begin(prompt)
        info["reused"] = r.reused
        fed, logits = info["fed_from"], None
        sampler = Sampler(params, prompt)
        while fed < len(prompt):
            piece = prompt[fed : fed + slice_]
            end = fed + len(piece)
            logits = r.feed(piece, prompt[end] if end < len(prompt) else None)
            fed = end
            if fed < len(prompt):
                yield
        assert logits is not None
        last = sampler.sample(logits).token
        out.append(last)
        yield
        while len(out) < args.tokens:
            if r.takes_draws and not params.greedy:
                settings, draws = sampler.speculative_rows(rows_n)
                rows, n = r.feed_speculative(last, settings, draws=draws)
            else:
                rows, n = r.feed_speculative(last, sampler.device_rows(rows_n))
            for j in range(n + 1):
                last = sampler.from_device(rows[j]).token
                out.append(last)
            yield
        del out[args.tokens :]

    def alone(r: Any, prompt: list[int], params: SamplingParams) -> tuple[list[int], dict[str, Any]]:
        out: list[int] = []
        info: dict[str, Any] = {}
        for _ in run(r, prompt, params, out, info):
            pass
        return out, info

    def turns(jobs: list[tuple[Any, list[int], SamplingParams]]) -> list[tuple[list[int], dict[str, Any]]]:
        results = [([], {}) for _ in jobs]
        gens = [run(r, p, s, results[i][0], results[i][1]) for i, (r, p, s) in enumerate(jobs)]
        live = list(range(len(gens)))
        while live:
            for i in list(live):
                try:
                    next(gens[i])
                except StopIteration:
                    live.remove(i)
        return results

    r0, r1 = runners
    # alone, each on the first session
    r0.forget()
    a1, _ = alone(r0, prompt_a, greedy)
    a2_prompt = prompt_a + a1 + extra
    a2, a2_info = alone(r0, a2_prompt, greedy)
    r0.forget()
    b1, _ = alone(r0, prompt_b, sampled)
    b2_prompt = prompt_b + b1 + extra
    b2, b2_info = alone(r0, b2_prompt, sampled)
    print(
        f"alone: follow-ups reused A {a2_info['reused']} of {len(a2_prompt)}, B {b2_info['reused']} of {len(b2_prompt)}"
    )

    # taking turns, a step each
    r0.forget()
    r1.forget()
    watched = _watch(session, s_qwen4.HOST, s_qwen4.OWN, tl_programs)
    (ta1, _), (tb1, _) = turns([(r0, prompt_a, greedy), (r1, prompt_b, sampled)])
    (ta2, ta2_info), (tb2, tb2_info) = turns([(r0, a2_prompt, greedy), (r1, b2_prompt, sampled)])
    changed = watched()

    def same(name: str, x: list[int], y: list[int]) -> bool:
        first = next((i for i, (p, q) in enumerate(zip(x, y, strict=False)) if p != q), None)
        ok = x == y
        print(f"  {name}: {'same' if ok else f'differs from token {first} of {len(x)}'}")
        return ok

    print("taking turns, against alone:")
    ok = all(
        [
            same("A", ta1, a1),
            same("B", tb1, b1),
            same("A follow-up", ta2, a2),
            same("B follow-up", tb2, b2),
        ]
    )
    for name, info, prompt, held, before in (
        ("A", ta2_info, a2_prompt, prompt_a + ta1, a2_info),
        ("B", tb2_info, b2_prompt, prompt_b + tb1, b2_info),
    ):
        # the turn before holds its prompt and reply, but for the reply's last token unless a cycle fed it before
        # the reply was cut at --tokens
        reused = info["reused"]
        alone_reused = before["reused"]
        print(f"  {name} follow-up reused {reused} of {len(prompt)} (alone {alone_reused}; turn before {len(held)})")
        ok = ok and reused == alone_reused and len(held) - 1 <= reused <= len(held)

    # the second session alone gives what the first gives alone
    r1.forget()
    c1, _ = alone(r1, prompt_a, greedy)
    ok = same("A alone on the second session", c1, a1) and ok

    print("changed while taking turns, outside the sessions' own state:")
    for line in changed[:40]:
        print(f"  {line}")

    # what a switch costs, with nothing to finish
    for _ in range(3):
        contexts.activate(0)
        contexts.activate(1)
    t = time.perf_counter()
    for _ in range(100):
        contexts.activate(0)
        contexts.activate(1)
    print(f"a switch: {1e6 * (time.perf_counter() - t) / 200:.0f} us")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def _watch(session: Any, host: tuple[str, ...], own: tuple[str, ...], tl_programs: Any) -> Any:
    """A function listing the session's attributes (outside `host` and `own`) that were rebound since now."""

    def ids() -> dict[str, int]:
        snapshot = tl_programs._Snapshot.of(session)
        out: dict[str, int] = {}
        for path, obj, attributes in snapshot.objects.values():
            for name, value in attributes.items():
                if name in own or (obj is session and name in host) or path[:1] == (("a", "trace"),):
                    continue  # a session's own (its trace is too)
                key = tl_programs._show((*path, ("a", name)))
                out[key] = id(value) if not isinstance(value, (int, float, bool, str, type(None))) else hash(value)
        return out

    first = ids()

    def changed() -> list[str]:
        now = ids()
        return sorted(k for k in now.keys() | first.keys() if now.get(k) != first.get(k))

    return changed


if __name__ == "__main__":
    raise SystemExit(main())
