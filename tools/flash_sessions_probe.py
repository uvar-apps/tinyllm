"""Two sessions taking turns on Qwen3.8-Flash-Next give each the tokens it gets alone (`tinyllm.sessions.flash`).

    DEV=KFD+AMD uv run python tools/flash_sessions_probe.py <first shard of Flash-Next> --programs DIR
        [--draft-model GGUF] [--ctx N --yarn MODE]

The Flash-Next copy of `tools/sessions_probe.py` (Qwen4-35B-A3B's). The runner is built and warmed up as
`tinyllm serve` builds it for Flash-Next (pass --programs a copy of a saved set), and runs request A as today's
engine feeds it (prompt slices of four prefill calls). Then a second session is made
(`tinyllm.sessions.flash.build`): the time its copies of the programs take to link and the memory it takes are
printed. Two conversations of three turns (A greedy, B sampled with a seed; a follow-up after the whole reply, then
a turn that departs 40 tokens into the first reply and resumes from a checkpoint) run as the sessions' engine runs
them (one prefill call a step, then draft-and-verify cycles): first each alone on the first session, then taking
turns step by step on the two sessions, so that calls of one prompt alternate with the other's. Every turn's tokens
and reuse must be those of the runs alone; A alone must match today's runner; a last run of A alone on the second
session checks that both sessions give the same tokens.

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
DEPART = "\n\n# Tests for the code above, with pytest:\n"


def mem_available() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen3.8-Flash-Next")
    ap.add_argument("--programs", type=Path, default=None, help="a directory of saved programs (a copy)")
    ap.add_argument("--tokens", type=int, default=160, help="tokens each request generates")
    ap.add_argument("--draft-model", type=Path, default=None, help="a DFlash2 drafter instead of the MTP block")
    ap.add_argument("--ctx", type=int, default=None, help="context tokens (default: the model's native)")
    ap.add_argument("--yarn", default=None, help="fixed or dynamic, for a context past the native one")
    args = ap.parse_args()

    from tinyllm import qwen4
    from tinyllm.server import serve

    arch = serve.architecture(args.model)
    if arch != "qwen4exp" or qwen4.handles(args.model):
        raise SystemExit(f"{args.model} is not Qwen3.8-Flash-Next")
    if serve.ARCH_BEAM[arch]:
        os.environ.setdefault("JITBEAM", str(serve.ARCH_BEAM[arch]))  # as the server sets it, for the programs' key
    from tinyllm import device

    device.configure("amd")
    from tinyllm import sessions
    from tinyllm.engine.sampling import Sampler, SamplingParams
    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.runner.upstream import UpstreamRunner
    from tinyllm.sessions import flash as s_flash
    from tinyllm.tg import programs as tl_programs
    from tinyllm.tg import yarn as tl_yarn
    from tinyllm.tg.tokenizer import GGUFTokenizer
    from tinyllm.weights import gguf

    drafter = args.draft_model.expanduser() if args.draft_model else None
    mtp = None if drafter else serve.find_mtp(args.model)
    mtp_drafts, dflash_drafts = serve.ARCH_DRAFTS[arch]
    context = args.ctx or serve.default_context(args.model)
    yarn = tl_yarn.check(gguf.read(args.model, header_only=True).kv, context, args.yarn)
    start = time.perf_counter()
    runner = UpstreamRunner(
        args.model,
        context,
        chunk=serve.ARCH_CHUNK[arch],
        speculative=dflash_drafts if drafter else mtp_drafts,
        drafter=drafter,
        checkpoints=CHECKPOINTS,
        mtp_path=mtp,
        copy=serve.ARCH_COPY[arch] if mtp else 0,
        programs=args.programs,
        extend=serve.ARCH_EXTEND[arch] if mtp else 0,
        yarn=yarn,
    )
    session = runner.session
    if hasattr(session, "draft_temperature"):  # as the server sets it
        session.draft_temperature = float(serve.DRAFT_TEMPERATURE)
    loaded = "loaded" if session.programs.restored else session.programs.note
    print(f"loaded in {time.perf_counter() - start:.1f}s; programs: {loaded}")
    runner.warmup()
    print(f"warm-up {runner.warmup_seconds:.1f}s; available {mem_available():.1f} GiB")

    tok = GGUFTokenizer(runner.kv)
    root = Path(__file__).resolve().parent.parent / "src" / "tinyllm"
    text_a = (root / "tg" / "upstream.py").read_text()[:18000]
    text_b = (root / "runner" / "upstream.py").read_text()[:11000]
    prompt_a, prompt_b = tok.encode(text_a), tok.encode(text_b)
    extra, other = tok.encode(FOLLOW_UP), tok.encode(DEPART)
    print(f"prompts: A {len(prompt_a)} tokens, B {len(prompt_b)} tokens; {args.tokens} generated each")
    greedy = SamplingParams(temperature=0.0)
    # top-k as the model's defaults set it: the engine runs draft-and-verify cycles only for settings the device
    # sampler takes (`SamplingParams.device_ok`), and this feeds every request through them
    sampled = SamplingParams(temperature=0.7, top_k=20, top_p=0.95, seed=1)
    rows_n = runner.speculative_rows

    def run(
        r: Any, prompt: list[int], params: SamplingParams, out: list[int], info: dict[str, Any], step: int
    ) -> Iterator[None]:
        """The engine's steps for one request (`Engine.step`): prompt slices of `step` tokens, then cycles,
        yielding after each."""
        info["fed_from"] = r.begin(prompt)
        info["reused"] = r.reused
        fed, logits = info["fed_from"], None
        sampler = Sampler(params, prompt)
        while fed < len(prompt):
            piece = prompt[fed : fed + step]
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

    call = runner.chunk  # the sessions' engine feeds one prefill call a step

    def alone(r: Any, prompt: list[int], params: SamplingParams, step: int = call) -> tuple[list[int], dict[str, Any]]:
        out: list[int] = []
        info: dict[str, Any] = {}
        for _ in run(r, prompt, params, out, info, step):
            pass
        return out, info

    def turns(jobs: list[tuple[Any, list[int], SamplingParams]]) -> list[tuple[list[int], dict[str, Any]]]:
        results: list[tuple[list[int], dict[str, Any]]] = [([], {}) for _ in jobs]
        gens = [run(r, p, s, results[i][0], results[i][1], call) for i, (r, p, s) in enumerate(jobs)]
        live = list(range(len(gens)))
        while live:
            for i in list(live):
                try:
                    next(gens[i])
                except StopIteration:
                    live.remove(i)
        return results

    # today's runner, as today's engine feeds it (slices of four calls), before any session is made
    plain, _ = alone(runner, prompt_a, greedy, runner.chunk * 4)
    runner.forget()

    before = mem_available()
    t = time.perf_counter()
    contexts, runners = s_flash.build(runner, 1)  # the first session's programs linked to their shared arenas
    print(f"first session relinked in {time.perf_counter() - t:.1f}s; available {mem_available():.1f} GiB")
    contexts.add(s_flash.fresh(session))
    runners.append(s_flash.SessionRunner(runner, contexts, 1))
    made = time.perf_counter()
    s_flash._make_slots(session, contexts, 2)  # as `build` makes every session's checkpoint slots
    print(f"the second session's checkpoint slots in {time.perf_counter() - made:.2f}s")
    from tinygrad import Device

    from tinyllm.tg import default_device

    Device[default_device()].allocator.free_cache()
    stages = ", ".join(f"{k} {v:.2f}s" for k, v in contexts.seconds.items())
    print(
        f"second session in {time.perf_counter() - t:.1f}s ({stages});"
        f" {len(contexts.places)} tensors, {contexts.bytes(1) / 2**30:.2f} GiB;"
        f" arenas {contexts.arena_bytes / 2**30:.2f} GiB; available {before:.1f} -> {mem_available():.1f} GiB"
    )

    pool = contexts.pool
    assert pool is not None
    for i in range(2):  # the engine backs a session before each call; here both are backed for every turn
        if not pool.grow(i, 2 * pool.step):
            raise SystemExit(f"session {i}: no memory for {2 * pool.step} positions")
    print(
        f"pool: {pool.budget / 2**30:.1f} GiB budget, {pool.per_position / 1024:.2f} KiB a position;"
        f" backed {[pool.backed(i) for i in range(2)]}, {pool.used() / 2**30:.2f} GiB;"
        f" available {mem_available():.1f} GiB"
    )
    demand = {u: s_flash._fold(p.shown) for p in contexts.places if p.name in s_flash.DEMAND for u in p.buffers}
    print("kernels that take a cache backed on demand (program, kernel, access: count):")
    for (prog, kernel, access), n in sorted(sessions.kernels(contexts.contexts[0].captured.items(), demand).items()):
        print(f"  {prog:24s} {kernel:40s} {access}: {n}")

    r0, r1 = runners

    def conversation(r: Any, prompt: list[int], params: SamplingParams) -> list[tuple[list[int], list[int], int]]:
        """Three turns alone: the prompt, a follow-up after the whole reply, and one that departs 40 tokens into
        the first reply (which resumes from a checkpoint); (prompt, tokens, reused) each."""
        r.forget()
        out1, _ = alone(r, prompt, params)
        p2 = prompt + out1 + extra
        out2, i2 = alone(r, p2, params)
        p3 = prompt + out1[:40] + other
        out3, i3 = alone(r, p3, params)
        return [(prompt, out1, 0), (p2, out2, i2["reused"]), (p3, out3, i3["reused"])]

    alone_a, alone_b = conversation(r0, prompt_a, greedy), conversation(r0, prompt_b, sampled)
    for name, c in (("A", alone_a), ("B", alone_b)):
        print(f"alone {name}: turns of {[len(p) for p, _, _ in c]} tokens reused {[u for _, _, u in c]}")

    # taking turns, a step each: prompts call by call, then cycles
    r0.forget()
    r1.forget()
    watched = _watch(session, s_flash.HOST, s_flash.OWN, tl_programs)
    together = [turns([(r0, alone_a[k][0], greedy), (r1, alone_b[k][0], sampled)]) for k in range(len(alone_a))]
    changed = watched()

    def same(name: str, x: list[int], y: list[int]) -> bool:
        first = next((i for i, (p, q) in enumerate(zip(x, y, strict=False)) if p != q), None)
        ok = x == y
        print(f"  {name}: {'same' if ok else f'differs from token {first} of {len(x)}'}")
        return ok

    print("today's runner (slices of four calls) against the first session alone (one call a slice):")
    ok = same("A", alone_a[0][1], plain)
    print("taking turns, against alone:")
    for k, label in enumerate(("first turn", "follow-up", "departing turn")):
        (ta, ia), (tb, ib) = together[k]
        for name, out, info, ref in (("A", ta, ia, alone_a[k]), ("B", tb, ib, alone_b[k])):
            ok = same(f"{name} {label}", out, ref[1]) and ok
            if k:
                print(f"    reused {info['reused']} of {len(ref[0])} (alone {ref[2]})")
                ok = ok and info["reused"] == ref[2]

    # the second session alone gives what the first gives alone
    r1.forget()
    c1, _ = alone(r1, prompt_a, greedy)
    ok = same("A alone on the second session", c1, alone_a[0][1]) and ok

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


OWN_OBJECTS = ((("a", "trace"),), (("a", "_rotation"),))  # objects under the session's own host attributes


def _watch(session: Any, host: tuple[str, ...], own: tuple[str, ...], tl_programs: Any) -> Any:
    """A function listing the session's attributes (outside `host` and `own`) that were rebound since now."""

    def ids() -> dict[str, int]:
        snapshot = tl_programs._Snapshot.of(session)
        out: dict[str, int] = {}
        for path, obj, attributes in snapshot.objects.values():
            for name, value in attributes.items():
                if name in own or (obj is session and name in host) or path[:1] in OWN_OBJECTS:
                    continue  # a session's own (its trace and its rotation are too)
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
