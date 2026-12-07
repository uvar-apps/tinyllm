"""Batched plain decoding of Qwen4-35B-A3B's sessions (`tinyllm.sessions.qwen4_batch`, docs/07 step C3): what one
call of B rows gives each session against its own one-row decode, whether a row depends on anything but its own
session, and what a step costs.

    DEV=KFD+AMD uv run python tools/batch_probe.py <first shard of Qwen4-35B-A3B> --programs DIR

The runner is built and warmed up as `tinyllm serve` builds it, and N sessions are made as `--sessions N` makes them
(`tinyllm.sessions.qwen4.build`). Each session takes a prompt of its own (tinyllm's sources, a few thousand tokens),
and the steps are fed the text that follows the prompt in its file.

1. Reference: each session alone, its prompt then K one-row decode steps (`feed`, the plain decode program loaded
   from the saved set) fed the text that follows: the logits of each step.
2. For each row count B, one batched program, the rows' session tensors its inputs (`qwen4_batch.STATE`), so that
   it serves any B sessions. A TinyJit's first two calls run outside the captured program and leave other bits in
   the state, so the program is captured on two steps that are thrown away, before anything is compared.
   a. sessions 0 .. B-1, each prompt again, then K steps fed the reference's tokens: each row's logits against its
      session's reference (the largest difference relative to the step's largest logit; the greedy token; the mean
      negative log-likelihood of the text's next tokens under each, which a fault would raise and rounding
      leaves level). The sessions not in the call must keep every tensor bit for bit.
   b. other sessions, in another order: a session in both passes sits in another row beside other neighbours, and
      must give the same logits bit for bit.
   c. two rows of one prompt (B >= 2): the second row's session is given the first's prompt and tokens. The two
      rows must be equal bit for bit at every step, and so must their sessions' state afterwards.
3. Then `--time` steps, each waited for: the host's work before the call, the call until it returns, the wait,
   the host's work after it; milliseconds a step and tokens a second.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np


def mem_available() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


SOURCES = (
    "tg/upstream.py",
    "runner/upstream.py",
    "sessions/__init__.py",
    "qwen4/tg/session.py",
    "tg/kernels/qsa.py",
    "server/app.py",
    "engine/sampling.py",
    "tg/kernels/moe_mm.py",
)


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / np.abs(b).max())


def nll(logits: np.ndarray, token: int) -> float:
    """-log p(token) under a row of logits."""
    row = logits.astype(np.float64)
    top = float(np.max(row))
    return float(np.log(np.sum(np.exp(row - top))) + top - float(row[token]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen4-35B-A3B")
    ap.add_argument("--programs", type=Path, default=None, help="a directory of saved programs (a copy)")
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--rows", default="1,2,4,8", help="row counts to try")
    ap.add_argument("--tokens", type=int, default=16, help="batched steps compared with the reference")
    ap.add_argument("--chars", type=int, default=9000, help="characters of each prompt")
    ap.add_argument("--time", type=int, default=40, help="timed steps after the comparisons")
    args = ap.parse_args()
    counts = [int(c) for c in args.rows.split(",")]
    if max(counts) > args.sessions:
        raise SystemExit("more rows than sessions")

    from tinyllm import qwen4

    if not qwen4.handles(args.model):
        raise SystemExit(f"{args.model} is not Qwen4-35B-A3B")
    from tinyllm.qwen4 import serve as q4_serve

    if q4_serve.BEAM:
        os.environ.setdefault("JITBEAM", str(q4_serve.BEAM))
    from tinyllm import device

    device.configure("amd")
    from tinygrad import Tensor, TinyJit
    from tinygrad.device import Buffer
    from tinygrad.engine.jit import CapturedJit

    from tinyllm.qwen4.runner import Qwen4Runner
    from tinyllm.qwen4.tg.tokenizer import Qwen4Tokenizer
    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.sessions import qwen4 as s_qwen4
    from tinyllm.sessions import qwen4_batch as qb
    from tinyllm.tg import ngram as tl_ngram
    from tinyllm.tg import synchronize
    from tinyllm.weights import gguf

    # an input that is also one of a program's own buffers is copied to a staging buffer of its full size
    # (`CapturedJit.__call__`): for a region that copy would read unbacked pages. Refused before any call.
    unchecked = CapturedJit.__call__

    def checked(self: Any, input_uops: list[Any], var_vals: dict[str, int]) -> Any:
        if set(input_uops) & self._jit_bufs:
            raise SystemExit("an input is also one of the program's own buffers: it would be copied")
        return unchecked(self, input_uops, var_vals)

    CapturedJit.__call__ = checked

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
    print(
        f"loaded in {time.perf_counter() - start:.1f}s; programs: "
        f"{'loaded' if session.programs.restored else session.programs.note}"
    )
    runner.warmup()
    print(f"warm-up {runner.warmup_seconds:.1f}s; available {mem_available():.1f} GiB")
    t = time.perf_counter()
    contexts, runners = s_qwen4.build(runner, args.sessions)
    print(
        f"{args.sessions} sessions in {time.perf_counter() - t:.1f}s; available {mem_available():.1f} GiB", flush=True
    )

    tok = Qwen4Tokenizer(runner.kv)
    root = Path(__file__).resolve().parent.parent / "src" / "tinyllm"
    prompts, following = [], []  # each session's prompt, and the tokens that follow it in its file
    for i in range(args.sessions):
        text = (root / SOURCES[i % len(SOURCES)]).read_text()
        whole, n = tok.encode(text[: args.chars + 4000]), len(tok.encode(text[: args.chars]))
        prompts.append(whole[:n])
        following.append(whole[n : n + args.tokens + 2])
        assert len(following[-1]) == args.tokens + 2, f"{SOURCES[i % len(SOURCES)]}: too short"
    print("prompts:", [len(p) for p in prompts])
    call = runner.chunk
    model = session.model
    max_context = runner.max_context
    ple = session._ple
    slots = max_context + session.chunk
    kpool = next(b.indexer.idx.kpool for b in model.blk if getattr(b, "indexer", None) is not None)

    def prefill(i: int, prompt: list[int] | None = None) -> np.ndarray:
        r, prompt = runners[i], prompts[i] if prompt is None else prompt
        r.forget()
        fed = r.begin(prompt)
        assert fed == 0, f"session {i} reused {fed}"
        logits = None
        while fed < len(prompt):
            piece = prompt[fed : fed + call]
            end = fed + len(piece)
            logits = r.feed(piece, prompt[end] if end < len(prompt) else None)
            fed = end
        assert logits is not None
        return np.array(logits, dtype=np.float32)

    # 1. the reference: each session alone, one-row plain decode
    ref_first, ref_tokens, ref_logits = [], [], []
    for i in range(args.sessions):
        first = prefill(i)
        ref_first.append(first)
        toks, logs = following[i], []
        for s in range(args.tokens + 1):  # one more: the step before the timed ones
            logs.append(np.array(runners[i].feed([toks[s]]), dtype=np.float32))
        ref_tokens.append(toks)
        ref_logits.append(logs)
    print(f"reference: {args.tokens} one-row steps a session; available {mem_available():.1f} GiB", flush=True)

    # the axes of positions of what is indexed by position
    positional = {"cache_kv": 3, "cache_kg": 1}

    def digests(i: int, written: bool = False) -> dict[str, str]:
        """Each of session i's tensors, hashed. Of what is indexed by position: the positions backed (`written`:
        only those written, below the session's position, the complete blocks of `cache_blk`, and only what a
        batched call takes)."""
        assert contexts.pool is not None
        pos = contexts.host(i, "pos")
        limit = pos if written else min(contexts.pool.backed(i), pos + 64)
        out = {}
        for place, t in zip(contexts.places, contexts.contexts[i].tensors, strict=True):
            if written and place.name not in qb.STATE:
                continue  # not a batched call's (the MTP block's)
            if place.name in positional:
                axis = positional[place.name]
                t = t.shrink(tuple((0, limit) if a == axis else None for a in range(t.ndim)))
            elif written and place.name == "cache_blk":
                t = t.shrink((None, None, (0, pos // kpool)))
            out[place.shown] = hashlib.sha256(t.numpy().tobytes()).hexdigest()[:16]
        return out

    variables = qb.positions(max(counts), max_context)
    keys = qb.state_keys(contexts)
    state_inputs = {i: qb.state_of(contexts, i, keys) for i in range(args.sessions)}
    logits_host: dict[int, np.ndarray] = {}
    parts: dict[str, list[float]] = {"before": [], "call": [], "wait": [], "after": []}

    def run(rows: list[int], jit: Any, tokens_in: Any, ids: list[int]) -> np.ndarray:
        """One batched step of sessions `rows` (row b: session rows[b]) fed `ids`, with the host's work a step
        needs before and after the call. Returns the logits (B, vocab) in an array the next step overwrites."""
        t0 = time.perf_counter()
        bound = []
        for b, i in enumerate(rows):
            contexts.activate(i)
            session._settle()
            at = session.pos
            history = session._history
            del history[at:]
            history.append(int(ids[b]))
            if session.speculative and session.copy:
                session._text[at : at + 1] = [int(ids[b])]
            ple.table.write(qb.table_slot(max_context, b), tl_ngram.row_ids(ple.ple, history, at, 1), slots)
            bound.append(variables[b].bind(at))
        host = np.asarray(ids, dtype=np.int32)
        tokens_in.uop.buffer.copy_from(Buffer("NPY", host.nbytes, opaque=memoryview(host).cast("B")))
        t1 = time.perf_counter()
        if jit.captured is None:  # traced and captured through TinyJit
            out = jit(tokens_in, *(t for i in rows for t in state_inputs[i]), *bound)
        else:  # the captured program called with the buffers in hand (`TinyJit` checks and unbinds each input)
            uops = [tokens_in.uop.base, *(t.uop.base for i in rows for t in state_inputs[i])]
            out = jit.captured(uops, {var.expr: int(val) for var, val in (b.unbind() for b in bound)})
        t2 = time.perf_counter()
        # the logits read as the session's `_read` reads them: into one reused host array
        buf = out.uop.base.buffer
        result = logits_host.get(buf.nbytes)
        if result is None:
            result = logits_host[buf.nbytes] = np.empty(tuple(int(d) for d in out.shape), dtype=np.float32)
        Buffer("NPY", buf.nbytes, opaque=memoryview(result).cast("B")).copy_from(buf)
        synchronize()
        t3 = time.perf_counter()
        for b, i in enumerate(rows):
            contexts.activate(i)
            runners[i]._jumps, runners[i]._fed = [], runners[i]._prompt_end
            session.pos += 1
            session._after_plain_step()
            runners[i]._extend([int(ids[b])])
            runners[i]._after_decode()
        t4 = time.perf_counter()
        for name, a, z in (("before", t0, t1), ("call", t1, t2), ("wait", t2, t3), ("after", t3, t4)):
            parts[name].append((z - a) * 1000)
        return result

    def steps(rows: list[int], jit: Any, tokens_in: Any, feed: list[int], count: int) -> list[np.ndarray]:
        """`count` steps of `rows` from their prompts' end, row b fed session feed[b]'s reference tokens."""
        return [run(rows, jit, tokens_in, [ref_tokens[f][s] for f in feed]).copy() for s in range(count)]

    def compare(rows: list[int], jit: Any, tokens_in: Any, label: str) -> dict[int, list[np.ndarray]]:
        """2a/2b: the rows' sessions' prompts again, then `--tokens` steps against the reference; returns each
        session's logits by step."""
        B = len(rows)
        firsts_same = [bool(np.array_equal(prefill(i), ref_first[i])) for i in rows]
        idle = [i for i in range(args.sessions) if i not in rows][-1:]
        before = {i: digests(i) for i in idle}
        outs = steps(rows, jit, tokens_in, rows, args.tokens)
        after = {i: digests(i) for i in idle}
        worst, agree, scores = [0.0] * B, [0] * B, []
        for b, i in enumerate(rows):
            by_step = [rel(o[b], ref_logits[i][s]) for s, o in enumerate(outs)]
            worst[b] = max(by_step)
            agree[b] = sum(int(np.argmax(o[b])) == int(np.argmax(ref_logits[i][s])) for s, o in enumerate(outs))
            mine = statistics.mean(nll(o[b], ref_tokens[i][s + 1]) for s, o in enumerate(outs))
            theirs = statistics.mean(nll(ref_logits[i][s], ref_tokens[i][s + 1]) for s in range(len(outs)))
            scores.append(f"{mine:.3f}/{theirs:.3f}")
            print(f"  row {b} (session {i}): by step {' '.join(f'{d:.1e}' for d in by_step)}")
        print(
            f"B={B}{label}: prompts again identical {all(firsts_same)}; largest relative logit difference per row "
            f"{[f'{w:.1e}' for w in worst]}; greedy agrees {agree} of {args.tokens}; mean NLL of the text "
            f"batched/one-row {scores}; idle session(s) {idle} unchanged {before == after}",
            flush=True,
        )
        return {i: [o[b] for o in outs] for b, i in enumerate(rows)}

    def trial(B: int) -> None:
        rows = list(range(B))
        tokens_in = Tensor.zeros(1, B, dtype="int32").contiguous().realize()
        slot, n = qb.table_slot(max_context, 0), len(keys) * B
        jit = TinyJit(
            lambda toks, *rest: qb.forward(model, qb.rows_from(keys, rest[:n]), toks, rest[n:], slot).realize()
        )
        # the program captured on two steps whose state is thrown away (the prompts run again below)
        t = time.perf_counter()
        for i in rows:
            prefill(i)
        steps(rows, jit, tokens_in, rows, 2)
        assert jit.captured is not None
        print(f"B={B}: {n} state inputs; traced and captured in {time.perf_counter() - t:.1f}s", flush=True)
        first = compare(rows, jit, tokens_in, "")
        # 2b. other sessions, in another order
        other = [(i + 1) % args.sessions for i in rows][::-1]
        if other != rows:
            second = compare(other, jit, tokens_in, f" on sessions {other}")
            both = sorted(set(first) & set(second))
            same = {i: all(np.array_equal(x, y) for x, y in zip(first[i], second[i], strict=True)) for i in both}
            moved = {i: (rows.index(i), other.index(i)) for i in both}
            print(f"B={B}: a session in another row beside others, logits identical {same} (rows {moved})")
        # 2c. two rows of one prompt
        if B >= 2:
            a, b2 = rows[0], rows[1]
            prefill(a)
            prefill(b2, prompts[a])
            for i in rows[2:]:
                prefill(i)
            outs = steps(rows, jit, tokens_in, [a, a, *rows[2:]], args.tokens)
            parted = [s for s, o in enumerate(outs) if not np.array_equal(o[0], o[1])]
            da, db = digests(a, written=True), digests(b2, written=True)
            differ = [k for k in da if da[k] != db[k]]
            print(
                f"B={B}: sessions {a} and {b2} on one prompt: rows identical at every step {not parted}"
                f"{f' (differ at steps {parted})' if parted else ''}; state "
                f"identical {not differ} ({len(da)} tensors{'; differ: ' + ', '.join(differ[:6]) if differ else ''})",
                flush=True,
            )
        # 3. time: steps from where the last pass left the sessions, each waited for
        for i in rows:
            prefill(i)
        ids = [int(np.argmax(r)) for r in run(rows, jit, tokens_in, [ref_tokens[i][0] for i in rows])]
        for p in parts.values():
            p.clear()
        times: list[float] = []
        for _ in range(args.time):
            synchronize()
            t = time.perf_counter()
            out = run(rows, jit, tokens_in, ids)
            times.append((time.perf_counter() - t) * 1000)
            ids = [int(np.argmax(r)) for r in out]
        med = statistics.median(times)
        dev = statistics.median(c + w for c, w in zip(parts["call"], parts["wait"], strict=True))
        split = ", ".join(f"{k} {statistics.median(v):.2f}" for k, v in parts.items())
        print(
            f"B={B}: {med:.2f} ms a step ({1000 * B / med:.1f} tok/s), the call and its wait {dev:.2f} ms "
            f"({1000 * B / dev:.1f} tok/s); median ms: {split}; positions {[contexts.host(i, 'pos') for i in rows]}; "
            f"available {mem_available():.1f} GiB",
            flush=True,
        )

    for B in counts:
        trial(B)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
