"""The batched draft-and-verify cycles that `tinyllm serve --sessions N --batch-verify` runs
(`tinyllm.sessions.qwen4_verify_step.VerifyBatch`), on Qwen4-35B-A3B: whether a session gives what any other session
gives in any place of a cycle, over many cycles of every count's programs, and whether a session goes from batched
cycles to C1's draft-and-verify cycles and back with its host state in order. As `tools/batch_rows_check.py` checks
C3's set: a program's kernels come from a search, and what a search chose belongs to the set built (docs/07 16.2).

    DEV=KFD+AMD uv run python tools/verify_batch_rows_check.py <first shard> --programs DIR --verify-programs DIR2

The runner is built and warmed up as `tinyllm serve` builds it, the sessions as `--sessions N` makes them, and the
batched programs as `--batch-verify` builds them (loaded from --verify-programs, or captured and saved there: the
server given `--program-cache DIR` keeps them in DIR/verify).

1. Sessions alike: for each count B, sessions 0 .. B-1 each take the same prompt (C1's prefill), then --cycles
   batched cycles, each session after the token it produced last: greedy cycles and sampled ones in turn, the
   sampled ones with one uniform number a row for all the sessions. Every session's samples (each row's token,
   log-sum-exp and candidates) and accepted count must equal session 0's bit for bit at every cycle, and the
   sessions' state (positions below the end) must be equal afterwards. The counts run from the most sessions down,
   so that the sessions of a count share their history: a verify of R rows rewrites R of `_vh`'s rows, and the MTP
   block's catch-up reads all of them, the others as the session's earlier cycles left them (a prefill leaves them
   be). What a session's draft block holds may depend on its own history; nothing may depend on its place.
2. Back and forth: session 0 between batched cycles (sessions 0, 2, 3) and C1's cycles alone (`feed_speculative`,
   greedy), twice. After each part its position, its runner's tokens, its n-gram history and its text agree; every
   token it produced is then checked against session 1 fed the same tokens by one-row plain decoding.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np


def mem_available() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen4-35B-A3B")
    ap.add_argument("--programs", type=Path, required=True, help="a directory of Qwen4's saved programs (a copy)")
    ap.add_argument("--verify-programs", type=Path, required=True, help="where the batched programs are kept")
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--cycles", type=int, default=150, help="batched cycles of each count")
    ap.add_argument("--chars", type=int, default=9000, help="characters of the prompt")
    ap.add_argument("--alone", type=int, default=40, help="C1 cycles in each part of the back and forth")
    ap.add_argument("--counts", default=None, help="the counts of sessions to check (default: all built)")
    ap.add_argument(
        "--drafts",
        default=None,
        help="B:K,... a set of these counts with these drafts instead of the served one (`DRAFTS`); keep it in its "
        "own --verify-programs directory",
    )
    args = ap.parse_args()

    from tinyllm import qwen4

    if not qwen4.handles(args.model):
        raise SystemExit(f"{args.model} is not Qwen4-35B-A3B")
    from tinyllm.qwen4 import serve as q4_serve

    if q4_serve.BEAM:
        os.environ.setdefault("JITBEAM", str(q4_serve.BEAM))
    from tinyllm import device

    device.configure("amd")
    from tinyllm.engine.sampling import Sampler, SamplingParams
    from tinyllm.qwen4.runner import Qwen4Runner
    from tinyllm.qwen4.tg.tokenizer import Qwen4Tokenizer
    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.sessions import qwen4 as s_qwen4
    from tinyllm.sessions import qwen4_verify as qv
    from tinyllm.sessions.qwen4_verify_step import VerifyBatch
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
    print(
        f"loaded in {time.perf_counter() - start:.1f}s; programs {'loaded' if session.programs.restored else 'built'}"
    )
    runner.warmup()
    contexts, runners = s_qwen4.build(runner, args.sessions)
    assert contexts.pool is not None
    for i in range(args.sessions):  # the positions every part below reaches (the engine backs them as they come)
        if not contexts.pool.grow(i, 16384):
            raise SystemExit(f"session {i}: 16,384 positions do not fit")
    free, t = mem_available(), time.perf_counter()
    if args.drafts is None:
        batch = VerifyBatch(runner, contexts, runners, args.verify_programs)
    else:
        table = {int(b): int(k) for b, k in (pair.split(":") for pair in args.drafts.split(","))}
        batch = VerifyBatch(runner, contexts, runners, args.verify_programs, min(table), max(table), drafts=table)
    made = batch.capture()
    saved = batch.programs.save() if made else False
    print(
        f"batched programs of {batch.counts} sessions, drafts {batch.K}: "
        f"{'loaded' if batch.programs.restored else 'built'}{', saved' if saved else ''} {batch.programs.note} in "
        f"{time.perf_counter() - t:.1f}s; {free - mem_available():.1f} GiB; available {mem_available():.1f} GiB",
        flush=True,
    )

    tok = Qwen4Tokenizer(runner.kv)
    text = (Path(__file__).resolve().parent.parent / "src" / "tinyllm" / "tg" / "upstream.py").read_text()
    prompt = tok.encode(text[: args.chars])
    call, kpool = runner.chunk, None
    for b in session.model.blk:
        if getattr(b, "indexer", None) is not None:
            kpool = b.indexer.idx.kpool
            break
    assert kpool is not None

    def prefill(i: int) -> np.ndarray:
        r = runners[i]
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

    def written(i: int) -> dict[str, str]:
        """Session i's state that a batched cycle takes, below its position, each tensor hashed."""
        pos = contexts.host(i, "pos")
        out = {}
        for place, tensor in zip(contexts.places, contexts.contexts[i].tensors, strict=True):
            if place.name not in qv.STATE:
                continue
            axis = {"cache_kv": 3, "cache_kg": 1}.get(place.name)
            if axis is not None:
                tensor = tensor.shrink(tuple((0, pos) if a == axis else None for a in range(tensor.ndim)))
            elif place.name == "cache_blk":
                tensor = tensor.shrink((None, None, (0, pos // kpool)))
            out[place.shown] = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()[:16]
        return out

    def consistent(i: int) -> str:
        pos, r = contexts.host(i, "pos"), runners[i]
        history, text_ids = contexts.host(i, "_history"), contexts.host(i, "_text")
        problems = []
        if len(r.tokens) != pos:
            problems.append(f"runner holds {len(r.tokens)} tokens at position {pos}")
        if len(history) < pos or list(history[:pos]) != list(r.tokens):
            problems.append(f"n-gram history {len(history)} ids, not the runner's tokens")
        if text_ids is not None and session.copy and list(np.asarray(text_ids[:pos]).astype(int)) != list(r.tokens):
            problems.append("the text for copied blocks is not the runner's tokens")
        return "; ".join(problems) or "in order"

    rng = np.random.default_rng(7)
    greedy_row = [0.0, 1.0, 1.0, 0.0, 0.0]
    sampled = [0.7, 40.0, 0.95, 0.0]
    failures = 0

    # 1. sessions alike
    # most sessions first: each count's sessions then ran the same counts before it (see the module's notes)
    for B in sorted(batch.counts if args.counts is None else [int(c) for c in args.counts.split(",")], reverse=True):
        rows, R = list(range(B)), batch.K[B] + 1
        first = int(np.argmax(prefill(0)))
        for i in rows[1:]:
            prefill(i)
        tokens, made_tokens, first_note = [first] * B, 0, ""
        differ: list[int] = []
        accepted: list[int] = []
        t = time.perf_counter()
        for c in range(args.cycles):
            p = [greedy_row] * R if c % 2 == 0 else [[*sampled, float(u)] for u in rng.random(R)]  # one u a row
            results = batch.cycle(rows, tokens, [p] * B)
            ref_rows, ref_n = results[0]
            if any(not np.array_equal(r_rows, ref_rows) or n != ref_n for r_rows, n in results[1:]):
                if not differ:  # where the first difference lies: sessions, rows, fields, largest gap
                    off = [
                        i for i, (r_rows, n) in enumerate(results) if not np.array_equal(r_rows, ref_rows) or n != ref_n
                    ]
                    r_rows, n = results[off[0]]
                    at = np.argwhere(r_rows != ref_rows)
                    gap = float(np.max(np.abs(r_rows.astype(np.float64) - ref_rows.astype(np.float64))))
                    first_note = (
                        f"; first at cycle {c}: sessions {off}, rows {sorted({int(r) for r in at[:, 0]})}, fields "
                        f"{sorted({int(f) for f in at[:, 1]})[:8]}, largest {gap:.3e}, accepted {n}/{ref_n}"
                    )
                differ.append(c)
            tokens = [int(r_rows[n, 0]) for r_rows, n in results]
            made_tokens += ref_n + 1
            accepted.append(ref_n)
        seconds = time.perf_counter() - t
        states = [written(i) for i in rows]
        apart = [name for name in states[0] if len({s[name] for s in states}) > 1]
        ok = not differ and not apart
        failures += not ok
        print(
            f"B={B} ({batch.K[B]} drafts): {args.cycles} cycles in {seconds:.1f}s ({seconds / args.cycles * 1e3:.1f} "
            f"ms), {made_tokens / args.cycles:.2f} tokens a session a cycle; sessions differ at cycles "
            f"{differ[:10]}{'...' if len(differ) > 10 else ''}{first_note}; states "
            f"{'equal' if not apart else f'DIFFER in {len(apart)}: {apart[:12]}'}; {'ok' if ok else 'FAIL'}",
            flush=True,
        )

    # 2. back and forth: session 0 between batched cycles (sessions 0, 2, 3) and C1's cycles; session 1 its twin
    greedy = SamplingParams(temperature=0)
    k_rows = runner.speculative_rows
    last = [int(np.argmax(prefill(i))) for i in range(4)]
    twin = Sampler(greedy, prompt)
    together = [0, 2, 3]
    r3 = batch.K[len(together)] + 1
    for part in range(4):
        if part % 2 == 0:  # batched cycles of sessions 0, 2, 3
            for _ in range(24):
                results = batch.cycle(together, [last[i] for i in together], [[greedy_row] * r3] * 3)
                for i, (r_rows, n) in zip(together, results, strict=True):
                    last[i] = int(r_rows[n, 0])
            label = "batched"
        else:
            contexts.activate(0)
            for _ in range(args.alone):
                rows_out, n = runners[0].feed_speculative(last[0], twin.device_rows(k_rows))
                last[0] = int(rows_out[n, 0])
            label = "cycles"
        state = consistent(0)
        failures += state != "in order"
        print(f"part {part} ({label}): session 0 at {contexts.host(0, 'pos')}: {state}", flush=True)
    # the twin: session 1 fed session 0's tokens one at a time by plain one-row decoding, greedy
    contexts.activate(1)
    mine = list(runners[0].tokens[len(prompt) :])
    plain_out = [int(runners[1].feed_sampled(token, greedy_row)[0]) for token in mine]
    agree = sum(a == b for a, b in zip(plain_out[:-1], mine[1:], strict=False))
    print(
        f"back and forth: {len(mine)} tokens; one-row plain decoding of the same tokens agrees with the next token at "
        f"{agree} of {len(mine) - 1} steps (decision 3: batched rows may round apart from one row)",
        flush=True,
    )
    print("FAIL" if failures else "ok")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
