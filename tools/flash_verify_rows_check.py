"""The batched draft-and-verify cycles that `tinyllm serve --sessions N --batch-verify` runs on Qwen3.8-Flash-Next
(`tinyllm.sessions.flash_verify_step.VerifyBatch`, C5): whether a session gives what any other session gives in any
place of a cycle, over many cycles of every count's programs, and whether a session goes from batched cycles to C1's
draft-and-verify cycles and back with its host state in order. Flash-Next's own copy of
`tools/verify_batch_rows_check.py` (Qwen4's): a program's kernels come from a search, and what a search chose belongs
to the set built (docs/07 16.2), so each set is checked.

    DEV=KFD+AMD uv run python tools/flash_verify_rows_check.py <model.gguf> --programs DIR --verify-programs DIR2

The runner is built and warmed up as `tinyllm serve` builds it, the sessions as `--sessions N` makes them, and the
batched programs as `--batch-verify` builds them (loaded from --verify-programs, or captured and saved there: the
server given `--program-cache DIR` keeps them in DIR/verify).

1. Sessions alike: for each count B, sessions 0 .. B-1 each take the same prompt (C1's prefill), then --cycles
   batched cycles, each session after the token it produced last: greedy cycles and sampled ones in turn, the sampled
   ones with one uniform number a row for all the sessions. Every session's samples (each row's token, log-sum-exp and
   candidates) and accepted count must equal session 0's bit for bit at every cycle, and the sessions' state must be
   equal afterwards at their accepted rows: below the position, and the MTP block's below the last verify's first row
   (`_spec_prev`). From there the MTP block holds what the draft program's catch-up wrote from all `_chain_rows` + 1
   rows of `_vh`, of which a verify of R rows writes R; the others are as the session's earlier work left them (the
   warm-up's chains on session 0, the capture of each count on its first sessions; a prefill leaves them be). A cycle's
   catch-up starts at that row and rewrites them before reading them; a prefill reads them, as it reads the rows past
   the accepted ones after C1's cycles. They steer drafts, not outputs; where they differ is printed. The counts run
   from the most sessions down, so that the sessions of a count share their recent history. What a session's draft block
   holds may depend on its own history; nothing may depend on its place.
2. Back and forth: session 0 between batched cycles (sessions 0, 2, 3) and C1's cycles alone (`feed_speculative`,
   greedy), twice. After each part its position, its runner's tokens, its n-gram history and its text agree; every
   token it produced is then checked against session 1 fed the same tokens by one-row plain decoding.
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="Qwen3.8-Flash-Next's GGUF (its MTP block next to it)")
    ap.add_argument("--programs", type=Path, required=True, help="a directory of Flash-Next's saved programs (a copy)")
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
    from tinyllm.server.serve import (
        ARCH_BEAM,
        ARCH_CHUNK,
        ARCH_COPY,
        ARCH_DRAFTS,
        ARCH_EXTEND,
        architecture,
        default_context,
        find_mtp,
    )

    arch = architecture(args.model)
    if arch != "qwen4exp" or qwen4.handles(args.model):
        raise SystemExit(f"{args.model} is not Qwen3.8-Flash-Next")
    mtp = find_mtp(args.model)
    if mtp is None:
        raise SystemExit(f"no MTP block next to {args.model.name}")
    if ARCH_BEAM[arch]:
        os.environ.setdefault("JITBEAM", str(ARCH_BEAM[arch]))
    from tinyllm import device

    device.configure("amd")
    from tinyllm.engine.sampling import Sampler, SamplingParams
    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.runner.upstream import UpstreamRunner
    from tinyllm.sessions import flash as s_flash
    from tinyllm.sessions import flash_verify as qv
    from tinyllm.sessions.flash_verify_step import VerifyBatch
    from tinyllm.tg.sampler import CANDIDATES
    from tinyllm.tg.tokenizer import GGUFTokenizer

    start = time.perf_counter()
    runner = UpstreamRunner(  # as `tinyllm.sessions.flash_verify_serve` builds it, with the server's defaults
        args.model,
        default_context(args.model),
        chunk=ARCH_CHUNK[arch],
        speculative=ARCH_DRAFTS[arch][0],
        drafter=None,
        checkpoints=CHECKPOINTS,
        mtp_path=mtp,
        copy=ARCH_COPY[arch],
        programs=args.programs,
        extend=ARCH_EXTEND[arch],
        yarn=None,
    )
    session = runner.session
    print(
        f"loaded in {time.perf_counter() - start:.1f}s; programs {'loaded' if session.programs.restored else 'built'}"
    )
    runner.warmup()
    contexts, runners = s_flash.build(runner, args.sessions)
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
    taken: dict[str, int] = {}  # a session's tensors by name: those the batched programs take, and the others
    left: dict[str, list[str]] = {}
    for place in contexts.places:
        if place.name in qv.STATE:
            taken[place.name] = taken.get(place.name, 0) + 1
        else:
            left.setdefault(place.name, []).append(place.shown)
    print(
        f"a session's {len(contexts.places)} tensors: the programs take {sum(taken.values())} ({taken}); not taken: "
        f"{ {name: shown[:3] for name, shown in left.items()} }",
        flush=True,
    )

    tok = GGUFTokenizer(runner.kv)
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

    def end(i: int, place: Any) -> int:
        """The positions of session i's tensor at `place` that are its accepted rows': below its position, and for
        the MTP block's below the first row of the last verify (`_spec_prev`). The MTP block's rows from there are
        written by the draft program's catch-up over all `_chain_rows` + 1 rows of `_vh`, past the K + 1 a cycle's
        verify writes, so they come from the session's own earlier work; the next catch-up, which starts there,
        rewrites them, and a prefill reads them as it reads them after C1's cycles."""
        if place.shown.startswith("session.mtp."):
            return int(contexts.host(i, "_spec_prev")[0])
        return int(contexts.host(i, "pos"))

    positional = {"cache_kv": 3, "cache_kg": 1, "cache_blk": 2}

    def below(tensor: Any, name: str, stop: int) -> Any:
        axis = positional.get(name)
        if axis is None:
            return tensor
        stop = stop // kpool if name == "cache_blk" else stop
        return tensor.shrink(tuple((0, stop) if a == axis else None for a in range(tensor.ndim)))

    def written(i: int) -> dict[str, str]:
        """Session i's state that a batched cycle takes, at its accepted rows' positions (`end`), each tensor
        hashed."""
        out = {}
        for place, tensor in zip(contexts.places, contexts.contexts[i].tensors, strict=True):
            if place.name not in qv.STATE:
                continue
            out[place.shown] = hashlib.sha256(below(tensor, place.name, end(i, place)).numpy().tobytes()).hexdigest()[
                :16
            ]
        return out

    r1 = int(session._chain_rows) + 1  # the rows of `_vh` the MTP block's catch-up reads
    vh_index = next(k for k, place in enumerate(contexts.places) if place.name == "_vh")
    mtp_places = [
        k
        for k, place in enumerate(contexts.places)
        if place.shown.startswith("session.mtp.") and place.name in positional
    ]

    def unwritten(i: int, R: int) -> str:
        """What a verify of R rows leaves as it was in session i for the catch-up: `_vh`'s and `_mtp_tokens`' rows
        from R, hashed."""
        vh = contexts.contexts[i].tensors[vh_index]
        rows_after = vh.shrink(tuple((R, r1) if a == 1 else None for a in range(vh.ndim))).numpy().tobytes()
        tokens_after = np.asarray(contexts.host(i, "_mtp_tokens"))[R:].tobytes()
        return hashlib.sha256(rows_after + tokens_after).hexdigest()[:16]

    def mtp_apart(a: int, b: int, stop: int) -> dict[str, list[int]]:
        """Where session b's MTP block differs from session a's below position `stop`: positions (blocks, for
        `cache_blk`) by tensor."""
        out = {}
        for k in mtp_places:
            place = contexts.places[k]
            axis = positional[place.name]
            x = below(contexts.contexts[a].tensors[k], place.name, stop).numpy()
            y = below(contexts.contexts[b].tensors[k], place.name, stop).numpy()
            diff = np.moveaxis(x != y, axis, 0).reshape(x.shape[axis], -1).any(axis=1)
            if diff.any():
                out[place.shown.removeprefix("session.mtp.")] = [int(v) for v in np.flatnonzero(diff)][:8]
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
        held = {i: unwritten(i, R) for i in rows}  # what this count's cycles leave as it is for the catch-up
        tokens, made_tokens, first_note = [first] * B, 0, ""
        differ: list[int] = []
        accepted: list[int] = []
        t = time.perf_counter()
        for c in range(args.cycles):
            p = [greedy_row] * R if c % 2 == 0 else [[*sampled, float(u)] for u in rng.random(R)]  # one u a row
            caught_up = int(contexts.host(rows[0], "_spec_prev")[0])  # where this cycle's catch-up starts
            results = batch.cycle(rows, tokens, [p] * B)
            ref_rows, ref_n = results[0]
            if any(not np.array_equal(r_rows, ref_rows) or n != ref_n for r_rows, n in results[1:]):
                if not differ:  # where the first difference lies: sessions, rows, fields, largest gap
                    off = [
                        i for i, (r_rows, n) in enumerate(results) if not np.array_equal(r_rows, ref_rows) or n != ref_n
                    ]
                    r_rows, n = results[off[0]]
                    at = np.argwhere(r_rows != ref_rows)
                    gap = np.abs(r_rows.astype(np.float64) - ref_rows.astype(np.float64))
                    logits = gap[:, 2 : 2 + CANDIDATES]  # the fields: token, log-sum-exp, candidates' logits, ids
                    size = float(np.max(np.abs(ref_rows[:, 1])))
                    first_note = (
                        f"; first at cycle {c} ({'greedy' if c % 2 == 0 else 'sampled'}): sessions {off}, rows "
                        f"{sorted({int(r) for r in at[:, 0]})}, fields {sorted({int(f) for f in at[:, 1]})[:8]}, "
                        f"tokens differ {int(np.sum(gap[:, 0] > 0))}, log-sum-exp gap {float(np.max(gap[:, 1])):.3e} "
                        f"(of {size:.3e}), largest logit gap {float(np.max(logits)):.3e}, "
                        f"ids differ {int(np.sum(gap[:, 2 + CANDIDATES :] > 0))}, accepted {n}/{ref_n}"
                    )
                differ.append(c)
            tokens = [int(r_rows[n, 0]) for r_rows, n in results]
            made_tokens += ref_n + 1
            accepted.append(ref_n)
        seconds = time.perf_counter() - t
        states = [written(i) for i in rows]
        apart = [name for name in states[0] if len({s[name] for s in states}) > 1]
        # the MTP block below the last catch-up's rows' end: equal among sessions that held the same rows for it
        spec, pos = int(contexts.host(rows[0], "_spec_prev")[0]), int(contexts.host(rows[0], "pos"))
        reach = caught_up + r1  # the last cycle's catch-up wrote from caught_up on, its drafts from spec on
        groups: dict[str, list[int]] = {}
        for i in rows:
            groups.setdefault(held[i], []).append(i)
        alike_apart = {i: d for g in groups.values() for i in g[1:] if (d := mtp_apart(g[0], i, reach))}
        from_first = {i: d for i in rows[1:] if (d := mtp_apart(rows[0], i, reach))}
        ok = not differ and not apart and not alike_apart
        failures += not ok
        state = "equal" if not apart else f"DIFFER in {len(apart)}: {apart[:12]}"
        greedy_tokens = 1 + statistics.mean(accepted[0::2])
        sampled_tokens = 1 + statistics.mean(accepted[1::2])
        print(
            f"B={B} ({batch.K[B]} drafts): {args.cycles} cycles in {seconds:.1f}s ({seconds / args.cycles * 1e3:.1f} "
            f"ms), {made_tokens / args.cycles:.2f} tokens a session a cycle (greedy {greedy_tokens:.2f}, sampled "
            f"{sampled_tokens:.2f}); sessions differ at cycles {differ[:10]}{'...' if len(differ) > 10 else ''}"
            f"{first_note}; states at the accepted rows {state}"
            f"; sessions by the rows the catch-up reads past the verify's {list(groups.values())}: the MTP block apart "
            f"within one {alike_apart or 'nowhere'}; from session {rows[0]}'s (the last verify's first row {spec}, "
            f"position {pos}, compared below {reach}): {from_first or 'nowhere'}; {'ok' if ok else 'FAIL'}",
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
