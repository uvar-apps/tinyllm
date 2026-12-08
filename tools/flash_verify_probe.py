"""Batched draft and verify of Qwen3.8-Flash-Next's sessions (`tinyllm.sessions.flash_verify`, docs/07 step C5),
`tools/verify_probe.py` (C4's, for Qwen4-35B-A3B) on Flash-Next's runner and modules: what a
verify of B sessions gives each against its own one-row decode, whether its in-program rollback leaves each session
as after its accepted rows, whether a row depends on anything but its own session, how batched cycles compare with
C1's cycles of one session, and what a cycle costs.

    DEV=KFD+AMD uv run python tools/flash_verify_probe.py <first shard of Qwen3.8-Flash-Next> --programs DIR --rows 2

The runner is built and warmed up as `tinyllm serve` builds it, and N sessions are made as `--sessions N` makes them
(`tinyllm.sessions.flash.build`), with the MTP file beside the model. Each session takes a prompt of its own (tinyllm's
sources, a few thousand tokens).

1. Reference: each session alone, its prompt, then `--tokens` one-row decode steps (`feed`) fed the text that follows
   it in its file: each step's greedy token, log-sum-exp, largest logit and the text's next token's NLL.
2. For each count B, the two programs, each captured on two calls whose state is thrown away (a TinyJit's first two
   calls run outside the captured program and leave other bits in the state).
   a. Teacher-forced verify: sessions 0 .. B-1, each prompt again, then verify calls whose rows are the text (the
      last token and K drafts), a draft replaced at random by a token the model never picks, so that partial
      rejections, and the rollback inside the program, run often. A row whose inputs are all the text is compared
      with the reference at its position; a session advances by its accepted rows, which are the text's. The
      sessions not in the call must keep every tensor bit for bit.
   b. The same on the same sessions in another order: each session's results must be identical bit for bit.
3. Cycles against C1: each session alone, its prompt then `--cycles` greedy cycles of K drafts (`feed_speculative`
   with the count forced: no copied block, no continued chain); then the same sessions batched (the draft program,
   the n-gram rows, the verify program). Per cycle, while the two texts agree: the drafts, n and the tokens. With
   `--drafts` a count C1 does not verify, the batched cycles alone.
4. `--time` batched cycles from where 3 left the sessions, each waited for: milliseconds in the draft call, the
   host's work between, the verify call and the host's work after; tokens a cycle; tokens a second; how many drafts
   each cycle accepted (n), and the n-gram rows the host read from the file's cached pages and from the disk.
5. `--bench`: the prompts `tools/batch_bench.py` sends instead (its code prompt of about --prompt tokens and its
   request, through the model's chat template as the server renders them), and only 4, from the end of each prompt.
   A greedy cycle of K drafts accepts the first min(n, K) of the drafts a cycle of more would accept (the draft
   head's chain does not depend on K), so one run at the most drafts gives every smaller count's tokens a cycle.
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
GREEDY = (0.0, 1.0, 1.0, 0.0, 0.0)
CORRUPT = 0.3  # the chance a teacher-forced draft is replaced


def summary(logits: np.ndarray, following: int) -> tuple[int, float, float, float]:
    """(greedy token, log-sum-exp, largest logit, NLL of `following`) of a row of logits."""
    row = logits.astype(np.float64)
    top = float(np.max(row))
    lse = float(np.log(np.sum(np.exp(row - top))) + top)
    return int(np.argmax(row)), lse, top, lse - float(row[following])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen3.8-Flash-Next")
    ap.add_argument("--programs", type=Path, default=None, help="a directory of saved programs (a copy)")
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--rows", default="2", help="session counts to try")
    ap.add_argument("--tokens", type=int, default=40, help="text tokens of the reference")
    ap.add_argument("--cycles", type=int, default=16, help="cycles compared with C1")
    ap.add_argument("--chars", type=int, default=9000, help="characters of each prompt")
    ap.add_argument("--time", type=int, default=30, help="timed cycles after the comparisons")
    ap.add_argument("--drafts", type=int, default=None, help="drafts a batched cycle (default: the session's K)")
    ap.add_argument("--same", action="store_true", help="the teacher-forced pass again in the same order too")
    ap.add_argument(
        "--layers", action="store_true", help="only: where a moved session's rows first differ, stage by stage"
    )
    ap.add_argument("--bench", action="store_true", help="batch_bench.py's prompts, and only the timed cycles")
    ap.add_argument("--prompt", type=int, default=1500, help="with --bench: tokens of each prompt (about)")
    args = ap.parse_args()
    counts = [int(c) for c in args.rows.split(",")]
    if max(counts) > args.sessions:
        raise SystemExit("more rows than sessions")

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
    from tinygrad import TinyJit
    from tinygrad.engine.jit import CapturedJit

    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.runner.upstream import UpstreamRunner
    from tinyllm.sessions import flash as s_flash
    from tinyllm.sessions import flash_batch as qb
    from tinyllm.sessions import flash_verify as qv
    from tinyllm.sessions.flash_rows_alike import rows_alike
    from tinyllm.tg import ngram as tl_ngram
    from tinyllm.tg import synchronize
    from tinyllm.tg.sampler import CANDIDATES, OUTPUT, PARAMS
    from tinyllm.tg.tokenizer import GGUFTokenizer
    from tinyllm.tg.upstream import _mapped

    # an input that is also one of a program's own buffers is copied to a staging buffer of its full size
    # (`CapturedJit.__call__`): for a region that copy would read unbacked pages. Refused before any call.
    unchecked = CapturedJit.__call__

    def checked(self: Any, input_uops: list[Any], var_vals: dict[str, int]) -> Any:
        if set(input_uops) & self._jit_bufs:
            raise SystemExit("an input is also one of the program's own buffers: it would be copied")
        return unchecked(self, input_uops, var_vals)

    CapturedJit.__call__ = checked

    start = time.perf_counter()
    runner = UpstreamRunner(  # as `tinyllm.sessions.flash_serve` builds it, with the server's defaults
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
        f"loaded in {time.perf_counter() - start:.1f}s; programs: "
        f"{'loaded' if session.programs.restored else session.programs.note}"
    )
    runner.warmup()
    print(f"warm-up {runner.warmup_seconds:.1f}s; available {mem_available():.1f} GiB")
    t = time.perf_counter()
    contexts, runners = s_flash.build(runner, args.sessions)
    print(
        f"{args.sessions} sessions in {time.perf_counter() - t:.1f}s; available {mem_available():.1f} GiB", flush=True
    )

    K = args.drafts or int(session.speculative)
    R = K + 1
    r1 = int(session._chain_rows) + 1
    print(f"K={K} drafts a cycle, verify of R={R} rows; the MTP block's catch-up over {r1} rows")
    tok = GGUFTokenizer(runner.kv)
    root = Path(__file__).resolve().parent.parent / "src" / "tinyllm"
    prompts, following = [], []  # each session's prompt, and the tokens that follow it in its file
    if args.bench:  # batch_bench.py's requests, rendered as the server renders them
        import batch_bench

        from tinyllm.frontend.template import ChatTemplate

        template = ChatTemplate(tok.chat_template, tok.bos_token, tok.eos_token)
        for i in range(args.sessions):
            content = f"{batch_bench.code(i, args.prompt)}\n\n{batch_bench.ASK}"
            prompts.append(tok.encode(template.render([{"role": "user", "content": content}])))
    for i in range(0 if args.bench else args.sessions):
        text = (root / SOURCES[i % len(SOURCES)]).read_text()
        whole, n = tok.encode(text[: args.chars + 4000]), len(tok.encode(text[: args.chars]))
        prompts.append(whole[:n])
        following.append(whole[n : n + args.tokens + 2])
        assert len(following[-1]) == args.tokens + 2, f"{SOURCES[i % len(SOURCES)]}: too short"
    print("prompts:", [len(p) for p in prompts])
    call = runner.chunk
    max_context = runner.max_context
    ple = session._ple
    slots = max_context + session.chunk
    slot = qb.table_slot(max_context, 0)
    vocab = int(runner.vocab_size)

    def prefill(i: int) -> np.ndarray:
        r, prompt = runners[i], prompts[i]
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

    # a session's host attributes, wherever they are held (`Batch._get`, `Batch._put`)
    def get(i: int, name: str) -> Any:
        return contexts.host(i, name)

    def put(i: int, name: str, value: Any) -> None:
        if i == contexts.active:
            setattr(session, name, value)
        else:
            contexts.contexts[i].host[name] = value

    # 1. the reference: each session alone, one-row plain decode along the text
    ref: list[list[tuple[int, float, float, float]]] = []
    ref_first = []
    for i in range(args.sessions):
        first = prefill(i)
        ref_first.append(int(np.argmax(first)))
        steps = []
        for s in range(0 if args.bench else args.tokens + 1):
            logits = np.array(runners[i].feed([following[i][s]]), dtype=np.float32)
            steps.append(summary(logits, following[i][s + 1]))
        ref.append(steps)
    print(f"reference: {args.tokens + 1} one-row steps a session; available {mem_available():.1f} GiB", flush=True)

    positional = {"cache_kv": 3, "cache_kg": 1}

    def digests(i: int) -> dict[str, str]:
        """Each of session i's tensors, hashed (of what is indexed by position, the positions backed)."""
        assert contexts.pool is not None
        limit = min(contexts.pool.backed(i), get(i, "pos") + 64)
        out = {}
        for place, t in zip(contexts.places, contexts.contexts[i].tensors, strict=True):
            if place.name in positional:
                axis = positional[place.name]
                t = t.shrink(tuple((0, limit) if a == axis else None for a in range(t.ndim)))
            out[place.shown] = hashlib.sha256(t.numpy().tobytes()).hexdigest()[:16]
        return out

    keys = qv.state_keys(contexts)
    assert (id(session), "_vh") in keys, "the session's `_vh` is not among the sessions' own tensors"
    state_inputs = {i: qb.state_of(contexts, i, keys) for i in range(args.sessions)}
    vprev, vrow, vpos = qv.variables(max(counts), max_context, r1)
    programs: dict[int, Any] = {}

    def make(B: int) -> Any:
        """The draft and verify programs of B sessions, and their inputs and outputs."""
        if B not in programs:
            draft = TinyJit(qv.draft_function(session, keys, B, K))
            verify = TinyJit(qv.verify_function(session, keys, slot, B, R))
            programs[B] = (
                draft,
                verify,
                (_mapped(B * r1), _mapped(B * K)),
                (_mapped(B * R * (PARAMS + 1)), _mapped(B * R * OUTPUT + B)),
            )
        return programs[B]

    def run_jit(jit: Any, io: tuple[Any, Any], rows: list[int], bound: list[Any]) -> None:
        state = [t for i in rows for t in state_inputs[i]]
        if jit.captured is None:
            jit(io[0], io[1], *state, *bound)
        else:
            uops = [io[0].uop.base, io[1].uop.base, *(t.uop.base for t in state)]
            jit.captured(uops, {var.expr: int(val) for var, val in (b.unbind() for b in bound)})

    def before(rows: list[int]) -> None:
        """What a session's own cycle does first: a deferred restore, rows written ahead dropped, positions backed."""
        for i in rows:
            if get(i, "_restore_row") is not None:
                contexts.activate(i)
                session._settle()
            ahead = get(i, "_ple_ahead")
            if ahead is not None:
                ahead[2].result()
                put(i, "_ple_ahead", None)
            assert contexts.pool is not None and contexts.pool.grow(i, runners[i].reach(R + 8))

    def write_rows(rows: list[int], verify_rows: list[list[int]]) -> None:
        """Each session's verify rows into its history, and their n-gram rows into the call's slots."""
        ids = []
        for i, toks in zip(rows, verify_rows, strict=True):
            pos, history = get(i, "pos"), get(i, "_history")
            if len(history) < pos:
                raise RuntimeError(f"session {i}: history of {len(history)} at position {pos}")
            del history[pos:]
            history.extend(toks)
            if session.copy:
                get(i, "_text")[pos : pos + R] = toks
            ids.append(tl_ngram.row_ids(ple.ple, history, pos, R))
        ple.table.write(slot, np.concatenate(ids), slots)

    def verify_call(rows: list[int], verify_rows: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        """One verify of sessions `rows`, greedy: (samples (B, R, OUTPUT), n (B,)), copies."""
        B = len(rows)
        _, verify, _, (io_in, io_out) = make(B)
        grid = io_in[1].reshape(B, R, PARAMS + 1)
        grid[:, :, :PARAMS] = GREEDY
        grid[:, :, PARAMS] = np.asarray(verify_rows, dtype=np.float32)
        bound = [vpos[b].bind(int(get(i, "pos"))) for b, i in enumerate(rows)]
        run_jit(verify, (io_in[0], io_out[0]), rows, bound)
        synchronize()
        out = io_out[1]
        return out[: B * R * OUTPUT].reshape(B, R, OUTPUT).copy(), out[B * R * OUTPUT :].astype(np.int64)

    def draft_call(rows: list[int], last: list[int]) -> np.ndarray:
        """One draft call of sessions `rows`, each after its sampled token `last[b]`: drafts (B, K), a copy."""
        B = len(rows)
        draft, _, (io_in, io_out), _ = make(B)
        tokens = io_in[1].reshape(B, r1)
        prev, row, at = [], [], []
        for b, i in enumerate(rows):
            p, r = get(i, "_spec_prev")
            mtp = get(i, "_mtp_tokens")
            mtp[r] = float(last[b])
            tokens[b] = mtp
            prev.append(vprev[b].bind(int(p)))
            row.append(vrow[b].bind(int(r)))
            at.append(vpos[b].bind(int(get(i, "pos"))))
        run_jit(draft, (io_in[0], io_out[0]), rows, prev + row + at)
        synchronize()
        return io_out[1].reshape(B, K).astype(np.int64)

    def after(rows: list[int], last: list[int], samples: np.ndarray, n: np.ndarray) -> list[int]:
        """A batched cycle's host work after the verify (`UpstreamSession.speculate`'s): each session's next token."""
        nxt = []
        for b, i in enumerate(rows):
            nb, pos = int(n[b]), int(get(i, "pos"))
            get(i, "_mtp_tokens")[:R] = samples[b, :, 0]
            put(i, "_spec_prev", (pos, nb))
            put(i, "_copy_prev", (False, False))
            put(i, "_restore_row", None)
            put(i, "last_drafted", K)
            put(i, "last_copied", False)
            put(i, "last_sampled", False)
            put(i, "pos", pos + nb + 1)
            del get(i, "_history")[pos + nb + 1 :]
            r = runners[i]
            r._written_end = max(r._written_end, len(r.tokens) + K + 1)
            r._extend([int(last[b]), *(int(t) for t in samples[b, :nb, 0])])
            if r.checkpoints.slots and len(r.tokens) - r._last_checkpoint >= r.checkpoint_every:
                contexts.activate(i)
                r._checkpoint(prompt=False)
            nxt.append(int(samples[b, nb, 0]))
        return nxt

    def cycle(rows: list[int], last: list[int], timing: list[list[float]] | None = None) -> tuple[Any, ...]:
        """One batched cycle: (each session's next token, the drafts, the samples, n)."""
        t0 = time.perf_counter()
        before(rows)
        t1 = time.perf_counter()
        d = draft_call(rows, last)
        t2 = time.perf_counter()
        write_rows(rows, [[int(last[b]), *(int(x) for x in d[b])] for b in range(len(rows))])
        t3 = time.perf_counter()
        samples, n = verify_call(rows, [[int(last[b]), *(int(x) for x in d[b])] for b in range(len(rows))])
        t4 = time.perf_counter()
        nxt = after(rows, last, samples, n)
        t5 = time.perf_counter()
        if timing is not None:
            timing.append([(z - a) * 1000 for a, z in ((t0, t1), (t1, t2), (t2, t3), (t3, t4), (t4, t5))])
        return nxt, d, samples, n

    def capture(B: int) -> None:
        """Each program captured on two calls on sessions 0 .. B-1, their state thrown away (prompts again after)."""
        rows = list(range(B))
        t = time.perf_counter()
        for i in rows:
            prefill(i)
        last = [ref_first[i] for i in rows]
        with rows_alike():  # as `VerifyBatch.capture` builds them
            for _ in range(2):
                last = cycle(rows, last)[0]
        draft, verify, _, _ = make(B)
        assert draft.captured is not None and verify.captured is not None
        print(f"B={B}: draft and verify programs traced and captured in {time.perf_counter() - t:.1f}s", flush=True)

    def teacher(rows: list[int]) -> dict[int, list[tuple[np.ndarray, int]]]:
        """2a: the rows' prompts again, then teacher-forced verify calls; each session's (samples, n) by call."""
        B = len(rows)
        for i in rows:
            prefill(i)
        idle = [i for i in range(args.sessions) if i not in rows][-1:]
        held = {i: digests(i) for i in idle}
        s = {i: 0 for i in rows}  # each session's place in its text: it holds the prompt and following[:s]
        record: dict[int, list[tuple[np.ndarray, int]]] = {i: [] for i in rows}
        worst = {i: [0.0, 0.0] for i in rows}  # largest relative difference of the log-sum-exp, of the top logit
        agree = {i: [0, 0] for i in rows}  # greedy tokens equal, rows compared
        nll = {i: ([], []) for i in rows}  # the text's NLL batched and one-row, where the candidates hold it
        partial = 0
        c = 0
        while all(s[i] + R <= args.tokens for i in rows):
            verify_rows, valid = [], []
            for i in rows:
                text = following[i][s[i] : s[i] + R]
                rng = np.random.default_rng(1000 * i + c)
                toks, first_bad = list(text), R
                for j in range(1, R):
                    if rng.random() < CORRUPT:
                        greedy = ref[i][s[i] + j - 1][0]
                        toks[j] = (greedy + 7919) % vocab  # never the greedy token there
                        first_bad = min(first_bad, j)
                verify_rows.append(toks)
                valid.append(first_bad)
            before(rows)
            write_rows(rows, verify_rows)
            samples, n = verify_call(rows, verify_rows)
            for b, i in enumerate(rows):
                record[i].append((samples[b].copy(), int(n[b])))
                for j in range(valid[b]):
                    g, lse, top, theirs = ref[i][s[i] + j]
                    out = samples[b, j]
                    agree[i][0] += int(out[0]) == g
                    agree[i][1] += 1
                    worst[i][0] = max(worst[i][0], abs(out[1] - lse) / max(abs(lse), 1.0))
                    worst[i][1] = max(worst[i][1], abs(out[2] - top) / abs(top))
                    ids = out[2 + (OUTPUT - 2) // 2 :].astype(np.int64)
                    hit = np.flatnonzero(ids == following[i][s[i] + j + 1])
                    if hit.size:
                        nll[i][0].append(float(out[1] - out[2 + hit[0]]))
                        nll[i][1].append(theirs)
                accepted = verify_rows[b][1 : int(n[b]) + 1]
                assert accepted == list(following[i][s[i] + 1 : s[i] + 1 + int(n[b])]), "an accepted row off the text"
                partial += int(n[b]) < K
            for b, i in enumerate(rows):  # the session advances by its accepted rows, all of them the text's
                nb, pos = int(n[b]), int(get(i, "pos"))
                put(i, "pos", pos + nb + 1)
                put(i, "_spec_prev", (pos, nb))
                put(i, "_restore_row", None)
                del get(i, "_history")[pos + nb + 1 :]
                s[i] += nb + 1
            c += 1
        unchanged = {i: digests(i) == held[i] for i in idle}
        for i in rows:
            a, b2 = nll[i]
            scores = f"{statistics.mean(a):.3f}/{statistics.mean(b2):.3f}" if a else "-"
            print(
                f"  session {i}: rows compared {agree[i][1]}, greedy agrees {agree[i][0]}; largest relative "
                f"difference: log-sum-exp {worst[i][0]:.1e}, top logit {worst[i][1]:.1e}; mean NLL of the text "
                f"batched/one-row {scores} ({len(a)} rows); text tokens through {s[i]}"
            )
        print(
            f"B={B} sessions {rows}: {c} verify calls, {partial} partly rejected; idle session(s) {idle} unchanged "
            f"{unchanged}",
            flush=True,
        )
        return record

    def against_c1(rows: list[int]) -> list[int]:
        """3: each session alone with C1's cycles, then batched; returns each session's next token after."""
        if K not in session.verify_counts:  # C1 verifies only its own counts: the batched cycles alone
            print(f"B={len(rows)}: C1 verifies {session.verify_counts} drafts, not {K}: no comparison")
            last = [ref_first[i] for i in rows]
            for i in rows:
                prefill(i)
            for _ in range(args.cycles):
                last = cycle(rows, last)[0]
            return last
        params = np.tile(np.asarray(GREEDY, dtype=np.float32), (int(session.speculative_rows), 1))
        c1: dict[int, list[tuple[list[int], int, list[int]]]] = {}
        for i in rows:
            prefill(i)
            last = ref_first[i]
            rec = []
            for _ in range(args.cycles):
                out, nb = runners[i].feed_speculative(last, params, verify=K)
                drafted = [int(x) for x in session._drafts_io[1]]
                produced = [int(x) for x in out[: nb + 1, 0]]
                rec.append((drafted, int(nb), produced))
                last = produced[-1]
            c1[i] = rec
        for i in rows:
            prefill(i)
        last = [ref_first[i] for i in rows]
        mine: dict[int, list[tuple[list[int], int, list[int]]]] = {i: [] for i in rows}
        for _ in range(args.cycles):
            nxt, d, samples, n = cycle(rows, last)
            for b, i in enumerate(rows):
                nb = int(n[b])
                mine[i].append(([int(x) for x in d[b]], nb, [int(x) for x in samples[b, : nb + 1, 0]]))
            last = nxt
        for i in rows:
            text_a = [t for _, _, p in c1[i] for t in p]
            text_b = [t for _, _, p in mine[i] for t in p]
            same = next((k for k, (x, y) in enumerate(zip(text_a, text_b, strict=False)) if x != y), None)
            upto = min(len(text_a), len(text_b)) if same is None else same
            compared = drafts_same = n_same = 0
            done_a = done_b = 0
            for (da, na, pa), (db, nb, pb) in zip(c1[i], mine[i], strict=True):
                if done_a + len(pa) > upto or done_b + len(pb) > upto or done_a != done_b:
                    break
                compared += 1
                drafts_same += da == db
                n_same += na == nb
                done_a += len(pa)
                done_b += len(pb)
            mean_a = statistics.mean(n for _, n, _ in c1[i])
            mean_b = statistics.mean(n for _, n, _ in mine[i])
            print(
                f"  session {i}: texts agree for {upto} tokens{'' if same is None else ' (then part)'}; cycles "
                f"compared {compared}: drafts equal {drafts_same}, n equal {n_same}; drafts accepted a cycle C1 "
                f"{mean_a:.2f}, batched {mean_b:.2f}"
            )
        print(f"B={len(rows)}: {args.cycles} cycles a session against C1", flush=True)
        return last

    def differences(first: dict[int, list[Any]], second: dict[int, list[Any]]) -> tuple[dict[int, bool], dict, str]:
        """Each session both passes ran: whether its results are identical over the calls both made, those counts,
        and where the first difference of each differing session lies (call, row, fields, largest difference)."""
        both = sorted(set(first) & set(second))
        # the calls both passes made (a pass ends when one of its sessions reaches the end of its text)
        common = {i: min(len(first[i]), len(second[i])) for i in both}
        same, notes = {}, []
        for i in both:
            same[i] = True
            for c, (x, y) in enumerate(zip(first[i][: common[i]], second[i][: common[i]], strict=True)):
                if np.array_equal(x[0], y[0]) and x[1] == y[1]:
                    continue
                same[i] = False
                rows_off = sorted({int(r) for r in np.argwhere(x[0] != y[0])[:, 0]})
                fields = sorted({int(f) for f in np.argwhere(x[0] != y[0])[:, 1]})
                # fields: the token, the log-sum-exp, the candidates' logits, then their ids
                gap = np.abs(x[0].astype(np.float64) - y[0].astype(np.float64))
                values = gap[:, 1 : 2 + CANDIDATES]
                worst = np.unravel_index(int(np.argmax(values)), values.shape)
                size = abs(float(x[0][worst[0], 1 + worst[1]]))
                notes.append(
                    f"session {i}: call {c} first, rows {rows_off}, fields {fields[:8]}, tokens differ "
                    f"{int(np.sum(gap[:, 0] > 0))}, log-sum-exp gap {float(np.max(gap[:, 1])):.3e}, largest logit "
                    f"gap {float(np.max(values)):.3e} (of {size:.3e}), ids differ "
                    f"{int(np.sum(gap[:, 2 + CANDIDATES :] > 0))}, n {x[1]}/{y[1]}"
                )
                break
        return same, common, "; ".join(notes)

    def layers(rows: list[int]) -> dict[tuple[Any, ...], dict[int, np.ndarray]]:
        """The verify's forward run step by step outside a program, on each session's prompt and the text's next R
        tokens: each session's rows after each block's n-gram layer, mixer and feed-forward, and the logits."""
        from tinygrad import Tensor, dtypes
        from tinygrad.llm.model import GatedDeltaNetBlock

        B = len(rows)
        for i in rows:
            prefill(i)
        verify_rows = [[int(t) for t in following[i][:R]] for i in rows]
        before(rows)
        write_rows(rows, verify_rows)
        sessions = qb.rows_from(keys, [t for i in rows for t in state_inputs[i]])
        positions = [vpos[b].bind(int(get(i, "pos"))) for b, i in enumerate(rows)]
        tokens = Tensor([[t for toks in verify_rows for t in toks]], dtype=dtypes.int32)
        model, back, P = session.model, qv.Rollback(R), qv.padded(B * R)
        x = qv._pad_rows(qv._embed(model, tokens).float(), P)
        x = x.unsqueeze(2).expand(1, P, model.config.hc.count, x.shape[-1]).contiguous().realize()
        out: dict[tuple[Any, ...], dict[int, np.ndarray]] = {}

        def keep(name: tuple[Any, ...], t: Tensor) -> None:
            a = t.numpy()
            out[name] = {i: a[0, b * R : (b + 1) * R].copy() for b, i in enumerate(rows)}

        for li, block in enumerate(model.blk):
            if hasattr(block, "ple"):
                x = (x + qv._ple(block.ple, x, sessions, positions, R, slot, back)).contiguous().realize()
                keep((li, "ple"), x)
            is_delta = isinstance(block, GatedDeltaNetBlock)

            def attend(h: Tensor, block: Any = block, is_delta: bool = is_delta) -> tuple[Tensor, None]:
                h = block.attn_norm(h)
                if is_delta:
                    return qv._delta(block, h, sessions, positions, R, back), None
                return qv.attention(block, h, sessions, positions, R), None

            x = block.hc_attn(x, attend)[0].contiguous().realize()
            keep((li, "delta" if is_delta else "attention"), x)
            ffn = block.hc_ffn(x, lambda h, block=block: (block._feed_forward(block.ffn_norm(h), None), None))
            x = ffn[0].contiguous().realize()
            keep((li, "feed-forward"), x)
        keep(("head",), qv.head(model, x).reshape(1, P, -1).realize())
        return out

    if args.layers:
        for B in counts:
            rows = list(range(B))
            other = [(i + 1) % args.sessions for i in rows][::-1]
            first, second = layers(rows), layers(other)
            for i in sorted(set(rows) & set(other)):
                where = "identical at every stage"
                for name in first:
                    a, b = first[name][i], second[name][i]
                    if not np.array_equal(a, b):
                        off = sorted({int(r) for r in np.argwhere(a != b)[:, 0]})
                        gap = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                        where = f"first differs at {name}: rows {off}, largest {gap:.3e} (of {np.max(np.abs(a)):.3e})"
                        break
                print(f"B={B}: session {i} at places {rows.index(i)} and {other.index(i)}: {where}", flush=True)
        return 0

    def timed(B: int, rows: list[int], last: list[int]) -> None:
        """4: `--time` batched cycles of sessions `rows` after their tokens `last`, each waited for."""
        if not args.time:
            return
        timing: list[list[float]] = []
        produced = []
        cold, warm = getattr(ple.table, "cold", 0), getattr(ple.table, "warm", 0)
        for _ in range(args.time):
            last, _, _, n = cycle(rows, last, timing)
            produced.append([int(x) + 1 for x in n])
        cold, warm = getattr(ple.table, "cold", 0) - cold, getattr(ple.table, "warm", 0) - warm
        total = [sum(t) for t in timing]
        med = statistics.median(total)
        tokens = statistics.mean(sum(p) for p in produced)
        split = ", ".join(
            f"{name} {statistics.median(t[k] for t in timing):.2f}"
            for k, name in enumerate(("before", "draft", "rows", "verify", "after"))
        )
        rate = 1000 * sum(sum(p) for p in produced) / sum(total)
        each = [1000 * sum(p[b] for p in produced) / sum(total) for b in range(B)]
        print(
            f"B={B}: {med:.2f} ms a cycle (median), {tokens:.2f} tokens a cycle (mean), {rate:.1f} tok/s in all, "
            f"per session median {statistics.median(each):.1f} tok/s; median ms: {split}; positions "
            f"{[get(i, 'pos') for i in rows]}; available {mem_available():.1f} GiB",
            flush=True,
        )
        accepted = [x - 1 for p in produced for x in p]  # n of every session's every cycle
        histogram = [accepted.count(k) for k in range(K + 1)]
        smaller = {k: 1 + statistics.mean(min(a, k) for a in accepted) for k in range(1, K + 1)}
        print(
            f"B={B}: drafts accepted a cycle (n = 0 .. {K}): {histogram}; tokens a session a cycle with k drafts "
            f"{ {k: round(v, 3) for k, v in smaller.items()} }; n-gram rows read: {warm} from cached pages, {cold} "
            f"from the disk",
            flush=True,
        )

    for B in counts:
        rows = list(range(B))
        capture(B)
        if args.bench:  # 5: from the end of each prompt, the timed cycles only
            last = [int(np.argmax(prefill(i))) for i in rows]
            timed(B, rows, last)
            continue
        first = teacher(rows)
        if args.same:
            same, common, notes = differences(first, teacher(rows))
            print(f"B={B}: the same sessions in the same places again, identical {same} over {common} {notes}")
        other = [(i + 1) % args.sessions for i in rows][::-1]
        if other != rows:
            second = teacher(other)
            same, common, notes = differences(first, second)
            moved = {i: (rows.index(i), other.index(i)) for i in same}
            print(
                f"B={B}: a session in another place beside others, results identical {same} over its first "
                f"{common} calls (places {moved}) {notes}"
            )
        timed(B, rows, against_c1(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
