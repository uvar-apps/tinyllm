"""The batched steps that `tinyllm serve --sessions N --batch` runs (`tinyllm.sessions.qwen4_batch_step.Batch`), on
Qwen4-35B-A3B: whether a row gives what any other row gives, over hundreds of steps of every program, and whether a
session goes from batched steps to C1's draft-and-verify cycles and back with its host state in order.

    DEV=KFD+AMD uv run python tools/batch_rows_check.py <first shard> --programs DIR --batch-programs DIR2

The runner is built and warmed up as `tinyllm serve` builds it, the sessions as `--sessions N` makes them, and the
batched programs as `--batch` builds them (loaded from --batch-programs, or captured and saved there).

1. Rows alike: for each program of B rows, sessions 0 .. B-1 each take the same prompt (C1's prefill), then --steps
   batched steps, each row fed the token it sampled last, with the program's own sampler: greedy steps and sampled
   ones in turn, the sampled ones with one uniform number for all the rows. Every row's samples (the token, the
   log-sum-exp and the candidates) must equal row 0's bit for bit at every step, and the sessions' state written
   (positions below the end) must be equal afterwards.
2. Back and forth: session 0, after its batched steps, runs C1's cycles alone (`feed_speculative`, greedy), then
   batched steps again beside the others, then cycles again. After each part its position, its runner's tokens, its
   n-gram history and its text agree, the cycles' acceptance is printed, and every token the cycles give after a
   batched stretch is checked against session 1 fed the same tokens by one-row plain decoding (`feed_sampled`).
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
    ap.add_argument("--batch-programs", type=Path, required=True, help="where the batched programs are kept")
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300, help="batched steps of each program")
    ap.add_argument("--chars", type=int, default=9000, help="characters of the prompt")
    ap.add_argument("--cycles", type=int, default=40, help="C1 cycles in each part of the back and forth")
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
    from tinyllm.sessions import qwen4_batch as qb
    from tinyllm.sessions.qwen4_batch_step import Batch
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
    batch = Batch(runner, contexts, runners, args.batch_programs)
    made = batch.capture()
    saved = batch.programs.save() if made else False
    print(
        f"batched programs of {batch.counts} rows: {'loaded' if batch.programs.restored else 'built'}"
        f"{', saved' if saved else ''} {batch.programs.note} in {time.perf_counter() - t:.1f}s; "
        f"{free - mem_available():.1f} GiB; available {mem_available():.1f} GiB",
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

    def written(i: int) -> str:
        """Session i's state that a batched call takes, below its position, hashed."""
        pos = contexts.host(i, "pos")
        digest = hashlib.sha256()
        for place, tensor in zip(contexts.places, contexts.contexts[i].tensors, strict=True):
            if place.name not in qb.STATE:
                continue
            axis = {"cache_kv": 3, "cache_kg": 1}.get(place.name)
            if axis is not None:
                tensor = tensor.shrink(tuple((0, pos) if a == axis else None for a in range(tensor.ndim)))
            elif place.name == "cache_blk":
                tensor = tensor.shrink((None, None, (0, pos // kpool)))
            digest.update(tensor.numpy().tobytes())
        return digest.hexdigest()[:16]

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
    sampled = [0.7, 40.0, 0.95, 0.0]
    failures = 0

    # 1. rows alike
    for B in batch.counts:
        rows = list(range(B))
        first = int(np.argmax(prefill(0)))
        for i in rows[1:]:
            prefill(i)
        tokens, differ, hist = [first] * B, [], []
        t = time.perf_counter()
        for s in range(args.steps):
            p = [0.0, 1.0, 1.0, 0.0, 0.0] if s % 2 == 0 else [*sampled, float(rng.random())]
            out = np.array(batch.step(rows, tokens, [p] * B))
            if any(not np.array_equal(out[b], out[0]) for b in rows[1:]):
                differ.append(s)
            tokens = [int(out[b, 0]) for b in rows]
            hist.append(tokens[0])
        seconds = time.perf_counter() - t
        digests = {written(i) for i in rows}
        ok = not differ and len(digests) == 1
        failures += not ok
        print(
            f"B={B}: {args.steps} steps in {seconds:.1f}s ({seconds / args.steps * 1e3:.1f} ms); rows differ at steps "
            f"{differ[:10]}{'...' if len(differ) > 10 else ''}; states {'equal' if len(digests) == 1 else 'DIFFER'}; "
            f"distinct tokens {len(set(hist))}; {'ok' if ok else 'FAIL'}",
            flush=True,
        )

    # 2. back and forth: session 0 between batched steps (rows 0, 2, 3) and C1's cycles; session 1 is its plain twin
    greedy = SamplingParams(temperature=0)
    k_rows = runner.speculative_rows
    last = [int(np.argmax(prefill(i))) for i in range(4)]
    twin = Sampler(greedy, prompt)
    accepted = drafted = 0
    for part in range(4):
        if part % 2 == 0:  # batched steps of sessions 0, 2, 3
            for _ in range(32):
                out = np.array(batch.step([0, 2, 3], [last[0], last[2], last[3]], [[0.0, 1.0, 1.0, 0.0, 0.0]] * 3))
                last[0], last[2], last[3] = int(out[0, 0]), int(out[1, 0]), int(out[2, 0])
            label = "batched"
        else:
            contexts.activate(0)
            for _ in range(args.cycles):
                rows_out, n = runners[0].feed_speculative(last[0], twin.device_rows(k_rows))
                accepted, drafted = accepted + n, drafted + int(runners[0].last_drafted)
                last[0] = int(rows_out[n, 0])
            label = "cycles"
        state = consistent(0)
        failures += state != "in order"
        print(f"part {part} ({label}): session 0 at {contexts.host(0, 'pos')}: {state}", flush=True)
    # the twin: session 1 fed session 0's tokens one at a time by plain one-row decoding, greedy
    contexts.activate(1)
    held = runners[0].tokens
    mine = list(held[len(prompt) :])
    plain_out: list[int] = []
    for token in mine:
        plain_out.append(int(runners[1].feed_sampled(token, [0.0, 1.0, 1.0, 0.0, 0.0])[0]))
    agree = sum(a == b for a, b in zip(plain_out[:-1], mine[1:], strict=False))
    print(
        f"back and forth: {len(mine)} tokens; cycles accepted {accepted} of {drafted} drafts; one-row plain decoding "
        f"of the same tokens agrees with the next token at {agree} of {len(mine) - 1} steps "
        f"(decision 3: batched rows may round apart from one row)",
        flush=True,
    )
    print("FAIL" if failures else "ok")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
