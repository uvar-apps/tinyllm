"""Batched draft-and-verify cycles of Qwen3.8-Flash-Next's sessions (docs/07, step C5): the two programs for each count
of sessions, and a cycle of B sessions' requests with the host's work a cycle does for each. Flash-Next's own copy of
`tinyllm.sessions.qwen4_verify_step` (C4's), over Flash-Next's modules.

A cycle of B sessions takes two programs, as a one-session cycle with the n-gram layer does
(`UpstreamSession.speculate`):
- the draft program (`flash_verify.draft_function`): each session's K drafts from the MTP block, K by the count of
  sessions (`DRAFTS`);
- between them the host writes each session's verify rows (its last token and its drafts) into its n-gram history,
  and their n-gram rows into the call's slots of the host table;
- the verify program (`flash_verify.verify_function`): each session's K + 1 rows through the model, sampled on the
  device with each row's own settings (`Sampler.device_rows`), the accepted drafts counted, and each session's state
  written as after its accepted rows.
A session leaves a cycle as after a one-session cycle of K drafts: its position, history, the tokens the main model
chose at the verify's rows (`_mtp_tokens`) and what the MTP block reads of them (`_vh`), with nothing to restore.
Drafts are the draft head's most likely tokens, and a sampled request's drafts are accepted when its own sample at
the row before matches: exact, with fewer drafts accepted than C1's speculative sampling.

The programs are kept on disk between starts beside Flash-Next's own (`tinyllm.tg.programs.Programs`, a directory of
their own), valid for Flash-Next's own key and the sources of the programs (`sources_hash`). A program's first two calls
run outside the captured program and leave other bits in the sessions' state than its replays: they run at the start
(`capture`) on sessions that hold nothing yet, as C3's and C4's do.

A cycle does without making each session the one the session object holds (`Contexts.activate`), as C3's step:
only a deferred restore (a one-session cycle's, before the cycle) and a state checkpoint (after it) run a session's
own programs, and those activate it.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from tinygrad.llm.gguf import GGUFPackedTable

from tinyllm.runner.upstream import TRACE_KEEP
from tinyllm.sessions import flash_batch as qb
from tinyllm.sessions import flash_verify as qv
from tinyllm.sessions.flash_rows_alike import rows_alike
from tinyllm.tg import ngram as tl_ngram
from tinyllm.tg import programs as tl_programs
from tinyllm.tg import synchronize
from tinyllm.tg.sampler import OUTPUT, PARAMS
from tinyllm.tg.upstream import StepRecord, UpstreamSession, _mapped

FIRST = 2  # the fewest decoding requests that take batched cycles; fewer take C1's
MOST = 8  # sessions a cycle takes at most; more decoding requests take several cycles
# drafts a session in a cycle of that many sessions, measured (docs/07 18.3): the fewest within 3% of the most tokens
# a second on batch_bench.py's prompts; the verify's rows (B(K + 1): 6, 6, 16, 15, 24, 28, 32) stay at 8 or fewer or
# near a multiple of 16, the rows the shared part runs on (`flash_verify.padded`). Other counts take the session's own
DRAFTS = {2: 2, 3: 1, 4: 3, 5: 2, 6: 3, 7: 3, 8: 3}
GREEDY = (0.0, 1.0, 1.0, 0.0, 0.0)  # sampler settings for the calls that build a program


def _code(path: Path) -> bytes:
    """A source's code without its notes: its syntax tree, docstrings dropped (comments and line numbers are not in
    it), so that editing a note does not rebuild the programs."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree).encode()


def sources_hash() -> str:
    """The code the programs are made from (the program store's key covers `tinyllm.tg` only): the batched forward
    (`flash_batch`, `flash_delta`), the draft and verify (`flash_verify`) and how they are searched
    (`flash_rows_alike`)."""
    here = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("flash_batch.py", "flash_delta.py", "flash_verify.py", "flash_rows_alike.py"):
        digest.update(_code(here / name))
    return digest.hexdigest()


class VerifyBatch:
    """The batched draft and verify programs over a set of sessions (`tinyllm.sessions.flash.build`), and their
    cycles."""

    def __init__(
        self,
        runner: Any,
        contexts: Any,
        runners: Sequence[Any],
        directory: Path | None,
        first: int = FIRST,
        most: int = MOST,
        drafts: dict[int, int] | None = None,
    ) -> None:
        session = runner.session
        if getattr(session, "_rotation", None) is not None:
            raise ValueError("batched cycles take no YaRN rotation")
        ple = session._ple
        if ple is None or not isinstance(ple.table, tl_ngram.FileRows):
            raise ValueError("batched cycles read the n-gram layer's rows from its host table")
        if not session.speculative or session.mtp is None or getattr(session, "dflash", None) is not None:
            raise ValueError("batched cycles draft with the model's MTP block")
        self.r1 = int(session._chain_rows) + 1  # the rows of `_vh`
        self.session, self.contexts, self.runners = session, contexts, list(runners)
        self.ple = ple
        self.first, self.most = first, most
        self.counts = list(range(first, min(most, len(self.runners)) + 1))
        table = DRAFTS if drafts is None else drafts
        self.K = {B: int(table.get(B, session.speculative)) for B in self.counts}  # drafts a session, by count
        for B, k in self.K.items():
            if not 1 <= k < self.r1:
                raise ValueError(f"{k} drafts a session: the MTP block keeps {self.r1} rows of a verify")
            if session.chunk < B * (k + 1):
                raise ValueError(f"{B} sessions of {k + 1} rows: the host table has {session.chunk} slots past it")
        self.R = max((k + 1 for k in self.K.values()), default=int(session.speculative) + 1)  # the most rows
        self.max_context = int(runner.max_context)
        self.slot, self.slots = qb.table_slot(self.max_context, 0), self.max_context + session.chunk
        self.keys = qv.state_keys(contexts)
        if (id(session), "_vh") not in self.keys:
            raise ValueError("the session's `_vh` is not among a session's own tensors")
        self.prev, self.row, self.pos = qv.variables(max(self.counts, default=0), self.max_context, self.r1)
        self._state = {i: qb.state_of(contexts, i, self.keys) for i in range(len(self.runners))}
        self._inputs: dict[tuple[str, tuple[int, ...]], list[Any]] = {}  # (program, sessions): its inputs
        self.programs = tl_programs.Programs(session, directory, (UpstreamSession, tl_ngram.FileRows, GGUFPackedTable))
        K, keys = self.K, self.keys
        self.drafts = {
            B: self.programs.jit(f"drafts {B}", qv.draft_function(session, keys, B, K[B])) for B in self.counts
        }
        self.verifies = {
            B: self.programs.jit(f"verify {B}", qv.verify_function(session, keys, self.slot, B, K[B] + 1))
            for B in self.counts
        }
        self.io = {
            B: (
                (_mapped(B * self.r1), _mapped(B * K[B])),
                (_mapped(B * (K[B] + 1) * (PARAMS + 1)), _mapped(B * (K[B] + 1) * OUTPUT + B)),
            )
            for B in self.counts
        }
        parent = session.programs
        settings = {"session": parent.key, "sources": sources_hash(), "counts": self.counts, "drafts": K}
        self.programs.identify(f"{parent.label}-verify", [], settings)
        self.programs.restore()

    # ---- a session's host attributes, wherever they are held ----

    def _get(self, index: int, name: str) -> Any:
        return self.contexts.host(index, name)

    def _put(self, index: int, name: str, value: Any) -> None:
        if index == self.contexts.active:
            setattr(self.session, name, value)
        else:
            self.contexts.contexts[index].host[name] = value

    # ---- calls ----

    def _call(self, name: str, jit: Any, io: tuple[Any, Any], rows: Sequence[int], bound: Sequence[Any]) -> None:
        """One call of a program over sessions `rows`, waited for."""
        if jit.captured is None:  # its first two calls (`capture`)
            state = [t for i in rows for t in self._state[i]]
            jit(io[0], io[1], *state, *bound)
        else:
            captured, key = jit.captured, (name, tuple(rows))
            if (inputs := self._inputs.get(key)) is None:  # the sessions' tensors are the same buffers for good
                inputs = [io[0].uop.base, io[1].uop.base, *(t.uop.base for i in rows for t in self._state[i])]
                # an input that is one of the program's own buffers would be copied in full to a staging buffer
                # (`CapturedJit.__call__`): for a region, through pages not backed
                if set(inputs) & captured._jit_bufs:
                    raise RuntimeError(f"sessions {list(rows)}: an input is one of the program {name}'s buffers")
                if len(self._inputs) >= 4096:
                    self._inputs.clear()
                self._inputs[key] = inputs
            captured(inputs, {var.expr: int(val) for var, val in (b.unbind() for b in bound)})
        synchronize()

    def _run(self, rows: Sequence[int], mtp: Any, prev: Sequence[int], row: Sequence[int],
             at: Sequence[int], verify: Any) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """The draft call, then `verify(drafts)` (the host's work, which fills the verify's inputs), then the verify
        call: the drafts (B, K) and the verify's output."""
        B = len(rows)
        K = self.K[B]
        (d_in, d_out), (v_in, v_out) = self.io[B]
        d_in[1].reshape(B, self.r1)[:] = np.asarray(mtp, dtype=np.float32)
        bound = [
            *(v.bind(int(p)) for v, p in zip(self.prev, prev, strict=False)),
            *(v.bind(int(r)) for v, r in zip(self.row, row, strict=False)),
            *(v.bind(int(a)) for v, a in zip(self.pos, at, strict=False)),
        ]
        self._call(f"drafts {B}", self.drafts[B], (d_in[0], d_out[0]), rows, bound)
        drafts = d_out[1].reshape(B, K).astype(np.int64)
        verify(drafts, v_in[1].reshape(B, K + 1, PARAMS + 1))
        self._call(f"verify {B}", self.verifies[B], (v_in[0], v_out[0]), rows, bound[2 * B :])
        return drafts, v_out[1]

    def capture(self) -> list[int]:
        """Build the programs not loaded from disk, each by two calls on sessions 0 .. B - 1 at position 0 while they
        hold nothing (what those calls write is overwritten by a prompt's first call), searched with no kernel
        vectorizing its outputs (`rows_alike`), and run each loaded one once there, so that its buffers are allocated
        now, not in a request. A count whose sessions cannot be backed is
        dropped. Returns the counts built."""
        import gc

        from tinygrad import Device

        from tinyllm.tg import default_device

        pool, built = self.contexts.pool, []
        for B in self.counts:
            rows = list(range(B))
            if any(self.runners[i].tokens or self._get(i, "pos") for i in rows):
                raise RuntimeError("the batched programs are built before any request")
            if pool is not None and not all(pool.grow(i, self.runners[i].reach(self.K[B] + 1)) for i in rows):
                continue
            loaded = self.drafts[B].captured is not None and self.verifies[B].captured is not None

            def fill(drafts: np.ndarray, grid: np.ndarray) -> None:
                grid[:, :, :PARAMS] = GREEDY
                grid[:, :, PARAMS] = 0.0

            with contextlib.nullcontext() if loaded else rows_alike():  # built: no kernel vectorizes its rows
                for _ in range(1 if loaded else 2):
                    zeros = [0] * B
                    self._run(rows, np.zeros((B, self.r1)), zeros, zeros, zeros, fill)
            if self.drafts[B].captured is None or self.verifies[B].captured is None:
                raise RuntimeError(f"the programs of {B} sessions were not captured by their second call")
            if not loaded:
                built.append(B)
            # what the count's calls left in tinygrad's cache of freed buffers (its first call's buffers, the kernel
            # search's) goes back now, not after the last count: on `UD-Q4_K_XL` each count left about 1.8 GiB there,
            # and the next count's build on top of it took the machine below the floor (docs/07 21)
            synchronize()
            gc.collect()
            Device[default_device()].allocator.free_cache()
        self.counts = [B for B in self.counts if self.drafts[B].captured is not None]
        self.most = max(self.counts, default=0)
        return built

    def cycle(self, rows: Sequence[int], tokens: Sequence[int], params: Sequence[Any]) -> list[tuple[np.ndarray, int]]:
        """One draft-and-verify cycle of sessions `rows`, session b after its sampled token tokens[b] (not yet fed),
        its verify rows sampled with params[b] (R = K + 1 rows of `Sampler.device_rows`, K = `self.K[B]`): each
        session's rows of sampler
        results (R, OUTPUT) and n, the drafts accepted (rows 0..n hold the n + 1 tokens produced), valid until the
        next cycle of as many sessions. Each session's runner holds the token and its accepted drafts afterwards, as
        after `feed_speculative`."""
        B = len(rows)
        if B not in self.counts:
            raise ValueError(f"no programs of {B} sessions (programs of {self.counts})")
        K = self.K[B]
        R = K + 1
        session = self.session
        mtp, prev, row, at = [], [], [], []
        for i, token in zip(rows, tokens, strict=True):
            if self._get(i, "_restore_row") is not None:  # a one-session cycle's restore, deferred
                self.contexts.activate(i)
                session._settle()
            ahead = self._get(i, "_ple_ahead")
            if ahead is not None:  # n-gram rows written ahead for a one-session call: unused
                ahead[2].result()
                self._put(i, "_ple_ahead", None)
            pos = int(self._get(i, "pos"))
            if pos + R >= self.max_context:
                raise ValueError(f"session {i}: a cycle of {R} tokens does not fit the context")
            spec_prev = self._get(i, "_spec_prev")
            if spec_prev is None:
                raise ValueError(f"session {i}: a cycle needs a prefill first")
            p, r = spec_prev
            tokens_at = self._get(i, "_mtp_tokens")
            tokens_at[r] = float(token)
            mtp.append(tokens_at)
            prev.append(int(p))
            row.append(int(r))
            at.append(pos)

        def fill(drafts: np.ndarray, grid: np.ndarray) -> None:
            """The verify's inputs: each session's rows into its history, their n-gram rows into the call's slots."""
            ids = []
            for b, (i, token) in enumerate(zip(rows, tokens, strict=True)):
                toks = [int(token), *(int(d) for d in drafts[b])]
                pos, history = at[b], self._get(i, "_history")
                if len(history) < pos:
                    raise RuntimeError(f"session {i}: n-gram history holds {len(history)} ids at position {pos}")
                del history[pos:]
                history.extend(toks)
                if session.copy:
                    self._get(i, "_text")[pos : pos + R] = toks
                ids.append(tl_ngram.row_ids(self.ple.ple, history, pos, R))
                grid[b, :, :PARAMS] = np.asarray(params[b], dtype=np.float32).reshape(R, PARAMS)
                grid[b, :, PARAMS] = toks
            self.ple.table.write(self.slot, np.concatenate(ids), self.slots)

        start = time.perf_counter()
        _, out = self._run(rows, mtp, prev, row, at, fill)
        seconds = time.perf_counter() - start
        samples = out[: B * R * OUTPUT].reshape(B, R, OUTPUT)
        counts = out[B * R * OUTPUT :]
        results = []
        for b, (i, token) in enumerate(zip(rows, tokens, strict=True)):
            n, pos = int(counts[b]), at[b]
            self._get(i, "_mtp_tokens")[:R] = samples[b, :, 0]
            self._put(i, "_spec_prev", (pos, n))
            self._put(i, "_copy_prev", (False, False))
            self._put(i, "_restore_row", None)
            self._put(i, "last_drafted", K)
            self._put(i, "last_copied", False)
            self._put(i, "last_sampled", False)
            self._put(i, "pos", pos + n + 1)
            del self._get(i, "_history")[pos + n + 1 :]  # the rejected drafts
            trace = self._get(i, "trace")
            trace.append(StepRecord("speculate", B * R, n + 1, seconds, 0))
            if len(trace) > 2 * TRACE_KEEP:
                del trace[:-TRACE_KEEP]
            runner = self.runners[i]
            runner._written_end = max(runner._written_end, len(runner.tokens) + K + 1)  # the verify's rows
            runner._extend([int(token), *(int(t) for t in samples[b, :n, 0])])
            if runner.checkpoints.slots and len(runner.tokens) - runner._last_checkpoint >= runner.checkpoint_every:
                self.contexts.activate(i)  # the checkpoint copies the session's state with its own program
                runner._checkpoint(prompt=False)
            results.append((samples[b], n))
        return results
