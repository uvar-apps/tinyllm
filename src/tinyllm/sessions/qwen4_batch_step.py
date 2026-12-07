"""Batched decode steps of Qwen4-35B-A3B's sessions (docs/07, step C3): a program for each row count, and a step of B
sessions' requests with the host's work a decode step does for each.

A program of B rows (`tinyllm.sessions.qwen4_batch.forward`) takes the B sessions' tensors as inputs and samples each
row's token on the device (`tinyllm.tg.sampler.sample_row`, as `decode_sampled` does for one row). Each row's logits
and settings are copied out first, so that every row's sampler is the same kernel: a sampler over a slice of all the
rows would be a kernel of its own for each row, which a BEAM search may round apart. The settings and tokens go in,
and the samples come out, through GPU memory the host maps (`_mapped`), passed as inputs: a program loaded from disk
gets new buffers for those it writes itself.

A program's first two calls run outside the captured program and leave other bits in the sessions' state than its
replays: they run at the start (`capture`), on sessions that hold nothing yet. The programs are kept on disk between
starts (`tinyllm.tg.programs.Programs`) in a directory of their own beside Qwen4's (that store keeps the sets used
last and drops the others), valid for Qwen4's own key and the sources of the programs (`sources_hash`). A program
loaded from disk runs once at the start too, so that the memory it takes is allocated before the sessions' positions
are counted.

A step does without making each session the one the session object holds (`Contexts.activate`): what it reads and
writes of a session on the host goes through `_get` and `_put`, which find it on the session object for the held
session and in the session's own record for the others. Only a deferred restore (a verify's, before the step) and a
state checkpoint (after it, every `checkpoint_every` tokens) run a session's own programs, and those activate it.
"""

from __future__ import annotations

import hashlib
import inspect
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.llm.gguf import GGUFPackedTable

from tinyllm.runner.upstream import TRACE_KEEP
from tinyllm.sessions import qwen4_batch as qb
from tinyllm.tg import ngram as tl_ngram
from tinyllm.tg import programs as tl_programs
from tinyllm.tg import synchronize
from tinyllm.tg.sampler import OUTPUT, PARAMS, sample_row
from tinyllm.tg.upstream import StepRecord, UpstreamSession, _mapped

# the fewest decoding requests that decode batched; fewer take turns with drafting (docs/07 13.5: turns total about
# one request's rate, 81.9 tok/s on the agent bench; batched plain steps total 72.9 at 2 rows, 104.7 at 4)
FIRST = 3
MOST = 8  # rows a batched call takes at most; more decoding requests take several calls
GREEDY = (0.0, 1.0, 1.0, 0.0, 0.0)  # sampler settings for the calls that build a program


def sources_hash() -> str:
    """The sources the batched programs are made from (the program store's key covers `tinyllm.tg` only):
    `qwen4_batch`, `qwen4_delta` and the programs' function (`Batch._function`), not the host's work."""
    here = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("qwen4_batch.py", "qwen4_delta.py"):
        digest.update((here / name).read_bytes())
    digest.update(inspect.getsource(Batch._function).encode())
    return digest.hexdigest()


class Batch:
    """The batched programs over a set of sessions (`tinyllm.sessions.qwen4.build`), and their steps."""

    def __init__(
        self,
        runner: Any,
        contexts: Any,
        runners: Sequence[Any],
        directory: Path | None,
        first: int = FIRST,
        most: int = MOST,
    ) -> None:
        session = runner.session
        if getattr(session, "_rotation", None) is not None:
            raise ValueError("batched steps take no YaRN rotation")
        ple = session._ple
        if ple is None or not isinstance(ple.table, tl_ngram.FileRows):
            raise ValueError("batched steps read the n-gram layer's rows from its host table")
        if most > session.chunk:
            raise ValueError(f"{most} rows a call: the host table has {session.chunk} slots past the context")
        self.session, self.contexts, self.runners = session, contexts, list(runners)
        self.model, self.ple = session.model, ple
        self.first, self.most = first, most
        self.counts = list(range(first, min(most, len(self.runners)) + 1))
        self.max_context = int(runner.max_context)
        self.slot, self.slots = qb.table_slot(self.max_context, 0), self.max_context + session.chunk
        self.keys = qb.state_keys(contexts)
        self.positions = qb.positions(max(self.counts, default=0), self.max_context)
        self._state = {i: qb.state_of(contexts, i, self.keys) for i in range(len(self.runners))}
        self._inputs: dict[tuple[int, ...], list[Any]] = {}  # each order of sessions called: the programs' inputs
        self.programs = tl_programs.Programs(session, directory, (UpstreamSession, tl_ngram.FileRows, GGUFPackedTable))
        self.jits = {B: self.programs.jit(f"batch {B}", self._function(B)) for B in self.counts}
        self.io = {B: (_mapped(B * (PARAMS + 1)), _mapped(B * OUTPUT)) for B in self.counts}
        parent = session.programs
        settings = {"session": parent.key, "sources": sources_hash(), "counts": self.counts}
        self.programs.identify(f"{parent.label}-batch", [], settings)
        self.programs.restore()

    def _function(self, B: int) -> Any:
        """The function of the program of B rows: (inputs, outputs, the sessions' tensors, the positions)."""
        model, keys, slot = self.model, self.keys, self.slot
        n = len(keys) * B

        def batch(io_in: Tensor, io_out: Tensor, *rest: Any) -> Tensor:
            grid = io_in.reshape(B, PARAMS + 1)
            tokens = grid[:, PARAMS].cast(dtypes.int32).reshape(1, B)  # each row's token travels with its settings
            logits = qb.forward(model, qb.rows_from(keys, rest[:n]), tokens, rest[n:], slot)
            rows = [sample_row(logits[b : b + 1].contiguous(), grid[b, :PARAMS].contiguous()) for b in range(B)]
            return io_out.assign(Tensor.stack(*rows).reshape(-1)).realize()

        return batch

    # ---- a session's host attributes, wherever they are held ----

    def _get(self, index: int, name: str) -> Any:
        return self.contexts.host(index, name)

    def _put(self, index: int, name: str, value: Any) -> None:
        if index == self.contexts.active:
            setattr(self.session, name, value)
        else:
            self.contexts.contexts[index].host[name] = value

    # ---- calls ----

    def _call(self, rows: Sequence[int], tokens: Sequence[int], params: Sequence[Any], at: Sequence[int]) -> Any:
        """One call of the program of len(rows) rows; returns the samples, (rows, OUTPUT), in memory the next call
        of that program overwrites."""
        B = len(rows)
        (io_in, in_view), (io_out, out_view) = self.io[B]
        grid = in_view.reshape(B, PARAMS + 1)
        for b, (token, p) in enumerate(zip(tokens, params, strict=True)):
            grid[b, :PARAMS] = p
            grid[b, PARAMS] = float(token)
        jit = self.jits[B]
        if jit.captured is None:  # its first two calls (`capture`)
            state = [t for i in rows for t in self._state[i]]
            jit(io_in, io_out, *state, *(v.bind(int(p)) for v, p in zip(self.positions, at, strict=False)))
        else:
            captured, key = jit.captured, tuple(rows)
            if (inputs := self._inputs.get(key)) is None:  # the sessions' tensors are the same buffers for good
                inputs = [io_in.uop.base, io_out.uop.base, *(t.uop.base for i in rows for t in self._state[i])]
                # an input that is one of the program's own buffers would be copied in full to a staging buffer
                # (`CapturedJit.__call__`): for a region, through pages not backed
                if set(inputs) & captured._jit_bufs:
                    raise RuntimeError(f"sessions {list(rows)}: an input is one of the program of {B} rows' buffers")
                if len(self._inputs) >= 4096:
                    self._inputs.clear()
                self._inputs[key] = inputs
            captured(inputs, {v.expr: int(p) for v, p in zip(self.positions, at, strict=False)})
        synchronize()
        return out_view.reshape(B, OUTPUT)

    def capture(self) -> list[int]:
        """Build the programs not loaded from disk, each by two calls on sessions 0 .. B - 1 at position 0 while they
        hold nothing (what those calls write is overwritten by a prompt's first call), and run each loaded one once
        there, so that its buffers are allocated now, not in a request. A row count whose sessions cannot be backed
        is dropped. Returns the row counts built."""
        pool, built = self.contexts.pool, []
        for B in self.counts:
            rows = list(range(B))
            if any(self.runners[i].tokens or self._get(i, "pos") for i in rows):
                raise RuntimeError("the batched programs are built before any request")
            if pool is not None and not all(pool.grow(i, self.runners[i].reach()) for i in rows):
                continue
            loaded = self.jits[B].captured is not None
            for _ in range(1 if loaded else 2):
                self._call(rows, [0] * B, [GREEDY] * B, [0] * B)
            if self.jits[B].captured is None:
                raise RuntimeError(f"the program of {B} rows was not captured by its second call")
            if not loaded:
                built.append(B)
        self.counts = [B for B in self.counts if self.jits[B].captured is not None]
        self.most = max(self.counts, default=0)
        return built

    def step(self, rows: Sequence[int], tokens: Sequence[int], params: Sequence[Any]) -> Any:
        """One decode step of sessions `rows`, row b fed tokens[b] and sampled with params[b] (`Sampler.device_params`):
        the samples, (rows, OUTPUT) (`Sampler.from_device` reads a row), valid until the next step of as many rows.
        Each session's runner holds the token afterwards, as after `feed_sampled`."""
        B = len(rows)
        if B not in self.counts:
            raise ValueError(f"no program of {B} rows (programs of {self.counts})")
        session, speculative = self.session, bool(self.session.speculative)
        ids, at = [], []
        for i, token in zip(rows, tokens, strict=True):
            if self._get(i, "_restore_row") is not None:  # a partly rejected verify's restore, deferred
                self.contexts.activate(i)
                session._settle()
            ahead = self._get(i, "_ple_ahead")
            if ahead is not None:  # n-gram rows written ahead for a speculative cycle: unused
                ahead[2].result()
                self._put(i, "_ple_ahead", None)
            pos = int(self._get(i, "pos"))
            if pos + 1 >= self.max_context:
                raise ValueError(f"session {i}: context of {self.max_context} tokens is full")
            history = self._get(i, "_history")
            if len(history) < pos:
                raise RuntimeError(f"session {i}: n-gram history holds {len(history)} ids at position {pos}")
            del history[pos:]
            history.append(int(token))
            if speculative and session.copy:
                self._get(i, "_text")[pos] = int(token)
            ids.append(tl_ngram.row_ids(self.ple.ple, history, pos, 1))
            if speculative:  # as `_after_plain_step`: drafting resumes from a hidden that is a call old
                self._put(i, "_spec_prev", (pos, 0))
                self._put(i, "_copy_prev", (False, False))
            at.append(pos)
        self.ple.table.write(self.slot, np.concatenate(ids), self.slots)  # the rows' batch slots (`table_slot`)
        start = time.perf_counter()
        out = self._call(rows, tokens, params, at)
        seconds = time.perf_counter() - start
        for i, token, pos in zip(rows, tokens, at, strict=True):
            self._put(i, "pos", pos + 1)
            trace = self._get(i, "trace")
            trace.append(StepRecord("decode", B, 1, seconds, 0))
            if len(trace) > 2 * TRACE_KEEP:
                del trace[:-TRACE_KEEP]
            runner = self.runners[i]
            runner._extend([int(token)])
            if runner.checkpoints.slots and len(runner.tokens) - runner._last_checkpoint >= runner.checkpoint_every:
                self.contexts.activate(i)  # the checkpoint copies the session's state with its own program
                runner._checkpoint(prompt=False)
        return out
