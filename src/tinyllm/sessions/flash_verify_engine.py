"""The engine loop with batched draft-and-verify cycles of Qwen3.8-Flash-Next's sessions (docs/07, step C5), a copy of
`tinyllm.sessions.qwen4_verify_engine` (C4's): `tinyllm.sessions.engine.Engine`, whose
round runs one prefill call and then one decode step of each decoding request, with those steps made batched cycles
when enough requests decode at once.

A round's decoding requests that sample on the device (`_Running.device`) take one batched cycle
(`tinyllm.sessions.flash_verify_step.VerifyBatch.cycle`) when there are at least `VerifyBatch.first` of them, in as
few cycles as `VerifyBatch.most` sessions allow: each request then gets a cycle a round, as with C2's turns. A
request decoding alone takes C2's cycle, with its drafts continued when sure and its copied blocks. Requests whose
sampling needs the whole row on the host (penalties, logit biases, more candidates than the device sampler keeps),
and a request whose cycle would reach past the context, take C2's steps.

Decision 3 of docs/07: with more than one session, a request's text may depend on how many requests decode beside it.
A batched cycle that fails ends every request in it with an error.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from tinyllm.sessions.engine import Engine, _Running

log = logging.getLogger("tinyllm.engine")


def chunks(count: int, most: int) -> list[int]:
    """The session counts of the cycles that take `count` requests: as few cycles as `most` sessions allow, of sizes
    as even as can be (`tinyllm.sessions.qwen4_batch_engine.chunks`)."""
    calls = -(-count // most)
    return [count // calls + (1 if k < count % calls else 0) for k in range(calls)]


class VerifyEngine(Engine):
    def __init__(self, runners: Sequence[Any], batch: Any, **kwargs: Any) -> None:
        super().__init__(runners, **kwargs)
        self.batch = batch  # `tinyllm.sessions.flash_verify_step.VerifyBatch` over these runners' sessions
        self.batched_cycles = 0  # cycles made, for the log
        self.batched_sessions = 0

    def run(self) -> None:
        try:
            super().run()
        finally:
            each = self.batched_sessions / self.batched_cycles if self.batched_cycles else 0.0
            log.info("batched cycles: %d, %.2f sessions a cycle", self.batched_cycles, each)

    def _round(self) -> None:
        for a in [a for a in self._running if a.request.id in self._cancelled]:
            self._finish(a, "cancelled")
        prompts = [a for a in self._running if a.fed < len(a.request.prompt)]
        for a in sorted(prompts, key=lambda a: (len(a.request.prompt) - a.fed, a.start)):
            if not a.done and self._grow(a):  # the shortest prompt that can run
                self._step(a)
                break
        decoding = [a for a in self._running if a.fed >= len(a.request.prompt)]
        together = [a for a in decoding if a.device] if self.batch.counts and self.speculative else []
        if len(together) >= self.batch.first:
            self._together(together)
            taken = {id(a) for a in together}  # by identity: `_Running` compares by value
            decoding = [a for a in decoding if id(a) not in taken]
        for a in decoding:
            if not a.done and self._grow(a):
                self._step(a)

    def _together(self, together: list[_Running]) -> None:
        """One cycle of each of `together`'s requests that can take one: batched cycles while there are at least
        `VerifyBatch.first` of them, else C2's."""
        ready = [a for a in together if not a.done and self._grow(a)]
        ready = [a for a in ready if not a.done]  # backing one may have ended another
        ready = [a for a in ready if a.request.id not in self._cancelled]
        late = [a for a in ready if a.fed + self.batch.R + 1 >= self.max_context]  # C2's step near the end
        ready = [a for a in ready if all(a is not b for b in late)]
        if len(ready) < self.batch.first:
            late += ready
            ready = []
        start = 0
        for size in chunks(len(ready), self.batch.most) if ready else []:
            group, start = ready[start : start + size], start + size
            if size in self.batch.counts:
                self._cycle(group)
            else:  # no programs of that many sessions (a count the start could not back)
                late += group
        for a in late:
            if not a.done:
                self._step(a)

    def _cycle(self, group: list[_Running]) -> None:
        """One batched cycle of `group`'s requests (as many as one of the batch's programs takes)."""
        K = self.batch.K[len(group)]  # drafts a session in a cycle of this many
        R = K + 1
        params = [a.sampler.device_rows(R) for a in group]
        tokens = [a.last for a in group]
        assert all(t is not None for t in tokens)
        try:
            results = self.batch.cycle([a.index for a in group], tokens, params)
        except Exception as e:  # a failing call must not take the server down
            log.exception("a batched cycle of %d requests failed", len(group))
            for a in group:
                self._finish(a, "error", error=f"{type(e).__name__}: {e}")
            return
        self.batched_cycles += 1
        self.batched_sessions += len(group)
        for a, (rows, n) in zip(group, results, strict=True):
            a.fed += n + 1
            self.metrics.record_cycle(K, n)
            a.cycles, a.drafted, a.accepted = a.cycles + 1, a.drafted + K, a.accepted + n
            for j in range(n + 1):
                self._emit(a, a.sampler.from_device(rows[j]))
                if a.done:
                    break
