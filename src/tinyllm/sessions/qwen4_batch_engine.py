"""The engine loop with batched decoding (docs/07, step C3): `tinyllm.sessions.engine.Engine`, whose round runs one
prefill call and then one decode step of each decoding request, with those steps made batched calls when enough
requests decode at once.

A round's decoding requests that sample on the device (`_Running.device`) decode in batched calls
(`tinyllm.sessions.qwen4_batch_step.Batch.step`) when there are at least `Batch.first` of them, as few calls as
`Batch.most` rows allow. Fewer take turns as in C1, each a draft-and-verify cycle: a request decoding alone runs C1's
path, and so do two (C0's tables, docs/07 13.5: turns with drafting total more than a batched plain call of 2 rows).
Requests whose sampling needs the whole row on the host (penalties, logit biases, more candidates than the device
sampler keeps) always take C1's steps.

Decision 3 of docs/07: with more than one session, a request's text may depend on how many requests decode beside it.
A batched call that fails ends every request in it with an error.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from tinyllm.sessions.engine import Engine, _Running

log = logging.getLogger("tinyllm.engine")


def chunks(count: int, most: int) -> list[int]:
    """The row counts of the calls that decode `count` requests: as few calls as `most` rows allow, of sizes as even
    as can be."""
    calls = -(-count // most)
    return [count // calls + (1 if k < count % calls else 0) for k in range(calls)]


class BatchEngine(Engine):
    def __init__(self, runners: Sequence[Any], batch: Any, **kwargs: Any) -> None:
        super().__init__(runners, **kwargs)
        self.batch = batch  # `tinyllm.sessions.qwen4_batch_step.Batch` over these runners' sessions
        self.batched_steps = 0  # calls made, for the log
        self.batched_rows = 0

    def run(self) -> None:
        try:
            super().run()
        finally:
            rows = self.batched_rows / self.batched_steps if self.batched_steps else 0.0
            log.info("batched decode steps: %d, %.2f rows a step", self.batched_steps, rows)

    def _round(self) -> None:
        for a in [a for a in self._running if a.request.id in self._cancelled]:
            self._finish(a, "cancelled")
        prompts = [a for a in self._running if a.fed < len(a.request.prompt)]
        for a in sorted(prompts, key=lambda a: (len(a.request.prompt) - a.fed, a.start)):
            if not a.done and self._grow(a):  # the shortest prompt that can run
                self._step(a)
                break
        decoding = [a for a in self._running if a.fed >= len(a.request.prompt)]
        together = [a for a in decoding if a.device] if self.batch.counts else []
        if len(together) >= self.batch.first:
            ready = [a for a in together if not a.done and self._grow(a)]
            ready = [a for a in ready if not a.done]  # backing one may have ended another
            for a in ready:
                if a.fed + 1 >= self.max_context:
                    self._finish(a, "length")
            ready = [a for a in ready if not a.done and a.request.id not in self._cancelled]
            if len(ready) >= self.batch.first:
                start = 0
                for size in chunks(len(ready), self.batch.most):
                    group, start = ready[start : start + size], start + size
                    if size in self.batch.counts:
                        self._batched(group)
                    else:  # no program of that many rows (one the start could not back)
                        for a in group:
                            self._step(a)
            else:
                for a in ready:
                    self._step(a)
            taken = {id(a) for a in together}  # by identity: `_Running` compares by value
            decoding = [a for a in decoding if id(a) not in taken]
        for a in decoding:
            if not a.done and self._grow(a):
                self._step(a)

    def _batched(self, group: list[_Running]) -> None:
        """One batched decode step of `group`'s requests (as many as one of the batch's programs takes)."""
        params = [a.sampler.device_params() for a in group]
        tokens = [a.last for a in group]
        assert all(t is not None for t in tokens)
        try:
            out = self.batch.step([a.index for a in group], tokens, params)
        except Exception as e:  # a failing call must not take the server down
            log.exception("a batched step of %d requests failed", len(group))
            for a in group:
                self._finish(a, "error", error=f"{type(e).__name__}: {e}")
            return
        self.batched_steps += 1
        self.batched_rows += len(group)
        for b, a in enumerate(group):
            a.fed += 1
            self._emit(a, a.sampler.from_device(out[b]))
