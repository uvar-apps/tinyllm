"""The engine loop for sessions taking turns (docs/07, step C1): `tinyllm.engine.core.Engine`'s API, requests and
events, with up to one running request per session (`tinyllm.sessions.qwen4.SessionRunner`) instead of one.

Each round runs one prefill call of the running prompt with the fewest tokens left, then one decode step (a
draft-and-verify cycle) of each request past its prompt. A prompt that arrives during a longer one runs after the
call in flight, ahead of the longer prompt's next call, and decode steps take turns. A prompt is fed one prefill
call at a time (`call`); requests arriving and cancellations are seen between rounds.

A waiting request starts when a session is free: on the free session that holds its conversation (`_choose`: a
conversation's next turn finds the session of the turn before), else an empty one, else the one idle longest. The
queue holds at most `max_waiting` requests beyond those running.

With a `pool` (sessions whose caches are backed on demand, `tinyllm.sessions.Pool`), a request starts when its
session can back its prompt and `reserve` generated tokens; before every step its session is backed as far as the
step can reach (`runner.reach`). When the pool is short (docs/07, 14.5):
- idle sessions give their positions up, the one idle longest first; their conversations are forgotten;
- a waiting request, or a running one that is not the oldest, waits for that rather than take from a running one;
- the oldest running request takes the positions of younger running requests, the youngest first: they end with
  an error. Alone and still short (the machine's memory, which other programs share), it ends with an error too.
"""

from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from tinyllm.engine.core import EngineRequest, FinishEvent, Sink, TokenEvent
from tinyllm.engine.metrics import Metrics
from tinyllm.engine.sampling import Sample, Sampler
from tinyllm.runner.checkpoints import common_prefix

log = logging.getLogger("tinyllm.engine")


@dataclass
class _Running:
    request: EngineRequest
    sink: Sink
    sampler: Sampler
    start: float  # when it left the queue
    index: int  # its session
    cached: int = 0  # prompt tokens whose state was reused
    fed: int = 0  # prompt tokens in the model state
    generated: int = 0
    first_token_at: float | None = None
    last_token_at: float | None = None
    prefill_seconds: float = 0.0
    last: int | None = None  # the last sampled token, still to be fed
    device: bool = False  # decode samples on the device (runner.feed_sampled)
    copied: int = 0
    cycles: int = 0
    drafted: int = 0
    accepted: int = 0
    done: bool = False


class Engine:
    def __init__(
        self,
        runners: Sequence[Any],
        max_waiting: int = 16,
        call: int = 2048,
        device_sampling: bool = True,
        speculative: bool = True,
        pool: Any = None,
        reserve: int = 8192,
    ) -> None:
        if not runners:
            raise ValueError("an engine needs at least one session")
        self.runners = list(runners)
        self.pool = pool  # `tinyllm.sessions.Pool`, or None: every session holds its whole context
        self.reserve = reserve  # generated tokens a request's session backs when it starts (Gufo's: 8,192)
        first = self.runners[0]
        self.device_sampling = device_sampling
        self.speculative = int(getattr(first, "speculative", 0)) if speculative else 0
        self.speculative_rows = int(getattr(first, "speculative_rows", self.speculative + 1))
        self.max_context = int(first.max_context)
        self.max_waiting = max_waiting
        self.call = call  # prompt tokens per step: one prefill call
        self.metrics = Metrics()
        self._inbox: queue.Queue[tuple[str, object]] = queue.Queue()
        self._waiting: collections.deque[tuple[EngineRequest, Sink]] = collections.deque()
        self._cancelled: set[str] = set()
        self._running: list[_Running] = []
        self._used = [0.0] * len(self.runners)  # when each session last finished a request
        self._lock = threading.Lock()
        self._admitted = 0  # requests submitted and not yet finished, for the queue limit
        self._stopping = False

    # ---- called from any thread -------------------------------------------------------------------------------

    def submit(self, request: EngineRequest, sink: Sink) -> bool:
        """Queue a request; False when the queue is full (nothing was queued)."""
        with self._lock:
            if self._admitted >= self.max_waiting + len(self.runners):
                return False
            self._admitted += 1
        self._inbox.put(("submit", (request, sink)))
        return True

    def cancel(self, request_id: str) -> None:
        self._inbox.put(("cancel", request_id))

    def stop(self) -> None:
        self._inbox.put(("stop", None))

    @property
    def load(self) -> tuple[int, int]:
        """(running, waiting) requests, approximately."""
        with self._lock:
            running = len(self._running)
            return running, max(0, self._admitted - running)

    # ---- the engine thread -------------------------------------------------------------------------------------

    def run(self) -> None:
        """Serve until `stop` is called."""
        while not self._stopping:
            self._drain(block=not self._running and not self._waiting)
            if self._stopping:
                break
            self._admit()
            if self._running:
                self._round()
        for request, sink in list(self._waiting):
            self._finish_waiting(request, sink, "cancelled")
        for a in list(self._running):
            self._finish(a, "cancelled")

    def _round(self) -> None:
        for a in [a for a in self._running if a.request.id in self._cancelled]:
            self._finish(a, "cancelled")
        prompts = [a for a in self._running if a.fed < len(a.request.prompt)]
        for a in sorted(prompts, key=lambda a: (len(a.request.prompt) - a.fed, a.start)):
            if not a.done and self._grow(a):  # the shortest prompt that can run
                self._step(a)
                break
        for a in [a for a in self._running if a.fed >= len(a.request.prompt)]:
            if not a.done and self._grow(a):
                self._step(a)

    # ---- the pool ----------------------------------------------------------------------------------------------

    def _grow(self, a: _Running) -> bool:
        """Back the positions `a`'s next step can reach; False: it waits (or ended, `a.done`)."""
        if self.pool is None:
            return True
        r = a.request
        more = min(self.call, len(r.prompt) - a.fed) if a.fed < len(r.prompt) else 0
        return self._room(a.index, self.runners[a.index].reach(more), a)

    def _room(self, index: int, end: int, a: _Running | None) -> bool:
        """Back session `index` to reach `end`, taking positions from idle sessions, and for the oldest running
        request (`a`) from younger ones. False: the request waits (`a` None: one waiting to start)."""
        pool = self.pool
        if self._back(index, end):
            return True
        busy = {x.index for x in self._running}
        idle = [i for i in range(len(self.runners)) if i not in busy and i != index and pool.backed(i)]
        idle.sort(key=lambda i: self._used[i])
        spare = sum(pool.held(i) for i in idle)
        oldest = a is not None and a is min(self._running, key=lambda x: x.start)
        if oldest or pool.used() - spare + pool.needs(index, end) <= pool.budget:
            for i in idle:
                self._reclaim(i, "idle")
                if self._back(index, end):
                    return True
        if not oldest:
            return False
        assert a is not None
        for b in sorted((x for x in self._running if x is not a), key=lambda x: x.start, reverse=True):
            self._finish(b, "error", error="its session's memory went to an older request")
            self._reclaim(b.index, "taken")
            if self._back(index, end):
                return True
        self._finish(a, "error", error=f"no memory for positions up to {end}")
        return False

    def _back(self, index: int, end: int) -> bool:
        """`pool.grow`, logged when it backs positions."""
        before, t = self.pool.backed(index), time.perf_counter()
        if not self.pool.grow(index, end):
            return False
        if (after := self.pool.backed(index)) > before:
            log.info(
                "session %d backed to %d positions in %.0f ms (%.1f GiB held by all)",
                index,
                after,
                (time.perf_counter() - t) * 1e3,
                self.pool.used() / 2**30,
            )
        return True

    def _reclaim(self, index: int, why: str) -> None:
        """Forget session `index`'s conversation and free its positions."""
        held = self.pool.backed(index)
        self.runners[index].forget()
        self.pool.release(index)
        log.info("session %d gave its %d positions up (%s)", index, held, why)

    def _drain(self, block: bool) -> None:
        try:
            kind, payload = self._inbox.get(timeout=0.5) if block else self._inbox.get_nowait()
        except queue.Empty:
            return
        while True:
            if kind == "submit":
                self._waiting.append(payload)  # type: ignore[arg-type]
                self.metrics.waiting = len(self._waiting)
            elif kind == "cancel" and self._known(str(payload)):
                self._cancelled.add(str(payload))
            elif kind == "stop":
                self._stopping = True
            try:
                kind, payload = self._inbox.get_nowait()
            except queue.Empty:
                return

    def _known(self, request_id: str) -> bool:
        return any(a.request.id == request_id for a in self._running) or any(
            r.id == request_id for r, _ in self._waiting
        )

    def _choose(self, prompt: list[int], free: list[int]) -> int:
        """The free session for `prompt`: the one holding its conversation (the prompt extends what it holds, or
        shares at least half of it; the longest such prefix), else an empty one, else the one idle longest. A prefix
        shorter than that (a chat template's first tokens) does not take a session holding another conversation."""
        best, longest = None, 0
        for i in free:
            held = self.runners[i].tokens
            n = common_prefix(held, prompt)
            if held and 2 * n >= len(held) and n > longest:
                best, longest = i, n
        if best is not None:
            return best
        empty = [i for i in free if not self.runners[i].tokens]
        return empty[0] if empty else min(free, key=lambda i: self._used[i])

    def _admit(self) -> None:
        while self._waiting:
            busy = {a.index for a in self._running}
            free = [i for i in range(len(self.runners)) if i not in busy]
            if not free:
                return
            request, sink = self._waiting.popleft()
            self.metrics.waiting = len(self._waiting)
            now = time.monotonic()
            if request.id in self._cancelled:
                self._finish_waiting(request, sink, "cancelled")
            elif request.queue_timeout is not None and now - request.arrival > request.queue_timeout:
                self._finish_waiting(request, sink, "timeout")
            else:
                index = self._choose(request.prompt, free)
                if self.pool is not None:
                    reach = len(request.prompt) + min(request.max_tokens, self.reserve) + 2 * self.call
                    if not self._room(index, min(reach, self.max_context), None):
                        if self._running:  # it waits, first in the queue, for a request to end
                            self._waiting.appendleft((request, sink))
                            self.metrics.waiting = len(self._waiting)
                            return
                        error = f"no memory for {len(request.prompt)} prompt tokens and {self.reserve} more"
                        self._finish_waiting(request, sink, "error", error)
                        continue
                runner = self.runners[index]
                cached = runner.begin(request.prompt)
                sampler = Sampler(request.params, request.prompt)
                device = self.device_sampling and request.params.device_ok and getattr(runner, "device_sampling", False)
                reused = getattr(runner, "reused", cached)
                self._running.append(_Running(request, sink, sampler, now, index, reused, cached, device=device))
                self.metrics.running = len(self._running)

    def _step(self, a: _Running) -> None:
        """One unit of work for a running request: a prefill call, or one decode step."""
        r, runner = a.request, self.runners[a.index]
        if r.id in self._cancelled:
            self._finish(a, "cancelled")
            return
        try:
            if a.fed < len(r.prompt):
                start = time.monotonic()
                piece = r.prompt[a.fed : a.fed + self.call]
                end = a.fed + len(piece)
                logits = runner.feed(piece, r.prompt[end] if end < len(r.prompt) else None)
                a.fed += len(piece)
                a.prefill_seconds += time.monotonic() - start
                if a.fed < len(r.prompt):
                    return
            else:
                assert a.last is not None
                if a.fed + 1 >= self.max_context:
                    self._finish(a, "length")
                    return
                k = self.speculative
                if a.device and k and a.fed + self.speculative_rows < self.max_context:
                    if getattr(runner, "takes_draws", False) and not a.sampler.params.greedy:
                        settings, draws = a.sampler.speculative_rows(self.speculative_rows)
                        rows, n = runner.feed_speculative(a.last, settings, draws=draws)
                    else:
                        rows, n = runner.feed_speculative(a.last, a.sampler.device_rows(self.speculative_rows))
                    a.fed += n + 1
                    drafted = int(getattr(runner, "last_drafted", k))
                    self.metrics.record_cycle(drafted, n)
                    a.cycles, a.drafted, a.accepted = a.cycles + 1, a.drafted + drafted, a.accepted + n
                    if getattr(runner, "last_copied", drafted != k):
                        a.copied += n
                    for j in range(n + 1):
                        self._emit(a, a.sampler.from_device(rows[j]))
                        if a.done:
                            break
                    return
                a.fed += 1
                if a.device:
                    out = runner.feed_sampled(a.last, a.sampler.device_params())
                    sample = a.sampler.from_device(out)
                else:
                    sample = a.sampler.sample(runner.feed([a.last]))
                self._emit(a, sample)
                return
            sample = a.sampler.sample(logits)
        except Exception as e:  # a failing request must not take the server down
            log.exception("request %s failed", r.id)
            self._finish(a, "error", error=f"{type(e).__name__}: {e}")
            return
        self._emit(a, sample)

    def _emit(self, a: _Running, sample: Sample) -> None:
        r = a.request
        a.generated += 1
        a.last = sample.token
        if a.first_token_at is None:
            a.first_token_at = time.monotonic()
        if sample.token in r.end_tokens:
            self._finish(a, "stop")
            return
        now = time.monotonic()
        if a.last_token_at is not None:
            self.metrics.record_token_gap(now - a.last_token_at)
        a.last_token_at = now
        a.sink(TokenEvent(sample.token, sample))
        if a.generated >= r.max_tokens or a.fed + 1 >= self.max_context:
            self._finish(a, "length")

    def _finish_waiting(self, request: EngineRequest, sink: Sink, reason: str, error: str | None = None) -> None:
        with self._lock:
            self._admitted -= 1
        self._cancelled.discard(request.id)
        queued = time.monotonic() - request.arrival
        self.metrics.record_finish(reason, len(request.prompt), 0, 0, queued, None, e2e=queued)
        sink(FinishEvent(reason, len(request.prompt), 0, error=error, queue_seconds=queued))

    def _finish(self, a: _Running, reason: str, error: str | None = None) -> None:
        r, now = a.request, time.monotonic()
        prompt_fed = max(0, min(a.fed, len(r.prompt)) - a.cached)
        decode_seconds = now - a.first_token_at if a.first_token_at is not None else 0.0
        event = FinishEvent(
            reason,
            len(r.prompt),
            a.generated,
            a.cached,
            error,
            queue_seconds=a.start - r.arrival,
            first_token_seconds=a.first_token_at - r.arrival if a.first_token_at is not None else None,
            prefill_tokens_per_second=prompt_fed / a.prefill_seconds if a.prefill_seconds > 0 else None,
            decode_tokens_per_second=(a.generated - 1) / decode_seconds if a.generated > 1 and decode_seconds else None,
            prompt_fed=prompt_fed,
            prefill_seconds=a.prefill_seconds if prompt_fed > 0 else None,
            decode_seconds=decode_seconds if a.first_token_at is not None else None,
            drafted=a.drafted if a.cycles else None,
            accepted=a.accepted if a.cycles else None,
        )
        a.done = True
        self._running.remove(a)
        self._used[a.index] = now
        self._cancelled.discard(r.id)
        with self._lock:
            self._admitted -= 1
        self.metrics.running = len(self._running)
        self.metrics.record_finish(
            reason,
            len(r.prompt),
            a.generated,
            a.cached,
            event.queue_seconds,
            event.first_token_seconds,
            e2e=now - r.arrival,
            prefill=a.prefill_seconds if prompt_fed > 0 else None,
            decode=decode_seconds if a.first_token_at is not None else None,
        )
        cycles = ""
        if a.cycles:
            ms = 1e3 * decode_seconds / a.cycles
            cycles = f"  cycles {a.cycles} of {ms:.1f} ms, accepted {a.accepted} of {a.drafted}"
        log.info(
            "%s %s session %d prompt %d (cached %d) out %d%s%s  queue %.2fs  ttft %s  prefill %s tok/s"
            "  decode %s tok/s",
            r.id,
            reason,
            a.index,
            len(r.prompt),
            a.cached,
            a.generated,
            f" (copied {a.copied})" if a.copied else "",
            cycles,
            event.queue_seconds,
            f"{event.first_token_seconds:.2f}s" if event.first_token_seconds is not None else "-",
            f"{event.prefill_tokens_per_second:.0f}" if event.prefill_tokens_per_second else "-",
            f"{event.decode_tokens_per_second:.1f}" if event.decode_tokens_per_second else "-",
        )
        a.sink(event)
