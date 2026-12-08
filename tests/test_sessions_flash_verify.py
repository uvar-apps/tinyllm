"""Flash-Next's engine with batched draft-and-verify cycles (tinyllm.sessions.flash_verify_engine, docs/07 step C5),
on fakes: which cycles run batched, and what a request gets from them (C4's tests, tests/test_sessions_verify.py)."""

from __future__ import annotations

import itertools
import queue
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
from fakes import SpecCountingRunner

from tinyllm.engine.core import EngineRequest, Event, FinishEvent, TokenEvent
from tinyllm.engine.sampling import SamplingParams
from tinyllm.sessions.flash_verify_engine import VerifyEngine, chunks

GREEDY = SamplingParams(temperature=0)
K = 2


class FakeVerifyBatch:
    """`tinyllm.sessions.flash_verify_step.VerifyBatch` over speculative fakes: a cycle of B sessions runs each
    session's own cycle of `K[B]` drafts as `feed_speculative` would, noting the sessions and the drafts."""

    def __init__(
        self,
        runners: Sequence[SpecCountingRunner],
        counts: list[int] | None = None,
        drafts: dict[int, int] | None = None,
    ) -> None:
        self.runners, self.first, self.most = list(runners), 2, 8
        self.counts = list(range(2, min(8, len(runners)) + 1)) if counts is None else counts
        self.K = {B: (drafts or {}).get(B, K) for B in self.counts}
        self.R = max((k + 1 for k in self.K.values()), default=K + 1)
        self.calls: list[list[int]] = []
        self.drafted = 0  # drafts of the batched cycles, over all sessions
        self.fail = False

    def cycle(self, rows: Sequence[int], tokens: Sequence[int], params: Sequence[Any]) -> list[tuple[np.ndarray, int]]:
        assert len(rows) in self.counts
        k = self.K[len(rows)]
        assert all(len(p) == k + 1 for p in params)
        assert all(len(self.runners[i].tokens) + k + 1 < self.runners[i].max_context for i in rows)  # fits
        if self.fail:
            raise RuntimeError("device fault")
        self.calls.append(list(rows))
        self.drafted += k * len(rows)
        out = []
        for i, t, p in zip(rows, tokens, params, strict=True):
            runner = self.runners[i]
            own, runner.speculative = runner.speculative, k
            try:
                out.append(runner.feed_speculative(t, p))
            finally:
                runner.speculative = own
        return out


def _runners(n: int, **kwargs: Any) -> list[SpecCountingRunner]:
    return [SpecCountingRunner(speculative=K, delay=0.001, **kwargs) for _ in range(n)]


def _run(
    runners: list[SpecCountingRunner],
    prompts: list[list[int]],
    max_tokens: int = 24,
    counts: list[int] | None = None,
    fail: bool = False,
    params: Sequence[SamplingParams] | None = None,
    drafts: dict[int, int] | None = None,
) -> tuple[list[tuple[list[int], FinishEvent]], FakeVerifyBatch]:
    batch = FakeVerifyBatch(runners, counts, drafts)
    batch.fail = fail
    engine = VerifyEngine(runners, batch, max_waiting=8, call=4)
    sinks = []
    for k, prompt in enumerate(prompts):  # all waiting before the loop starts: they start in one round
        events: queue.Queue[Event] = queue.Queue()
        p = GREEDY if params is None else params[k]
        assert engine.submit(EngineRequest(f"r{k}", prompt, p, max_tokens=max_tokens), events.put)
        sinks.append(events)
    thread = threading.Thread(target=engine.run, daemon=True)
    thread.start()
    try:
        results = [_collect(events) for events in sinks]
    finally:
        engine.stop()
        thread.join(timeout=5)
    assert not thread.is_alive()
    return results, batch


def _collect(events: queue.Queue[Event]) -> tuple[list[int], FinishEvent]:
    tokens = []
    while True:
        event = events.get(timeout=10)
        if isinstance(event, FinishEvent):
            return tokens, event
        assert isinstance(event, TokenEvent)
        tokens.append(event.token)


def _prompts(n: int) -> list[list[int]]:
    return [list(range(10 * k, 10 * k + 5 + k)) for k in range(n)]  # of different lengths: they finish apart


def _counting(prompt: list[int], count: int = 24) -> list[int]:
    return list(range(prompt[-1] + 1, prompt[-1] + 1 + count))


def test_four_decoding_requests_take_batched_cycles_and_count_on() -> None:
    prompts = _prompts(4)
    results, batch = _run(_runners(4), prompts)
    for prompt, (tokens, done) in zip(prompts, results, strict=True):
        assert tokens == _counting(prompt) and done.reason == "length"
    assert batch.calls and all(len(rows) >= 2 for rows in batch.calls)
    assert any(len(rows) == 4 for rows in batch.calls)


def test_rejected_drafts_leave_the_text_as_it_is() -> None:
    prompts = _prompts(3)
    runners = _runners(3, wrong=frozenset(range(0, 200, 3)))  # a wrong draft at every third position
    results, batch = _run(runners, prompts)
    for prompt, (tokens, _) in zip(prompts, results, strict=True):
        assert tokens == _counting(prompt)
    assert batch.calls and any(n < K for r in runners for n in r.cycles)


def test_a_request_alone_takes_its_own_cycles() -> None:
    prompts = _prompts(1)
    runners = _runners(3)
    results, batch = _run(runners, prompts)
    assert results[0][0] == _counting(prompts[0])
    assert batch.calls == [] and runners[0].cycles


def test_requests_sampled_on_the_host_take_their_own_steps_beside_a_batched_cycle() -> None:
    prompts = _prompts(3)
    params = [SamplingParams(temperature=0, repetition_penalty=1.1 if k == 0 else 1.0) for k in range(3)]
    results, batch = _run(_runners(3), prompts, params=params)  # the first: not device_ok
    for prompt, (tokens, done) in zip(prompts, results, strict=True):
        assert tokens == _counting(prompt) and done.reason == "length"
    assert batch.calls and all(len(rows) == 2 and 0 not in rows for rows in batch.calls)


def test_a_count_without_programs_takes_its_own_cycles() -> None:
    prompts = _prompts(3)
    results, batch = _run(_runners(3), prompts, counts=[2])  # no programs of 3 sessions: three take C1's cycles
    for prompt, (tokens, _) in zip(prompts, results, strict=True):
        assert tokens == _counting(prompt)
    assert all(len(rows) == 2 for rows in batch.calls)


def test_nine_decoding_requests_take_two_cycles_a_round() -> None:
    prompts = _prompts(9)
    results, batch = _run(_runners(9), prompts, max_tokens=120)  # long enough for all nine to decode at once
    for prompt, (tokens, _) in zip(prompts, results, strict=True):
        assert tokens == _counting(prompt, 120)
    sizes = [len(rows) for rows in batch.calls]
    assert max(sizes) <= 8 and any(sorted(pair) == [4, 5] for pair in itertools.pairwise(sizes))


def test_a_cycle_drafts_as_many_as_its_count_of_sessions_takes() -> None:
    prompts = _prompts(3)
    runners = _runners(3, wrong=frozenset(range(0, 300, 4)))
    results, batch = _run(runners, prompts, max_tokens=60, drafts={2: 1, 3: 3})
    for prompt, (tokens, _) in zip(prompts, results, strict=True):
        assert tokens == _counting(prompt, 60)
    assert any(len(rows) == 3 for rows in batch.calls)
    own = sum(len(r.cycles) for r in runners) - sum(len(rows) for rows in batch.calls)  # cycles alone, of K drafts
    assert sum(done.drafted or 0 for _, done in results) == batch.drafted + K * own


def test_a_failing_batched_cycle_ends_its_requests_with_an_error() -> None:
    results, _ = _run(_runners(2), _prompts(2), fail=True)
    assert [done.reason for _, done in results] == ["error"] * 2
    assert all("device fault" in (done.error or "") for _, done in results)


def test_a_request_near_the_end_of_the_context_takes_its_own_steps() -> None:
    prompts = _prompts(2)
    runners = _runners(2, max_context=40)
    results, batch = _run(runners, prompts, max_tokens=100)
    for prompt, (tokens, done) in zip(prompts, results, strict=True):
        assert tokens == list(range(prompt[-1] + 1, prompt[-1] + 1 + len(tokens))) and done.reason == "length"
        assert 36 <= len(prompt) + len(tokens) <= 40  # to the context's end, a cycle's tokens past it dropped
    assert batch.calls


def test_cycles_are_as_few_and_as_even_as_the_most_sessions_allow() -> None:
    assert chunks(8, 8) == [8] and chunks(9, 8) == [5, 4] and chunks(17, 8) == [6, 6, 5] and chunks(3, 2) == [2, 1]
