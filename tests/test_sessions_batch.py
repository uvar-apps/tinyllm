"""The engine with batched decoding (tinyllm.sessions.qwen4_batch_engine, docs/07 step C3), on fakes: which decode
steps run batched, and what a request gets from them."""

from __future__ import annotations

import itertools
import queue
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from fakes import DeviceCountingRunner

from tinyllm.engine.core import EngineRequest, Event, FinishEvent, TokenEvent
from tinyllm.engine.sampling import SamplingParams
from tinyllm.sessions.qwen4_batch_engine import AFTER_PREFILL, BatchEngine, chunks

GREEDY = SamplingParams(temperature=0)


class FakeBatch:
    """`tinyllm.sessions.qwen4_batch_step.Batch` over device-sampling fakes: a step of B rows feeds each row's
    session its token and samples it as `feed_sampled` would, noting the rows."""

    def __init__(self, runners: Sequence[DeviceCountingRunner], counts: list[int] | None = None) -> None:
        self.runners, self.first, self.most = list(runners), 3, 8
        self.counts = list(range(3, min(8, len(runners)) + 1)) if counts is None else counts
        self.calls: list[list[int]] = []
        self.fail = False

    def step(self, rows: Sequence[int], tokens: Sequence[int], params: Sequence[Any]) -> np.ndarray:
        assert len(rows) in self.counts
        if self.fail:
            raise RuntimeError("device fault")
        self.calls.append(list(rows))
        out = [
            self.runners[i]._sample(self.runners[i].feed([t]), p) for i, t, p in zip(rows, tokens, params, strict=True)
        ]
        return np.stack(out)


def _run(
    sessions: int, prompts: list[list[int]], max_tokens: int = 24, counts: list[int] | None = None, fail: bool = False
) -> tuple[list[tuple[list[int], FinishEvent]], FakeBatch, list[DeviceCountingRunner]]:
    runners = [DeviceCountingRunner(delay=0.001) for _ in range(sessions)]
    batch = FakeBatch(runners, counts)
    batch.fail = fail
    engine = BatchEngine(runners, batch, max_waiting=8, call=4)
    sinks = []
    for k, prompt in enumerate(prompts):  # all waiting before the loop starts: they start in one round
        events: queue.Queue[Event] = queue.Queue()
        assert engine.submit(EngineRequest(f"r{k}", prompt, GREEDY, max_tokens=max_tokens), events.put)
        sinks.append(events)
    thread = threading.Thread(target=engine.run, daemon=True)
    thread.start()
    try:
        results = [_collect(events) for events in sinks]
    finally:
        engine.stop()
        thread.join(timeout=5)
    assert not thread.is_alive()
    return results, batch, runners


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


@pytest.mark.parametrize(("count", "most", "sizes"), [(3, 8, [3]), (8, 8, [8]), (9, 8, [5, 4]), (17, 8, [6, 6, 5])])
def test_chunks_are_as_few_and_as_even_as_the_rows_allow(count: int, most: int, sizes: list[int]) -> None:
    assert chunks(count, most) == sizes


def test_four_decoding_requests_decode_in_batched_steps_and_count_on() -> None:
    prompts = _prompts(4)
    results, batch, _ = _run(4, prompts)
    for prompt, (tokens, done) in zip(prompts, results, strict=True):
        assert tokens == list(range(prompt[-1] + 1, prompt[-1] + 25)) and done.reason == "length"
    assert batch.calls and all(len(rows) >= 3 for rows in batch.calls)
    assert any(len(rows) == 4 for rows in batch.calls)


def test_two_decoding_requests_take_turns() -> None:
    prompts = _prompts(2)
    results, batch, runners = _run(4, prompts)
    for prompt, (tokens, _) in zip(prompts, results, strict=True):
        assert tokens == list(range(prompt[-1] + 1, prompt[-1] + 25))
    assert batch.calls == [] and all(r.sampled_calls for r in runners[:2])


def test_requests_sampled_on_the_host_take_turns_beside_a_batched_step() -> None:
    runners = [DeviceCountingRunner(delay=0.001) for _ in range(4)]
    batch = FakeBatch(runners)
    engine = BatchEngine(runners, batch, call=4)
    sinks = []
    for k, prompt in enumerate(_prompts(4)):
        params = SamplingParams(temperature=0, repetition_penalty=1.0 if k else 1.1)  # the first: not device_ok
        events: queue.Queue[Event] = queue.Queue()
        assert engine.submit(EngineRequest(f"r{k}", prompt, params, max_tokens=24), events.put)
        sinks.append(events)
    thread = threading.Thread(target=engine.run, daemon=True)
    thread.start()
    try:
        results = [_collect(events) for events in sinks]
    finally:
        engine.stop()
        thread.join(timeout=5)
    assert all(done.reason == "length" for _, done in results)
    assert batch.calls and all(len(rows) == 3 and 0 not in rows for rows in batch.calls)


def test_a_row_count_without_a_program_takes_turns() -> None:
    prompts = _prompts(4)
    results, batch, _ = _run(4, prompts, counts=[4])  # no program of 3 rows: three decoding take turns
    for prompt, (tokens, _) in zip(prompts, results, strict=True):
        assert tokens == list(range(prompt[-1] + 1, prompt[-1] + 25))
    assert batch.calls and all(len(rows) == 4 for rows in batch.calls)


def test_a_failing_batched_step_ends_its_requests_with_an_error() -> None:
    results, _, _ = _run(3, _prompts(3), fail=True)
    assert [done.reason for _, done in results] == ["error"] * 3
    assert all("device fault" in (done.error or "") for _, done in results)


class TimedRunner(DeviceCountingRunner):
    """Notes each prefill call in a timeline shared with the batch."""

    def __init__(self, index: int, timeline: list[tuple[str, int]], **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.index, self.timeline = index, timeline

    def feed(self, tokens: Sequence[int], following: int | None = None) -> np.ndarray:
        if len(tokens) > 1:
            self.timeline.append(("prefill", self.index))
        return super().feed(tokens, following)


def test_a_round_with_a_prefill_call_gives_the_decoding_requests_several_batched_steps() -> None:
    timeline: list[tuple[str, int]] = []
    runners = [TimedRunner(i, timeline, delay=0.001) for i in range(4)]
    batch = FakeBatch(runners)
    step = batch.step

    def noted(rows: Sequence[int], tokens: Sequence[int], params: Sequence[Any]) -> np.ndarray:
        timeline.append(("batch", len(rows)))
        return step(rows, tokens, params)

    batch.step = noted  # type: ignore[method-assign]
    engine = BatchEngine(runners, batch, call=4)
    prompts = [*_prompts(3), list(range(200, 240))]  # three short prompts, then a long one of 10 calls
    sinks = []
    for k, prompt in enumerate(prompts):
        events: queue.Queue[Event] = queue.Queue()
        assert engine.submit(EngineRequest(f"r{k}", prompt, GREEDY, max_tokens=60 if k < 3 else 4), events.put)
        sinks.append(events)
    thread = threading.Thread(target=engine.run, daemon=True)
    thread.start()
    try:
        results = [_collect(events) for events in sinks]
    finally:
        engine.stop()
        thread.join(timeout=5)
    for prompt, (tokens, _) in zip(prompts, results, strict=True):
        assert tokens[:4] == list(range(prompt[-1] + 1, prompt[-1] + 5))
    long = [k for k, event in enumerate(timeline) if event == ("prefill", 3)]
    assert len(long) == 10
    between = [sum(1 for e in timeline[a:b] if e[0] == "batch") for a, b in itertools.pairwise(long)]
    assert between == [AFTER_PREFILL] * 9
