"""Sessions taking turns (`tinyllm.sessions`): the engine's scheduling and session choice with predictable runners,
and the session attributes the host code changes between calls, all classified."""

from __future__ import annotations

import ast
import queue
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fakes import CountingRunner, SpecCountingRunner

from tinyllm.engine.core import EngineRequest, Event, FinishEvent, TokenEvent
from tinyllm.engine.sampling import SamplingParams
from tinyllm.sessions import Pool
from tinyllm.sessions.engine import Engine

GREEDY = SamplingParams(temperature=0)
SRC = Path(__file__).resolve().parent.parent / "src" / "tinyllm"


class LoggedRunner(CountingRunner):
    """A CountingRunner that notes each feed in a log shared by the sessions: (session, tokens fed)."""

    def __init__(self, index: int, log: list[tuple[int, int]], **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.index, self.log = index, log
        self.reused = 0

    def begin(self, tokens: Sequence[int]) -> int:
        start = super().begin(tokens)
        self.reused = start
        return start

    def feed(self, tokens: Sequence[int], following: int | None = None) -> np.ndarray:
        self.log.append((self.index, len(tokens)))
        return super().feed(tokens, following)

    def forget(self) -> None:
        self.tokens = []
        self.forgotten = getattr(self, "forgotten", 0) + 1

    def reach(self, more: int = 0) -> int:
        return len(self.tokens) + more + 8  # two calls of 4 past the step, as `SessionRunner.reach`


def _start(engine: Engine) -> threading.Thread:
    thread = threading.Thread(target=engine.run, daemon=True)
    thread.start()
    return thread


def _stop(engine: Engine, thread: threading.Thread) -> None:
    engine.stop()
    thread.join(timeout=5)
    assert not thread.is_alive()


@pytest.fixture
def two() -> Iterator[tuple[Engine, list[tuple[int, int]]]]:
    log: list[tuple[int, int]] = []
    engine = Engine([LoggedRunner(i, log, delay=0.005) for i in range(2)], max_waiting=2, call=4)
    thread = _start(engine)
    yield engine, log
    _stop(engine, thread)


def _collect(events: queue.Queue[Event], timeout: float = 10) -> tuple[list[int], FinishEvent]:
    tokens = []
    while True:
        event = events.get(timeout=timeout)
        if isinstance(event, FinishEvent):
            return tokens, event
        assert isinstance(event, TokenEvent)
        tokens.append(event.token)


def _submit(engine: Engine, request: EngineRequest) -> queue.Queue[Event]:
    events: queue.Queue[Event] = queue.Queue()
    assert engine.submit(request, events.put)
    return events


def test_two_requests_run_at_once_each_on_its_session(two: tuple[Engine, list[tuple[int, int]]]) -> None:
    engine, log = two
    a = _submit(engine, EngineRequest("a", list(range(10)), GREEDY, max_tokens=30))
    b = _submit(engine, EngineRequest("b", list(range(100, 106)), GREEDY, max_tokens=30))
    (ta, da), (tb, db) = _collect(a), _collect(b)
    assert ta == list(range(10, 40)) and tb == list(range(106, 136))
    assert (da.reason, db.reason) == ("length", "length")
    # both decoded at once: their one-token calls interleave
    steps = [i for i, n in log if n == 1]
    first_b, last_a = steps.index(1), len(steps) - 1 - steps[::-1].index(0)
    assert first_b < last_a


def test_a_short_prompt_runs_before_the_next_call_of_a_long_one(two: tuple[Engine, list[tuple[int, int]]]) -> None:
    engine, log = two
    long = _submit(engine, EngineRequest("long", list(range(80)), GREEDY, max_tokens=2))  # 20 calls of 4
    deadline = time.monotonic() + 5
    while sum(1 for i, _ in log if i == 0) < 3 and time.monotonic() < deadline:
        time.sleep(0.001)
    arrived = len(log)
    short = _submit(engine, EngineRequest("short", list(range(200, 210)), GREEDY, max_tokens=2))  # 3 calls
    _, done = _collect(short)
    _collect(long)
    assert done.reason == "length"
    after = log[arrived:]
    own = [k for k, (i, _) in enumerate(after) if i == 1]
    # the short prompt's three calls and its first decode step, after at most the long prompt's call in flight
    # and one more that may have started before the request was seen
    assert own[0] <= 2 and own[2] - own[0] == 2


def test_a_follow_up_turn_finds_its_session_after_a_side_request(two: tuple[Engine, list[tuple[int, int]]]) -> None:
    engine, _ = two
    template = [1, 2, 3]  # the first tokens of every chat prompt
    turn = template + list(range(20, 40))
    tokens, done = _collect(_submit(engine, EngineRequest("t1", turn, GREEDY, max_tokens=5)))
    assert done.cached_tokens == 0
    # the side request shares the template's tokens with the conversation, and goes to the empty session
    _, side = _collect(_submit(engine, EngineRequest("side", [*template, 7, 7, 7], GREEDY, max_tokens=3)))
    assert side.cached_tokens == 0
    # the next turn holds the reply but its last token (sampled, never fed), then new text
    _, done = _collect(_submit(engine, EngineRequest("t2", turn + tokens + [1, 2, 3], GREEDY, max_tokens=2)))
    assert done.cached_tokens == len(turn) + len(tokens) - 1


def test_a_prompt_sharing_most_of_a_session_goes_there(two: tuple[Engine, list[tuple[int, int]]]) -> None:
    engine, _ = two
    turn = list(range(20, 60))
    _collect(_submit(engine, EngineRequest("t1", turn, GREEDY, max_tokens=2)))
    _collect(_submit(engine, EngineRequest("other", [9] * 10, GREEDY, max_tokens=2)))
    # the same conversation from an earlier point (a regenerated reply): more than half of what session 0 holds
    _collect(_submit(engine, EngineRequest("again", [*turn[:30], 5, 5], GREEDY, max_tokens=2)))
    assert engine.runners[0].tokens[:32] == [*turn[:30], 5, 5]
    assert engine.runners[1].tokens[:10] == [9] * 10


def test_the_queue_holds_max_waiting_beyond_the_sessions() -> None:
    engine = Engine([CountingRunner(), CountingRunner()], max_waiting=1, call=4)  # not running: nothing starts
    for i in range(3):
        assert engine.submit(EngineRequest(str(i), [1], GREEDY), lambda e: None)
    assert not engine.submit(EngineRequest("x", [1], GREEDY), lambda e: None)


def test_cancel_a_running_request_leaves_the_other(two: tuple[Engine, list[tuple[int, int]]]) -> None:
    engine, _ = two
    a = _submit(engine, EngineRequest("a", [1, 2], GREEDY, max_tokens=10_000))
    b = _submit(engine, EngineRequest("b", [5, 6], GREEDY, max_tokens=20))
    assert isinstance(a.get(timeout=5), TokenEvent)
    engine.cancel("a")
    _, done_a = _collect(a)
    tokens_b, done_b = _collect(b)
    assert done_a.reason == "cancelled" and done_b.reason == "length" and tokens_b == list(range(7, 27))


def test_speculative_cycles_on_two_sessions() -> None:
    runners = [SpecCountingRunner(speculative=3, wrong=frozenset({12, 40})) for _ in range(2)]
    engine = Engine(runners, call=4)
    thread = _start(engine)
    try:
        a = _submit(engine, EngineRequest("a", list(range(10)), GREEDY, max_tokens=40))
        b = _submit(engine, EngineRequest("b", list(range(50, 60)), GREEDY, max_tokens=40))
        (ta, _), (tb, _) = _collect(a), _collect(b)
    finally:
        _stop(engine, thread)
    assert ta == list(range(10, 50)) and tb == list(range(60, 100))
    assert all(r.cycles for r in runners)


# ---- the pool: positions backed on demand ------------------------------------------------------------------------


class FakeRegion:
    """A region of `length` positions of one byte each, backed in multiples of `grain`."""

    def __init__(self, length: int = 4096, grain: int = 16, fails: bool = False) -> None:
        self.length, self.grain, self.bytes_per_position = length, grain, 1
        self.backed, self.fails, self.released = 0, fails, 0

    def back(self, n: int) -> None:
        assert n % self.grain == 0 and n <= self.length
        if self.fails:
            raise MemoryError
        self.backed = max(self.backed, n)

    def truncate(self, n: int) -> None:
        self.backed = min(self.backed, n)

    def release(self) -> None:
        self.backed, self.released = 0, self.released + 1


def test_the_pool_backs_whole_steps_within_its_budget_and_the_floor() -> None:
    free = [1000]
    pool = Pool([[FakeRegion(), FakeRegion()], [FakeRegion(), FakeRegion()]], 64, 512, lambda: free[0], 200)
    assert pool.grow(0, 100) and pool.backed(0) == 128 and pool.used() == 256
    assert not pool.grow(1, 200)  # 256 more is over the budget: nothing backed
    assert pool.backed(1) == 0 and pool.used() == 256
    assert pool.grow(1, 64) and pool.used() == 384
    free[0] = 300
    assert not pool.grow(0, 129)  # 128 more would leave the machine below its floor
    pool.release(0)
    assert pool.backed(0) == 0 and pool.used() == 128


def test_a_region_kfd_cannot_back_leaves_the_session_as_it_was() -> None:
    zeroed: list[tuple[int, int]] = []
    bad = FakeRegion(fails=True)
    pool = Pool([[FakeRegion(), FakeRegion()], [FakeRegion(), bad]], 64, 10_000, zeroing=_zeroing(zeroed))
    assert pool.grow(1, 0) and not pool.grow(1, 64)
    assert pool.regions[1][0].backed == 0 and pool.backed(1) == 0 and pool.used() == 0 and not zeroed
    bad.fails = False
    assert pool.grow(1, 64) and pool.backed(1) == 64
    assert pool.grow(0, 130) and pool.grow(0, 100)  # whole steps, each zeroed once, in every session's own program
    assert zeroed == [(1, 0), (0, 0), (0, 64), (0, 128)]


def _zeroing(log: list[tuple[int, int]]) -> Any:
    """A zeroing factory that logs (session, position) for each zeroing, the sessions numbered as made."""
    made = [0]

    def make(regions: list[Any], step: int) -> Any:
        session, made[0] = made[0], made[0] + 1
        return lambda at: log.append((session, at))

    return make


def _pooled(sessions: int, budget: int) -> tuple[Engine, list[LoggedRunner], threading.Thread]:
    log: list[tuple[int, int]] = []
    runners = [LoggedRunner(i, log, delay=0.002) for i in range(sessions)]
    pool = Pool([[FakeRegion()] for _ in runners], 16, budget)
    engine = Engine(runners, max_waiting=4, call=4, pool=pool, reserve=8)
    return engine, runners, _start(engine)


def test_a_request_waits_for_memory_then_takes_an_idle_sessions() -> None:
    engine, runners, thread = _pooled(2, 48)
    try:
        # a backs 10 + 8 + 8 = 26 -> 32 to start and grows to 48; b's 32 more fit once a's session is idle
        a = _submit(engine, EngineRequest("a", list(range(10)), GREEDY, max_tokens=30))
        b = _submit(engine, EngineRequest("b", list(range(100, 110)), GREEDY, max_tokens=4))
        (_, da), (tb, db) = _collect(a), _collect(b)
    finally:
        _stop(engine, thread)
    assert (da.reason, db.reason) == ("length", "length") and tb == list(range(110, 114))
    assert db.queue_seconds > 0.02  # it waited for a
    assert runners[0].tokens == [] and getattr(runners[0], "forgotten", 0) == 1  # a's session gave its positions up


def test_idle_sessions_give_positions_up_the_one_idle_longest_first() -> None:
    engine, runners, thread = _pooled(3, 64)
    try:
        for name, first in (("t1", 10), ("t2", 30), ("t3", 50)):
            _, done = _collect(
                _submit(engine, EngineRequest(name, list(range(first, first + 10)), GREEDY, max_tokens=2))
            )
            assert done.reason == "length"
    finally:
        _stop(engine, thread)
    pool = engine.pool
    assert [pool.backed(i) for i in range(3)] == [0, 32, 32]
    assert runners[0].tokens == [] and runners[1].tokens[:10] == list(range(30, 40))


def test_the_oldest_request_takes_a_younger_ones_memory() -> None:
    engine, _, thread = _pooled(2, 256)
    try:
        a = _submit(engine, EngineRequest("a", list(range(10)), GREEDY, max_tokens=150))
        assert isinstance(a.get(timeout=5), TokenEvent)
        b = _submit(engine, EngineRequest("b", list(range(100, 110)), GREEDY, max_tokens=200))
        (ta, da), (_, db) = _collect(a), _collect(b)
    finally:
        _stop(engine, thread)
    assert da.reason == "length" and len(ta) == 149  # its first token was taken above
    assert db.reason == "error" and "older request" in (db.error or "")


def test_a_request_too_long_for_the_memory_alone_ends_with_an_error() -> None:
    engine, _, thread = _pooled(2, 64)
    try:
        _, done = _collect(_submit(engine, EngineRequest("big", list(range(100)), GREEDY, max_tokens=4)))
    finally:
        _stop(engine, thread)
    assert done.reason == "error" and "no memory" in (done.error or "")


# ---- the session object's host attributes ----------------------------------------------------------------------


def _changed(path: Path, classes: set[str]) -> set[str]:
    """Attributes of `self` that methods of `classes` other than the constructors rebind or change in place."""
    tree = ast.parse(path.read_text())
    out: set[str] = set()
    mutators = {"append", "extend", "clear", "pop", "insert", "remove", "update", "add", "discard"}
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in classes):
        for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
            if fn.name in ("__init__", "_init_speculative"):
                continue
            for node in ast.walk(fn):
                targets: list[ast.expr] = []
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                    targets = [node.target]
                elif isinstance(node, ast.Delete):
                    targets = list(node.targets)
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in mutators:
                    targets = [node.func.value]
                for target in targets:
                    for t in ast.walk(target):
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                            out.add(t.attr)
    return out


def test_every_session_attribute_changed_between_calls_is_classified() -> None:
    import tinyllm.tg  # noqa: F401  (chooses tinygrad's device before Qwen4's modules import tinygrad)
    from tinyllm.sessions import qwen4 as s_qwen4

    changed = _changed(SRC / "tg" / "upstream.py", {"UpstreamSession"})
    changed |= _changed(SRC / "qwen4" / "tg" / "session.py", {"Qwen4Session"})
    # written before a call and read before the next; settings and objects whose attributes `places` covers
    scratch = {"_decode_in", "_io", "_logits_host", "_sampled_host", "_prefetcher", "_inputs", "_input_ids", "model"}
    scratch |= {"_forced_verify"}  # set and cleared inside one `speculate`
    assert changed - set(s_qwen4.HOST) - scratch == set()


def test_qwen4_zeroing_writes_its_positions_only_from_rows_of_one_position() -> None:
    from types import SimpleNamespace

    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions import qwen4 as s_qwen4

    rng = np.random.default_rng(5)
    from tinygrad import Tensor

    layouts = [((2, 1, 2, 64, 8), 3), ((2, 1, 2, 64, 8), 3), ((1, 1, 64, 8), 2)]
    values = [rng.standard_normal(shape).astype(np.float32) for shape, _ in layouts]
    tensors = [Tensor(v).contiguous().realize() for v in values]
    regions = [SimpleNamespace(tensor=t, axis=a, length=64) for t, (_, a) in zip(tensors, layouts, strict=True)]
    zeroing = s_qwen4.Zeroing(regions, 16)
    # one row per shape, a position long, shared by the regions of that shape: no zeros tensor of a whole step
    assert sorted(tuple(r.shape) for r in zeroing.rows) == [(1, 1, 1, 8), (2, 1, 2, 1, 8)]
    for at in (32, 0, 48):  # run, captured, replayed
        zeroing(at)
    for t, v, (_, axis) in zip(tensors, values, layouts, strict=True):
        want = v.copy()
        for at in (32, 0, 48):
            index: list[Any] = [slice(None)] * v.ndim
            index[axis] = slice(at, at + 16)
            want[tuple(index)] = 0
        np.testing.assert_array_equal(t.numpy(), want)
    with pytest.raises(ValueError):
        s_qwen4.Zeroing(regions, 24)
