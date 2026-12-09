"""Qwen4-35B-A3B's sessions (`tinyllm.sessions`): what a session holds of its own, and a runner per session.

On the device, a session's own are the attention caches and the indexer's keys (the model's blocks and the MTP
block's), the DeltaNet blocks' recurrent and convolution state, the n-gram layer's convolution state, and what the
MTP block reads of the last verify (`_vh`): 95 tensors, about 26 GiB at the native 1,048,576 positions. Its
checkpoint slots are its own too, made on first use. What else the programs hold is shared, and `check` refuses
a start where anything is neither a session's nor known to be shared:

  weights and tables   read only
  rollback buffers     written by a verify, read by the restore that follows (`base`, `keep`, `conv_window`,
                       `replay_core`); the switch runs a deferred restore first (`before`)
  a padded call's      written by a padded prefill call, read by the checkpoint copy that follows it inside the
  state (`mid_*`)      same `prefill`
  `_g_more`            the MTP block's hidden at the last draft, read by the continuation of the same cycle
  the n-gram rows      a host slot per position, written before the call that reads them; the switch waits for
                       rows written ahead and drops them (`before`), so the next call writes its own
  a program's output   held by that program alone, read before the next call; the restore and state programs
                       return a tensor they write, which no caller reads (`IGNORED`)

On the host, the session object's attributes that change between calls (`HOST`) are a session's own; its other
attributes are settings, or scratch written before each call and read before the next (the mapped inputs and
outputs, the logits array).

The attention caches and the indexer's keys (`DEMAND`, 24.75 KiB a position) are regions backed as a session's
positions grow (`tinyllm.sessions.regions`, docs/07 14.5); the first session's are made regions too. What they hold
past a call's rows is read by these kernels only (14.5): the cache stores write the call's rows (a padded call's
padding rows too); `qsa_block_keys` reads the indexer's keys to the end of the last block the call fills; the
attention reads keys and values at positions up to its row's, or at 0. `places` reads every program's kernels and
refuses a start where any other kernel reads these caches, or a copy takes them (`READERS`). A session is backed to
its position, plus the call, plus two calls more (`SessionRunner.reach`) before every call, and a call that would
reach further is refused (`SessionRunner._guard`).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from tinyllm import sessions
from tinyllm.qwen4.runner import Qwen4Runner
from tinyllm.runner.checkpoints import Checkpoints, Ownership

# the attributes of a session's own tensors, wherever they are in the model
OWN = ("cache_kv", "cache_kg", "cache_blk", "recurrent_state", "conv_state", "_vh")
# those backed on demand along their axis of the native context's length: the cache's keys and values, the
# indexer's raw keys (its block keys, `cache_blk`, have positions on their last axis, ranges of 1 MiB: held whole)
DEMAND = ("cache_kv", "cache_kg")
# the kernels that read them (`places` checks every program): the attention's and the block keys'; a kernel that
# writes them is a cache store, which writes the call's rows (the audit, 14.5)
READERS = ("qsa_attention", "qsa_attention_group", "qsa_block_keys")
STEP = 16384  # positions backed at a time: 396 MiB on Qwen4, 2.5 ms a region (14.5)
FLOOR = 8 << 30  # the machine's memory left free, as the start guard leaves it
# the places of the buffers the programs share, with block numbers folded (`_fold`)
SHARED = re.compile(
    r"(weight|bias|_tinyllm_\w+|\.scale|\.packed|freqs_cis|_rope|\.ssm_a|\.table\b|\.rows|_draft_ids|_draft_head"
    r"|\.output|embd"  # read only
    r"|\.(base|keep\[N\]|conv_window|replay_core|mid_state|mid_conv)$|^session\._g_more$)"  # scratch
)
# programs the warm-up leaves uncaptured because they never run: with an n-gram embedding a cycle is two programs
UNUSED = ("cycle",)
# programs whose result the session never reads (a program must return a tensor: these return one they write, the
# first session's in each copy)
IGNORED = re.compile(r"^(restore \d+|state in|state out|state out of a call)$")
# the session object's attributes that are a session's own on the host
HOST = (
    "pos",
    "yarn_reach",
    "padded_end",
    "trace",
    "_sampled",
    "_sampled_ids",
    "_history",
    "_ple_ahead",
    "_slots",
    "_restore_row",
    "_spec_prev",
    "_copy_pause",
    "_copy_prev",
    "copied",
    "last_drafted",
    "last_copied",
    "last_sampled",
    "_text",
    "_mtp_tokens",
)
# a runner's attributes: shared settings, and the host state of the sequence it holds (`UpstreamRunner.__init__`)
RUNNER_SHARED = (
    "spec_trace",
    "session",
    "checkpoint_every",
    "speculative",
    "speculative_rows",
    "copy",
    "device_sampling",
    "chunk",
    "max_context",
    "vocab_size",
    "kv",
    "warmup_seconds",
    "warmup_stages",
)
RUNNER_OWN = (
    "checkpoints",
    "_prompt_end",
    "tokens",
    "reused",
    "_prompt",
    "_fed",
    "_jumps",
    "_owned",
    "_live",
    "_epoch",
    "_last_checkpoint",
    "_written_end",
)


def _fold(shown: str) -> str:
    return re.sub(r"\[\d+\]", "[N]", shown)


def places(session: Any) -> tuple[list[sessions.Place], list[str]]:
    """The places of a session's own tensors, and the problems `check` found: buffers the programs hold that are
    neither a session's nor known to be shared, and programs that return a session's tensor."""
    from tinyllm.tg import programs as tl_programs

    snapshot = tl_programs._Snapshot.of(session)
    found: list[sessions.Place] = []
    for path, tensor, _, owner in snapshot.tensors.values():
        kind, name = path[-1]
        if kind == "a" and name in OWN and getattr(owner, name, None) is tensor:
            shown = tl_programs._show(path)
            found.append(sessions.Place(owner, name, shown, sessions.buffers(tensor)))
    found.sort(key=lambda p: p.shown)
    own = {u for p in found for u in p.buffers}
    problems: list[str] = []
    jits = {name: p.captured for name, p in session.programs.jits.items() if p.captured is not None}
    # a program captured later would hold the buffers of the session that ran it, for every session
    for name, p in session.programs.jits.items():
        if p.captured is None and not (name in UNUSED and session._ple is not None):
            problems.append(f"program {name} was not captured while warming up")
    for u, names in sessions.held(jits.items()).items():
        if u in own:
            continue
        if u not in snapshot.buffers:  # a program's own buffer (its output): one program holds it
            if len(names) > 1:
                problems.append(f"a buffer no attribute holds, in {len(names)} programs: {sorted(names)[:4]}")
            continue
        shown = _fold(tl_programs._show(snapshot.buffers[u][0]))
        if not SHARED.search(shown):
            problems.append(f"{shown}: in {sorted(names)[:4]}")
    from tinygrad.nn.state import get_parameters

    for name, captured in jits.items():
        if IGNORED.match(name):
            continue
        for t in get_parameters(captured.ret):
            if any(u in own for u in sessions.buffers(t)):
                problems.append(f"program {name} returns a session's tensor")
    for p in found:
        if len(p.buffers) != 1:
            problems.append(f"{p.shown}: {len(p.buffers)} buffers")
    # what the kernels do with the caches backed on demand: read by READERS only, written by stores that read nothing
    demand = {u: _fold(p.shown) for p in found if p.name in DEMAND for u in p.buffers}
    try:
        used = sessions.kernels(jits.items(), demand)
    except ValueError as e:
        problems.append(f"the programs' kernels could not be read: {e}")
        used = {}
    for (name, kernel, access), _ in sorted(used.items()):
        if not access.startswith(("reads ", "writes ")) or (access.startswith("reads ") and kernel not in READERS):
            problems.append(f"program {name}: {kernel} {access}, which only {', '.join(READERS)} may")
    if session.speculative and getattr(session, "_forced_verify", False):
        problems.append("a forced verify count is set")
    if getattr(session, "_rotation", None) is not None:
        problems.append("dynamic YaRN keeps a factor of the held positions (tinyllm.tg.yarn.Rotation)")
    for name in HOST:
        if not hasattr(session, name) and name not in ("_text",):
            problems.append(f"the session has no attribute {name}")
    return found, problems


def fresh(session: Any) -> Any:
    """The host state of a new session, by attribute, from the first session's value (`HOST`)."""

    def value(name: str, first: Any) -> Any:
        if name in ("pos", "yarn_reach", "padded_end", "_copy_pause"):
            return 0
        if name in ("trace", "_history", "_slots"):
            return []
        if name in ("_sampled", "_sampled_ids", "_ple_ahead", "_restore_row", "_spec_prev"):
            return None
        if name == "_copy_prev":
            return (False, False)
        if name == "copied":
            return [0] * len(first)
        if name == "last_drafted":
            return session.speculative
        if name in ("last_copied", "last_sampled"):
            return False
        if isinstance(first, np.ndarray):  # `_text`, `_mtp_tokens`
            return np.zeros_like(first)
        raise ValueError(f"no fresh value for the session's {name}")

    return value


def before(session: Any) -> Any:
    """What the session object finishes before it leaves a session: the restore a partly rejected verify deferred,
    and the n-gram rows written ahead for the session's next call (the next session writes its own there)."""
    from tinyllm.tg import synchronize

    def finish() -> None:
        session._settle()
        ahead = session._ple_ahead
        if ahead is not None:
            ahead[2].result()
            session._ple_ahead = None
        synchronize()  # nothing of this session's is still to read its host inputs

    return finish


class SessionRunner(Qwen4Runner):
    """`Qwen4Runner` over one session of a shared session object: its own sequence, checkpoints and record of the
    caches, with the session object made to hold this session before each call (`Contexts.activate`)."""

    def __init__(self, base: Qwen4Runner, contexts: sessions.Contexts, index: int) -> None:
        attributes = set(vars(base))
        if attributes != set(RUNNER_SHARED) | set(RUNNER_OWN):
            raise ValueError(
                f"the runner's attributes changed: {sorted(attributes ^ (set(RUNNER_SHARED) | set(RUNNER_OWN)))}"
            )
        for name in RUNNER_SHARED:
            setattr(self, name, getattr(base, name))
        self.contexts, self.index = contexts, index
        self.checkpoints = Checkpoints(self.session.checkpoints)
        self._prompt_end = 0
        self.tokens: list[int] = []
        self.reused = 0
        self._prompt: list[int] | None = None
        self._fed = 0
        self._jumps = []
        self._owned = Ownership()
        self._live: list[list[int]] = []
        self._epoch = 0
        self._last_checkpoint = 0
        self._written_end = 0

    def _hold(self) -> None:
        self.contexts.activate(self.index)

    def reach(self, more: int = 0) -> int:
        """The positions the next call may touch, from where the sequence stands: `more` tokens, a call's padding and
        one more call (the indexer reads to the end of the last block a call fills; a verify writes its rows, the
        drafts theirs)."""
        return min(self.max_context, max(self._fed, len(self.tokens)) + more + 2 * self.chunk)

    def _guard(self, more: int) -> None:
        """Refuse a call that could reach positions this session has not backed."""
        pool = self.contexts.pool
        if pool is not None and pool.backed(self.index) < self.reach(more):
            raise RuntimeError(
                f"session {self.index}: a call reaching position {self.reach(more)} with "
                f"{pool.backed(self.index)} backed"
            )

    @property
    def trace(self) -> Any:
        return self.contexts.host(self.index, "trace")

    def begin(self, tokens: Any) -> int:
        self._hold()
        return super().begin(tokens)

    def forget(self) -> None:
        self._hold()
        super().forget()

    def feed(self, tokens: Any, following: int | None = None) -> np.ndarray:
        self._hold()
        self._guard(len(tokens))
        return super().feed(tokens, following)

    def feed_sampled(self, token: int, params: Any) -> np.ndarray:
        self._hold()
        self._guard(0)
        return super().feed_sampled(token, params)

    def feed_speculative(
        self, token: int, params: Any, copy: Any = None, verify: int | None = None, draws: Any = None
    ) -> tuple[np.ndarray, int]:
        self._hold()
        self._guard(0)
        return super().feed_speculative(token, params, copy, verify, draws)

    @property
    def last_drafted(self) -> int:
        return int(self.contexts.host(self.index, "last_drafted"))

    @property
    def last_copied(self) -> bool:
        return bool(self.contexts.host(self.index, "last_copied"))

    def warmup(self) -> None:
        raise RuntimeError("the sessions' runners are made after the model's runner has warmed up")


def available() -> int:
    """The machine's free memory (MemAvailable): the GPU's memory is the machine's here."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) << 10
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def region(session: Any, kfd: Any) -> Any:
    """The factory of `Contexts`: a region for a place of `DEMAND`, along its axis of the native context."""
    from tinyllm.sessions import regions

    def make(place: sessions.Place) -> Any:
        if place.name not in DEMAND:
            return None
        t = getattr(place.owner, place.name)
        axes = [i for i, n in enumerate(t.shape) if int(n) == session.max_context]
        if len(axes) != 1:
            raise ValueError(f"{place.shown}: no single axis of {session.max_context} positions in {t.shape}")
        return regions.Region(kfd, tuple(int(n) for n in t.shape), t.dtype, axes[0])

    return make


class Zeroing:
    """Zeroes positions [at, at + unit) of each of a session's regions: `tinyllm.sessions.regions.Zeroing` (one
    TinyJit for all of them, `at` bound to a variable), but each store reads a zero row broadcast along the
    positions, realized once per shape, as Flash-Next's sessions do (`tinyllm.sessions.flash.Zeroing`). A zeros
    tensor of the unit's size is made real by tinygrad (a kernel writes the zeros, a second copies them into the
    region): the captured program keeps one per region as scratch, 396 MiB a session on Qwen4, which the pool does
    not count. With 16 sessions on `UD-Q8_K_XL` that took the machine below the 8 GiB floor (docs/07 20). Here a
    store is one kernel, and a session's rows take a few KiB."""

    def __init__(self, regions: list[Any], unit: int) -> None:
        from tinygrad import Tensor, TinyJit
        from tinygrad.uop.ops import UOp

        length = regions[0].length
        if any(r.length != length for r in regions) or length % unit:
            raise ValueError(f"regions of {[r.length for r in regions]} positions cannot be zeroed {unit} at a time")
        self.unit = unit
        self.variable = UOp.variable("zeroing_at", 0, length - unit)
        rows: dict[tuple[Any, ...], Tensor] = {}
        sources = []
        for r in regions:
            t = r.tensor
            shape = tuple(1 if i == r.axis else int(n) for i, n in enumerate(t.shape))
            key = (shape, t.dtype, t.device)
            if key not in rows:
                rows[key] = Tensor.zeros(*shape, dtype=t.dtype, device=t.device).contiguous().realize()
            sources.append(rows[key])
        self.rows = list(rows.values())

        def run(at: Any) -> None:
            stores = [_store_rows(r.tensor, r.axis, at, unit, row) for r, row in zip(regions, sources, strict=True)]
            stores[0].realize(*stores[1:])

        self.jit = TinyJit(run)

    def __call__(self, at: int) -> None:
        """Zero [at, at + unit) of every region; those positions must be backed in all of them."""
        self.jit(self.variable.bind(at))


def _store_rows(t: Any, axis: int, bound: Any, unit: int, row: Any) -> Any:
    """A tensor that, realized, writes `row` (`t`'s shape with 1 along `axis`) to positions [bound, bound + unit) of
    `t` along `axis` (a bound variable)."""
    from tinygrad import Tensor

    view = t.shrink(tuple((bound, bound + unit) if i == axis else None for i in range(t.ndim)))
    source = row.expand(*(unit if i == axis else int(n) for i, n in enumerate(t.shape)))
    return Tensor(t.uop.after(view.uop.store(source.uop)))


def build(runner: Qwen4Runner, count: int) -> tuple[sessions.Contexts, list[SessionRunner]]:
    """`count` sessions over a warmed-up runner's session object, and a runner for each; the first session is the
    one the runner held (its tensors, its checkpoint slots). The caches of every session are regions (`DEMAND`),
    and the pool backs them within the memory left: what is available now, less the 8 GiB floor, the checkpoint
    slots the sessions have yet to make and the n-gram layer's host slots. Each session backs its first STEP
    positions and captures its zeroing program (`Zeroing`), so that a later backing replays it."""
    import time

    session = runner.session
    t = time.perf_counter()
    found, problems = places(session)
    checked = time.perf_counter() - t
    if problems:
        raise ValueError("the sessions cannot share this model's programs:\n  " + "\n  ".join(problems))
    host = tuple(n for n in HOST if hasattr(session, n))
    from tinygrad import Device

    from tinyllm.sessions import regions
    from tinyllm.tg import default_device, synchronize

    device = default_device()
    allocator = Device[device].allocator
    runner.forget()  # nothing the warm-up wrote is kept: the first session's caches become empty regions
    contexts = sessions.Contexts(
        session,
        session.programs.jits,
        found,
        host,
        fresh(session),
        before(session),
        count,
        allocator.free_cache,
        region(session, regions.Kfd(device)),
    )
    contexts.seconds["check"] = checked
    synchronize()
    import gc

    gc.collect()  # the first session's own tensors there, in any cycle, before the memory left is read
    allocator.free_cache()
    slots = session.checkpoints * session.checkpoint_bytes
    pending = sum(slots for i in range(count) if not contexts.host(i, "_slots"))
    # the n-gram layer's host slots, one a position up to the native context, shared: their pages are committed as
    # positions are reached (1.13 GiB at 1,048,576), so they are counted as taken now
    ple = session._ple
    view = getattr(ple.table, "_view", None) if ple is not None else None
    rows = int(view.nbytes) if view is not None else 0
    budget = available() - FLOOR - pending - rows
    pool = contexts.pool = sessions.Pool(contexts.regions, STEP, budget, available, FLOOR, synchronize, Zeroing)
    for i in range(count):
        if not pool.grow(i, STEP):
            if i == 0:
                raise MemoryError(f"no room for {STEP} positions: {budget >> 20} MiB above the floor")
            break  # the others capture theirs when they first back positions
        zero = pool.zeros[i]
        assert zero is not None
        zero(0)  # its second call: the program is captured
    synchronize()
    return contexts, [SessionRunner(runner, contexts, i) for i in range(count)]
