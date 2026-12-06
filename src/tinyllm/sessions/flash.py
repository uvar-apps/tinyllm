"""Qwen3.8-Flash-Next's sessions (`tinyllm.sessions`): what a session holds of its own, and a runner per session.

Flash-Next runs on `tinyllm.runner.upstream.UpstreamRunner` over a `tinyllm.tg.upstream.UpstreamSession`, with its
MTP block from a file of its own. This module is a copy of `tinyllm.sessions.qwen4` for that runner; nothing here
is shared with Qwen4's, so a change for one model never moves the other. `tools/flash_sessions_inventory.py` lists
what the programs hold (docs/07 section 15).

On the device, a session's own are the attention caches and the indexer's keys (the model's 12 attention blocks'
and the MTP block's), the DeltaNet blocks' recurrent and convolution state, the n-gram layer's convolution state,
and what the MTP block reads of the last verify (`_vh`): 113 tensors, 7.8 GiB at the native 262,144 positions. Its
checkpoint slots are its own too, made with the sessions (`_make_slots`). What else the programs hold is shared, and
`check` refuses a start where anything is neither a session's nor known to be shared:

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

The attention caches and the indexer's keys (`DEMAND`, 29.25 KiB a position) are regions backed as a session's
positions grow (`tinyllm.sessions.regions`); the first session's are made regions too. What they hold past a call's
rows is read by these kernels only: the cache stores write the call's rows (a padded call's padding rows too);
`qsa_block_keys` reads the indexer's keys to the end of the last block the call fills; the attention reads keys and
values at positions up to its row's, or at 0. `places` reads every program's kernels and refuses a start where any
other kernel reads these caches, or a copy takes them (`READERS`). A session is backed to its position, plus the
call, plus two calls more (`SessionRunner.reach`) before every call, and a call that would reach further is refused
(`SessionRunner._guard`).

With `dynamic` YaRN each session has a factor of its own, the rotary tables following the session held
(`tinyllm.sessions.flash_yarn`).

With a DFlash2 drafter (`--draft-model`) instead of the MTP block, a session's own are the drafter's cache too, a
tensor per layer in a list (`_Item` makes each a place). It holds position p at index p plus the drafter's window
and block, so its positions axis is not the native context's, and its ranges do not end on the 2 MiB a region's
must: it is held whole, 5.04 GiB a session at 262,144 positions (5 layers of 8 KV heads of 128). There is no `_vh`,
`_g_more`, `_mtp_tokens` or `_text` then (`host_names`).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from tinyllm import sessions
from tinyllm.runner.checkpoints import Checkpoints, Ownership
from tinyllm.runner.upstream import UpstreamRunner
from tinyllm.sessions.flash_yarn import SessionRotation

# the attributes of a session's own tensors, wherever they are in the model
OWN = ("cache_kv", "cache_kg", "cache_blk", "recurrent_state", "conv_state", "_vh")
# those backed on demand along their axis of the native context's length: the cache's keys and values, the
# indexer's raw keys (its block keys, `cache_blk`, have positions on their last axis, ranges of 256 KiB: held whole)
DEMAND = ("cache_kv", "cache_kg")
# the kernels that read them (`places` checks every program): the attention's and the block keys'; a kernel that
# writes them is a cache store, which writes the call's rows
READERS = ("qsa_attention", "qsa_attention_group", "qsa_block_keys")
STEP = 16384  # positions backed at a time: 468 MiB on Flash-Next
FLOOR = 8 << 30  # the machine's memory left free, as the start guard leaves it
# the places of the buffers the programs share, with block numbers folded (`_fold`)
SHARED = re.compile(
    r"(weight|bias|_tinyllm_\w+|\.scale|\.packed|freqs_cis|_rope|\.ssm_a|\.table\b|\.rows|_draft_ids|_draft_head"
    r"|\.output|embd|_conv_base$"  # read only (`_conv_base`: the drafter's convolutions)
    r"|\.(base|keep\[N\]|conv_window|replay_core|mid_state|mid_conv)$|^session\._g_more$)"  # scratch
)
# programs the warm-up leaves uncaptured because they never run (`unused`): with an n-gram embedding a cycle is two
# programs; without padded prefill calls (they need the MTP block) nothing copies the state they keep
UNUSED = ("cycle", "state out of a call")
# programs whose result the session never reads (a program must return a tensor: these return one they write, the
# first session's in each copy)
IGNORED = re.compile(r"^(restore \d+|state in|state out|state out of a call)$")
# the session object's attributes that are a session's own on the host (`host_names`: those this session has)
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
# of those, the ones a session has with speculative decoding only (`UpstreamSession._init_speculative`)
SPECULATIVE = (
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


class _Item:
    """An item of a list as the attribute `item`, so that a tensor held in a list is a `sessions.Place` (owner and
    attribute name): the DFlash2 drafter's cache is a list of a tensor per layer."""

    def __init__(self, items: list[Any], index: int) -> None:
        object.__setattr__(self, "_items", items)
        object.__setattr__(self, "_index", index)

    def __getattr__(self, name: str) -> Any:
        if name != "item":
            raise AttributeError(name)
        return self._items[self._index]

    def __setattr__(self, name: str, value: Any) -> None:
        if name != "item":
            raise AttributeError(name)
        self._items[self._index] = value


def host_names(session: Any) -> tuple[str, ...]:
    """The attributes of `HOST` this session object has: those of speculative decoding with it, the text of copied
    blocks with them, the MTP block's tokens with the MTP block."""
    speculative = bool(session.speculative)
    has = {
        "_text": speculative and bool(getattr(session, "copy", 0)),
        "_mtp_tokens": speculative and getattr(session, "dflash", None) is None,
    }
    names = tuple(n for n in HOST if has.get(n, n not in SPECULATIVE or speculative))
    # `dynamic` YaRN: each session its own factor (`tinyllm.sessions.flash_yarn.SessionRotation`)
    return (*names, "_rotation") if getattr(session, "_rotation", None) is not None else names


def unused(session: Any, name: str) -> bool:
    """Whether program `name` never runs on this session object (`UNUSED`)."""
    if name == "cycle":
        return session._ple is not None
    if name == "state out of a call":
        return not session.pads
    return False


def unsupported(session: Any) -> list[str]:
    """What the sessions cannot take yet on this session object."""
    found = []
    rotation = getattr(session, "_rotation", None)
    if rotation is not None and not isinstance(rotation, SessionRotation):
        found.append("dynamic YaRN with the session object's one factor (tinyllm.tg.yarn.Rotation)")
    return found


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
    cache: list[Any] = getattr(getattr(session, "dflash", None), "cache", None) or []
    for i, tensor in enumerate(cache):  # the drafter's, held whole (module docstring)
        found.append(sessions.Place(_Item(cache, i), "item", f"session.dflash.cache[{i}]", sessions.buffers(tensor)))
    found.sort(key=lambda p: p.shown)
    own = {u for p in found for u in p.buffers}
    problems: list[str] = unsupported(session)
    jits = {name: p.captured for name, p in session.programs.jits.items() if p.captured is not None}
    # a program captured later would hold the buffers of the session that ran it, for every session
    for name, p in session.programs.jits.items():
        if p.captured is None and not unused(session, name):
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
    for name in host_names(session):
        if not hasattr(session, name):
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
        if name == "_rotation":  # factor 1, the tables shared (`tinyllm.sessions.flash_yarn`)
            return first.fresh()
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


class SessionRunner(UpstreamRunner):
    """`UpstreamRunner` over one session of a shared session object: its own sequence, checkpoints and record of the
    caches, with the session object made to hold this session before each call (`Contexts.activate`)."""

    def __init__(self, base: UpstreamRunner, contexts: sessions.Contexts, index: int) -> None:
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
        rotation = self.session._rotation
        if isinstance(rotation, SessionRotation):  # the rotary tables at this session's factor (`flash_yarn`)
            rotation.tables.follow(rotation.factor)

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
    positions, realized once per shape, instead of a zeros tensor of the unit's size. tinygrad makes such a tensor
    real (a kernel writes the zeros, a second copies them into the region): the captured program keeps one per region
    as scratch, and its first call leaves as much in the cache of freed buffers, 0.46 GiB each on Flash-Next, which
    the pool does not count. Here a store is one kernel, and a session's rows take a few KiB."""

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


def _make_slots(session: Any, contexts: sessions.Contexts, count: int) -> None:
    """Every session's checkpoint slots, made now in one call. Made on first use (`UpstreamSession._slot`), each of
    their 584 tensors is realized on its own: 7 s of a session's first request on Flash-Next. The first session's
    are made by the warm-up."""
    if not session.checkpoints:
        return
    from tinygrad import Tensor

    states = session._state_tensors()
    made: list[Any] = []
    for i in range(count):
        if contexts.host(i, "_slots"):
            continue
        slots = [
            [Tensor.zeros(*t.shape, dtype=t.dtype, device=t.device).contiguous() for t in states]
            for _ in range(session.checkpoints)
        ]
        made += [t for slot in slots for t in slot]
        if i == contexts.active:
            session._slots = slots
        else:
            contexts.contexts[i].host["_slots"] = slots
    if made:
        Tensor.realize(*made)


def build(runner: UpstreamRunner, count: int) -> tuple[sessions.Contexts, list[SessionRunner]]:
    """`count` sessions over a warmed-up runner's session object, and a runner for each; the first session is the
    one the runner held (its tensors, its checkpoint slots). The caches of every session are regions (`DEMAND`),
    and the pool backs them within the memory left: what is available now (every session's checkpoint slots made,
    `_make_slots`), less the 8 GiB floor and the n-gram layer's host slots. Each session backs its first STEP
    positions and captures its zeroing program (`Zeroing`), so that a later backing replays
    it."""
    import time

    session = runner.session
    if session._rotation is not None:  # `dynamic` YaRN: a factor per session, the tables shared
        session._rotation = SessionRotation.first(session._rotation, session._attention_blocks)
    t = time.perf_counter()
    found, problems = places(session)
    checked = time.perf_counter() - t
    if problems:
        raise ValueError("the sessions cannot share this model's programs:\n  " + "\n  ".join(problems))
    host = host_names(session)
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
    if isinstance(session._rotation, SessionRotation):
        session._rotation.tables.contexts = contexts
    _make_slots(session, contexts, count)
    synchronize()
    import gc

    gc.collect()  # the first session's own tensors there, in any cycle, before the memory left is read
    allocator.free_cache()
    slots = session.checkpoints * session.checkpoint_bytes
    pending = sum(slots for i in range(count) if not contexts.host(i, "_slots"))  # none since `_make_slots`
    # the n-gram layer's host slots, one a position up to the native context, shared: their pages are committed as
    # positions are reached, so they are counted as taken now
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
