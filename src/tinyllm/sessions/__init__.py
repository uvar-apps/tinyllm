"""Sessions taking turns on one model (docs/07, step C1): each holds its own state, on the device and on the host,
and the engine runs one session's call at a time.

A session's programs are copies of the model's (tinygrad's `CapturedJit`), linked to that session's buffers. The
compiled calls are the same; only the buffers that hold a session's state (the caches, the recurrent state, ...)
are swapped for the session's own, and the copy is linked again (`relink`). Every other buffer is shared: the
weights, the host inputs written before each call, and the scratch a call leaves nothing in. A program's arena
(the intermediates tinygrad plans and binds at link, `jit_lower`) is shared by all its copies (`scratch`): one
call runs at a time, and the GPU runs them in order.

Switching sessions (`Contexts.activate`) puts the session's host state on the session object, points the blocks'
attributes at its tensors (for what runs outside a program) and hands each program its copy (`Program.captured`).
A call then costs what it costs with one session.

The tensors sized by the native context (the attention caches) can be regions instead (`tinyllm.sessions.regions`):
address space reserved for all of it, memory backed for the positions a session reaches. The first session's are
made regions too, and its own tensors freed. `Pool` backs each session's positions within the memory the machine
has; the engine asks it before every call (docs/07, 14.5).

The model's own code is unchanged: this package only reads it, and copies programs it has captured. Which buffers
and attributes are a session's is the model's to say (`tinyllm.sessions.qwen4`).
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # tinygrad is imported once the device is chosen (`tinyllm.device.configure`)
    from tinygrad import Tensor


def buffers(tensor: Tensor) -> list[Any]:
    """The BUFFER nodes a tensor is made of (one for a realized contiguous tensor)."""
    from tinygrad.uop.ops import Ops

    return [u for u in tensor.uop.toposort() if u.op is Ops.BUFFER and u.arg.buffer is not None]


def scratch(captured: Any) -> dict[Any, Any]:
    """A buffer for each allocation tinygrad binds when it links a compiled program (an unnamed global ALLOC:
    the planned intermediates, `bufferize_buf`), made as the link makes it. Linked with these, every copy of the
    program uses the same arena instead of one of its own."""
    from tinygrad.dtype import AddrSpace
    from tinygrad.uop.ops import Ops, UOp

    allocs = [
        u
        for u in captured._linear.toposort()
        if u.op is Ops.ALLOC and u.arg.name is None and u.arg.addrspace is AddrSpace.GLOBAL
    ]
    return {u: UOp.new_buffer(u.device, u.max_numel(), u.dtype) for u in allocs}


def relink(captured: Any, swap: Mapping[Any, Any]) -> Any:
    """A copy of a captured program with the nodes of `swap` replaced (buffers, the arena's allocations), linked as
    its first call would link it for inputs that are none of its own buffers (`CapturedJit.__call__`)."""
    from tinygrad.engine import realize as tg_realize
    from tinygrad.engine.jit import CapturedJit

    if set(captured._linears) - {()}:
        raise ValueError("a program linked for aliased inputs: its staging copies are not made again")
    linear = captured._linear.substitute(dict(swap), walk=True)
    copy = CapturedJit(captured.ret, linear, captured.expected_names, captured.expected_input_info, captured.var_vals)
    copy._linears[()] = (tg_realize.link_linear(linear), {})
    return copy


@dataclass
class Context:
    """One session's own state: its tensors (in the order of `Contexts.places`), its host attributes, and its copy of
    each program."""

    tensors: list[Tensor]
    host: dict[str, Any]
    captured: dict[str, Any] = field(default_factory=dict)


@dataclass
class Place:
    """Where a session's tensor is held: `owner.name`, and the buffers of the first session's tensor there."""

    owner: Any
    name: str
    shown: str
    buffers: list[Any]


class Contexts:
    """The sessions of one model's session object, and which of them it holds now (`active`).

    `places`: the attributes that hold a session's tensors. `host`: the session object's attributes that are a
    session's own on the host, and `fresh(name, value)` their value for a new session, from the first session's at
    the start. `before`: what to finish before the session object leaves a session (a rollback it deferred, rows
    written ahead), on the session it holds. `programs`: the session's captured programs, by name. `free`: returns
    the device memory freed buffers leave in tinygrad's cache (it keeps them until an allocation fails), called as
    each program's first arena is freed, so that the first session's programs never hold two arenas at once."""

    def __init__(
        self,
        session: Any,
        programs: Mapping[str, Any],
        places: Sequence[Place],
        host: Sequence[str],
        fresh: Callable[[str, Any], Any],
        before: Callable[[], None],
        count: int,
        free: Callable[[], None] = lambda: None,
        region: Callable[[Place], Any] | None = None,
    ) -> None:
        if count < 1:
            raise ValueError(f"at least one session, not {count}")
        self.session, self.places, self.host_names, self.before = session, list(places), tuple(host), before
        self.programs = {name: p for name, p in programs.items() if p.captured is not None}
        self.active = 0
        self.seconds: dict[str, float] = {}  # time spent making the copies, by stage
        self.region = region  # a place's region (`tinyllm.sessions.regions.Region`), or None: a tensor of its own
        self.regions: list[list[Any]] = []  # each session's regions
        self.pool: Pool | None = None  # set by the model's `build` once every session is made
        first = Context(
            [getattr(p.owner, p.name) for p in self.places], {n: getattr(session, n) for n in self.host_names}
        )
        self.contexts = [first]
        # the first session's tensors sized by the context become regions: its programs are linked to those
        t = time.perf_counter()
        made, swap = self._regions()
        for k, r in made.items():
            first.tensors[k] = r.tensor
        self.regions.append(list(made.values()))
        self.seconds["regions"] = time.perf_counter() - t
        # the arena of each program, shared by its copies; the first session's programs are linked to it too
        t = time.perf_counter()
        self._scratch = {name: scratch(p.captured) for name, p in self.programs.items()}
        self.seconds["scratch"] = time.perf_counter() - t
        t = time.perf_counter()
        self.arena_bytes = sum(int(u.arg.buffer.nbytes) for m in self._scratch.values() for u in m.values())
        for name, program in self.programs.items():
            first.captured[name] = relink(program.captured, {**self._scratch[name], **swap})
            program.captured = first.captured[name]  # the first link's arena is freed with it
            free()
        for k in made:  # the places hold the regions now: the first session's own tensors there are freed
            place = self.places[k]
            setattr(place.owner, place.name, first.tensors[k])
            place.buffers = buffers(first.tensors[k])
        del swap
        free()
        self.seconds["relink the first"] = time.perf_counter() - t
        for _ in range(count - 1):
            self.add(fresh)

    def _regions(self) -> tuple[dict[int, Any], dict[Any, Any]]:
        """A region for each place the model backs on demand (by index in `places`), and the swap from the first
        session's buffers there to the regions'."""
        made: dict[int, Any] = {}
        swap: dict[Any, Any] = {}
        if self.region is None:
            return made, swap
        for k, place in enumerate(self.places):
            r = self.region(place)
            if r is None:
                continue
            mine = buffers(r.tensor)
            if (
                len(mine) != 1
                or len(place.buffers) != 1
                or mine[0].arg.buffer.nbytes != place.buffers[0].arg.buffer.nbytes
            ):
                raise ValueError(f"{place.shown}: its region's buffer differs from the session's")
            made[k], swap[place.buffers[0]] = r, mine[0]
        return made, swap

    def add(self, fresh: Callable[[str, Any], Any]) -> int:
        """A new session, with zeroed tensors, host state from `fresh`, and its own copies of the programs."""
        from tinygrad import Tensor

        t = time.perf_counter()
        made, _ = self._regions()
        tensors = [
            made[k].tensor if k in made else Tensor.zeros(*t0.shape, dtype=t0.dtype, device=t0.device).contiguous()
            for k, t0 in enumerate(self.contexts[0].tensors)
        ]
        own = [t for k, t in enumerate(tensors) if k not in made]
        if own:  # in one call; a region is never touched whole
            own[0].realize(*own[1:])
        self.seconds["tensors"] = self.seconds.get("tensors", 0.0) + time.perf_counter() - t
        swap: dict[Any, Any] = {}
        for place, tensor in zip(self.places, tensors, strict=True):
            mine = buffers(tensor)
            if len(mine) != len(place.buffers) or any(
                a.arg.buffer.nbytes != b.arg.buffer.nbytes for a, b in zip(mine, place.buffers, strict=True)
            ):
                raise ValueError(f"{place.shown}: the new tensor's buffers differ from the first session's")
            swap.update(zip(place.buffers, mine, strict=True))
        context = Context(tensors, {name: fresh(name, self.host(0, name)) for name in self.host_names})
        t = time.perf_counter()
        for name in self.programs:
            # from the first session's copy, whose arena is bound already: only the session's buffers change
            first = self.contexts[0].captured[name]
            context.captured[name] = relink(first, {u: swap[u] for u in first._jit_bufs if u in swap})
        self.seconds["relink"] = self.seconds.get("relink", 0.0) + time.perf_counter() - t
        self.contexts.append(context)
        self.regions.append(list(made.values()))
        if self.pool is not None:
            self.pool.add(self.regions[-1])
        return len(self.contexts) - 1

    def activate(self, index: int) -> None:
        """Make the session object hold session `index`."""
        if index == self.active:
            return
        session = self.session
        self.before()
        old, new = self.contexts[self.active], self.contexts[index]
        for name in self.host_names:
            old.host[name] = getattr(session, name)
        for name in self.host_names:
            setattr(session, name, new.host[name])
        for place, tensor in zip(self.places, new.tensors, strict=True):
            setattr(place.owner, place.name, tensor)
        for name, program in self.programs.items():
            program.captured = new.captured[name]
        self.active = index

    def host(self, index: int, name: str) -> Any:
        """Session `index`'s host attribute `name`, wherever it is held now."""
        return getattr(self.session, name) if index == self.active else self.contexts[index].host[name]

    def bytes(self, index: int, regions: bool = False) -> int:
        """What session `index`'s own tensors take: those of its own (`regions` False), or its regions' reserved
        address space (True)."""
        held = {id(r.tensor) for r in self.regions[index]} if index < len(self.regions) else set()
        tensors = [t for t in self.contexts[index].tensors if (id(t) in held) == regions]
        return sum(int(b.arg.buffer.nbytes) for t in tensors for b in buffers(t))


def held(captured_programs: Iterable[tuple[str, Any]]) -> dict[Any, set[str]]:
    """Each buffer the programs hold, and which programs hold it."""
    out: dict[Any, set[str]] = {}
    for name, captured in captured_programs:
        for u in captured._jit_bufs:
            if u.arg.buffer is not None:
                out.setdefault(u, set()).add(name)
    return out


def kernels(
    captured_programs: Iterable[tuple[str, Any]], watched: Mapping[Any, str]
) -> dict[tuple[str, str, str], int]:
    """The kernels of compiled programs that take one of the `watched` buffers (a buffer node, by the name shown for
    it): how many of each (program, kernel, "writes NAME" or "reads NAME").

    A captured program is encoded already (tinygrad's `hcq_compile`): its calls are command buffers, and a kernel's
    arguments are a slice of its batch's `kernargs` buffer, which the kernel's dispatch points at (a view of that
    buffer; the dispatches are in the order of the batch's kernels, and kernels with the same arguments share a
    slice). Its buffers' addresses are 8-byte words from the slice's start, in the order of its buffer arguments,
    where its outputs (`outs`) are known. Any other word that reaches a watched buffer (a copy's address, an address
    with an offset) shows as ("addressed in NAME" or "reached by a OP word in NAME", where). Raises ValueError for a
    program that does not read this way, or that holds a watched buffer no word reaches."""
    import re

    from tinygrad.uop.ops import Ops

    ansi = re.compile(r"\x1b\[[0-9;]*m")

    def view(v: Any) -> tuple[Any, int, int | None]:
        """A view's base node, start in bytes and size (None: to the end)."""
        start, size = 0, None
        while True:
            if v.op in (Ops.BITCAST, Ops.AFTER):
                v = v.src[0]
            elif v.op is Ops.SHRINK:
                if len(v.src) != 3 or any(x.op is not Ops.CONST for x in v.src[1:]):
                    raise ValueError(f"a view not read: {v.src[1:]}")
                start, size = start + int(v.src[1].arg), int(v.src[2].arg) if size is None else size
                v = v.src[0]
            else:
                return v, start, size

    def label(b: Any) -> str:
        return str(getattr(b.arg, "name", None) or b.op)

    out: dict[tuple[str, str, str], int] = {}
    for name, captured in captured_programs:
        nodes = captured._linear.toposort()
        words: dict[Any, dict[int, Any]] = {}  # buffer -> byte -> word
        pointers: dict[Any, list[tuple[str, int, int, int]]] = {}  # kernargs -> (where, byte, start, size) each
        for st in nodes:
            if st.op is not Ops.STORE or st.src[0].op is not Ops.INDEX or st.src[1].op is not Ops.STACK:
                continue
            offs = st.src[0].src[1]
            if offs.op is not Ops.STACK:
                continue
            target, phase, _ = view(st.src[0].src[0])
            size = st.src[0].src[0].dtype.itemsize
            for o, w in zip(offs.src, st.src[1].src, strict=True):
                if o.op is not Ops.CONST:
                    raise ValueError(f"{name}: a word at a computed offset in {label(target)}")
                words.setdefault(target, {})[phase + int(o.arg) * size] = w
                if w.op is Ops.GETADDR:
                    b, at, n = view(w.src[0])
                    if b.op is Ops.ALLOC and label(b).startswith("kernargs"):
                        if n is None:
                            raise ValueError(f"{name}: a pointer to {label(b)} without a size")
                        pointers.setdefault(b, []).append((label(target), phase + int(o.arg) * size, at, n))
        seen: set[tuple[Any, int]] = set()
        calls = [u for u in nodes if u.op is Ops.CALL and u.arg.hcq is not None]
        for call in calls:
            progs = [(ansi.sub("", k[1]), set(k[6][0]), set(k[6][1])) for k in call.arg.hcq.kernels if k[4] is not None]
            mine = [u for u in call.src if u.op is Ops.ALLOC and label(u).startswith("kernargs")]
            if len(mine) > 1 or (not mine and progs) or any(ka not in pointers for ka in mine):
                raise ValueError(f"{name}: {len(mine)} kernel argument buffers for {len(progs)} kernels")
            for ka in mine:
                # one pointer a dispatch, in the order of the commands (kernels with the same arguments share a slice)
                pointed = sorted(pointers.pop(ka))
                dispatched = [(at, n) for _, _, at, n in pointed]
                if len(dispatched) != len(progs) or len({where for where, *_ in pointed}) > 1:
                    raise ValueError(f"{name}: {len(dispatched)} dispatches for {len(progs)} kernels, or two queues")
                spans = sorted(set(dispatched))
                if any(a + n > b for (a, n), (b, _) in itertools.pairwise(spans)):
                    raise ValueError(f"{name}: kernel argument slices overlap")
                for (at, n), (kernel, outs, ins) in zip(dispatched, progs, strict=True):
                    for byte in range(at, at + n, 8):
                        w = words.get(ka, {}).get(byte)
                        if w is None or w.op is not Ops.GETADDR:
                            continue
                        b = view(w.src[0])[0]
                        if b not in watched:
                            continue
                        i = (byte - at) // 8
                        if i not in outs | ins:
                            raise ValueError(f"{name}: {kernel}'s argument {i} is neither an output nor an input")
                        key = (name, kernel, f"{'writes' if i in outs else 'reads'} {watched[b]}")
                        out[key] = out.get(key, 0) + 1
                        seen.add((ka, byte))
        if pointers:
            raise ValueError(f"{name}: kernel argument buffers of no call: {[label(u) for u in pointers]}")
        # every other word that reaches a watched buffer (a copy's address, an address with an offset added, ...),
        # and every watched buffer the program holds is in some word: what the reading above does not account for
        # shows, so that the caller refuses it
        found: set[Any] = set()
        for target, at_words in words.items():
            for byte, w in at_words.items():
                reached = [u for u in w.toposort() if u in watched]
                found.update(reached)
                if reached and (target, byte) not in seen:
                    how = "addressed" if w.op is Ops.GETADDR else f"reached by a {w.op.name} word"
                    key = (name, f"{how} in {label(target)}", watched[reached[0]])
                    out[key] = out.get(key, 0) + 1
        if missing := {u for u in captured._jit_bufs if u in watched} - found:
            raise ValueError(f"{name}: holds {len(missing)} watched buffers that no argument word reaches")
    return out


class Pool:
    """The positions each session's regions have backed, within the memory the machine has (docs/07, 14.5).

    `regions[i]`: session i's regions (`tinyllm.sessions.regions.Region`: `back`, `truncate`, `release`, `backed`,
    `grain`, `length`, `bytes_per_position`), backed together in `step` positions at a time, and zeroed by what
    `zeroing(regions, step)` makes for the session (`tinyllm.sessions.regions.Zeroing`; None: not zeroed).
    `budget`: the bytes every session's backed positions may take. Before each backing, `available()` (the
    machine's free memory) must stay above `floor` after it: other programs share the machine. `sync` waits for the
    GPU before memory is released.

    The pool only backs and releases; which session gives positions up is the engine's to decide."""

    def __init__(
        self,
        regions: Sequence[Sequence[Any]],
        step: int,
        budget: int,
        available: Callable[[], int] | None = None,
        floor: int = 0,
        sync: Callable[[], None] = lambda: None,
        zeroing: Callable[[list[Any], int], Callable[[int], None]] | None = None,
    ) -> None:
        if not regions or not regions[0]:
            raise ValueError("a pool needs sessions with regions")
        self.length, self.step, self.zeroing = int(regions[0][0].length), step, zeroing
        self.regions: list[list[Any]] = []
        self.zeros: list[Callable[[int], None] | None] = []  # each session's zeroing
        for rs in regions:
            self.add(rs)
        self.budget, self.available, self.floor, self.sync = budget, available, floor, sync
        self.per_position = sum(int(r.bytes_per_position) for r in self.regions[0])
        self.seconds = 0.0  # spent backing

    def add(self, regions: Sequence[Any]) -> None:
        """A session made after the pool, with its regions."""
        for r in regions:
            if r.length != self.length or self.step % r.grain or self.length % self.step:
                raise ValueError(f"step {self.step} does not fit a region of {r.length} positions (grain {r.grain})")
        self.regions.append(list(regions))
        self.zeros.append(self.zeroing(self.regions[-1], self.step) if self.zeroing is not None else None)

    def backed(self, index: int) -> int:
        """Positions session `index` has backed in every region."""
        return min(int(r.backed) for r in self.regions[index])

    def held(self, index: int) -> int:
        """Bytes session `index` has backed."""
        return sum(int(r.backed) * int(r.bytes_per_position) for r in self.regions[index])

    def used(self) -> int:
        return sum(self.held(i) for i in range(len(self.regions)))

    def target(self, end: int) -> int:
        """The positions backed for a call that reaches `end`: whole steps, at most the regions' length."""
        return min(-(-end // self.step) * self.step, self.length)

    def needs(self, index: int, end: int) -> int:
        """Bytes session `index` still needs backed to reach `end`."""
        n = self.target(end)
        return sum(max(0, n - int(r.backed)) * int(r.bytes_per_position) for r in self.regions[index])

    def grow(self, index: int, end: int) -> bool:
        """Back session `index` to reach `end`; False (nothing more backed than fits) when the budget, the
        machine's memory or KFD has no room for it."""
        need = self.needs(index, end)
        if need == 0:
            return True
        if self.used() + need > self.budget:
            return False
        if self.available is not None and self.available() - need < self.floor:
            return False
        n, regions = self.target(end), self.regions[index]
        start = [int(r.backed) for r in regions]
        t = time.perf_counter()
        try:
            try:
                for r in regions:
                    r.back(n)
            except MemoryError:  # the session as it was: what this backed is freed (nothing ran on it)
                for r, b in zip(regions, start, strict=True):
                    r.truncate(b)
                return False
            if (zero := self.zeros[index]) is not None:
                for at in range(min(start), n, self.step):
                    zero(at)
        finally:
            self.seconds += time.perf_counter() - t
        return True

    def release(self, index: int) -> None:
        """Free every position session `index` has backed; its caches hold nothing after this."""
        self.sync()
        for r in self.regions[index]:
            r.release()
