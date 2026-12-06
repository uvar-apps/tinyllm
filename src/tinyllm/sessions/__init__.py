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

The model's own code is unchanged: this package only reads it, and copies programs it has captured. Which buffers
and attributes are a session's is the model's to say (`tinyllm.sessions.qwen4`).
"""

from __future__ import annotations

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
    ) -> None:
        if count < 1:
            raise ValueError(f"at least one session, not {count}")
        self.session, self.places, self.host_names, self.before = session, list(places), tuple(host), before
        self.programs = {name: p for name, p in programs.items() if p.captured is not None}
        self.active = 0
        self.seconds: dict[str, float] = {}  # time spent making the copies, by stage
        first = Context(
            [getattr(p.owner, p.name) for p in self.places], {n: getattr(session, n) for n in self.host_names}
        )
        self.contexts = [first]
        # the arena of each program, shared by its copies; the first session's programs are linked to it too
        t = time.perf_counter()
        self._scratch = {name: scratch(p.captured) for name, p in self.programs.items()}
        self.seconds["scratch"] = time.perf_counter() - t
        t = time.perf_counter()
        self.arena_bytes = sum(int(u.arg.buffer.nbytes) for m in self._scratch.values() for u in m.values())
        for name, program in self.programs.items():
            first.captured[name] = relink(program.captured, self._scratch[name])
            program.captured = first.captured[name]  # the first link's arena is freed with it
            free()
        self.seconds["relink the first"] = time.perf_counter() - t
        for _ in range(count - 1):
            self.add(fresh)

    def add(self, fresh: Callable[[str, Any], Any]) -> int:
        """A new session, with zeroed tensors, host state from `fresh`, and its own copies of the programs."""
        from tinygrad import Tensor

        t = time.perf_counter()
        tensors = [
            Tensor.zeros(*t0.shape, dtype=t0.dtype, device=t0.device).contiguous() for t0 in self.contexts[0].tensors
        ]
        if tensors:  # in one call
            tensors[0].realize(*tensors[1:])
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

    def bytes(self, index: int) -> int:
        return sum(int(b.arg.buffer.nbytes) for t in self.contexts[index].tensors for b in buffers(t))


def held(captured_programs: Iterable[tuple[str, Any]]) -> dict[Any, set[str]]:
    """Each buffer the programs hold, and which programs hold it."""
    out: dict[Any, set[str]] = {}
    for name, captured in captured_programs:
        for u in captured._jit_bufs:
            if u.arg.buffer is not None:
                out.setdefault(u, set()).add(name)
    return out
