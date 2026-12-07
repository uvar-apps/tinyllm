"""`dynamic` YaRN on Qwen3.8-Flash-Next's sessions (`tinyllm.sessions.flash`): a factor per session.

With one conversation the session object has one factor (`tinyllm.tg.yarn.Rotation`): a short side request between
the turns of a conversation past the native 262,144 positions turns it back to 1, and the next turn to 2, each
change rotating every cached key again (docs/04, "One factor at a time"). With sessions:

- each session holds a rotation of its own (`SessionRotation`: the session object's `_rotation` is a host attribute
  of the sessions, `tinyllm.sessions.flash.host_names`), so a request on another session changes neither the
  factor nor the keys of a conversation;
- the rotary tables stay one set, which every session's programs read; they hold the factor of the session the
  session object holds (`Tables.follow`, after each switch), written from the copy kept for that factor: the
  native one is the model's own, bit for bit (as `Rotation` keeps it);
- a change rotates the session's keys again at the positions its regions have backed only (`tinyllm.sessions.Pool`):
  past them the address space is not backed and holds nothing. The sparse attention's block keys are held whole
  and rotated whole, as `Rotation` does.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from tinyllm.tg import yarn as tl_yarn

log = logging.getLogger(__name__)


class Tables:
    """The session object's rotary tables (one buffer per table, read by every session's programs) and the factor
    they hold now; a copy of them per factor a session has taken."""

    def __init__(self, blocks: Callable[[], list[Any]]) -> None:
        self.blocks = blocks  # the blocks with an attention cache (`UpstreamSession._attention_blocks`)
        self.factor = 1.0
        self.saved: dict[float, dict[int, Any]] = {}  # per factor, per table buffer: the table at that factor
        self.contexts: Any = None  # the sessions (`tinyllm.sessions.Contexts`), once made: which one is held
        self.writes = 0  # tables written by `follow`, and the seconds that took
        self.seconds = 0.0

    def tables(self) -> dict[int, Any]:
        """The tables, by their buffer."""
        out: dict[int, Any] = {}
        for b in self.blocks():
            t = getattr(b, "freqs_cis", None)
            if t is not None:
                out.setdefault(id(t.uop.base), t)
        return out

    def keep(self, factor: float, tables: dict[int, Any] | None = None) -> None:
        """Keep `tables` (by buffer; None: a copy of the tables as they are) as those of `factor`."""
        if factor in self.saved:
            return
        if tables is None:
            tables = {k: t.clone().realize() for k, t in self.tables().items()}
        self.saved[factor] = tables

    def follow(self, factor: float) -> None:
        """Make the tables hold `factor`'s, for the session now held."""
        if factor == self.factor:
            return
        start = time.perf_counter()
        saved = self.saved[factor]  # a session's factor was kept when the session took it
        for k, t in self.tables().items():
            t.assign(saved[k]).realize()
        self.factor = factor
        self.writes += 1
        self.seconds += time.perf_counter() - start


class SessionRotation(tl_yarn.Rotation):
    """A session's `dynamic` YaRN: `Rotation`'s factor, with the tables shared (`Tables`) and the keys rotated at the
    positions the session has backed."""

    def __init__(self, model: tl_yarn.Rotation, tables: Tables) -> None:
        super().__init__(model.scaling, model.context, model.rope_dim, model.theta, model.blocks)
        self.tables = tables

    @staticmethod
    def first(rotation: tl_yarn.Rotation, blocks: Callable[[], list[Any]]) -> SessionRotation:
        """The first session's, in place of the session object's own `rotation`, which must hold factor 1 (the
        model's own tables, which are kept as those of factor 1)."""
        if rotation.factor != 1.0:
            raise ValueError(f"dynamic YaRN at factor {rotation.factor:g} before the sessions are made")
        tables = Tables(blocks)
        tables.keep(1.0)
        return SessionRotation(rotation, tables)

    def fresh(self) -> SessionRotation:
        """A new session's: factor 1, the same tables."""
        return SessionRotation(self, self.tables)

    def _change(self, blocks: list[Any], factor: float) -> None:
        """`Rotation._change` for a session: the keys at its backed positions only, the tables from the copy kept for
        `factor` (made and kept the first time a session takes it)."""
        shared = self.tables
        if shared.factor != self.factor:
            raise RuntimeError(f"the tables hold factor {shared.factor:g}, the session {self.factor:g}")
        contexts = shared.contexts
        if contexts is None or contexts.pool is None:
            raise RuntimeError("a factor change before the sessions are made")
        n = int(contexts.pool.backed(contexts.active))
        start = time.perf_counter()
        current = shared.tables()
        made = factor not in shared.saved
        new: dict[int, Any] = shared.saved.get(factor) or {
            k: tl_yarn.table(self.rope_dim, int(t.shape[0]), self.theta, t.device, factor, self.scaling.native)
            .contiguous()
            .realize()
            for k, t in current.items()
        }
        rope, layers = self.rope_dim, 0
        for b in blocks:
            old, fresh = b.freqs_cis, new[id(b.freqs_cis.uop.base)]
            if hasattr(b, "cache_kv"):  # (k and v, batch, kv heads, positions, head dim): the backed positions
                keys = b.cache_kv[0, :, :, :n, :rope]
                keys.assign(tl_yarn.rerotated(keys.float(), old[:n], fresh[:n]).cast(keys.dtype)).realize()
                layers += 1
            blk = getattr(getattr(b, "indexer", None), "cache_blk", None)
            if blk is not None:  # (batch, key size, blocks): block i rotated at position i * kpool; held whole
                kpool, m = int(b.indexer.idx.kpool), int(blk.shape[2])
                part = blk[:, :rope, :]
                turned = tl_yarn.rerotated(part.transpose(1, 2), old[: m * kpool : kpool], fresh[: m * kpool : kpool])
                part.assign(turned.transpose(1, 2)).realize()
        for k, t in current.items():
            t.assign(new[k]).realize()
        if made:
            shared.keep(factor, new)
        shared.factor = factor
        seconds = time.perf_counter() - start
        log.info(
            "session %d: YaRN factor %g -> %g, the keys of %d attention layers at %d positions rotated again "
            "in %.0f ms",
            contexts.active,
            self.factor,
            factor,
            layers,
            n,
            1000 * seconds,
        )
        self.factor = factor
        self.changes += 1
        self.seconds += seconds
