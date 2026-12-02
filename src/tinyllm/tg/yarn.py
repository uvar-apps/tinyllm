"""YaRN: positions past the context a model was trained for (its file's `<arch>.context_length`, "native").

YaRN (Peng et al., 2023) stretches the rotary position encoding by a factor s. Rotary pairs that turn many times
over the native context keep their frequency, those that turn less than once are slowed down by s, and the ones
between blend linearly; beta_fast 32 and beta_slow 1 turns bound that ramp. cos and sin also grow by 0.1 ln s + 1.
tinygrad's `precompute_freqs_cis` computes that table from a `YaRNConfig` as Hugging Face's `rope_type: yarn` does,
and so do llama.cpp (`--rope-scaling yarn`) and Gufo (`--enable-yarn`). For Qwen3.8 (64 rotary dimensions, base
10,000,000, native 262,144) pairs 0-13 keep their frequency, 14-22 blend and 23-31 are divided by s.

Every rotation of a tinygrad model goes through that one table: attention's queries and keys, the sparse
attention's indexer (tinyllm.tg.kernels.qsa) and the MTP block, which is built from the model's config.

The GGUF files of Qwen3.8 carry no `rope.scaling` keys, and tinygrad's `Transformer.from_gguf` caps the context at
the file's. `loading` amends the keys as the file is read: the context raised to the session's and, for `fixed`,
YaRN at context / native with the original context pinned to the native one (left alone, tinygrad would take the
raised context for it and move the ramp).

- `fixed`: one factor, context / native, for every position of every request, as llama.cpp's
  `--rope-scaling yarn --rope-scale s --yarn-orig-ctx 262144`. Requests within the native context change too: Gufo
  measured 4 of 5 greedy 384-token answers changed at factor 1.5625 (its docs/internal/models/qwen3.8-flash-next/
  QUALITY.md, "Extended context (YaRN)").
- `dynamic` (Gufo's way since October 30, 2026): a session keeps the native rotation while what it holds fits the
  native context, so short requests are computed exactly as without YaRN; past that it takes the smallest whole
  factor that covers its positions (2, 3, ...), at most context / native. The factor follows the prompt being run
  (`reach`, which the runner sets to the prompt's length) and the positions decoding reaches. `Rotation` changes
  it: the tables are computed again and written over the old ones in place, and every cached key is rotated
  again (`rerotated`).
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import tinygrad.llm.model as llm_model
from tinygrad import Tensor

log = logging.getLogger(__name__)

MODES = ("fixed", "dynamic")
BETA_FAST, BETA_SLOW = 32.0, 1.0  # Hugging Face's and llama.cpp's defaults, and tinygrad's when a file has none


@dataclass(frozen=True)
class Scaling:
    """YaRN for a session: the model's native context and how the factor is chosen."""

    native: int
    mode: str = "fixed"

    def largest(self, context: int) -> float:
        """The factor that covers `context` positions."""
        return context / self.native


def native_context(kv: Mapping[str, Any]) -> int | None:
    """The context the model was trained for, None if its file does not say."""
    native = kv.get(f"{kv.get('general.architecture', '')}.context_length")
    return int(native) if native else None


def check(kv: Mapping[str, Any], context: int, mode: str | None) -> Scaling | None:
    """The scaling a session of `context` positions takes with `--yarn mode` (None: off). Raises ValueError for a
    context the model cannot hold that way: above the native one without YaRN, or YaRN where it would do nothing."""
    arch = str(kv.get("general.architecture", ""))
    native = native_context(kv)
    if mode is None:
        if native is not None and context > native:
            raise ValueError(
                f"a context of {context} is above the {native} tokens the model was trained for: add --yarn "
                "dynamic (or fixed)"
            )
        return None
    if mode not in MODES:
        raise ValueError(f"--yarn takes one of {', '.join(MODES)}, not {mode}")
    if native is None or f"{arch}.rope.freq_base" not in kv:
        raise ValueError("--yarn needs a model with rotary positions and a native context in its file")
    if kv.get(f"{arch}.rope.scaling.type") not in (None, "none"):
        raise ValueError(f"the model's file already scales its positions ({kv[f'{arch}.rope.scaling.type']})")
    if context <= native:
        raise ValueError(f"--yarn needs --ctx above the model's native {native} tokens, where it changes something")
    return Scaling(native, mode)


def amended(kv: Mapping[str, Any], scaling: Scaling, context: int) -> dict[str, Any]:
    """A file's keys as a session of `context` positions with `scaling` reads them."""
    arch = str(kv["general.architecture"])
    keys = {**kv, f"{arch}.context_length": context}
    if scaling.mode == "fixed":
        keys[f"{arch}.rope.scaling.type"] = "yarn"
        keys[f"{arch}.rope.scaling.factor"] = scaling.largest(context)
        keys[f"{arch}.rope.scaling.original_context_length"] = scaling.native
        keys[f"{arch}.rope.scaling.yarn_beta_fast"] = BETA_FAST
        keys[f"{arch}.rope.scaling.yarn_beta_slow"] = BETA_SLOW
    return keys


@contextlib.contextmanager
def loading(scaling: Scaling | None, context: int) -> Iterator[None]:
    """tinygrad's `Transformer.from_gguf` reading the file's keys `amended` while inside (nothing changes for
    None)."""
    if scaling is None:
        yield
        return
    parse = llm_model.gguf_parse

    def amended_parse(*args: Any, **kwargs: Any) -> Any:
        kv, entries = parse(*args, **kwargs)
        return amended(kv, scaling, context), entries

    llm_model.gguf_parse = amended_parse
    try:
        yield
    finally:
        llm_model.gguf_parse = parse


# ---- dynamic: the factor follows what the session holds ----


def factor_for(scaling: Scaling, context: int, end: int) -> float:
    """The factor of a `dynamic` session that holds `end` positions: 1 (the native rotation) while they fit the
    native context, past that the smallest whole factor that covers them, at most context / native."""
    if end <= scaling.native:
        return 1.0
    return min(float(math.ceil(end / scaling.native)), scaling.largest(context))


def table(rope_dim: int, end: int, theta: float, device: Any, factor: float, native: int) -> Tensor:
    """The rotary table of `end` positions at `factor`, made as tinygrad makes it: at 1 exactly its native table."""
    yarn = None if factor == 1.0 else llm_model.YaRNConfig(factor, native, BETA_FAST, BETA_SLOW)
    return llm_model.precompute_freqs_cis.__wrapped__(rope_dim, end, theta, device=device, yarn=yarn)


def rerotated(x: Tensor, old: Tensor, new: Tensor) -> Tensor:
    """`x` (..., positions, rope) float32, which was rotated with the table rows `old` (positions, rope: cos then
    sin, YaRN's scale included), taken back and rotated with `new`: what rotating with `new` would have given."""
    co, so = old.float().chunk(2, dim=-1)
    cn, sn = new.float().chunk(2, dim=-1)
    x1, x2 = x.chunk(2, dim=-1)
    inv = (co * co + so * so).reciprocal()  # the old scale squared (cos^2 + sin^2 of the rotation itself is 1)
    u1, u2 = (x1 * co + x2 * so) * inv, (x2 * co - x1 * so) * inv
    return (u1 * cn - u2 * sn).cat(u2 * cn + u1 * sn, dim=-1)


class Rotation:
    """The factor a `dynamic` session rotates positions with, and its changes.

    A change computes each rotary table again at the new factor and writes it over the old one in place, so the
    compiled programs keep reading the same buffers. Before that, every key cached with the old rotation is rotated
    again: each attention layer's keys (the first `rope_dim` dimensions of each head, half) and the sparse
    attention's block keys (tinyllm.tg.kernels.qsa, float32), at every position of the cache, since the runner may
    resume from cache positions past the session's (tinyllm.runner.checkpoints). What the old factor computed from
    those keys (values, recurrent state, later layers) stays as it was, as in Gufo. Each change rounds the cached
    keys to half once more."""

    def __init__(
        self, scaling: Scaling, context: int, rope_dim: int, theta: float, blocks: Callable[[], list[Any]]
    ) -> None:
        self.scaling, self.context, self.rope_dim, self.theta = scaling, context, rope_dim, theta
        self.blocks = blocks  # the attention blocks whose caches and tables it rotates: the model's and the MTP's
        self.factor = 1.0
        self.changes = 0  # factor changes so far, and the seconds they took
        self.seconds = 0.0
        # per table buffer, a copy of the native table as the model made it, kept at the first change: going back to
        # factor 1 puts it back bit for bit (tinygrad computed it inside the first call, maybe in other kernels)
        self._native: dict[int, Tensor] = {}

    def ensure(self, end: int, reach: int = 0) -> None:
        """Rotate with the factor for `end` positions, or for `reach` when larger (the end of the prompt run)."""
        blocks = [b for b in self.blocks() if hasattr(b, "freqs_cis")]
        if not blocks:  # nothing has run yet: the first call makes the native tables, and its own rows fit them
            return
        factor = factor_for(self.scaling, self.context, max(end, reach))
        if factor != self.factor:
            self._change(blocks, factor)

    def _change(self, blocks: list[Any], factor: float) -> None:
        start = time.perf_counter()
        tables: dict[int, tuple[Tensor, Tensor]] = {}  # per table buffer: the table and its contents at `factor`
        for b in blocks:
            t, key = b.freqs_cis, id(b.freqs_cis.uop.base)
            if key in tables:
                continue
            if self.factor == 1.0 and key not in self._native:
                self._native[key] = t.clone().realize()
            if factor == 1.0 and key in self._native:
                tables[key] = (t, self._native[key])
            else:
                fresh = table(self.rope_dim, int(t.shape[0]), self.theta, t.device, factor, self.scaling.native)
                tables[key] = (t, fresh.contiguous().realize())
        rope, layers = self.rope_dim, 0
        for b in blocks:
            old, new = b.freqs_cis, tables[id(b.freqs_cis.uop.base)][1]
            if hasattr(b, "cache_kv"):  # (k and v, batch, kv heads, positions, head dim)
                n = int(b.cache_kv.shape[3])
                keys = b.cache_kv[0, :, :, :, :rope]
                keys.assign(rerotated(keys.float(), old[:n], new[:n]).cast(keys.dtype)).realize()
                layers += 1
            blk = getattr(getattr(b, "indexer", None), "cache_blk", None)
            if blk is not None:  # (batch, key size, blocks): block i rotated at position i * kpool
                kpool, m = int(b.indexer.idx.kpool), int(blk.shape[2])
                part = blk[:, :rope, :]
                turned = rerotated(part.transpose(1, 2), old[: m * kpool : kpool], new[: m * kpool : kpool])
                part.assign(turned.transpose(1, 2)).realize()
        for t, fresh in tables.values():
            t.assign(fresh).realize()
        seconds = time.perf_counter() - start
        log.info(
            "YaRN factor %g -> %g: %d tables and the keys of %d attention layers rotated again in %.0f ms",
            self.factor,
            factor,
            len(tables),
            layers,
            1000 * seconds,
        )
        self.factor = factor
        self.changes += 1
        self.seconds += seconds
