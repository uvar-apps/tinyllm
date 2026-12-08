"""Building batched programs whose rows keep their bits wherever they sit in a call (docs/07, 17.4): Flash-Next's
own copy of `tinyllm.sessions.rows_alike` (C4's, for Qwen4-35B-A3B), for its batched programs (docs/07, step C5), so
that a change for one model never moves the other's programs (each set's key hashes its own copy).

A batched call runs the rows of several sessions through one kernel wherever a row's result depends on that row
alone. tinygrad's search may vectorize such a kernel over its outputs (an UPCAST of an output axis, or matrix cores),
and the outputs that share a vector then round apart: a row's bits come to depend on its place in the call. C3 found
this at up to 8 rows and kept the sets that happened to avoid it (16.2). C4's calls run up to 48 rows, and its sets
are built inside `rows_alike()`, so that the search does not choose it; the cycles of a set built so ran as fast as
those of a set built without it (docs/07, 17). Kernels left to tinygrad's heuristics (no search) are not filtered:
as in C3, that a set's rows are alike is a property of the set, checked on it
(Flash-Next's: `tools/flash_verify_rows_check.py`).

While programs are built inside `rows_alike()`, the search keeps only candidates that vectorize no output axis
(`tinygrad.codegen.opt.search.get_kernel_actions`): each output is computed by the same scalar code as every other.
A reduction may still be unrolled or split over a workgroup, which keeps each output's order of summation the same.
Kernels of fixed code (`opts_to_apply` set: the custom kernels) are not searched and keep their own form.

The search's disk cache is off meanwhile (`CACHELEVEL` 0), so these restricted choices are neither taken from nor
left for other programs' searches of the same kernels, and the in-memory cache of compiled kernels is set aside and
put back, so that no kernel compiled before without the restriction is reused, and none compiled with it is left.
Saved programs carry their compiled code: loading them needs none of this.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import tinygrad.codegen as tg_codegen
from tinygrad.codegen.opt import search
from tinygrad.helpers import Context
from tinygrad.uop.ops import AxisType


def _vectorizes_outputs(scheduler: Any) -> bool:
    """Whether a candidate kernel computes several outputs in one vector: an UPCAST axis that no reduction runs
    over (matrix-core candidates have them too)."""
    return bool(scheduler.axes_of(AxisType.UPCAST, reduce=False))


@contextlib.contextmanager
def rows_alike() -> Iterator[None]:
    """Programs built inside: no searched kernel vectorizes its outputs (see the module's notes)."""
    actions = search.get_kernel_actions

    def kept(s: Any, include_0: bool = True, max_up: int | None = None) -> dict[int, Any]:
        return {i: k for i, k in actions(s, include_0, max_up).items() if not _vectorizes_outputs(k)}

    cache = tg_codegen.to_program_cache
    held = dict(cache)
    cache.clear()
    search.get_kernel_actions = kept
    try:
        with Context(CACHELEVEL=0):
            yield
    finally:
        search.get_kernel_actions = actions
        cache.clear()
        cache.update(held)
