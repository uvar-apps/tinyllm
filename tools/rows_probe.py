#!/usr/bin/env python3
"""Milliseconds against rows: what one decode step for B sessions at once would cost (docs/07, C0, probe 3).

    DEV=KFD+AMD uv run python tools/rows_probe.py <first shard of Qwen4-35B-A3B or Flash-Next> --programs DIR

Batched decoding (docs/07, C3) runs the shared part of a step once for B rows, one row per session: every
projection, the experts and the head. The rest runs per session: attention over the session's cache, the DeltaNet
recurrence and convolution, the mixers, the n-gram rows, the norms and the embedding. Today's kernels cannot take
rows of different sessions in that part, so the probe measures the two parts apart:

1. The shared part at B rows, one row per session: two programs, one running every projection one decode step
   makes through its layer's call (recorded from an uncaptured decode step, with its inputs' shapes; the head is
   one of them), one running each block's feed-forward. The inputs' values are random, as the projections' time
   does not depend on them; the experts are not left to chance. Their choices come from one uncaptured prefill
   call over a text of 64 snippets of 32 tokens (Python, Rust, prose), recorded at each block (`pairwise_topk`, or
   the selection kernel `moe_select.select`) and forced the same way in the programs: row i of B takes the choices
   of snippet i's last token, so the rows choose as tokens of different texts do.
2. The per-session part: the server's decode step (`decode_sampled`, one row) at several depths, minus the
   shared part at one row. It includes what a step runs once whatever the rows (launches, the sampler's fixed
   work), so B x per-session over-counts it.

prediction(B) = shared(B) + B x per-session(depth): an upper bound for C3, whose kernels take every session's
rows in one launch. Totals are B / prediction; "turns" is the rate one session reaches alone with drafting, which
sessions taking turns share (docs/07, C1).

Invariance (docs/07 section 8): every input is made once at the most rows and a call of B rows takes its first B,
so row 0 is the same row at every count; its outputs are compared across every pair of counts. At the
--neighbours counts the same captured programs run again with their inputs rewritten in place: row 0 beside other
rows and other experts, and row 0's data in the last slot. Two controls show the rewrites reach the programs: row 1
changes with its inputs, and row 0's feed-forwards change with its experts; a failed control fails the run.

The runner is built as `tinyllm serve` builds the model's, so a saved program set loads: pass --programs a directory
holding a copy of one, never the directory the server uses. Each time is the median of --repeat calls, each timed
to its end with polling waits, after --warm-shared seconds of running the program, and after --warm seconds of
decoding at each depth (the CPU clock drops under load).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import importlib
import os
import statistics
import sys
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_bench
import concurrent_bench

SNIPPETS = 64  # snippets in the recording prompt (--snippet tokens each: 32, one chunk of 2,048)


def texts() -> list[str]:
    """64 different texts: tinyllm's Python sources, agent_bench's Rust and Python modules, made-up history."""
    root = Path(__file__).resolve().parent.parent / "src" / "tinyllm"
    out = [p.read_text() for p in sorted(root.rglob("*.py")) if p.stat().st_size > 4000][:24]
    names = concurrent_bench.NAMES
    out += [agent_bench.rust_file(n, 3) for n in names[:12]] + [agent_bench.python_file(n, 3) for n in names[12:]]
    out += [concurrent_bench.prose_section(t, n) for t in concurrent_bench.TOWNS for n in range(3)]
    return out[:SNIPPETS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen4-35B-A3B or Qwen3.8-Flash-Next")
    ap.add_argument("--programs", type=Path, default=None, help="a directory of saved programs (a copy)")
    ap.add_argument("--rows", default="1,2,4,8,15,16,32,33,64", help="row counts (at most 64)")
    ap.add_argument(
        "--depths", default="4096,32768,131072", help="positions the per-session part is timed at ('': none)"
    )
    ap.add_argument("--snippet", type=int, default=32, help="tokens a snippet of the recording prompt (64 snippets)")
    ap.add_argument("--repeat", type=int, default=100)
    ap.add_argument("--neighbours", default="2,8,16,64", help="row counts where row 0 is run beside other rows too")
    ap.add_argument("--warm-shared", type=float, default=3.0, help="seconds each shared program runs before timing")
    ap.add_argument("--warm", type=float, default=20.0, help="seconds of decoding before each depth's timing")
    ap.add_argument("--turns", type=float, default=None, help="one session's rate with drafting, tok/s, to compare")
    args = ap.parse_args()
    rows = [int(r) for r in args.rows.split(",")]
    depths = [int(d) for d in args.depths.split(",") if d]
    neighbours = {int(r) for r in args.neighbours.split(",") if r}
    snippet = args.snippet
    assert max(rows) <= SNIPPETS

    from tinyllm import qwen4
    from tinyllm.server import serve as tl_serve

    is_qwen4 = qwen4.handles(args.model)  # Qwen4-35B-A3B on its own code; Flash-Next as `tinyllm serve` runs it
    arch = tl_serve.architecture(args.model)
    if is_qwen4:
        from tinyllm.qwen4 import serve as q4_serve

        beam = q4_serve.BEAM
    else:
        beam = tl_serve.ARCH_BEAM.get(arch, 0)
    if beam:
        os.environ.setdefault("JITBEAM", str(beam))  # as the server sets it, for the programs' key
    from tinyllm import device

    device.configure("amd")
    import numpy as np
    from tinygrad import Device, Tensor, TinyJit

    tg_function = importlib.import_module("tinygrad.function")  # the module: `tinygrad.function` is the decorator
    from tinygrad.helpers import Context
    from tinygrad.llm import model as llm_model
    from tinygrad.llm.kernels import amd

    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.tg import set_wait, synchronize
    from tinyllm.tg.kernels import hc as tg_hc
    from tinyllm.tg.kernels import moe_select
    from tinyllm.weights import gguf

    kv = gguf.read(args.model, header_only=True).kv
    start = time.perf_counter()
    runner: Any
    if is_qwen4:
        from tinyllm.qwen4.runner import Qwen4Runner
        from tinyllm.qwen4.tg.tokenizer import Qwen4Tokenizer

        runner = Qwen4Runner(
            args.model,
            int(kv[f"{arch}.context_length"]),
            chunk=q4_serve.CHUNK,
            speculative=q4_serve.DRAFTS,
            checkpoints=CHECKPOINTS,
            copy=q4_serve.COPY,
            programs=args.programs,
            extend=q4_serve.EXTEND,
        )
        make_tokenizer: Any = Qwen4Tokenizer
    else:  # `tinyllm.server.serve.main`'s runner with its defaults: MTP drafting from the block's own file
        from tinyllm.runner.upstream import UpstreamRunner
        from tinyllm.tg import yarn as tl_yarn
        from tinyllm.tg.tokenizer import GGUFTokenizer

        mtp = None if tl_serve.has_mtp(args.model) else tl_serve.find_mtp(args.model)
        drafts = tl_serve.ARCH_DRAFTS.get(arch, (tl_serve.DEFAULT_DRAFTS, tl_serve.DFLASH_DRAFTS))[0]
        k = drafts if mtp or tl_serve.has_mtp(args.model) else 0
        context = tl_serve.default_context(args.model)
        runner = UpstreamRunner(
            args.model,
            context,
            chunk=tl_serve.ARCH_CHUNK.get(arch, tl_serve.DEFAULT_CHUNK),
            speculative=k,
            drafter=None,
            checkpoints=CHECKPOINTS,
            mtp_path=mtp if k else None,
            copy=tl_serve.ARCH_COPY.get(arch, 0) if k and mtp else 0,
            programs=args.programs,
            extend=tl_serve.ARCH_EXTEND.get(arch, 0) if k and mtp else 0,
            yarn=tl_yarn.check(kv, context, None),
        )
        if hasattr(runner.session, "draft_temperature"):
            runner.session.draft_temperature = float(tl_serve.DRAFT_TEMPERATURE)
        make_tokenizer = GGUFTokenizer
    session, model = runner.session, runner.session.model
    saved = session.programs
    print(f"loaded in {time.perf_counter() - start:.1f}s; programs: {'loaded' if saved.restored else saved.note}")
    runner.warmup()
    print(f"warm-up {runner.warmup_seconds:.1f}s")
    tokenizer = make_tokenizer(runner.kv)

    # ---- the model's objects: the feed-forward blocks, the projections, the MTP block's (left out) ----
    leaves = (Tensor, str, bytes, int, float, bool, np.ndarray, type, types.FunctionType, types.MethodType,
              types.BuiltinFunctionType, types.ModuleType, functools.partial)  # fmt: skip

    def walk(obj: Any, seen: set[int], out: list[Any]) -> None:
        if obj is None or isinstance(obj, leaves) or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, (list, tuple)):
            for x in obj:
                walk(x, seen, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                walk(x, seen, out)
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(("tinygrad", "tinyllm")):
            out.append(obj)
            for x in vars(obj).values():
                walk(x, seen, out)

    objects: list[Any] = []
    walk(model, set(), objects)
    mtp_objects: list[Any] = []
    if session.mtp is not None:
        walk(session.mtp, set(), mtp_objects)
    in_mtp = {id(o) for o in mtp_objects}
    blocks = [b for b in model.blk if hasattr(b, "ffn_gate_exps")]
    linears = [o for o in objects if isinstance(o, amd.Linear)]
    print(f"model: {len(model.blk)} blocks, {len(blocks)} with experts, {len(linears)} projections")

    # ---- recording and forcing, by class: a block's feed-forward and every projection ----
    state: dict[str, Any] = {"block": None, "record": False, "force": None, "depth": 0, "forced": set()}
    # block -> the selections its feed-forward made, in call order, copied to the host when made (no live tensors:
    # one still referenced when tinygrad schedules is written out with what it depends on)
    chosen: dict[int, list[Any]] = {}
    ffn_input: dict[int, tuple[tuple[int, ...], Any]] = {}
    calls: list[tuple[Any, tuple[int, ...], Any]] = []  # projections outside the feed-forward, as called

    def wrap_feed_forward(cls: type) -> None:
        original = cls._feed_forward

        def _feed_forward(self: Any, x: Tensor, tokens: Any = None) -> Tensor:
            outer, state["block"] = state["block"], self
            if state["record"] and id(self) not in in_mtp:
                ffn_input[id(self)] = (tuple(int(s) for s in x.shape), x.dtype)
            try:
                return original(self, x, tokens)
            finally:
                state["block"] = outer

        cls._feed_forward = _feed_forward

    for cls in {type(b) for b in blocks}:
        wrap_feed_forward(cls)
    topk = llm_model.pairwise_topk

    def pairwise_topk(x: Tensor, k: int) -> tuple[Tensor, Tensor]:
        vals, sel = topk(x, k)
        block = state["block"]
        if block is not None and state["record"] and id(block) not in in_mtp:
            chosen.setdefault(id(block), []).append(sel.numpy())  # on the host now: no live tensor
        if block is not None and state["force"] is not None and id(block) in state["force"]:
            state["forced"].add(id(block))
            return vals, state["force"][id(block)]
        return vals, sel

    llm_model.pairwise_topk = pairwise_topk
    select = moe_select.select  # the selection kernel of fixed-row calls of MIN_ROWS rows or more (`moe_mm`)

    def select_wrapped(logits: Tensor, k: int) -> tuple[Tensor, Tensor]:
        sel, probs = select(logits, k)
        block = state["block"]
        if block is not None and state["record"] and id(block) not in in_mtp:
            chosen.setdefault(id(block), []).append(sel.numpy())  # on the host now: no live tensor
        if block is not None and state["force"] is not None and id(block) in state["force"]:
            state["forced"].add(id(block))
            return state["force"][id(block)], probs
        return sel, probs

    moe_select.select = select_wrapped

    def wrap_call(cls: type) -> None:
        original = cls.__call__

        def __call__(self: Any, x: Tensor, *rest: Any, **kw: Any) -> Tensor:
            if state["record"] and state["depth"] == 0 and state["block"] is None and id(self) not in in_mtp:
                calls.append((self, tuple(int(s) for s in x.shape), x.dtype))
            state["depth"] += 1
            try:
                return original(self, x, *rest, **kw)
            finally:
                state["depth"] -= 1

        cls.__call__ = __call__

    for cls in {amd.Linear, *(type(o) for o in linears)}:
        if "__call__" in cls.__dict__:
            wrap_call(cls)

    # ---- 1. record, uncaptured: every program runs its Python, so the hooks above see each call; and tinygrad's
    # functions (each block's) run inline, where a selection can be read: traced, the device is closed to them. The
    # blocks take tinygrad's path (`FFNBlock.__call__`), not `hc._block_call`, whose outputs suit a traced function
    @contextlib.contextmanager
    def uncaptured() -> Iterator[None]:
        fuse_blocks, tg_hc.FUSE_BLOCKS = tg_hc.FUSE_BLOCKS, False
        traced = tg_function._function.__call__
        tg_function._function.__call__ = lambda self, *a, **kw: self.fxn(*a, **kw)
        state["record"] = True
        try:
            with Context(JIT=0):
                yield
            synchronize()
        finally:
            state["record"] = False
            tg_hc.FUSE_BLOCKS = fuse_blocks
            tg_function._function.__call__ = traced

    # (a) one prefill call of 64 snippets: each block's expert choices at each snippet's last token
    ids: list[int] = []
    for text in texts():
        tok = tokenizer.encode(text)
        mid = max(0, len(tok) // 2 - snippet)
        ids += tok[mid : mid + snippet]
    assert len(ids) == SNIPPETS * snippet, len(ids)
    session.reset()
    t0 = time.perf_counter()
    with uncaptured():
        session.prefill(ids)
    prefill_calls = len(calls)
    print(f"recorded one prefill call of {len(ids)} tokens in {time.perf_counter() - t0:.1f}s")
    picks = [snippet * i + snippet - 1 for i in range(SNIPPETS)]  # each snippet's last token
    selections: dict[int, np.ndarray] = {}
    for b in blocks:
        got = chosen.get(id(b), [])
        if len(got) != 1:
            print(f"block {model.blk.index(b)}: {len(got)} selections recorded, not 1")
            return 1
        sel = got[0].reshape(-1, got[0].shape[-1])
        selections[id(b)] = sel[picks]
    k = next(iter(selections.values())).shape[1]
    distinct = {B: np.mean([len(np.unique(s[:B])) for s in selections.values()]) for B in rows}
    print("experts per block among B rows (mean): " + ", ".join(f"{B}: {distinct[B]:.0f}" for B in rows))

    # (b) one decode step: the projections a step makes through their layers' call, with the inputs' shapes, and each
    # feed-forward's input (a prefill's fused kernels make some projections without that call)
    calls.clear()
    ffn_input.clear()
    chosen.clear()
    params = [0.0, 1.0, 1.0, 0.0, 0.5]  # greedy (tinyllm.tg.sampler: temperature, top_k, top_p, min_p, u)
    with uncaptured():
        session.decode_sampled([ids[-1]], params)
    chosen.clear()
    print(f"recorded one decode step: {len(calls)} projections (the prefill call made {prefill_calls})")
    shapes = [shape for _, shape, _ in calls] + [shape for shape, _ in ffn_input.values()]
    odd = sorted({s for s in shapes if len(s) < 3 or s[:2] != (1, 1)})
    if odd or len(ffn_input) != len(blocks):
        print(f"inputs not of one row at axis 1: {odd}; feed-forwards recorded: {len(ffn_input)}")
        return 1

    # ---- the shared part at B rows: the projections' program and the feed-forwards' program ----
    set_wait("poll")

    def timed(fn: Any, repeat: int) -> float:
        end = time.perf_counter() + args.warm_shared
        while time.perf_counter() < end:  # the CPU clock as under a server's load
            fn()
        out = []
        for _ in range(repeat):
            synchronize()
            t0 = time.perf_counter()
            fn()
            synchronize()
            out.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(out)

    # every input is made once at the most rows, one row per session at axis 1; a call of B rows takes the first B,
    # so row 0 is the same row at every count and its outputs can be compared across counts (docs/07 section 8)
    rng, most = np.random.default_rng(0), max(rows)

    def at_rows(shape: tuple[int, ...], n: int) -> tuple[int, ...]:
        return (shape[0], n, *shape[2:])

    def first_rows(full: np.ndarray, n: int, dtype: Any) -> Tensor:
        return Tensor(np.ascontiguousarray(full[:, :n])).cast(dtype).contiguous().realize()

    def made(keys: Any, seed: int) -> dict:
        r = np.random.default_rng(seed)
        return {key: r.standard_normal(at_rows(key[0], most)).astype(np.float32) for key in keys}

    proj_keys = list(dict.fromkeys((shape, dtype) for _, shape, dtype in calls))
    full_in = made(proj_keys, 0)
    full_ffn = {id(b): rng.standard_normal(at_rows(ffn_input[id(b)][0], most)).astype(np.float32) for b in blocks}
    # the neighbours' variant: the same row 0, other rows and other experts beside it
    alt_in = made(proj_keys, 1)
    alt_ffn = {i: np.random.default_rng(2 + n).standard_normal(f.shape).astype(np.float32) for n, (i, f) in
               enumerate(full_ffn.items())}  # fmt: skip
    for full, alt in [
        *((full_in[key], alt_in[key]) for key in proj_keys),
        *((full_ffn[i], alt_ffn[i]) for i in full_ffn),
    ]:
        alt[:, 0] = full[:, 0]

    def row_0(outs: list[Tensor]) -> list[np.ndarray]:
        return [o.numpy()[:, :1] for o in outs]

    def rows_at(outs: list[np.ndarray], i: int) -> list[np.ndarray]:
        return [o[:, i : i + 1] for o in outs]

    proj_ms: dict[int, float] = {}
    ffn_ms: dict[int, float] = {}
    row0: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}  # per row count: the projections', the experts'
    checks: dict[int, dict[str, tuple[list[np.ndarray], list[np.ndarray]]]] = {}  # the neighbour checks' rows
    failed: list[str] = []
    for B in rows:
        inputs = {key: first_rows(full_in[key], B, key[1]) for key in proj_keys}
        ffn_x = {id(b): first_rows(full_ffn[id(b)], B, ffn_input[id(b)][1]) for b in blocks}
        forced = {id(b): Tensor(selections[id(b)][:B].reshape(1, B, k).astype(np.int32)).realize() for b in blocks}

        def projections(inputs: dict = inputs) -> list[Tensor]:
            outs = [m(inputs[(shape, dtype)]) for m, shape, dtype in calls]
            Tensor.realize(*outs)
            return outs

        def experts(ffn_x: dict = ffn_x, forced: dict = forced) -> list[Tensor]:
            state["force"] = forced
            try:
                outs = [b._feed_forward(ffn_x[id(b)]) for b in blocks]
            finally:
                state["force"] = None
            Tensor.realize(*outs)
            return outs

        t0 = time.perf_counter()
        p_prog, f_prog = TinyJit(projections), TinyJit(experts)
        state["forced"] = set()
        for _ in range(2):
            p_prog()
            f_prog()
        build = time.perf_counter() - t0
        # every block took the forced choices (`moe_select.select` calls `pairwise_topk` too: both wrappers return them)
        if len(state["forced"]) != len(blocks):
            failed.append(f"{B} rows: {len(state['forced'])} of {len(blocks)} blocks took the forced choices")
        proj_ms[B], ffn_ms[B] = timed(p_prog, args.repeat), timed(f_prog, args.repeat)
        row0[B] = (row_0(p_prog()), row_0(f_prog()))
        if B in neighbours:  # the same captured programs, their inputs rewritten in place

            def put(
                proj: dict,
                ffn: dict,
                sel: dict,
                B: int = B,
                inputs: dict = inputs,
                ffn_x: dict = ffn_x,
                forced: dict = forced,
                p_prog: Any = p_prog,
                f_prog: Any = f_prog,
            ) -> tuple[list, list]:
                """Write these rows into the programs' inputs, run both, and return every output whole."""
                for key in proj_keys:
                    inputs[key].assign(Tensor(np.ascontiguousarray(proj[key])).cast(key[1])).realize()
                for b in blocks:
                    ffn_x[id(b)].assign(Tensor(np.ascontiguousarray(ffn[id(b)])).cast(ffn_input[id(b)][1])).realize()
                    forced[id(b)].assign(Tensor(sel[id(b)].reshape(1, B, k).astype(np.int32))).realize()
                return [o.numpy() for o in p_prog()], [o.numpy() for o in f_prog()]

            base = ({q: full_in[q][:, :B] for q in proj_keys}, {i: f[:, :B] for i, f in full_ffn.items()},
                    {i: s[:B] for i, s in selections.items()})  # fmt: skip
            other = ({q: alt_in[q][:, :B] for q in proj_keys}, {i: f[:, :B] for i, f in alt_ffn.items()},
                     {i: np.concatenate([s[:1], s[::-1][: B - 1]]) for i, s in selections.items()})  # fmt: skip
            # row 0's inputs and choices in the last slot, other rows before it
            moved = tuple({i: np.roll(a, -1, axis=0 if n == 2 else 1) for i, a in part.items()}
                          for n, part in enumerate(other))  # fmt: skip
            # row 0 with another snippet's experts: its feed-forwards must change if the choices are used
            experts_0 = (base[0], base[1], {i: np.concatenate([s[-1:], s[1:B]]) for i, s in selections.items()})
            got = {name: put(*data) for name, data in
                   (("base", base), ("other", other), ("moved", moved), ("experts", experts_0))}  # fmt: skip
            slot = {"moved": B - 1}  # where row 0's data sits
            checks[B] = {name: (rows_at(p, slot.get(name, 0)), rows_at(f, slot.get(name, 0)))
                         for name, (p, f) in got.items()}  # fmt: skip
            checks[B]["base 1"] = (rows_at(got["base"][0], 1), rows_at(got["base"][1], 1))
            checks[B]["other 1"] = (rows_at(got["other"][0], 1), rows_at(got["other"][1], 1))
        print(
            f"shared part at {B:2d} rows: {proj_ms[B] + ffn_ms[B]:7.2f} ms = projections {proj_ms[B]:6.2f}"
            f" + feed-forwards {ffn_ms[B]:7.2f} (programs built in {build:.0f}s)"
        )
        del p_prog, f_prog, inputs, ffn_x, forced, projections, experts
        gc.collect()
        Device[Device.DEFAULT].allocator.free_cache()  # one count's buffers at a time (Flash-Next has ~16 GiB spare)
    shared = {B: proj_ms[B] + ffn_ms[B] for B in rows}

    # ---- invariance: row 0's outputs at each row count against every other count, and beside other rows ----
    def compare(a: list[np.ndarray], b: list[np.ndarray]) -> tuple[int, float]:
        differ, worst = 0, 0.0
        for x, y in zip(a, b, strict=True):
            x, y = x.astype(np.float64), y.astype(np.float64)
            if not np.array_equal(x, y):
                differ += 1
                worst = max(worst, float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-30)))
        return differ, worst

    for part, name in ((0, "projections"), (1, "feed-forwards")):
        print(
            f"row 0's {name} at each pair of row counts: how many of {len(row0[rows[0]][part])} differ, and the"
            " largest difference / the row's largest"
        )
        print("rows " + "".join(f"{B:>13d}" for B in rows))
        for B in rows:
            cells = []
            for ref in rows:
                differ, worst = compare(row0[B][part], row0[ref][part]) if ref != B else (0, 0.0)
                cells.append(f"{differ:4d} {worst:7.1e}" if ref != B else f"{'-':>12s}")
            print(f"{B:4d} " + " ".join(cells))

    def line(a: tuple[list, list], b: tuple[list, list]) -> str:
        (pd, pw), (fd, fw) = compare(a[0], b[0]), compare(a[1], b[1])
        return f"projections {pd} of {len(a[0])} differ ({pw:.1e}), feed-forwards {fd} of {len(a[1])} ({fw:.1e})"

    for B in sorted(checks):
        c = checks[B]
        print(f"at {B} rows, row 0 against row 0 of the timed runs:")
        print(f"  rewritten as it was:                {line(c['base'], row0[B])}")
        print(f"  beside other rows and experts:      {line(c['other'], row0[B])}")
        print(f"  in the last slot, beside others:    {line(c['moved'], row0[B])}")
        print(f"  controls: row 1 after the rewrite:  {line(c['other 1'], c['base 1'])}")
        print(f"  controls: row 0 with other experts: {line(c['experts'], row0[B])}")
        if compare(c["base"][0], row0[B][0])[0] or compare(c["base"][1], row0[B][1])[0]:
            failed.append(f"{B} rows: rewriting the same inputs changed row 0")
        if compare(c["other 1"][0], c["base 1"][0])[0] < len(c["base 1"][0]):
            failed.append(f"{B} rows: row 1's projections did not all change with its inputs")
        if compare(c["other 1"][1], c["base 1"][1])[0] < len(blocks):
            failed.append(f"{B} rows: row 1's feed-forwards did not all change with its inputs")
        # blocks where snippet 63's choices are not snippet 0's: each of their feed-forwards must change
        other_set = sum(set(s[0].tolist()) != set(s[-1].tolist()) for s in selections.values())
        if compare(c["experts"][1], row0[B][1])[0] < other_set:
            failed.append(f"{B} rows: row 0's feed-forwards changed in fewer than the {other_set} blocks it changed")
    for f in failed:
        print(f"CONTROL FAILED: {f}")
    if failed:
        return 1
    if not depths:
        return 0

    # ---- 2. the per-session part: the server's decode step at each depth, minus the shared part at one row ----
    filler = tokenizer.encode(Path(__file__).read_text() + "".join(texts()))
    per: dict[int, float] = {}
    step: dict[int, float] = {}
    for depth in depths:
        while session.pos < depth:
            n = min(depth - session.pos, 65536)
            session.prefill([filler[(session.pos + i) % len(filler)] for i in range(n)])
        synchronize()
        token = filler[0]
        t_end = time.perf_counter() + args.warm
        while time.perf_counter() < t_end:
            session.decode_sampled([token], params)
        step[depth] = timed(lambda t=token: session.decode_sampled([t], params), args.repeat)
        per[depth] = step[depth] - shared[1] if 1 in shared else step[depth]
        print(f"decode step at {depth:7d}: {step[depth]:.2f} ms; per-session part {per[depth]:.2f} ms")

    # ---- the table ----
    print()
    print("rows  shared ms  " + "  ".join(f"step@{d // 1024}k ms  total tok/s" for d in depths))
    for B in rows:
        cells = []
        for d in depths:
            pred = shared[B] + B * per[d]
            cells.append(f"{pred:11.1f}  {B / pred * 1e3:11.1f}")
        print(f"{B:4d}  {shared[B]:9.2f}  " + "  ".join(cells))
    if args.turns:
        print(f"turns with drafting: {args.turns:.1f} tok/s in total, at any number of sessions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
