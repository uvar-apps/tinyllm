"""Qwen4-35B-A3B's copy of the selection and attention entry of `tinyllm.tg.kernels.qsa`.

Only Qwen4's attention blocks run this (`tinyllm.qwen4.tg.kernels.hook.Attention`); every other model runs
`tinyllm.tg.kernels.qsa`, which this module leaves as it was and reuses for everything else (the block keys, the
matrix-core scores of prefill rows, the attention, the queries and the gated output kernel).

What differs is the selection of each row's blocks (`select`):
- In calls of a few rows (decode, drafts, the verify) one thread per block scores it for every row (`_scores`), so
  each block key is read once a call.
- The selection runs on `_top`: a thread issues four 16-byte loads before it uses them.
- A call of a few rows would leave all but a few workgroup processors idle, its passes bound by compares (one per
  threshold and score), so past SPLIT_BLOCKS blocks it takes two levels: one workgroup to each run of SPLIT_BLOCKS
  blocks keeps the run's best 512 (`_select_chunks`), and one workgroup to a row takes the best 512 of those
  (`_select_merge`), which are the row's (a block that 512 others do not beat in the row does not lose in its run).
  At 1,046,528 positions a row's selection went from 2.3 to 0.08 ms.
And `_attention`'s output projection reads its activations by tile on Qwen4's gemm (BF16 and F16 layers too).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from tinygrad import Tensor, UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.llm import model as llm_model
from tinygrad.llm.kernels.amd import WARP_SIZE, _amd_load, _unbind, warp_reduce
from tinygrad.uop.ops import AxisType, KernelInfo, Ops

from tinyllm.qwen4.tg.kernels import gemm
from tinyllm.tg.kernels.qsa import (
    NO_SCORE,
    SEARCH_PASSES,
    THREADS,
    WAYS,
    _bound,
    _gated_out_kernel,
    _int,
    _ireg,
    _queries,
    _scores_mma,
    _scores_serve_mma,
    attend,
    update_block_keys,
)

SELECT_THREADS, SELECT_FEW_ROWS = 1024, 16  # a selection workgroup's threads in calls of at most this many rows
VEC, UNROLL = 4, 4  # scores a selection load reads (16 bytes), and the loads a thread issues before it uses them
SCORES_FEW_ROWS = 8  # calls of at most this many rows score a block for all of them in one thread
SPLIT_BLOCKS = 8192  # a few-row call's selection takes a row's runs of this many blocks on workgroups of their own
SPLIT_THREADS = 256  # threads of a run's workgroup
SPLIT_WAYS, SPLIT_PASSES = 4, 16  # the two levels' threshold search (`_top`)


@functools.cache
def _scores(out: UOp, iq: UOp, blk: UOp, q_first: Any, rows: Any, kpool: int, topb: int) -> UOp:
    """Score of every complete block of the last row's history, for each valid row (`qsa._scores`'s). A
    call of at most SCORES_FEW_ROWS rows (decode, drafts, the verify) scores a block for all of them in one thread,
    so each block key is read once a call, not once a row."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    B, R, H, D = iq.shape  # (batch, rows, heads, 128) float32
    n_last = (q_first + rows) // kpool  # complete blocks the last row sees
    chunks = (n_last + THREADS - 1) // THREADS
    shared = R <= SCORES_FEW_ROWS
    bb = UOp.range(B, 0, AxisType.GLOBAL)
    row = None if shared else UOp.range(rows, 1, AxisType.GLOBAL)
    chunk, tid = UOp.range(chunks, 2, AxisType.GLOBAL), UOp.range(THREADS, 3, AxisType.LOCAL)
    block = chunk * THREADS + tid
    inside = block < n_last
    safe = inside.where(block, 0)
    keys = [blk[bb, d, safe].load() for d in range(D)]

    def score(r: UOp | int) -> UOp:
        total = UOp.const(0, dtypes.float32)
        for h in range(H):
            dot = iq[bb, r, h, 0].load() * keys[0]
            for d in range(1, D):
                dot = dot + iq[bb, r, h, d].load() * keys[d]
            total = total + dot.maximum(0) * D**-0.5
        return total

    if row is not None:
        store = out[bb, row, block.valid(inside)].store(score(row))
        return store.end(tid, chunk, row, bb).sink(arg=KernelInfo(name="qsa_scores", opts_to_apply=()))
    stores = []
    for r in range(R):  # rows past `rows` (padding) are not written: `_select` reads the last valid row for them
        if isinstance(rows, int) and r >= rows:
            break
        valid = inside if isinstance(rows, int) else inside & (rows > r)
        stores.append(out[bb, r, block.valid(valid)].store(score(r)))
    group = UOp.group(*stores)
    return group.end(tid, chunk, bb).sink(arg=KernelInfo(name="qsa_scores_rows", opts_to_apply=()))


def _count(conds: list[UOp]) -> UOp:
    """How many of `conds` hold, as int32."""
    one, zero = _int(1), _int(0)
    return functools.reduce(lambda acc, c: acc + c.where(one, zero), conds[1:], conds[0].where(one, zero))


Item = tuple[UOp, UOp, UOp]  # a selection item: (its block, whether it counts, its score)


def _top(
    tid: UOp,
    T: int,
    n: UOp,
    load: Callable[[list[UOp]], list[Item]],
    dense: UOp,
    topb: int,
    emit: Callable[[UOp, UOp, UOp, UOp], list[UOp]],
    ways: int = 0,
    passes: int = 0,
) -> tuple[UOp, UOp]:
    """A workgroup of T threads (`tid`) takes the best `topb` of n items, all of them if `dense`, in item order:
    `load(firsts)` gives the VEC items from each of `firsts` (multiples of VEC) and `emit(block, score, slot, take)`
    stores an item at its slot when taken. Returns the stores (ended) and how many items were taken.

    The largest threshold that at least topb scores reach is found as float bits: lo reaches it, hi does not. Each
    pass counts the scores reaching WAYS - 1 thresholds evenly spaced between them and keeps the interval where the
    count drops below topb, so the bits' 2^31 span closes in `passes` passes (WAYS and SEARCH_PASSES by default). A
    pass costs a compare per threshold and item, and a barrier: a run of SPLIT_BLOCKS blocks on one workgroup of the
    two-level selection is bound by its compares at depth, so the two levels take SPLIT_WAYS ways in SPLIT_PASSES
    passes (4 in 16: at 1,046,528 positions 0.085 ms a row against 0.194 with 16 ways in 8, for 0.01 ms more at
    4,096)."""
    ways, passes = ways or WAYS, passes or SEARCH_PASSES
    waves = T // WARP_SIZE
    wave = tid // WARP_SIZE
    zero, one = _int(0), _int(1)
    per = VEC * UNROLL  # items a thread reads in one step

    lohi = UOp.alloc((2,), dtypes.int32, addrspace=AddrSpace.REG)
    lohi = lohi.after(lohi[0].store(zero), lohi[1].store(_int(NO_SCORE)))
    it = UOp.range(dense.where(0, passes), 100)
    cur = lohi.after(it)
    lo, hi = cur[0].load(), cur[1].load()
    stride = (hi - lo + (ways - 1)) // ways
    marks = [(lo + stride * i).minimum(hi) for i in range(1, ways)]
    thresholds = [m.bitcast(dtypes.float32) for m in marks]
    cnt = _ireg((ways - 1,), 0, it)
    j = UOp.range((n + T * per - 1) // (T * per), 101)
    got = load([(j * UNROLL + u) * (T * VEC) + tid * VEC for u in range(UNROLL)])  # coalesced: a load per thread
    tally = cnt.after(j)
    adds = [_count([ok & (v >= t) for _, ok, v in got]) for t in thresholds]
    cnt = cnt.after(UOp.group(*[cnt[i].store(tally[i].load() + add) for i, add in enumerate(adds)]).end(j))
    wave_sums = UOp.alloc((waves, ways - 1), dtypes.int32, addrspace=AddrSpace.LOCAL)
    wave_sums = wave_sums.after(
        *[wave_sums[wave, i].store(warp_reduce(cnt[i].load(), Ops.ADD, full_wave=True)) for i in range(ways - 1)]
    )
    totals = [sum((wave_sums[w, i].load() for w in range(1, waves)), wave_sums[0, i].load()) for i in range(ways - 1)]
    # the counts fall as the thresholds rise: the marks with enough scores are the first `reached`
    reached = _count([t >= topb for t in totals])
    new_lo = functools.reduce(lambda acc, im: reached.eq(im[0]).where(im[1], acc), enumerate(marks, 1), lo)
    new_hi = functools.reduce(lambda acc, im: reached.eq(im[0]).where(im[1], acc), enumerate(marks), hi)
    step = UOp.group(lohi[0].store(new_lo), lohi[1].store(new_hi)).end(it)
    tau = dense.where(UOp.const(-1.0, dtypes.float32), lohi.after(step)[0].load().bitcast(dtypes.float32))

    # each thread's contiguous run of items, whole steps: how many are above the threshold and how many equal it
    run = ((n + T - 1) // T + per - 1) // per * per
    start = tid * run

    def classify(a: UOp) -> list[tuple[UOp, UOp, UOp, UOp]]:
        out = []
        for block, inside, value in load([start + a * per + u * VEC for u in range(UNROLL)]):
            above = inside & (dense | (value > tau))
            out.append((block, value, above, inside & dense.logical_not() & value.eq(tau)))
        return out

    counts = UOp.alloc((2,), dtypes.int32, addrspace=AddrSpace.REG)
    counts = counts.after(counts[0].store(zero), counts[1].store(zero))
    a = UOp.range(run // per, 102)
    classified = classify(a)
    tally = counts.after(a)
    counts = counts.after(
        UOp.group(
            counts[0].store(tally[0].load() + _count([above for _, _, above, _ in classified])),
            counts[1].store(tally[1].load() + _count([equal for _, _, _, equal in classified])),
        ).end(a)
    )
    mine_above, mine_equal = counts[0].load(), counts[1].load()
    # inclusive prefix sums over the threads (Hillis-Steele, double-buffered in local memory)
    scan = UOp.alloc((2, 2, T), dtypes.int32, addrspace=AddrSpace.LOCAL)
    buf = scan.after(scan[0, 0, tid].store(mine_above), scan[0, 1, tid].store(mine_equal))
    p, off = 0, 1
    while off < T:
        prev = (tid - off).maximum(0)
        has = tid >= off
        g = buf[p, 0, tid].load() + has.where(buf[p, 0, prev].load(), zero)
        h = buf[p, 1, tid].load() + has.where(buf[p, 1, prev].load(), zero)
        buf = scan.after(scan[1 - p, 0, tid].store(g), scan[1 - p, 1, tid].store(h))
        p, off = 1 - p, off * 2
    before_above = buf[p, 0, tid].load() - mine_above
    before_equal = buf[p, 1, tid].load() - mine_equal
    need = topb - buf[p, 0, T - 1].load()  # equal scores to take, lowest items first
    base = before_above + before_equal.minimum(need)
    total = buf[p, 0, T - 1].load() + buf[p, 1, T - 1].load().minimum(need)

    written = UOp.alloc((2,), dtypes.int32, addrspace=AddrSpace.REG)
    written = written.after(written[0].store(zero), written[1].store(zero))
    a2 = UOp.range(run // per, 103)
    state = written.after(a2)
    taken, seen = state[0].load(), state[1].load()
    stores = []
    for block, value, above, equal in classify(a2):  # in item order
        take = above | (equal & (before_equal + seen < need))
        stores += emit(block, value, (base + taken).cast(dtypes.weakint), take)
        taken, seen = taken + take.where(one, zero), seen + equal.where(one, zero)
    return UOp.group(*stores, written[0].store(taken), written[1].store(seen)).end(a2), total


def _tail(sel: UOp, bb: UOp, row: UOp, tid: UOp, n: UOp, topb: int) -> UOp:
    """The list's last entry: the row's tail block (n, its first incomplete one), after its selected blocks."""
    return sel[bb, row, n.minimum(topb).valid(tid.eq(0))].store(n.cast(dtypes.int32))


@functools.cache
def _select(sel: UOp, scores: UOp, q_first: Any, rows: Any, kpool: int, topb: int) -> UOp:
    """On `_top`: each row's list, its best `topb` complete blocks in ascending order (all
    of them if it has no more), then its tail block. Rows past `rows` (padding) repeat the last valid row."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    B, R, _ = sel.shape
    few = R <= SELECT_FEW_ROWS
    T = SELECT_THREADS if few else THREADS
    bb, row = UOp.range(B, 0, AxisType.GLOBAL), UOp.range(R, 1, AxisType.GLOBAL)
    tid = UOp.range(T, 2, AxisType.LOCAL)
    srow = row.minimum(rows - 1)
    n = (q_first + srow + 1) // kpool  # this row's complete blocks

    def load(firsts: list[UOp]) -> list[Item]:
        # a row's scores start at a multiple of VEC (the cache's blocks are), so a load that starts below n is whole
        vecs = [_amd_load(scores[bb, srow, (f < n).where(f, 0)], VEC) for f in firsts]
        return [(f + k, f + k < n, vec[k]) for f, vec in zip(firsts, vecs, strict=True) for k in range(VEC)]

    def emit(block: UOp, value: UOp, slot: UOp, take: UOp) -> list[UOp]:
        return [sel[bb, row, slot.valid(take)].store(block.cast(dtypes.int32))]

    write, _ = _top(tid, T, n, load, n <= topb, topb, emit)
    tail = _tail(sel, bb, row, tid, n, topb)
    return UOp.group(write, tail).end(tid, row, bb).sink(arg=KernelInfo(name="qsa_select", opts_to_apply=()))


@functools.cache
def _select_chunks(
    cand: UOp, cand_score: UOp, scores: UOp, q_first: Any, rows: Any, kpool: int, topb: int, chunk: int
) -> UOp:
    """The first of a two-level selection: each row's best `topb` blocks of each run of `chunk` complete blocks, one
    workgroup to a run, ascending, into its `topb` slots of `cand` with their scores; slots past them score -1."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    B, R, _ = cand.shape
    bb, row = UOp.range(B, 0, AxisType.GLOBAL), UOp.range(R, 1, AxisType.GLOBAL)
    runs = ((q_first + rows) // kpool + chunk - 1) // chunk  # the last row's runs
    c, tid = UOp.range(runs, 3, AxisType.GLOBAL), UOp.range(SPLIT_THREADS, 2, AxisType.LOCAL)
    srow = row.minimum(rows - 1)
    first = c * chunk
    m = ((q_first + srow + 1) // kpool - first).maximum(0).minimum(chunk)  # the run's complete blocks

    def load(firsts: list[UOp]) -> list[Item]:
        vecs = [_amd_load(scores[bb, srow, first + (f < m).where(f, 0)], VEC) for f in firsts]
        return [(first + f + k, f + k < m, vec[k]) for f, vec in zip(firsts, vecs, strict=True) for k in range(VEC)]

    def emit(block: UOp, value: UOp, slot: UOp, take: UOp) -> list[UOp]:
        at = c * topb + slot
        return [
            cand[bb, row, at.valid(take)].store(block.cast(dtypes.int32)),
            cand_score[bb, row, at.valid(take)].store(value),
        ]

    write, total = _top(tid, SPLIT_THREADS, m, load, m <= topb, topb, emit, SPLIT_WAYS, SPLIT_PASSES)
    pads = []
    for i in range(-(-topb // SPLIT_THREADS)):
        slot = tid + i * SPLIT_THREADS
        pads.append(
            cand_score[bb, row, (c * topb + slot).valid((slot >= total) & (slot < topb))].store(
                UOp.const(-1.0, dtypes.float32)
            )
        )
    out = UOp.group(write, *pads).end(tid, c, row, bb)
    return out.sink(arg=KernelInfo(name="qsa_select_chunks", opts_to_apply=()))


@functools.cache
def _select_merge(
    sel: UOp, cand: UOp, cand_score: UOp, q_first: Any, rows: Any, kpool: int, topb: int, chunk: int
) -> UOp:
    """The second level: each row's list from its runs' best blocks (`_select_chunks`). Runs are in block order and
    each run's blocks ascend, so the candidates do too, and the best `topb` of the candidates, ties lowest first, are
    the row's best `topb` blocks: a block that `topb` others do not beat in the row does not lose in its run."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    B, R, _ = sel.shape
    bb, row = UOp.range(B, 0, AxisType.GLOBAL), UOp.range(R, 1, AxisType.GLOBAL)
    tid = UOp.range(SELECT_THREADS, 2, AxisType.LOCAL)
    srow = row.minimum(rows - 1)
    n = (q_first + srow + 1) // kpool
    items = (n + chunk - 1) // chunk * topb

    def load(firsts: list[UOp]) -> list[Item]:
        safe = [(f < items).where(f, 0) for f in firsts]
        blocks = [_amd_load(cand[bb, srow, i], VEC) for i in safe]
        values = [_amd_load(cand_score[bb, srow, i], VEC) for i in safe]
        return [
            (b[k], (f + k < items) & (v[k] >= 0), v[k])
            for f, b, v in zip(firsts, blocks, values, strict=True)
            for k in range(VEC)
        ]

    def emit(block: UOp, value: UOp, slot: UOp, take: UOp) -> list[UOp]:
        return [sel[bb, row, slot.valid(take)].store(block)]

    # a row of one run has its list already: its candidates are taken as they are
    dense = (n <= topb) | (n <= chunk)
    write, _ = _top(tid, SELECT_THREADS, items, load, dense, topb, emit, SPLIT_WAYS, SPLIT_PASSES)
    tail = _tail(sel, bb, row, tid, n, topb)
    return UOp.group(write, tail).end(tid, row, bb).sink(arg=KernelInfo(name="qsa_select_merge", opts_to_apply=()))


def select(iq: Tensor, blk: Tensor, q_first: Any, rows: Any, kpool: int, topb: int) -> Tensor:
    """`qsa.select` for Qwen4-35B-A3B: few-row calls score a block for every row in one thread (`_scores`), the
    selection runs on `_top` (`_select`), and past SPLIT_BLOCKS blocks a few-row call selects in two levels
    (`_select_chunks`, `_select_merge`)."""
    B, R = iq.shape[:2]
    scores = Tensor.empty(B, R, blk.shape[2], dtype=dtypes.float32, device=iq.device)
    kernel = _scores_mma if _scores_serve_mma(iq) else _scores
    fxn = functools.partial(kernel, q_first=q_first, rows=rows, kpool=kpool, topb=topb)
    scores = Tensor.custom_kernel(scores, _bound(iq, q_first, rows), blk, fxn=fxn)[0]
    sel = Tensor.empty(B, R, topb + 1, dtype=dtypes.int32, device=iq.device)
    blocks = int(blk.shape[2])
    if R <= SELECT_FEW_ROWS and blocks > SPLIT_BLOCKS:  # two levels: a row's runs of blocks on many workgroups
        runs = -(-blocks // SPLIT_BLOCKS)
        cand = Tensor.empty(B, R, runs * topb, dtype=dtypes.int32, device=iq.device)
        cand_score = Tensor.empty(B, R, runs * topb, dtype=dtypes.float32, device=iq.device)
        fxn = functools.partial(_select_chunks, q_first=q_first, rows=rows, kpool=kpool, topb=topb, chunk=SPLIT_BLOCKS)
        cand, cand_score = Tensor.custom_kernel(cand, cand_score, _bound(scores, q_first, rows), fxn=fxn)[:2]
        fxn = functools.partial(_select_merge, q_first=q_first, rows=rows, kpool=kpool, topb=topb, chunk=SPLIT_BLOCKS)
        return Tensor.custom_kernel(sel, _bound(cand, q_first, rows), cand_score, fxn=fxn)[0]
    fxn = functools.partial(_select, q_first=q_first, rows=rows, kpool=kpool, topb=topb)
    return Tensor.custom_kernel(sel, _bound(scores, q_first, rows), fxn=fxn)[0]


def _attention(block: Any, x: Tensor, start_pos: tuple[Any, ...]) -> Tensor:
    """`qsa._attention` for a Qwen4-35B-A3B attention block: its blocks' selection (`select`) and its output
    projection's tiled gemm (`tinyllm.qwen4.tg.kernels.gemm`: BF16 and F16 layers too)."""
    cfg, ind = block.config, block.indexer
    idx = ind.idx
    q, k, v = block.attn_q(x), block.attn_k(x), block.attn_v(x)
    if cfg.qk_norm and cfg.qk_norm != cfg.head_dim:
        q, k = block.attn_q_norm(q), block.attn_k_norm(k)
    B, T, _ = x.shape
    gate = proj = None
    if cfg.attn_output_gate:
        proj = q  # each head's query, then its output gate
        qg = q.reshape(B, T, cfg.n_heads, 2, cfg.head_dim)
        q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(B, T, cfg.n_heads * cfg.head_dim)
    q = q.reshape(B, T, cfg.n_heads, cfg.head_dim).transpose(1, 2)
    k = k.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
    v = v.reshape(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
    if cfg.qk_norm == cfg.head_dim:
        q, k = block.attn_q_norm(q), block.attn_k_norm(k)
    pos = start_pos[0]
    freqs = Tensor.stack(*(block.freqs_cis[p : p + T] for p in start_pos))
    q = llm_model.apply_rope(q[..., : cfg.rope_dim], freqs).cat(q[..., cfg.rope_dim :], dim=-1)
    k = llm_model.apply_rope(k[..., : cfg.rope_dim], freqs).cat(k[..., cfg.rope_dim :], dim=-1)
    assigned_kv = llm_model._update_cache(
        block.cache_kv.transpose(0, 1), Tensor.stack(k, v).transpose(0, 1), start_pos, 3
    ).transpose(0, 1)

    # the indexer: raw keys into its cache, block keys recomputed for the blocks this call fills, queries
    kpool, topb = idx.kpool, idx.top_k // idx.kpool
    kg = llm_model._update_cache(ind.cache_kg, ind.attn_k(x), start_pos, 1)
    R = int(x.max_shape[1])
    weight = ind.k_norm.weight.float()
    blk = update_block_keys(ind.cache_blk, kg, weight, block.freqs_cis, pos, T, R, ind.k_norm.eps, kpool)
    iq = ind.q_norm(ind.attn_q_b(x).reshape(B, T, idx.n_heads, idx.head_dim))
    iq = llm_model.apply_rope(iq.transpose(1, 2), freqs, idx.rope_interleave).transpose(1, 2)
    if isinstance(T, UOp):  # symbolic chunk: pad the rows to the static maximum; garbage rows are sliced off
        iq, q = iq.pad_to((B, R, idx.n_heads, idx.head_dim)), q.pad_to((B, cfg.n_heads, R, cfg.head_dim))
    sel = select(iq.float().contiguous(), blk, pos, T, kpool, topb)
    qg = _queries(block, proj, start_pos, T, R) if proj is not None else None
    attn = attend(q, assigned_kv, sel, pos, T, kpool, topb, qg)
    out = block.attn_output
    # the output projection reads its activations by tile when it is a layer of the tiled kernel (gemm.py)
    tiled = proj is not None and int(B) == 1 and cfg.head_dim % WARP_SIZE == 0
    ggml_type = gemm.takes_blocked(out, T, x.device) if tiled else None
    if ggml_type is not None and proj is not None:
        shape = gemm.blocked_shape(T, cfg.n_heads * cfg.head_dim)
        z = Tensor.empty(*shape, dtype=dtypes.half, device=x.device)
        fxn = functools.partial(_gated_out_kernel, heads=cfg.n_heads, dim=cfg.head_dim, tile=shape[2])
        z = Tensor.custom_kernel(z, attn, proj.float().reshape(T, -1), fxn=fxn)[0]
        return gemm.blocked_linear(out, ggml_type, z, T).reshape(B, T, -1)
    if isinstance(T, UOp):
        attn = attn[:, :, :T]
    attn = attn.transpose(1, 2).reshape(B, T, -1)
    return out(attn if gate is None else attn * gate.sigmoid())
