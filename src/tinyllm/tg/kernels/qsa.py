"""Qwen3.8-Flash-Next's sparse attention (QSA) on gfx11: each query reads at most 2,051 positions, whatever the
context, instead of the whole history.

A QSA layer's indexer scores blocks of 4 consecutive positions: a block's key is the mean of its 4 raw indexer
keys, RMS-normalised and rotated at the block's first position; its score for a query is the sum over the 4
indexer heads of relu(q_h . key) / sqrt(128). The query attends to its 512 best complete blocks and to its
incomplete block (the tail: positions from the last multiple of 4 up to itself). While it sees at most 512
complete blocks it takes them all, and the layer is dense causal attention.

tinygrad's path (`tinygrad.llm.model.Indexer`, `TransformerBlock._attention`) builds a mask over the whole cache
and runs its generic attention through it. At 16,000 positions that was 138 of a 196 ms decode step: about 11.5 ms
a layer, growing with every token (docs/04-qwen3.8-flash-next.md, section 12). It also pools, normalises and
rotates every block key of the configured context again on every call, and sorts all the blocks. Here, as in
Radiance's design (section 6), four kernels do it:

  block keys  the keys of the blocks this call's tokens fall in, computed once into a cache of block keys
              (float32, dimension-major so the scoring reads them coalesced). A block's key is recomputed while
              it fills, so it is final when its fourth token arrives; it is indexed by position and needs no
              checkpoint, like the raw keys it comes from.
  scores      one thread per (query, complete block) of the live history, not of the configured context.
  select      one workgroup per query: an exact top 512 in linear time. A 16-way search over the float bits finds
              the 512th largest score in 8 passes (scores are sums of relus, so never negative, and their bits order
              like their values); then every thread counts its contiguous run of blocks above it and equal to it, a
              prefix sum gives each thread where its blocks go, and they are written in ascending order. Equal
              scores at the threshold are taken lowest block first. A query that sees at most 512 blocks takes
              them all without reading a score. The list ends with the tail block.
  attention   paged attention over the list, 8 list entries (32 keys) per tile, on the matrix cores. It is
              `tinyllm.tg.kernels.decode_mma`'s tile loop with one query row per workgroup and the row a grid axis:
              each row gathers its own keys. Positions past the query (in its tail block) and entries past its list
              are masked, and their values are zeroed when loaded. A second kernel combines the splits.
  grouped     for prefill calls of GROUP_MIN_ROWS rows or more: consecutive rows' lists overlap, so groups of
              GROUP rows share their keys. One kernel merges a group's sorted lists into their union with, per
              entry, which rows listed it (binary searches and prefix sums in local memory set by the lists'
              length, not by the context); another runs
              the group's GROUP x 12 queries (12 query heads per KV head, three matrix tiles, no padding) over the
              union's tiles, each gathered once, with a key counting for a query when its row listed the block.
              On 16,384 tokens of code (`UD-Q4_K_XL`, 2,048-token calls) prefill went from 773 to 797 tok/s. A
              row's result depends on its group, which depends only on the call's own rows, so a request resumed
              from a checkpoint repeats the same calls and the same groups.

Selected blocks keep the scores' float32 rounding, so a near tie can resolve differently from tinygrad's sort
(and llama.cpp's); the selection itself is exact for the scores computed here.

Mirrors `TransformerBlock._attention` and `Indexer.__call__` at the pinned commit for what it replaces; re-check
on every tinygrad bump.
"""

from __future__ import annotations

import functools
import math
from typing import Any

from tinygrad import Tensor, UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.llm import model as llm_model
from tinygrad.llm.kernels.amd import (
    BLOCK_N,
    LANES_PER_WAVE_M,
    LANES_PER_WAVE_N,
    LDS_PAD,
    LOG2E,
    WARP_SIZE,
    WMMA_ACC,
    WMMA_ARG,
    WMMA_K,
    WMMA_M,
    WMMA_N,
    _amd_load,
    _is_cdna,
    _is_rdna4,
    _reg,
    _unbind,
    _wmma_fragment,
    amd_custom_kernels_supported,
    warp_reduce,
)
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import AxisType, KernelInfo, Ops

from tinyllm.tg.kernels import gemm
from tinyllm.tg.kernels.lanes import xor_reduce

THREADS = 256  # threads of a scoring or selection workgroup
SLOTS = WMMA_M  # a row's query heads of one KV head, padded to a matrix tile
WAVES_N = 4  # waves per attention workgroup: they share out the output dimensions
SPLITS_DECODE = 32  # workgroups a decoded row's tiles are dealt to, per KV head (at most 65 tiles)
SPLITS_PREFILL = 4  # the same for prefill rows, which fill the machine by themselves
SPLITS_LARGE, LARGE_ROWS = 1, 512  # from this many rows one workgroup takes all of a row's tiles: no partials
GROUPED = True  # prefill rows in groups sharing their keys (`_union`, `_attend_group`); off: one row a workgroup
GROUP, WAVES_D = 4, 2  # rows of a group; waves sharing out the output dimensions of the group attention
GROUP_MIN_ROWS = 64  # fewer rows (decode, the speculative verify) keep the one-row kernel
SCORES_MMA = True  # prefill scores on the matrix cores (`_scores_mma`), from rows of whole SCORE_TILE tiles
SCORE_TILE = 64  # rows and blocks of a workgroup's tile of scores
QUERIES = True  # prefill: the attention's queries normalised, rotated and laid out in one kernel (`_queries_kernel`)
TILE_REF = 40.0  # most a grouped tile's reference (its maximum) is held below the running maximum
GRID = {"head": 0, "split": 1, "row": 2}  # range ids of the attention kernel's grid axes
NO_SCORE = 0x7F800001  # the bits after +inf: no score is at least this
WAYS = 16  # intervals each pass of the threshold search splits its interval into
SEARCH_PASSES = 8  # passes that close the 2^31 span of the bits, 16 times narrower each
_enabled = False


def _ireg(shape: tuple[int, ...], value: int, dep: UOp | None = None) -> UOp:
    ret = UOp.alloc(shape, dtypes.int32, addrspace=AddrSpace.REG)
    return ret.after((ret if dep is None else ret.after(dep)).store(ret.const_like(value)))


def _int(x: int) -> UOp:
    return UOp.const(x, dtypes.int32)


def _list_len(q_pos: UOp, kpool: int, topb: int) -> UOp:
    """Entries of a query's list: its selected complete blocks, then its tail block if it has one."""
    return ((q_pos + 1) // kpool).minimum(topb) + ((q_pos + 1) % kpool).minimum(1)


@functools.cache
def _block_keys(
    blk: UOp, kg: UOp, weight: UOp, freqs: UOp, q_first: Any, rows: Any, most: int, eps: float, kpool: int
) -> UOp:
    """Keys of the blocks positions q_first .. q_first + rows - 1 fall in (at most `most`): mean of the raw keys,
    RMSNorm, rotary at the block's start."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    B, D, _ = blk.shape  # (batch, 128, blocks) float32
    rope = freqs.shape[1]  # cos for rope / 2 dimensions, then sin
    assert D == 4 * WARP_SIZE and rope == 2 * WARP_SIZE, "one wave per block: 4 dimensions a lane, rotary on 64"
    bb, nth = UOp.range(B, 0, AxisType.GLOBAL), UOp.range(most, 1, AxisType.GLOBAL)
    lane = UOp.range(WARP_SIZE, 2, AxisType.LOCAL)
    first = q_first // kpool
    inside = first + nth <= (q_first + rows - 1) // kpool
    block = inside.where(first + nth, first)
    dims = [lane + i * WARP_SIZE for i in range(4)]  # rotary pairs dimension d with d + 32
    xs = []
    for d in dims:
        total = kg[bb, block * kpool, d].load().cast(dtypes.float32)
        for j in range(1, kpool):
            total = total + kg[bb, block * kpool + j, d].load().cast(dtypes.float32)
        xs.append(total / kpool)
    sq = warp_reduce(sum((x * x for x in xs[1:]), xs[0] * xs[0]), full_wave=True)
    inv = (sq / D + eps).rsqrt()
    ys = [x * inv * weight[d].load() for x, d in zip(xs, dims, strict=True)]
    cos, sin = freqs[block * kpool, lane].load(), freqs[block * kpool, lane + WARP_SIZE].load()
    out = [ys[0] * cos - ys[1] * sin, ys[1] * cos + ys[0] * sin, ys[2], ys[3]]
    stores = [blk[bb, d, block.valid(inside)].store(o) for o, d in zip(out, dims, strict=True)]
    return UOp.group(*stores).end(lane, nth, bb).sink(arg=KernelInfo(name="qsa_block_keys", opts_to_apply=()))


@functools.cache
def _scores(out: UOp, iq: UOp, blk: UOp, q_first: Any, rows: Any, kpool: int, topb: int) -> UOp:
    """Score of every complete block of the last row's history, for each valid row."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    B, _, H, D = iq.shape  # (batch, rows, heads, 128) float32
    n_last = (q_first + rows) // kpool  # complete blocks the last row sees
    chunks = (n_last + THREADS - 1) // THREADS
    bb, row = UOp.range(B, 0, AxisType.GLOBAL), UOp.range(rows, 1, AxisType.GLOBAL)
    chunk, tid = UOp.range(chunks, 2, AxisType.GLOBAL), UOp.range(THREADS, 3, AxisType.LOCAL)
    block = chunk * THREADS + tid
    inside = block < n_last
    safe = inside.where(block, 0)
    keys = [blk[bb, d, safe].load() for d in range(D)]
    total = UOp.const(0, dtypes.float32)
    for h in range(H):
        dot = iq[bb, row, h, 0].load() * keys[0]
        for d in range(1, D):
            dot = dot + iq[bb, row, h, d].load() * keys[d]
        total = total + dot.maximum(0) * D**-0.5
    store = out[bb, row, block.valid(inside)].store(total)
    return store.end(tid, chunk, row, bb).sink(arg=KernelInfo(name="qsa_scores", opts_to_apply=()))


@functools.cache
def _scores_mma(out: UOp, iq: UOp, blk: UOp, q_first: Any, rows: Any, kpool: int, topb: int) -> UOp:
    """`_scores` on the matrix cores, as float32 as theirs: a workgroup takes SCORE_TILE rows x SCORE_TILE blocks,
    a wave 16 rows. The tile's keys go into local memory once, blocks x dims, each value as two fp16 parts (high,
    then what the high part misses), and the queries are split the same way in registers; each product is three
    matrix operations (high x high, high x low, low x high: 22 bits of each factor, products exact in fp32), summed
    in fp32. The old kernel read a block's 128 keys again for every row, from L2 (4.8 GB a layer at 2,048 rows and
    16k positions). Tiles of blocks that no row of the tile sees do no work (their scores are not read)."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    B, R, H, D = iq.shape  # (batch, padded rows, heads, 128) float32
    TR = TB = SCORE_TILE
    waves, TBw, KS = TR // 16, TB // 16, D // 16
    threads = waves * WARP_SIZE
    assert R % TR == 0 and D % 32 == 0 and TB * D // 2 % threads == 0
    n_last = (q_first + rows) // kpool  # complete blocks the last row sees
    bb = UOp.range(B, 0, AxisType.GLOBAL)
    rt = UOp.range((rows + TR - 1) // TR, 1, AxisType.GLOBAL)
    bt = UOp.range((n_last + TB - 1) // TB, 2, AxisType.GLOBAL)
    wave, lane = UOp.range(waves, 3, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    tid = wave * WARP_SIZE + lane
    col, lane_group = lane % 16, lane // 16
    first_block = bt * TB
    # the tile's keys: a thread takes two dims of one block (a wave reads 32 consecutive blocks of a dim's row)
    K_hi = UOp.alloc((TB, D + LDS_PAD * 2), dtypes.half, addrspace=AddrSpace.LOCAL)
    K_lo = UOp.alloc((TB, D + LDS_PAD * 2), dtypes.half, addrspace=AddrSpace.LOCAL)
    stores = []
    for i in range(TB * D // 2 // threads):
        item = tid + i * threads
        b, d = item % TB, (item // TB) * 2
        live = first_block + b < n_last
        for e in range(2):
            x = blk[bb, d + e, live.where(first_block + b, 0)].load()
            hi = x.cast(dtypes.half)
            lo = (x - hi.cast(dtypes.float32)).cast(dtypes.half)
            stores += [K_hi[b, d + e].store(hi), K_lo[b, d + e].store(lo)]
    k_hi, k_lo = K_hi.after(*stores), K_lo.after(*stores)
    # the tile does work when its last valid row sees its first block
    last_row = (rt * TR + TR - 1).minimum(rows - 1)
    needed = first_block < (q_first + last_row + 1) // kpool
    totals = [UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG) for _ in range(TBw)]
    totals = [t.after(t.store(t.const_like(0))) for t in totals]
    head = UOp.range(needed.where(H, 0), 10)
    accs = [UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG) for _ in range(TBw)]
    accs = [a.after(a.after(head).store(a.const_like(0))) for a in accs]
    ks = UOp.range(KS, 11)
    row = rt * TR + wave * 16 + col  # this lane's row of the A fragments
    q = [iq[bb, row, head, ks * 16 + e].load() for e in range(16)]
    q_hi = [x.cast(dtypes.half) for x in q]
    q_lo = [(x - h.cast(dtypes.float32)).cast(dtypes.half) for x, h in zip(q, q_hi, strict=True)]
    a_hi, a_lo = UOp.stack(*q_hi), UOp.stack(*q_lo)
    values = [a.after(ks) for a in accs]
    for j in range(TBw):
        b_hi = UOp.stack(*(k_hi[j * 16 + col, ks * 16 + e].load() for e in range(16)))
        b_lo = UOp.stack(*(k_lo[j * 16 + col, ks * 16 + e].load() for e in range(16)))
        v = UOp.wmma(a_hi, b_hi, values[j], WMMA_ARG[0], 32)
        v = UOp.wmma(a_hi, b_lo, v, WMMA_ARG[0], 32)
        values[j] = UOp.wmma(a_lo, b_hi, v, WMMA_ARG[0], 32)
    step = UOp.group(*(accs[j].store(values[j]) for j in range(TBw))).end(ks)
    done = [a.after(step) for a in accs]
    relu_add = UOp.group(
        *(
            totals[j][v].store(totals[j].after(head)[v].load() + done[j][v].load().maximum(0))
            for j in range(TBw)
            for v in range(8)
        )
    ).end(head)
    finals = [t.after(relu_add) for t in totals]
    # lane l holds rows 2v + l // 16 of block column l % 16 of each 16 x 16 tile
    out_stores = []
    for j in range(TBw):
        block = first_block + j * 16 + col
        inside = block < n_last
        for v in range(8):
            r = rt * TR + wave * 16 + 2 * v + lane_group
            out_stores.append(out[bb, r, block.valid(inside)].store(finals[j][v].load() * D**-0.5))
    sink = UOp.group(*out_stores).end(wave, lane).end(bb, rt, bt)
    return sink.sink(arg=KernelInfo(name="qsa_scores_mma", opts_to_apply=()))


def _scores_serve_mma(iq: Tensor) -> bool:
    """Prefill calls the matrix-core scores take: whole SCORE_TILE tiles of rows, 128-dimensional keys, gfx11."""
    R, D = int(iq.shape[1]), int(iq.shape[3])
    dev = iq.device
    if not SCORES_MMA or R % SCORE_TILE or D != 128 or not isinstance(dev, str):
        return False
    return amd_custom_kernels_supported(dev) and not _is_rdna4(dev) and not _is_cdna(dev)


@functools.cache
def _select(sel: UOp, scores: UOp, q_first: Any, rows: Any, kpool: int, topb: int) -> UOp:
    """Each row's list: its best `topb` complete blocks in ascending order (all of them if it has no more), then
    its tail block. Rows past `rows` (padding) repeat the last valid row."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    B, R, _ = sel.shape
    waves = THREADS // WARP_SIZE
    bb, row = UOp.range(B, 0, AxisType.GLOBAL), UOp.range(R, 1, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 2, AxisType.LOCAL)
    wave = tid // WARP_SIZE
    srow = row.minimum(rows - 1)
    n = (q_first + srow + 1) // kpool  # this row's complete blocks
    dense = n <= topb
    one, zero = _int(1), _int(0)

    # the largest threshold that at least topb scores reach, as float bits: lo reaches it, hi does not. Each pass
    # counts the scores reaching WAYS - 1 thresholds evenly spaced between them and keeps the interval where the
    # count drops below topb, so the bits' 2^31 span closes in SEARCH_PASSES passes over the scores
    lohi = UOp.alloc((2,), dtypes.int32, addrspace=AddrSpace.REG)
    lohi = lohi.after(lohi[0].store(zero), lohi[1].store(_int(NO_SCORE)))
    it = UOp.range(dense.where(0, SEARCH_PASSES), 100)
    cur = lohi.after(it)
    lo, hi = cur[0].load(), cur[1].load()
    stride = (hi - lo + (WAYS - 1)) // WAYS
    marks = [(lo + stride * i).minimum(hi) for i in range(1, WAYS)]
    thresholds = [m.bitcast(dtypes.float32) for m in marks]
    cnt = _ireg((WAYS - 1,), 0, it)
    j = UOp.range((n + THREADS - 1) // THREADS, 101)
    e = j * THREADS + tid
    ok = e < n
    value = scores[bb, srow, ok.where(e, 0)].load()
    tally = cnt.after(j)
    cnt = cnt.after(
        UOp.group(
            *[cnt[i].store(tally[i].load() + (ok & (value >= t)).where(one, zero)) for i, t in enumerate(thresholds)]
        ).end(j)
    )
    wave_sums = UOp.alloc((waves, WAYS - 1), dtypes.int32, addrspace=AddrSpace.LOCAL)
    wave_sums = wave_sums.after(
        *[wave_sums[wave, i].store(warp_reduce(cnt[i].load(), Ops.ADD, full_wave=True)) for i in range(WAYS - 1)]
    )
    totals = [sum((wave_sums[w, i].load() for w in range(1, waves)), wave_sums[0, i].load()) for i in range(WAYS - 1)]
    # the counts fall as the thresholds rise: the marks with enough scores are the first `reached`
    reached = sum(((t >= topb).where(one, zero) for t in totals[1:]), (totals[0] >= topb).where(one, zero))
    new_lo = functools.reduce(lambda acc, im: reached.eq(im[0]).where(im[1], acc), enumerate(marks, 1), lo)
    new_hi = functools.reduce(lambda acc, im: reached.eq(im[0]).where(im[1], acc), enumerate(marks), hi)
    step = UOp.group(lohi[0].store(new_lo), lohi[1].store(new_hi)).end(it)
    tau = dense.where(UOp.const(-1.0, dtypes.float32), lohi.after(step)[0].load().bitcast(dtypes.float32))

    # each thread's contiguous run of blocks: how many are above the threshold and how many equal it
    run = (n + THREADS - 1) // THREADS
    start = tid * run

    def classify(a: UOp) -> tuple[UOp, UOp, UOp]:
        idx = start + a
        inside = idx < n
        value = scores[bb, srow, inside.where(idx, 0)].load()
        above = inside & (dense | (value > tau))
        return idx, above, inside & dense.logical_not() & value.eq(tau)

    counts = UOp.alloc((2,), dtypes.int32, addrspace=AddrSpace.REG)
    counts = counts.after(counts[0].store(zero), counts[1].store(zero))
    a = UOp.range(run, 102)
    _, above, equal = classify(a)
    tally = counts.after(a)
    counts = counts.after(
        UOp.group(
            counts[0].store(tally[0].load() + above.where(one, zero)),
            counts[1].store(tally[1].load() + equal.where(one, zero)),
        ).end(a)
    )
    mine_above, mine_equal = counts[0].load(), counts[1].load()
    # inclusive prefix sums over the threads (Hillis-Steele, double-buffered in local memory)
    scan = UOp.alloc((2, 2, THREADS), dtypes.int32, addrspace=AddrSpace.LOCAL)
    buf = scan.after(scan[0, 0, tid].store(mine_above), scan[0, 1, tid].store(mine_equal))
    p, off = 0, 1
    while off < THREADS:
        prev = (tid - off).maximum(0)
        has = tid >= off
        g = buf[p, 0, tid].load() + has.where(buf[p, 0, prev].load(), zero)
        h = buf[p, 1, tid].load() + has.where(buf[p, 1, prev].load(), zero)
        buf = scan.after(scan[1 - p, 0, tid].store(g), scan[1 - p, 1, tid].store(h))
        p, off = 1 - p, off * 2
    before_above = buf[p, 0, tid].load() - mine_above
    before_equal = buf[p, 1, tid].load() - mine_equal
    need = topb - buf[p, 0, THREADS - 1].load()  # equal scores to take, lowest blocks first
    base = before_above + before_equal.minimum(need)

    written = UOp.alloc((2,), dtypes.int32, addrspace=AddrSpace.REG)
    written = written.after(written[0].store(zero), written[1].store(zero))
    a2 = UOp.range(run, 103)
    idx, above, equal = classify(a2)
    state = written.after(a2)
    taken, seen = state[0].load(), state[1].load()
    take = above | (equal & (before_equal + seen < need))
    slot = (base + taken).cast(dtypes.weakint)
    write = UOp.group(
        sel[bb, row, slot.valid(take)].store(idx.cast(dtypes.int32)),
        written[0].store(taken + take.where(one, zero)),
        written[1].store(seen + equal.where(one, zero)),
    ).end(a2)
    tail = sel[bb, row, n.minimum(topb).valid(tid.eq(0))].store(n.cast(dtypes.int32))
    return UOp.group(write, tail).end(tid, row, bb).sink(arg=KernelInfo(name="qsa_select", opts_to_apply=()))


@functools.cache
def _union(ulist: UOp, umask: UOp, ulen: UOp, sel: UOp, q_first: Any, rows: Any, kpool: int, topb: int) -> UOp:
    """For each group of GROUP consecutive rows: the union of their lists, ascending (`ulist`, `ulen` entries), and
    for each entry the rows that listed it (`umask`, bit i for row i of the group). Padding rows repeat the last
    valid row's list (`_select`), so they list what it lists.

    A list is ascending and names each block once, so the union is a merge of GROUP sorted lists of at most
    topb + 1 entries, and its local memory is set by them (32 KiB), whatever the context or the position.
    A block belongs to the first list that holds it. An entry's place in the union is the number of distinct
    blocks below it: over the lists, the blocks each one owns below the entry's block (a binary search for where
    the block falls in that list, then a prefix sum of the entries it owns). Its mark has bit j where list j holds
    the block.

    No store is gated: tinygrad simplifies a gated store's address and value under the gate, and here both hold the
    prefix sums, so it would copy the whole scan once per gate. Every list holding a block finds the same place and
    mark for it and writes them. Positions past a list's end hold `past`, above any block: their place is the
    union's length, which they write to `ulen[..., 0]` and, with a meaningless mark, to the spare entry after the
    union (`ulist` has one more entry than a union can fill). Real entries write `ulen[..., 1]`, which nothing
    reads."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    B, R, L = sel.shape  # L = topb + 1
    bb, grp = UOp.range(B, 0, AxisType.GLOBAL), UOp.range(R // GROUP, 1, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 2, AxisType.LOCAL)
    one, zero, past = _int(1), _int(0), _int(2**31 - 1)
    lens = [_list_len(q_first + (grp * GROUP + i).minimum(rows - 1), kpool, topb) for i in range(GROUP)]
    per = (L + 1 + THREADS - 1) // THREADS  # positions a thread takes in each list: they reach past every list's end
    width = THREADS * per

    # the lists, with `past` from each one's length to `width`
    lst = UOp.alloc((GROUP, width), dtypes.int32, addrspace=AddrSpace.LOCAL)
    loads = []
    for i in range(GROUP):
        for j in range(per):
            e = tid + j * THREADS
            ok = e < lens[i]
            loads.append(lst[i, e].store(ok.where(sel[bb, grp * GROUP + i, ok.where(e, 0)].load(), past)))
    lst = lst.after(*loads)
    steps = [1 << b for b in range(L.bit_length() - 1, -1, -1)]

    def below(j: int, v: UOp) -> UOp:
        """How many entries of list j are less than v (its first L positions hold all of them)."""
        pos = UOp.const(0, dtypes.weakint)
        for step in steps:
            at = pos + (step - 1)
            ok = at < L
            pos = (ok & (lst[j, ok.where(at, 0)].load() < v)).where(pos + step, pos)
        return pos

    # each thread a run of `per` positions of every list
    start = tid * per
    entries = []  # (list, position, block, owned, {other list: (entries below, holds it)})
    counts = []
    for i in range(GROUP):
        owned_here = zero
        for a in range(per):
            k = start + a
            v = lst[i, k].load()
            others = {}
            for j in range(GROUP):
                if j != i:
                    at = below(j, v)
                    others[j] = (at, lst[j, at].load().eq(v))
            owned = functools.reduce(lambda acc, j: acc & others[j][1].logical_not(), range(i), v < past)
            entries.append((i, k, v, owned, others))
            owned_here = owned_here + owned.where(one, zero)
        counts.append(owned_here)

    # owned entries before each thread's run, per list (inclusive Hillis-Steele scan, double-buffered)
    scan = UOp.alloc((2, GROUP, THREADS), dtypes.int32, addrspace=AddrSpace.LOCAL)
    buf = scan.after(*[scan[0, i, tid].store(counts[i]) for i in range(GROUP)])
    p, off = 0, 1
    while off < THREADS:
        prev, has = (tid - off).maximum(0), tid >= off
        nxt = [buf[p, i, tid].load() + has.where(buf[p, i, prev].load(), zero) for i in range(GROUP)]
        buf = scan.after(*[scan[1 - p, i, tid].store(nxt[i]) for i in range(GROUP)])
        p, off = 1 - p, off * 2

    # owned_below[i, k]: the entries list i owns among its first k
    owned_below = UOp.alloc((GROUP, width), dtypes.int32, addrspace=AddrSpace.LOCAL)
    stores, before = [], []
    for i in range(GROUP):
        acc = buf[p, i, tid].load() - counts[i]
        for a in range(per):
            _, k, _, owned, _ = entries[i * per + a]
            stores.append(owned_below[i, k].store(acc))
            before.append(acc)
            acc = acc + owned.where(one, zero)
    owned_below = owned_below.after(*stores)

    writes = []
    for (i, _, v, _, others), mine in zip(entries, before, strict=True):
        place = sum((owned_below[j, at].load() for j, (at, _) in others.items()), mine)
        mark = sum((held.where(_int(1 << j), zero) for j, (_, held) in others.items()), _int(1 << i))
        slot = place.cast(dtypes.weakint)
        writes += [ulist[bb, grp, slot].store(v), umask[bb, grp, slot].store(mark)]
        writes.append(ulen[bb, grp, v.eq(past).where(0, 1)].store(place))
    return UOp.group(*writes).end(tid, grp, bb).sink(arg=KernelInfo(name="qsa_union", opts_to_apply=()))


@functools.cache
def _attend_group(
    o: UOp, q: UOp, cache: UOp, ulist: UOp, umask: UOp, ulen: UOp, q_first: Any, rows: Any, kpool: int, rdna4: bool
) -> UOp:
    """Attention of a group of GROUP rows over the union of their lists (`_union`), one workgroup per (KV head,
    group): each union tile of BLOCK_N keys is gathered once for the group's GROUP x (query heads of the KV head)
    queries, packed into matrix tiles. A key counts for a query when the query's row listed its block and it is not
    past the query.

    A pair of waves takes a matrix tile of queries. Each wave holds its queries over half the dims in registers for
    the whole sweep and scores both 16-key halves of a key tile with them (two independent chains); the pair adds
    the halves through local memory, each wave keeping its own 16 keys, and splits the output dims for P.V, which
    accumulates straight into the output registers. A tile's probabilities are taken against its own maximum:
    against the running one, their fp16 rounding made the output 40% less accurate. The output registers and the
    sum are kept against the last tile's maximum (`m_a`), and TILE_REF bounds how far a tile's reference falls below
    the running maximum, so they cannot overflow. The result is normalised here (one workgroup sees all of a group's
    keys)."""
    q_first, rows = _unbind(q_first), _unbind(rows)
    BKV, RQ, D = q.shape  # (batch * KV heads, rows * heads per KV head, head size) half
    _, B, H_KV, N, cache_dim = cache.shape
    _, H, R, _ = o.shape
    HG = H // H_KV
    QM = GROUP * HG
    WM = QM // WMMA_M  # waves along the queries
    assert QM % WMMA_M == 0 and R % GROUP == 0 and RQ == R * HG and cache_dim == D and D % (8 * WAVES_D) == 0
    k, v = cache[0].reshape(B * H_KV, N * D), cache[1].reshape(B * H_KV, N * D)
    threads = WARP_SIZE * WM * WAVES_D
    TM, TN = WMMA_M // LANES_PER_WAVE_M, BLOCK_N // LANES_PER_WAVE_N
    TD, SCALE = D // (WAVES_D * LANES_PER_WAVE_N), 1 / math.sqrt(D)
    entries, maxu = BLOCK_N // kpool, int(ulist.shape[2])
    KS, CHUNKS = D // (WAVES_D * WMMA_K), BLOCK_N * D // 8  # k-steps of a wave's share of the dims; 8-value chunks
    assert TN == WAVES_D == 2, "a wave pair: each wave scores both 16-key matrix tiles over half the dims"
    block_bh, grp = UOp.range(BKV, 0, AxisType.GLOBAL), UOp.range(R // GROUP, 1, AxisType.GLOBAL)
    wave_m, wave_n = UOp.range(WM, 2, AxisType.LOCAL), UOp.range(WAVES_D, 3, AxisType.LOCAL)
    lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
    tid = (wave_m * WAVES_D + wave_n) * WARP_SIZE + lane
    lane_m, lane_n = lane // LANES_PER_WAVE_N, lane % LANES_PER_WAVE_N
    b, kv_head = block_bh // H_KV, block_bh % H_KV
    n_u = ulen[b, grp, 0].load().cast(dtypes.weakint).maximum(0).minimum(maxu)
    last_pos = q_first + (grp * GROUP + GROUP - 1).minimum(rows - 1)  # keys past it are not written yet
    # the wave's 16 queries over its half of the dims, held for the whole sweep: lane_n's query, k-step by k-step
    q_src = q.reshape(BKV, R // GROUP, WM, WMMA_M, WAVES_D, KS, WMMA_K)[block_bh, grp, wave_m, lane_n, wave_n]
    q_reg = UOp.alloc((KS, WMMA_K), dtypes.half, addrspace=AddrSpace.REG)
    q_reg = q_reg.after(q_reg.store(q_src))
    # one buffer for the K tile (keys x dims), then the V tile (dims x keys): QK is done before V is copied
    KV = UOp.alloc((max(BLOCK_N * (D + LDS_PAD), D * (BLOCK_N + LDS_PAD)),), dtypes.half, addrspace=AddrSpace.LOCAL)
    K_lds = KV[: BLOCK_N * (D + LDS_PAD)].reshape(BLOCK_N, D + LDS_PAD)[:, :D]
    V_lds = KV[: D * (BLOCK_N + LDS_PAD)].reshape(D, BLOCK_N + LDS_PAD)[:, :BLOCK_N]
    acc, m_i, l_i = _reg((TM, TD), 0), _reg((TM,), -math.inf), _reg((TM,), 0)
    m_a = _reg((TM,), -math.inf)  # the maximum acc and l_i are kept against (the last tile's reference)
    tile = UOp.range((n_u + entries - 1) // entries, 100)

    def entry_of(kidx: UOp) -> tuple[UOp, UOp, UOp]:
        """(listed, union entry, position) of key kidx of this tile."""
        entry = tile * entries + kidx // kpool
        listed = entry < n_u
        safe = listed.where(entry, 0)
        pos = ulist[b, grp, safe].load().cast(dtypes.weakint) * kpool + kidx % kpool
        return listed, safe, pos

    def copy_keys(target: Any) -> list[UOp]:
        """The K tile, keys x dims: a wave reads a key's 512 contiguous bytes (values of unwritten keys only meet
        masked scores)."""
        stores = []
        for c in range(-(-CHUNKS // threads)):
            chunk = tid + c * threads
            ok = chunk < CHUNKS
            key, d0 = (chunk // (D // 8)).minimum(BLOCK_N - 1), (chunk % (D // 8)) * 8
            listed, _, pos = entry_of(key)
            live = listed & (pos <= last_pos)
            vec = _amd_load(k[block_bh, live.where(pos, 0) * D + d0], 8)
            for e in range(8):
                stores.append(target[key.valid(ok) if CHUNKS % threads else key, d0 + e].store(vec[e]))
        return stores

    def copy_values(target: Any) -> list[UOp]:
        """The V tile, dims x keys, with values of keys not yet written zeroed. A thread takes 8 dims of two adjacent
        keys, so its two values of a dim fill one dword; a wave's 16 lanes of a dim chunk take the tile's 16 key
        pairs (16 consecutive dwords of a row) and its other 16 lanes the next chunk, 8 rows on (another 16 banks).
        One 16-bit store a value with a wave's lanes on rows 8 apart put every lane of a store on the same banks."""
        pairs = BLOCK_N // 2
        units = pairs * (D // 8)
        stores = []
        for c in range(-(-units // threads)):
            unit = tid + c * threads
            ok = unit < units
            pair, d0 = unit % pairs, (unit // pairs).minimum(D // 8 - 1) * 8
            vals = []
            for h in range(2):
                listed, _, pos = entry_of(pair * 2 + h)
                live = listed & (pos <= last_pos)
                vec = _amd_load(v[block_bh, live.where(pos, 0) * D + d0], 8)
                vals.append([live.where(vec[e], vec[e].const_like(0)) for e in range(8)])
            for e in range(8):
                for h in range(2):
                    key = pair * 2 + h
                    stores.append(target[d0 + e, key.valid(ok) if units % threads else key].store(vals[h][e]))
        return stores

    K_tile = K_lds.after(*copy_keys(K_lds.after(tile)))
    # each wave scores both 16-key matrix tiles of the key tile over its half of the dims (two independent chains),
    # then keeps the one of its own keys (wave_n) and hands the other half-sum to its partner through local memory;
    # the pair splits the output dimensions for PV
    S_part = _reg((TN, TM), 0, tile)
    k_qk, kt = UOp.range(KS, 101), UOp.range(TN, 200)
    S_frag = S_part[kt]
    k_frag = K_tile.reshape(TN, WMMA_N, WAVES_D, KS, WMMA_K)[kt, lane_n, wave_n, k_qk]
    q_frag, k_frag = (_wmma_fragment(f, lane, rdna4) for f in (q_reg[k_qk], k_frag))
    S_part = S_part.after(S_frag.store(UOp.wmma(q_frag, k_frag, S_frag.after(k_qk), *WMMA_ARG)).end(kt).end(k_qk))
    X_lds = UOp.alloc((WM, WAVES_D, TM, WARP_SIZE), dtypes.float, addrspace=AddrSpace.LOCAL)
    rh = UOp.range(TM, 210)
    own = wave_n.eq(0)
    # one barrier: the half-sums are written and every wave is done reading the K tile, which V overwrites
    qk = X_lds[wave_m, wave_n, rh, lane].store(own.where(S_part[1, rh], S_part[0, rh])).end(rh).barrier()
    X_tile = X_lds.after(qk)
    S_reg, rs = UOp.alloc((TM, 1), dtypes.float, addrspace=AddrSpace.REG), UOp.range(TM, 220)
    half_sum = own.where(S_part[0, rs], S_part[1, rs]) + X_tile[wave_m, 1 - wave_n, rs, lane].load()
    S_reg = S_reg.after(S_reg[rs, 0].store(half_sum * SCALE).end(rs))

    def query_index(rm: UOp | int) -> UOp:
        """This lane's query rm, as an index into the group's queries."""
        return wave_m * WMMA_M + (lane_m * TM + rm if rdna4 else rm * LANES_PER_WAVE_M + lane_m)

    def query(rm: UOp | int) -> tuple[UOp, UOp]:
        """(row of the group, query head) of this lane's query rm."""
        ql = query_index(rm)
        return ql // HG, ql % HG

    rm = UOp.range(TM, 250)
    r_in, _ = query(rm)
    q_pos = q_first + (grp * GROUP + r_in).minimum(rows - 1)
    listed, entry, pos = entry_of(wave_n * LANES_PER_WAVE_N + lane_n)
    member = ((umask[b, grp, entry].load() >> r_in.cast(dtypes.int32)) & 1).eq(1)
    attended = listed & member & (pos <= q_pos)
    masked = attended.where(S_reg[rm, 0], S_reg[rm, 0].const_like(-math.inf))
    S_reg = S_reg.after(S_reg[rm, 0].store(masked).end(rm))
    # the row maxima over this wave's keys, then over the pair's, exchanged through local memory
    m_part, ri_w = _reg((TM,), -math.inf, tile), UOp.range(TM, 270)
    m_part = m_part.after(m_part[ri_w].store(xor_reduce(S_reg[ri_w, 0], op=Ops.MAX)).end(ri_w))
    M_lds = UOp.alloc((WAVES_D, QM), dtypes.float, addrspace=AddrSpace.LOCAL)
    rw = UOp.range(TM, 272)
    M_tile = M_lds.after(M_lds[wave_n, query_index(rw)].store(m_part[rw]).end(rw))
    m_ij, rx = _reg((TM,), -math.inf, tile), UOp.range(TM, 274)
    pair_max = M_tile[0, query_index(rx)].load()
    for w in range(1, WAVES_D):
        pair_max = pair_max.maximum(M_tile[w, query_index(rx)].load())
    m_ij = m_ij.after(m_ij[rx].store(pair_max).end(rx))
    # probabilities against the running maximum with this tile's, so their products accumulate into acc (a union tile
    # can hold no key of a row: with no key seen yet both maxima are -inf, and -inf - -inf would make the rescaling
    # NaN; clamped, the rescale and the tile's probabilities are both 0)
    m_new, rn = _reg((TM,), -math.inf, tile), UOp.range(TM, 276)
    m_new = m_new.after(m_new[rn].store(m_i[rn].maximum(m_ij[rn]).maximum(-1e30)).end(rn))
    m_ref, rq = _reg((TM,), -math.inf, tile), UOp.range(TM, 277)
    m_ref = m_ref.after(m_ref[rq].store(m_ij[rq].maximum(m_new[rq] - TILE_REF)).end(rq))
    S_reg = S_reg.after(S_reg.store(((S_reg - m_ref.reshape(TM, 1)) * LOG2E).exp2()))
    p_part, ri_ws = _reg((TM,), 0, tile), UOp.range(TM, 295)
    p_part = p_part.after(p_part[ri_ws].store(xor_reduce(S_reg[ri_ws, 0])).end(ri_ws))
    # one probability tile for the pair: this wave writes its keys' columns, and its rows' partial sums
    P_lds = UOp.alloc((QM, BLOCK_N), dtypes.half, addrspace=AddrSpace.LOCAL)
    L_lds = UOp.alloc((WAVES_D, QM), dtypes.float, addrspace=AddrSpace.LOCAL)
    rp, rl = UOp.range(TM, 296), UOp.range(TM, 297)
    key = wave_n * LANES_PER_WAVE_N + lane_n
    P_store = P_lds[query_index(rp), key].store(S_reg[rp, 0].cast(dtypes.half)).end(rp)
    L_store = L_lds[wave_n, query_index(rl)].store(p_part[rl]).end(rl)
    # values of keys not yet written are zeroed: garbage times a zero probability need not be zero
    V_store = copy_values(V_lds.after(qk))
    P_tile = P_lds.after(P_store, L_store, *V_store)
    V_tile = V_lds.after(P_store, L_store, *V_store)
    L_tile = L_lds.after(P_store, L_store, *V_store)
    ri4, rj4 = UOp.range(TM, 330), UOp.range(TD, 331)
    p_sum = L_tile[0, query_index(ri4)].load()
    for w in range(1, WAVES_D):
        p_sum = p_sum + L_tile[w, query_index(ri4)].load()
    up_val = ((m_a[ri4] - m_ref[ri4]) * LOG2E).exp2()
    correction = UOp.group(
        acc[ri4, rj4].store(up_val * acc[ri4, rj4]).end(rj4),
        l_i[ri4].store(up_val * l_i[ri4] + p_sum),
        m_i[ri4].store(m_new[ri4]),
        m_a[ri4].store(m_ref[ri4]),
    ).end(ri4)
    acc, l_i, m_i, m_a = acc.after(correction), l_i.after(correction), m_i.after(correction), m_a.after(correction)
    k_pv, tm2, tn2 = UOp.range(BLOCK_N // WMMA_K, 400), UOp.range(TM // WMMA_ACC, 401), UOp.range(TD, 402)
    pv_frag = acc.reshape(TM // WMMA_ACC, WMMA_ACC, TD).permute(0, 2, 1)[tm2, tn2]
    p_frag = P_tile.reshape(WM, TM // WMMA_ACC, WMMA_M, BLOCK_N // WMMA_K, WMMA_K)[wave_m, tm2, lane_n, k_pv]
    v_frag = V_tile.reshape(WAVES_D, TD, WMMA_N, BLOCK_N // WMMA_K, WMMA_K)[wave_n, tn2, lane_n, k_pv]
    p_frag, v_frag = (_wmma_fragment(f, lane, rdna4) for f in (p_frag, v_frag))
    pv_done = pv_frag.store(UOp.wmma(p_frag, v_frag, pv_frag.after(k_pv), *WMMA_ARG)).end(tm2, tn2).end(k_pv)
    tile_end = pv_done.end(tile)
    acc, l_i = acc.after(tile_end), l_i.after(tile_end)
    stores = []
    for rm_ in range(TM):
        r_in_, head = query(rm_)
        inv = 1 / l_i[rm_].load()
        for td in range(TD):
            dim = (wave_n * TD + td) * WMMA_N + lane_n
            stores.append(o[b, kv_head * HG + head, grp * GROUP + r_in_, dim].store(acc[rm_, td].load() * inv))
    flops = 4 * BKV * R * HG * maxu * kpool * D  # the most a launch can do: every union entry for every query
    estimates = Estimates(ops=flops, lds=flops // 8, mem=BKV * R * HG * D * 6)
    info = KernelInfo(name="qsa_attention_group", opts_to_apply=(), estimates=estimates, optimized=True)
    return UOp.group(*stores).end(wave_m, wave_n, lane).end(grp, block_bh).sink(arg=info)


@functools.cache
def _attend_partial(
    part: UOp, stats: UOp, q: UOp, cache: UOp, sel: UOp, q_first: Any, rows: Any, kpool: int, topb: int, rdna4: bool
) -> UOp:
    q_first, rows = _unbind(q_first), _unbind(rows)
    BKV, RS, D = q.shape  # (batch * KV heads, rows * SLOTS, head size) half
    _, B, H_KV, N, cache_dim = cache.shape
    R, splits, entries = RS // SLOTS, part.shape[1], BLOCK_N // kpool
    k, v = cache[0].reshape(B * H_KV, N, cache_dim), cache[1].reshape(B * H_KV, N, cache_dim)
    threads = WARP_SIZE * WAVES_N
    TM, TN = SLOTS // LANES_PER_WAVE_M, BLOCK_N // LANES_PER_WAVE_N
    TD, SCALE = D // (WAVES_N * LANES_PER_WAVE_N), 1 / math.sqrt(D)
    KV_ELEMS, Q_ELEMS = BLOCK_N * D // threads, SLOTS * D // threads
    assert D % WMMA_K == 0 and D % KV_ELEMS == 0 and BLOCK_N % kpool == 0
    longest = (_list_len(q_first + rows - 1, kpool, topb) + 1 + entries - 1) // entries  # tiles of the longest list
    block_bh = UOp.range(BKV, GRID["head"], AxisType.GLOBAL)
    split = UOp.range(longest.minimum(splits), GRID["split"], AxisType.GLOBAL)
    row = UOp.range(R, GRID["row"], AxisType.GLOBAL)
    wave_n, lane = UOp.range(WAVES_N, 3, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    tid = wave_n * WARP_SIZE + lane
    lane_m, lane_n = lane // LANES_PER_WAVE_N, lane % LANES_PER_WAVE_N
    b = block_bh // H_KV
    q_pos = q_first + row.minimum(rows - 1)
    n_list = _list_len(q_pos, kpool, topb)
    tiles = (row < rows).where((n_list + entries - 1) // entries, 0)  # padding rows do no work (sliced off)
    # the row's query slots, copied to local memory once
    Q_lds = UOp.alloc((SLOTS, D + LDS_PAD), dtypes.half, addrspace=AddrSpace.LOCAL)[:, :D]
    q_rows = q.reshape(BKV, R, SLOTS * D)[block_bh, row].reshape(threads, Q_ELEMS)
    qv = Q_lds.after(Q_lds.reshape(threads, Q_ELEMS)[tid].store(q_rows[tid]))
    k, v = k[block_bh], v[block_bh]
    KV_lds = UOp.alloc((BLOCK_N, D + LDS_PAD), dtypes.half, addrspace=AddrSpace.LOCAL)[:, :D]
    acc, m_i, l_i = _reg((TM, TD), 0), _reg((TM,), -math.inf), _reg((TM,), 0)
    rnd = UOp.range((tiles - split + splits - 1) // splits, 100)  # this block's tiles: split, split + splits, ...
    tile = split + rnd * splits

    def key(kidx: UOp) -> tuple[UOp, UOp]:
        """Whether key kidx of this tile is one the row attends to, and its position (0 if not)."""
        entry = tile * entries + kidx // kpool
        listed = entry < n_list
        pos = sel[b, row, listed.where(entry, 0)].cast(dtypes.weakint) * kpool + kidx % kpool
        attended = listed & (pos <= q_pos)
        return attended, attended.where(pos, 0)

    per_key = D // KV_ELEMS  # threads loading one key
    mine, mine_pos = key(tid // per_key)
    dim0 = (tid % per_key) * KV_ELEMS
    load_k = UOp.range(KV_ELEMS, 90)
    kval = k.reshape(N * D)[mine_pos * D + dim0 + load_k]
    K_store = KV_lds.reshape(threads, KV_ELEMS)[tid, load_k].store(kval).end(load_k)
    KV_lds_k = KV_lds.after(K_store)
    S_reg = _reg((TM, TN), 0, rnd)
    k_qk, tm1, tn1 = UOp.range(D // WMMA_K, 101), UOp.range(TM // WMMA_ACC, 200), UOp.range(TN, 201)
    S_frag = S_reg.reshape(TM // WMMA_ACC, WMMA_ACC, TN).permute(0, 2, 1)[tm1, tn1]
    q_frag = qv.after(rnd).reshape(TM // WMMA_ACC, WMMA_M, D // WMMA_K, WMMA_K)[tm1, lane_n, k_qk]
    k_frag = KV_lds_k.reshape(TN, WMMA_N, D // WMMA_K, WMMA_K)[tn1, lane_n, k_qk]
    q_frag, k_frag = (_wmma_fragment(f, lane, rdna4) for f in (q_frag, k_frag))
    qk = S_frag.store(UOp.wmma(q_frag, k_frag, S_frag.after(k_qk), *WMMA_ARG)).end(tm1, tn1).end(k_qk).barrier()
    S_reg = S_reg.after(qk, S_reg.store(S_reg * SCALE))
    rm, rn = UOp.range(TM, 250), UOp.range(TN, 251)
    attended, _ = key(rn * LANES_PER_WAVE_N + lane_n)
    masked = attended.where(S_reg[rm, rn], S_reg[rm, rn].const_like(-math.inf))
    S_reg = S_reg.after(S_reg[rm, rn].store(masked).end(rm, rn))
    m_ij, rm2 = _reg((TM,), -math.inf, rnd), UOp.range(TN, 261)
    m_ij = m_ij.after(m_ij.store(m_ij.after(rm2).maximum(S_reg[:, rm2])).end(rm2))
    ri_w = UOp.range(TM, 270)
    m_ij = m_ij.after(m_ij[ri_w].store(warp_reduce(m_ij[ri_w], Ops.MAX)).end(ri_w))
    tile_max = m_ij.reshape(TM, 1).expand(TM, TN).maximum(-1e30)
    S_reg = S_reg.after(S_reg.store(((S_reg - tile_max) * LOG2E).exp2()))
    p_local, ri_ws = _reg((TM,), 0, rnd), UOp.range(TM, 295)
    p_sum = p_local.after(p_local[ri_ws].store(sum(warp_reduce(S_reg[ri_ws, rn]) for rn in range(TN))).end(ri_ws))
    # one probability tile; the four waves computed the same scores and store the same values
    P_lds = UOp.alloc((SLOTS, BLOCK_N), dtypes.half, addrspace=AddrSpace.LOCAL)
    # gfx11 distributes even/odd rows between half-waves; gfx12 distributes the low/high eight rows.
    row_shape = (LANES_PER_WAVE_M, TM) if rdna4 else (TM, LANES_PER_WAVE_M)
    row_lane, row_elem = (2, 3) if rdna4 else (3, 2)
    P_write = (
        P_lds.reshape(1, 1, *row_shape, TN, LANES_PER_WAVE_N)
        .permute(1, 0, row_lane, 5, row_elem, 4)
        .reshape(WARP_SIZE, TM, TN)
    )
    P_store = P_write[lane].store(S_reg.cast(dtypes.half))
    beta_i, ri4, rj4 = UOp.alloc((TM,), dtypes.float, addrspace=AddrSpace.REG), UOp.range(TM, 330), UOp.range(TD, 331)
    m_new = m_i[ri4].maximum(m_ij[ri4])
    alpha_val, beta_val = ((m_i[ri4] - m_new) * LOG2E).exp2(), ((m_ij[ri4] - m_new) * LOG2E).exp2()
    correction = UOp.group(
        acc[ri4, rj4].store(alpha_val * acc[ri4, rj4]).end(rj4),
        l_i[ri4].store(alpha_val * l_i[ri4] + beta_val * p_sum[ri4]),
        m_i[ri4].store(m_new),
        beta_i[ri4].store(beta_val),
    ).end(ri4)
    acc, l_i, m_i = acc.after(correction), l_i.after(correction), m_i.after(correction)
    beta_i = beta_i.after(correction)
    V_lds = UOp.alloc((D, BLOCK_N + LDS_PAD), dtypes.half, addrspace=AddrSpace.LOCAL)[:, :BLOCK_N]
    V_copy, load_v = V_lds.after(qk).permute(1, 0), UOp.range(KV_ELEMS, 390)
    # values of keys the row does not attend to are zeroed: the matrix units do not add a zero probability
    # times a value as an exact zero
    vval = mine.where(v.reshape(N * D)[mine_pos * D + dim0 + load_v], 0)
    V_store = V_copy.reshape(threads, KV_ELEMS)[tid, load_v].store(vval).end(load_v)
    P_lds, V_lds = P_lds.after(P_store, V_store), V_lds.after(P_store, V_store)
    pv_acc = _reg((TM, TD), 0, rnd)
    k_pv, tm2, tn2 = UOp.range(BLOCK_N // WMMA_K, 400), UOp.range(TM // WMMA_ACC, 401), UOp.range(TD, 402)
    pv_frag = pv_acc.reshape(TM // WMMA_ACC, WMMA_ACC, TD).permute(0, 2, 1)[tm2, tn2]
    p_frag = P_lds.reshape(TM // WMMA_ACC, WMMA_M, BLOCK_N // WMMA_K, WMMA_K)[tm2, lane_n, k_pv]
    v_frag = V_lds.reshape(WAVES_N, TD, WMMA_N, BLOCK_N // WMMA_K, WMMA_K)[wave_n, tn2, lane_n, k_pv]
    p_frag, v_frag = (_wmma_fragment(f, lane, rdna4) for f in (p_frag, v_frag))
    pv_done = pv_frag.store(UOp.wmma(p_frag, v_frag, pv_frag.after(k_pv), *WMMA_ARG)).end(tm2, tn2).end(k_pv)
    pv_acc = pv_acc.after(pv_done)
    ri5, rj5 = UOp.range(TM, 410), UOp.range(TD, 411)
    rnd_end = acc[ri5, rj5].store(acc[ri5, rj5] + beta_i[ri5] * pv_acc[ri5, rj5]).end(ri5, rj5).end(rnd)
    acc, l_i, m_i = acc.after(rnd_end), l_i.after(rnd_end), m_i.after(rnd_end)
    # this block's unnormalized sum, maximum and total for each slot: the combine kernel weighs the blocks
    out = part.reshape(BKV, splits, R, SLOTS, D)[block_bh, split, row]
    out = (
        out.reshape(1, *row_shape, WAVES_N, TD, LANES_PER_WAVE_N)
        .permute(0, 3, row_lane - 1, 5, row_elem - 1, 4)
        .reshape(threads, TM, TD)
    )
    rs = UOp.range(TM, 420)
    slot = row * SLOTS + (lane_m * TM + rs if rdna4 else rs * LANES_PER_WAVE_M + lane_m)
    stat_stores = UOp.group(
        stats[block_bh, split, slot, 0].store(m_i[rs]), stats[block_bh, split, slot, 1].store(l_i[rs])
    ).end(rs)
    return (
        UOp.group(out[tid].store(acc), stat_stores)
        .end(wave_n, lane)
        .end(row, split, block_bh)
        .sink(arg=KernelInfo(name="qsa_attention", opts_to_apply=()))
    )


@functools.cache
def _attend_combine(
    o: UOp, part: UOp, stats: UOp, q_first: Any, rows: Any, group: int, h_kv: int, kpool: int, topb: int
) -> UOp:
    # one wave per (batch * KV head, row, head of the group, 64-dim tile); every lane weighs the same blocks
    q_first, rows = _unbind(q_first), _unbind(rows)
    _, _, R, D = o.shape
    BKV, splits, _, _ = part.shape
    entries = BLOCK_N // kpool
    DT = 64 if D % 64 == 0 else WARP_SIZE
    assert D % DT == 0
    pairs = R * group
    block, block_dt = UOp.range(BKV * pairs, 0, AxisType.GLOBAL), UOp.range(D // DT, 1, AxisType.GLOBAL)
    lane = UOp.range(WARP_SIZE, 2, AxisType.LOCAL)
    bkv, pair = block // pairs, block % pairs
    row, g, b, kv_head = pair // group, pair % group, bkv // h_kv, bkv % h_kv
    slot, head = row * SLOTS + g, kv_head * group + g
    NPD = DT // WARP_SIZE
    dims = tuple(block_dt * DT + lane * NPD + i for i in range(NPD))
    tiles = (_list_len(q_first + row.minimum(rows - 1), kpool, topb) + entries - 1) // entries
    live = (row < rows).where(tiles.minimum(splits), 0)  # the blocks that saw this row's keys; none for padding

    def iloop(ph: UOp, val: float) -> UOp:
        return ph.store(ph.const_like(val))

    s1 = UOp.range(live, 100)
    top = UOp.alloc((1,), dtypes.float, addrspace=AddrSpace.REG)
    top_i = top.after(iloop(top, -math.inf))
    update0 = top_i.store(top_i.after(s1).maximum(stats[bkv, s1, slot, 0].load())).end(s1)
    top = top_i.after(update0)
    s2 = UOp.range(live, 101)
    acc = UOp.alloc((NPD,), dtypes.float, addrspace=AddrSpace.REG)
    total = UOp.alloc((1,), dtypes.float, addrspace=AddrSpace.REG)
    acc_i, total_i = acc.after(iloop(acc, 0)), total.after(iloop(total, 0))
    w = ((stats[bkv, s2, slot, 0].load() - top) * LOG2E).exp2()
    update1 = UOp.group(
        *[acc_i[i].store(acc_i.after(s2)[i].load() + w * part[bkv, s2, slot, d].load()) for i, d in enumerate(dims)],
        total_i[0].store(total_i.after(s2)[0].load() + w * stats[bkv, s2, slot, 1].load()),
    ).end(s2)
    acc, total = acc_i.after(update1), total_i.after(update1)
    inv = 1 / total[0].load()
    return (
        UOp.group(*[o[b, head, row, d].store(acc[i].load() * inv) for i, d in enumerate(dims)])
        .end(lane, block_dt, block)
        .sink(arg=KernelInfo(name="qsa_attention_combine", opts_to_apply=()))
    )


def _bound(t: Tensor, *values: Any) -> Tensor:
    """`t` carrying the bindings of the symbolic values into the graph, as decoding's attention does."""
    symbolic = [v for v in values if isinstance(v, UOp)]
    return Tensor(t.uop.after(*symbolic)) if symbolic else t


def update_block_keys(
    blk: Tensor, kg: Tensor, weight: Tensor, freqs: Tensor, q_first: Any, rows: Any, padded: int, eps: float, kpool: int
) -> Tensor:
    """Recompute the keys of the blocks that positions q_first .. q_first + rows - 1 (rows at most `padded`) fall
    in, into `blk` (batch, key size, blocks) float32 from the raw keys `kg` (batch, positions, key size) half."""
    most = -(-padded // kpool) + 1  # blocks a call of `padded` rows can touch
    fxn = functools.partial(_block_keys, q_first=q_first, rows=rows, most=most, eps=eps, kpool=kpool)
    return Tensor.custom_kernel(blk, _bound(kg, q_first, rows), weight, freqs, fxn=fxn)[0]


def select(iq: Tensor, blk: Tensor, q_first: Any, rows: Any, kpool: int, topb: int) -> Tensor:
    """Lists (batch, padded rows, topb + 1) int32 for the queries `iq` (batch, padded rows, heads, key size)
    float32 at positions q_first .. q_first + rows - 1: selected blocks ascending, then the tail block."""
    B, R = iq.shape[:2]
    scores = Tensor.empty(B, R, blk.shape[2], dtype=dtypes.float32, device=iq.device)
    kernel = _scores_mma if _scores_serve_mma(iq) else _scores
    fxn = functools.partial(kernel, q_first=q_first, rows=rows, kpool=kpool, topb=topb)
    scores = Tensor.custom_kernel(scores, _bound(iq, q_first, rows), blk, fxn=fxn)[0]
    sel = Tensor.empty(B, R, topb + 1, dtype=dtypes.int32, device=iq.device)
    fxn = functools.partial(_select, q_first=q_first, rows=rows, kpool=kpool, topb=topb)
    return Tensor.custom_kernel(sel, _bound(scores, q_first, rows), fxn=fxn)[0]


def union(sel: Tensor, q_first: Any, rows: Any, kpool: int, topb: int, blocks: int) -> tuple[Tensor, Tensor, Tensor]:
    """For each group of GROUP rows of the lists `sel` (batch, padded rows, topb + 1): the union of the group's
    lists, ascending, the rows that listed each entry (bit i for row i of the group), both (batch, groups, one more
    than the at most GROUP * (topb + 1) or `blocks` entries of a union), and the union's length (batch, groups, 2:
    the length, then a slot nothing reads), int32 (`_union`)."""
    B, R, _ = sel.shape
    most = min(GROUP * (topb + 1), blocks) + 1  # and the spare entry `_union` writes after the union
    i32 = functools.partial(Tensor.empty, dtype=dtypes.int32, device=sel.device)
    fxn = functools.partial(_union, q_first=q_first, rows=rows, kpool=kpool, topb=topb)
    out = Tensor.custom_kernel(
        i32(B, R // GROUP, most), i32(B, R // GROUP, most), i32(B, R // GROUP, 2), _bound(sel, q_first, rows), fxn=fxn
    )
    return out[0], out[1], out[2]


def attend(
    q: Tensor, cache_kv: Tensor, sel: Tensor, q_first: Any, rows: Any, kpool: int, topb: int, qg: Tensor | None = None
) -> Tensor:
    """Attention of `q` (B, H, padded rows, D) over the positions each row's list names in `cache_kv`
    (2, B, H_KV, N, D) half: (B, H, padded rows, D) float32. With `qg`, the grouped kernel takes the queries in its
    own layout from there (`_queries_kernel`), and q gives only the shape."""
    B, H, R, D = q.shape
    H_KV = int(cache_kv.shape[2])
    group = H // H_KV
    if GROUPED and R >= GROUP_MIN_ROWS and R % GROUP == 0 and (GROUP * group) % WMMA_M == 0 and not _is_rdna4(q.device):
        ulist, umask, ulen = union(sel, q_first, rows, kpool, topb, int(cache_kv.shape[3]) // kpool + 1)
        if qg is None:
            qg = q.half().reshape(B, H_KV, group, R, D).permute(0, 1, 3, 2, 4).reshape(B * H_KV, R * group, D)
            qg = qg.contiguous()
        out = Tensor.empty(B, H, R, D, dtype=dtypes.float32, device=q.device)
        fxn = functools.partial(_attend_group, q_first=q_first, rows=rows, kpool=kpool, rdna4=False)
        return Tensor.custom_kernel(out, qg, _bound(cache_kv, q_first, rows), ulist, umask, ulen, fxn=fxn)[0]
    qp = q.half().reshape(B, H_KV, group, R, D).permute(0, 1, 3, 2, 4)
    qp = qp.pad((None, None, None, (0, SLOTS - group), None)).reshape(B * H_KV, R * SLOTS, D).contiguous()
    splits = SPLITS_DECODE if R == 1 else SPLITS_PREFILL if R < LARGE_ROWS else SPLITS_LARGE
    part = Tensor.empty(B * H_KV, splits, R * SLOTS, D, dtype=dtypes.float32, device=q.device)
    stats = Tensor.empty(B * H_KV, splits, R * SLOTS, 2, dtype=dtypes.float32, device=q.device)
    fxn = functools.partial(
        _attend_partial, q_first=q_first, rows=rows, kpool=kpool, topb=topb, rdna4=_is_rdna4(q.device)
    )
    part, stats = Tensor.custom_kernel(part, stats, qp, _bound(cache_kv, q_first, rows), sel, fxn=fxn)[:2]
    out = Tensor.empty(B, H, R, D, dtype=dtypes.float32, device=q.device)
    fxn = functools.partial(_attend_combine, q_first=q_first, rows=rows, group=group, h_kv=H_KV, kpool=kpool, topb=topb)
    return Tensor.custom_kernel(out, part, stats, fxn=fxn)[0]


# ---- the model: QSA layers of tinygrad.llm.model.TransformerBlock -------------------------------------------------


def serves(block: Any, x: Tensor, start_pos: tuple[Any, ...]) -> bool:
    """Whether this block's attention runs here: a QSA layer whose indexer selects (the context exceeds what it
    keeps), one position for the batch, on gfx11, with the shapes the kernels are written for."""
    if not _enabled or getattr(block, "indexer", None) is None:
        return False
    cfg, idx = block.config, block.indexer.idx
    if not (idx.qsa and cfg.max_context > idx.top_k and len(start_pos) == 1 and isinstance(x.device, str)):
        return False
    if not amd_custom_kernels_supported(x.device) or _is_rdna4(x.device) or _is_cdna(x.device):
        return False
    group = cfg.n_heads // cfg.n_kv_heads
    return bool(
        cfg.head_dim % (WAVES_N * LANES_PER_WAVE_N) == 0
        and group <= SLOTS
        and cfg.max_context % BLOCK_N == 0
        and idx.head_dim == 4 * WARP_SIZE
        and idx.rope_dim == 2 * WARP_SIZE
        and not idx.rope_interleave
        and BLOCK_N % idx.kpool == 0
        and idx.top_k % idx.kpool == 0
        and not hasattr(block, "attn_sinks")
        and not cfg.sliding_window
    )


def _attention(block: Any, x: Tensor, start_pos: tuple[Any, ...]) -> Tensor:
    """`TransformerBlock._attention` with the indexer's selection and the sparse attention above."""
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


@functools.cache
def _queries_kernel(
    qg: UOp, proj: UOp, weight: UOp, freqs: UOp, q_first: Any, heads: int, group: int, dim: int, rope: int, eps: float
) -> UOp:
    """The grouped attention's queries qg (KV heads, rows * group, dim) half from the query projection proj (rows,
    heads * 2 * dim) float32 (each head's query, then its output gate): each head RMS-normalised over its dims
    (`weight`), rotated on its first `rope` dims at its row's position (cos, then sin, in `freqs`), as tinygrad's
    `attn_q_norm` and `apply_rope` compute them, and laid out as `attend` lays them out. A wave a head of a row,
    dimension lane + 32 i in lane `lane`, so a rotary pair (d, d + 32) is in one lane. tinygrad took two passes
    over the 100 MB projection (the norm's sums, then the rest): 2.2 ms a layer at 2,048 rows."""
    q_first = _unbind(q_first)
    T = proj.shape[0]
    per, waves = dim // WARP_SIZE, 8
    assert rope == 2 * WARP_SIZE and dim % WARP_SIZE == 0 and heads % waves == 0 and heads % group == 0
    row, hb = UOp.range(T, 0, AxisType.GLOBAL), UOp.range(heads // waves, 1, AxisType.GLOBAL)
    wave, lane = UOp.range(waves, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    h = hb * waves + wave
    dims = [lane + WARP_SIZE * i for i in range(per)]
    xs = [proj[row, h * 2 * dim + d].load() for d in dims]
    sq = warp_reduce(sum((x * x for x in xs[1:]), xs[0] * xs[0]), full_wave=True)
    inv = (sq / dim + eps).rsqrt()
    ys = [x * inv * weight[d].load() for x, d in zip(xs, dims, strict=True)]
    cos, sin = freqs[q_first + row, lane].load(), freqs[q_first + row, lane + WARP_SIZE].load()
    ys = [ys[0] * cos - ys[1] * sin, ys[1] * cos + ys[0] * sin, *ys[2:]]
    g, j = h // group, h % group
    stores = [qg[g, row * group + j, d].store(y.cast(dtypes.half)) for d, y in zip(dims, ys, strict=True)]
    return UOp.group(*stores).end(wave, lane).end(row, hb).sink(arg=KernelInfo(name="qsa_queries", opts_to_apply=()))


def _queries(block: Any, proj: Tensor, start_pos: tuple[Any, ...], T: Any, R: int) -> Tensor | None:
    """`_queries_kernel` for this layer and call, or None where tinygrad's path stays (a symbolic row count, a batch,
    calls the grouped kernel does not take, another layout of the norm or the rotary)."""
    cfg = block.config
    if not QUERIES or not isinstance(T, int) or int(proj.shape[0]) != 1 or T != R or R < GROUP_MIN_ROWS:
        return None
    if cfg.qk_norm != cfg.head_dim or not cfg.attn_output_gate or cfg.rope_dim != 2 * WARP_SIZE:
        return None
    heads, kv_heads, dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    group = heads // kv_heads
    if dim % WARP_SIZE or heads % 8 or R % GROUP or (GROUP * group) % WMMA_M or _is_rdna4(proj.device):
        return None
    norm = block.attn_q_norm
    qg = Tensor.empty(kv_heads, T * group, dim, dtype=dtypes.half, device=proj.device)
    fxn = functools.partial(
        _queries_kernel, q_first=start_pos[0], heads=heads, group=group, dim=dim, rope=cfg.rope_dim, eps=norm.eps
    )
    weight, freqs = norm.weight.float().contiguous(), block.freqs_cis.float().contiguous()
    flat = proj.float().contiguous().reshape(T, heads * 2 * dim)  # contiguous first: no copy
    return Tensor.custom_kernel(qg, _bound(flat, start_pos[0]), weight, freqs, fxn=fxn)[0]


@functools.cache
def _gated_out_kernel(z: UOp, attn: UOp, proj: UOp, heads: int, dim: int, tile: int) -> UOp:
    """The output projection's activations: every head's attention output times the sigmoid of its gate (the
    second half of the head's query projection), in fp16 and laid out by tile (`gemm.blocked_shape`, `tile` rows a
    block). One wave per token and head; each store is one 32-input piece of a row."""
    tokens = int(proj.shape[0])
    attn = attn.reshape(heads, tokens, dim)  # (1, heads, tokens, dim) float32, as the attention kernel wrote it
    token, head = UOp.range(tokens, 0, AxisType.GLOBAL), UOp.range(heads, 1, AxisType.GLOBAL)
    lane = UOp.range(WARP_SIZE, -1, AxisType.WARP)
    stores = []
    for i in range(dim // WARP_SIZE):
        c = lane + i * WARP_SIZE
        value = attn[head, token, c].load() * proj[token, (head * 2 + 1) * dim + c].load().sigmoid()
        place = z[token // tile, head * (dim // WARP_SIZE) + i, token % tile, lane]
        stores.append(place.store(value.cast(dtypes.half)))
    return UOp.group(*stores).end(lane, head, token).sink(arg=KernelInfo(name="qsa_gated_out", opts_to_apply=()))


def install() -> None:
    """Route QSA layers of tinygrad.llm models here (once per process)."""
    global _enabled
    _enabled = True
    block_cls, indexer_cls = llm_model.TransformerBlock, llm_model.Indexer
    if getattr(block_cls._attention, "_tinyllm_qsa", False):
        return
    attention, indexer_mask, init_state = block_cls._attention, block_cls._indexer_mask, indexer_cls._init_state

    def _attention_hook(self: Any, x: Tensor, start_pos: Any, idx_mask: Tensor | None = None) -> Tensor:
        return _attention(self, x, start_pos) if serves(self, x, start_pos) else attention(self, x, start_pos, idx_mask)

    def _indexer_mask_hook(self: Any, x: Tensor, start_pos: Any, idx_mask: Tensor | None) -> Tensor | None:
        # a served layer selects inside its attention: no mask over the cache is built or passed on
        return idx_mask if serves(self, x, start_pos) else indexer_mask(self, x, start_pos, idx_mask)

    def _init_state_hook(self: Any, x: Tensor) -> None:
        init_state(self, x)
        if self.idx.qsa and not hasattr(self, "cache_blk"):
            blocks = -(-self.max_context // self.idx.kpool)
            device = x.device if isinstance(x.device, str) else None
            self.cache_blk = Tensor.zeros(x.shape[0], self.idx.head_dim, blocks, dtype=dtypes.float32, device=device)
            self.cache_blk = self.cache_blk.contiguous().realize()

    _attention_hook._tinyllm_qsa = True  # type: ignore[attr-defined]
    block_cls._attention = _attention_hook
    block_cls._indexer_mask = _indexer_mask_hook
    indexer_cls._init_state = _init_state_hook
