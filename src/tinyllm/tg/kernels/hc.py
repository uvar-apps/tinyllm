"""Qwen3.8-Flash-Next's gated residual (tinygrad.llm.model.GatedResidual): the stream norm and the inject gates in one
kernel, in prefill and (`_few_rows`) in calls of a few rows.

Each layer keeps four residual streams of 2,560 values per token. Before each sublayer (attention, FFN) tinygrad's
GatedResidual normalises every stream (GroupedRMSNorm), casts the result to fp16 for the down projection, and
projects it to four inject gates on a one-row kernel: separate passes over 10,240 floats a token. Here one
workgroup per token reads the streams once and writes the normalised streams in fp16 (what the down projection
reads), each stream's 1 / rms, and the gates sigmoid(inject(xn) / 4) * 2. The down projection runs on tinyllm's
matrix kernels. The streams are made contiguous once per call and read as views: a contiguous() of a reshape of
them would copy their 84 MB.

The mix. For a Q8_0 or Q6_K up projection of whole 128-row blocks it is formed in the up projection's stores
(`gemm.mix_linear`): the 2,048 x 10,240 fp32 outputs are never written. Calls with a fixed number of rows read the
normalised streams from this kernel's fp16 copy, laid out by tile (`MIX_TILES`): half the bytes of the fp32
streams, in whole tiles, for inputs rounded to fp16 (1,667 -> 1,629 ms a 2,048-token call on code). Other calls
rebuild the fp32 normalised streams from the streams and 1 / rms, as tinygrad computes them.

The residual update. Where one gated residual follows another in a block, the second one's norm kernel forms the
streams itself in those calls (`FUSE_UPDATE`: streams + output * gates, written out and normalised), and the
streams are read once for both (1,640 -> 1,622 ms). The update at a block's end goes to the next block's first norm
kernel too (`FUSE_BLOCKS`, `_block_call`): the block's function returns the output and the gates, its streams stay
in a buffer the caller gave it, and the next block passes the three in (the stream kernels of a 2,048-row call
272 -> 258 ms). What a pending update is made of is remembered only while the tensor that stands for it is alive
(`_remember`): tinygrad writes out every tensor that is still referenced when it schedules a block, and parts kept
longer cost the pass they were meant to save.

Two reductions over the streams that tinygrad ran on 16 workgroups, a thread a row of 2,560 values, take a kernel a
token in prefill: the n-gram layer's score of its rows, its two norms and their sum in one pass (`stream_score`,
12.5 -> 0.9 ms of a 2,048-row call), and the MTP block's norm of the main model's streams (`stream_rms_norm`).

Calls of a few rows ran tinygrad's path as some 13 small kernels a gated residual; the stream norm alone 13.6 us at
5 rows, a reduction of 160 serial steps a thread. Calls of 2 to 31 rows (the speculative verify, the MTP block's
catch-up, a copied block) take the same kernel, with the normalised streams kept in float32 as tinygrad's path has
them for the down projection, and the residual update of a gated residual before it in the block (`_few_rows`): the
24k verify 64.7 -> 63.3 ms. One row (decoding) keeps tinygrad's path: a workgroup a row took 8 us a call there, no
faster, and decoding's numerics (the golden records) stay as they were.

Mirrors `GatedResidual.mix` and `GatedResidual.__call__` at the pinned commit; re-check on every tinygrad bump.
"""

from __future__ import annotations

import functools
import weakref
from typing import Any

from tinygrad import Tensor, UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.function import function
from tinygrad.llm import model as llm_model
from tinygrad.llm.kernels.amd import WARP_SIZE, _is_cdna, _is_rdna4, _unbind, amd_custom_kernels_supported, warp_reduce
from tinygrad.uop.ops import AxisType, KernelInfo, Ops

from tinyllm.tg.kernels import wmma

THREADS = 256
MIN_TOKENS = 32  # fewer tokens (decoding, the verify, the MTP block): `_few_rows` with SMALL, else tinygrad's path
ACTIVE = True  # off: tinygrad's path, for comparison
MIX = True  # the mix in the up projection's stores (`gemm.mix_linear`)
MIX_TILES = True  # that mix reads the norm kernel's fp16 streams by tile, not the fp32 streams again
FUSE_UPDATE = True  # a sublayer's residual update in the next sublayer's norm kernel, where one follows the other
SMALL = True  # calls of fewer than MIN_TOKENS rows: the norm, the gates and the update in one kernel (`_few_rows`)
FUSE_BLOCKS = True  # a block's last residual update in the next block's first norm kernel (`_block_call`, prefill)
STREAM_RMS = True  # prefill: the MTP block's stream norm, the n-gram layer's score (`stream_rms_norm`, `stream_score`)
_enabled = False
# What each pending residual update is made of, (streams, output, gates), by the id of the tensor a gated residual
# returned for it. An entry lives as long as that tensor: a tensor alive when tinygrad schedules a block is
# written out there, so parts kept past the tensor would cost the pass over their bytes that fusing saves
_updates: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
# The buffer a gated residual's norm kernel writes its updated streams into, by the id of the gated residual, when
# the caller provides it (`_block_call`): a value a block's function returns is copied into storage of the call's own
_stream_targets: dict[int, Tensor] = {}


@functools.cache
def _norm_inject_kernel(
    xn: UOp,
    gates: UOp,
    invs: UOp,
    *rest: UOp,
    rows: Any,
    count: int,
    eps: float,
    scale: float,
    tile: int = 0,
    update: bool = False,
    half: bool = True,
) -> UOp:
    """rest = (xs, weight, inject). With `tile` (rows a block), xn is laid out by tile as the down projection's
    kernel reads it (`gemm.blocked_shape`): each store, a wave's 32 consecutive values, is one 32-input piece of a
    row.

    With `update`, rest = (new, xs, weight, inject, out, out_gates): the kernel first forms the streams after the
    sublayer before, xs + out * out_gates per stream as `GatedResidual` adds them, writes them to `new`, and
    normalises those. The streams are then read once for the update and the norm."""
    new, (xs, weight, inject), last = (rest[0], rest[1:4], rest[4:]) if update else (None, rest[:3], ())
    rows = _unbind(rows)
    _, width = xs.shape  # (tokens, count * dim) float32
    dim, waves = width // count, THREADS // WARP_SIZE
    per = width // THREADS  # values per thread, `per // count` of them in each stream
    assert dim % THREADS == 0 and per % count == 0
    n_out = inject.shape[0]
    token = UOp.range(rows, 0, AxisType.GLOBAL)
    # the wave and its lane as ranges of their own: tinygrad splits one range of 256 threads that is used through
    # // 32 and % 32 into two hardware dimensions, 8 by 32, and a wave is then 4 lanes of each of 8 "waves"
    wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    tid = wave * WARP_SIZE + lane
    cols = [tid + THREADS * j for j in range(per)]  # coalesced; column c is in stream c // dim
    vals = [xs[token, c].load() for c in cols]
    per_stream = per // count
    first_stores = []
    if (
        new is not None
    ):  # column tid + THREADS * j is dimension tid + THREADS * (j % per_stream) of stream j // per_stream
        out, out_gates = last
        added = [out[token, tid + THREADS * k].load() for k in range(per_stream)]
        factors = [out_gates[token, s].load() for s in range(count)]
        vals = [v + added[j % per_stream] * factors[j // per_stream] for j, v in enumerate(vals)]
        first_stores = [new[token, c].store(v) for c, v in zip(cols, vals, strict=True)]
    lds = UOp.alloc((2, waves, max(count, n_out)), dtypes.float32, addrspace=AddrSpace.LOCAL)

    def block_sums(partials: list[UOp], buf: int) -> list[UOp]:
        reduced = [warp_reduce(p, Ops.ADD, full_wave=True) for p in partials]
        done = lds.after(*(lds[buf, wave, i].store(r) for i, r in enumerate(reduced)))
        return [
            sum((done[buf, w, i].load() for w in range(1, waves)), done[buf, 0, i].load()) for i in range(len(partials))
        ]

    squares = [
        sum(
            (v * v for v in vals[s * per_stream + 1 : (s + 1) * per_stream]),
            vals[s * per_stream] * vals[s * per_stream],
        )
        for s in range(count)
    ]
    inv = [(total / dim + eps).rsqrt() for total in block_sums(squares, 0)]
    normed = [v * inv[j // per_stream] * weight[c].load() for j, (v, c) in enumerate(zip(vals, cols, strict=True))]
    if tile:  # column tid + THREADS * j is element `lane` of input block wave + waves * j
        places = [xn[token // tile, wave + waves * j, token % tile, lane] for j in range(per)]
    else:
        places = [xn[token, c] for c in cols]
    stores = first_stores + [
        place.store(v.cast(dtypes.half) if half else v) for place, v in zip(places, normed, strict=True)
    ]
    dots = [
        sum(
            (v * inject[o, c].load() for v, c in zip(normed[1:], cols[1:], strict=True)),
            normed[0] * inject[o, cols[0]].load(),
        )
        for o in range(n_out)
    ]
    sums = block_sums(dots, 1)
    first = tid.eq(0)
    stores += [
        gates[token, UOp.const(o, dtypes.weakint).valid(first)].store((s * scale).sigmoid() * 2)
        for o, s in enumerate(sums)
    ]
    stores += [invs[token, UOp.const(i, dtypes.weakint).valid(first)].store(v) for i, v in enumerate(inv)]
    name = "hc_update_norm_inject" if update else "hc_norm_inject"
    return UOp.group(*stores).end(wave, lane, token).sink(arg=KernelInfo(name=name, opts_to_apply=()))


def norm_inject(
    block: Any,
    xs: Tensor,
    blocked: bool = False,
    before: tuple[Tensor, Tensor] | None = None,
    half: bool = True,
    target: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """(xn (B, T, count * dim) fp16, gates (B, T, count) and the streams' 1 / rms (B, T, count), float32, and the
    streams) for the streams xs (B, T, count, dim). With `blocked` (one sequence, a fixed number of rows), xn is
    laid out by tile for the down projection (`gemm.blocked_shape`). With `before`, the output (B, T, dim) and the
    gates (B, T, count) of the sublayer before, xs are the streams it started from: the kernel adds its update, and
    the streams returned are the updated ones (a fixed number of rows), written into `target` (B * T, count * dim)
    when given. Without `half`, xn is float32."""
    from tinyllm.tg.kernels import gemm

    B, T, count, dim = xs.shape
    R = int(xs.max_shape[1])
    if isinstance(T, UOp):  # a padded copy
        flat = (
            xs.reshape(B, T, count * dim).pad_to((B, R, count * dim)).reshape(B * R, count * dim).float().contiguous()
        )
    else:  # the caller's contiguous streams, viewed: a second contiguous of a reshape would copy them
        flat = xs.float().contiguous().reshape(B * R, count * dim)
    if isinstance(T, UOp):
        flat = Tensor(flat.uop.after(T))  # the kernel's grid follows the bound token count
    tiles = gemm.blocked_shape(B * R, count * dim)
    xn = Tensor.empty(
        *(tiles if blocked else (B * R, count * dim)), dtype=dtypes.half if half else dtypes.float32, device=xs.device
    )
    gates = Tensor.empty(B * R, count, dtype=dtypes.float32, device=xs.device)
    invs = Tensor.empty(B * R, count, dtype=dtypes.float32, device=xs.device)
    weight = block.norm.weight.float().contiguous()
    inject = block.inject.weight.float().contiguous()
    fxn = functools.partial(
        _norm_inject_kernel,
        rows=B * R if not isinstance(T, UOp) else T,
        count=count,
        eps=block.norm.eps,
        scale=1 / count,
        tile=tiles[2] if blocked else 0,
        update=before is not None,
        half=half,
    )
    streams = xs
    if before is None:
        xn, gates, invs = Tensor.custom_kernel(xn, gates, invs, flat, weight, inject, fxn=fxn)[:3]
    else:
        assert not isinstance(T, UOp), "the update in the norm kernel takes a fixed number of rows"
        out, out_gates = before
        new = Tensor.empty(B * R, count * dim, dtype=dtypes.float32, device=xs.device) if target is None else target
        sources = (out.float().contiguous().reshape(B * R, dim), out_gates.float().contiguous().reshape(B * R, count))
        xn, gates, invs, new = Tensor.custom_kernel(xn, gates, invs, new, flat, weight, inject, *sources, fxn=fxn)[:4]
        streams = new.reshape(B, R, count, dim)
    gates, invs = gates.reshape(B, R, count), invs.reshape(B, R, count)
    if blocked:
        return xn, gates, invs, streams
    xn = xn.reshape(B, R, count * dim)
    if isinstance(T, UOp):
        xn, gates, invs = xn[:, :T], gates[:, :T], invs[:, :T]
    return xn, gates, invs, streams


@functools.cache
def _stream_rms_kernel(invs: UOp, *src: UOp, count: int, eps: float) -> UOp:
    """1 / rms of each of the `count` streams of each token (invs (tokens, count)): src = (xs,), the streams
    (tokens, count * dim), or (xs, out, out_gates), the streams xs + out * out_gates of a pending residual update.
    One workgroup a token, as `_norm_inject_kernel`."""
    xs = src[0]
    rows, width = xs.shape
    dim, waves = width // count, THREADS // WARP_SIZE
    per = width // THREADS
    per_stream = per // count
    token = UOp.range(rows, 0, AxisType.GLOBAL)
    wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    tid = wave * WARP_SIZE + lane
    cols = [tid + THREADS * j for j in range(per)]  # column tid + THREADS * j is in stream j // per_stream
    vals = [xs[token, c].load() for c in cols]
    if len(src) == 3:
        out, out_gates = src[1:]
        added = [out[token, tid + THREADS * k].load() for k in range(per_stream)]
        factors = [out_gates[token, s].load() for s in range(count)]
        vals = [v + added[j % per_stream] * factors[j // per_stream] for j, v in enumerate(vals)]
    squares = [
        sum(
            (v * v for v in vals[s * per_stream + 1 : (s + 1) * per_stream]),
            vals[s * per_stream] * vals[s * per_stream],
        )
        for s in range(count)
    ]
    lds = UOp.alloc((waves, count), dtypes.float32, addrspace=AddrSpace.LOCAL)
    done = lds.after(*(lds[wave, i].store(warp_reduce(p, Ops.ADD, full_wave=True)) for i, p in enumerate(squares)))
    totals = [sum((done[w, i].load() for w in range(1, waves)), done[0, i].load()) for i in range(count)]
    first = tid.eq(0)
    stores = [
        invs[token, UOp.const(i, dtypes.weakint).valid(first)].store((t / dim + eps).rsqrt())
        for i, t in enumerate(totals)
    ]
    return UOp.group(*stores).end(wave, lane, token).sink(arg=KernelInfo(name="hc_stream_rms", opts_to_apply=()))


def stream_rms_norm(norm: Any, h: Tensor, check: bool = False) -> Tensor | None:
    """`GroupedRMSNorm` (`norm`) of float32 streams h (B, T, count, dim) in a prefill call of a fixed number of rows:
    the 1 / rms of each stream from one kernel, a workgroup a token, with the products left to the reader; it reads
    a pending residual update's parts (`_block_call`) when h is one. None for other calls (tinygrad's path); with
    `check`, h itself when it would serve, without running anything. The
    MTP block's norm of the main model's streams is one: tinygrad's reduction took about 4 ms of a 2,048-row call
    (16 workgroups, a thread a row of 2,560 values)."""
    if len(h.shape) != 4 or h.dtype != dtypes.float32:
        return None
    B, T, count, dim = h.shape
    dev = h.device
    if not (STREAM_RMS and _enabled and ACTIVE) or not isinstance(T, int) or int(B) != 1 or T < MIN_TOKENS:
        return None
    if not isinstance(dev, str) or not amd_custom_kernels_supported(dev) or _is_rdna4(dev) or _is_cdna(dev):
        return None
    if dim % THREADS or (count * dim // THREADS) % count:
        return None
    if check:
        return h
    rows, parts = B * T, _updates.get(id(h))
    src: tuple[Tensor, ...]
    if parts is not None:  # contiguous first, then the reshape: the other order copies the streams
        xs, out, gates = parts
        src = (
            xs.float().contiguous().reshape(rows, count * dim),
            out.float().contiguous().reshape(rows, dim),
            gates.float().contiguous().reshape(rows, count),
        )
    else:
        src = (h.float().contiguous().reshape(rows, count * dim),)
    invs = Tensor.empty(rows, count, dtype=dtypes.float32, device=dev)
    fxn = functools.partial(_stream_rms_kernel, count=count, eps=norm.eps)
    invs = Tensor.custom_kernel(invs, *src, fxn=fxn)[0]
    return h.float() * invs.reshape(B, T, count, 1) * norm.weight.reshape(count, dim)


@functools.cache
def _stream_score_kernel(out: UOp, a: UOp, b: UOp, wa: UOp, wb: UOp, *, count: int, eps: tuple[float, float],
                         scale: float) -> UOp:  # fmt: skip
    """out (tokens, count): per stream, the sum over its dims of norm_a(a) * norm_b(b) * scale, where norm_x is a
    GroupedRMSNorm (weights wa, wb): sum(a * wa * b * wb) / rms(a) / rms(b) * scale, from three sums per stream in
    one pass over a and b. One workgroup a token, as `_norm_inject_kernel`."""
    rows, width = a.shape
    dim, waves = width // count, THREADS // WARP_SIZE
    per = width // THREADS
    per_stream = per // count
    token = UOp.range(rows, 0, AxisType.GLOBAL)
    wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    tid = wave * WARP_SIZE + lane
    cols = [tid + THREADS * j for j in range(per)]  # column tid + THREADS * j is in stream j // per_stream
    av, bv = [a[token, c].load() for c in cols], [b[token, c].load() for c in cols]
    products = [x * wa[c].load() * y * wb[c].load() for x, y, c in zip(av, bv, cols, strict=True)]

    def per_stream_sums(vals: list[UOp]) -> list[UOp]:
        return [sum(vals[s * per_stream + 1 : (s + 1) * per_stream], vals[s * per_stream]) for s in range(count)]

    partials = per_stream_sums([x * x for x in av]) + per_stream_sums([y * y for y in bv]) + per_stream_sums(products)
    lds = UOp.alloc((waves, 3 * count), dtypes.float32, addrspace=AddrSpace.LOCAL)
    done = lds.after(*(lds[wave, i].store(warp_reduce(p, Ops.ADD, full_wave=True)) for i, p in enumerate(partials)))
    totals = [sum((done[w, i].load() for w in range(1, waves)), done[0, i].load()) for i in range(3 * count)]
    first = tid.eq(0)
    stores = []
    for i in range(count):
        inv_a, inv_b = ((totals[k * count + i] / dim + eps[k]).rsqrt() for k in range(2))
        stores.append(
            out[token, UOp.const(i, dtypes.weakint).valid(first)].store(totals[2 * count + i] * inv_a * inv_b * scale)
        )
    return UOp.group(*stores).end(wave, lane, token).sink(arg=KernelInfo(name="hc_stream_score", opts_to_apply=()))


def stream_score(norm_a: Any, a: Tensor, norm_b: Any, b: Tensor, scale: float) -> Tensor:
    """(norm_a(a) * norm_b(b)).sum(-1, keepdim=True) * scale for float32 streams a and b (B, T, count, dim) and
    GroupedRMSNorms norm_a and norm_b, as the n-gram layer scores its rows (`PLELayer.__call__`). In a prefill call
    of a fixed number of rows (`stream_rms_norm`'s) one kernel takes the two norms and the sum in a pass; tinygrad's
    reduction of the products took 11-12.5 ms of a 2,048-row call (16 workgroups, a thread a row of 2,560)."""
    if stream_rms_norm(norm_a, a, check=True) is None or b.shape != a.shape or b.dtype != dtypes.float32:
        return (norm_a(a) * norm_b(b)).sum(-1, keepdim=True) * scale
    B, T, count, dim = a.shape
    rows = B * T
    src = [t.float().contiguous().reshape(rows, count * dim) for t in (a, b)]  # contiguous first: no copy
    weights = [n.weight.float().contiguous().reshape(count * dim) for n in (norm_a, norm_b)]
    out = Tensor.empty(rows, count, dtype=dtypes.float32, device=a.device)
    fxn = functools.partial(_stream_score_kernel, count=count, eps=(norm_a.eps, norm_b.eps), scale=scale)
    return Tensor.custom_kernel(out, *src, *weights, fxn=fxn)[0].reshape(B, T, count, 1)


def mix(block: Any, h: Tensor, xs: Tensor, invs: Tensor, xn: Tensor | None = None) -> Tensor:
    """mean over the streams of sigmoid(up(h)) * xs / rms * weight (B, T, dim) float32, as `GatedResidual.mix`. A Q8_0
    or Q6_K up projection of whole 128-row blocks forms it in the tiled gemm's stores (`gemm.mix_linear`); with
    `xn`, the norm kernel's fp16 streams by tile, from those instead of xs and invs (`MIX_TILES`)."""
    from tinyllm.tg.kernels import gemm, hook

    B, T, count, dim = xs.shape
    weight = block.norm.weight.reshape(count, dim)
    up = block.up
    # the layer's packed weights as the linear hook adopts them on its first call (it replaces `up.weight`)
    kernel = up.__dict__.get("_tinyllm_kernel", hook._UNSET) if MIX else None
    if kernel is hook._UNSET:
        kernel = up._tinyllm_kernel = hook._choose(up)
    R = int(xs.max_shape[1])
    if kernel not in ("q8", "q6k") or (isinstance(T, UOp) and int(B) != 1):  # one sequence: padding comes last
        normed = xs * invs.unsqueeze(-1) * weight
        return (up(h).sigmoid().reshape(xs.shape) * normed).mean(2)
    ggml_type = int(up.ggml_type)
    if isinstance(T, UOp):  # run on the padded maximum, as the linear hook does; the garbage rows are sliced off
        hp, xsp, invp = h.pad_to(h.max_shape), xs.pad_to(xs.max_shape), invs.pad_to(invs.max_shape)
        rows: Any = T
    else:
        hp, xsp, invp, rows = h, xs, invs, None
    hx = hp.reshape(B * R, -1).cast(dtypes.half).contiguous()
    if not gemm.mix_serves(up, hx, ggml_type, count):
        normed = xs * invs.unsqueeze(-1) * weight
        return (up(h).sigmoid().reshape(xs.shape) * normed).mean(2)
    # contiguous first, then the reshape: the other order copies the 84 MB of streams
    flat_xs = xsp.float().contiguous().reshape(B * R, count * dim)
    with wmma.padded_rows(rows):
        out = gemm.mix_linear(
            up,
            up.weight,
            ggml_type,
            hx,
            flat_xs,
            invp.float().contiguous().reshape(B * R, count),
            weight.float().contiguous().reshape(count * dim),
            xn if MIX_TILES and rows is None else None,
        )
    out = out.reshape(B, R, dim)
    return out[:, :T] if isinstance(T, UOp) else out


def _remember(result: Tensor, parts: tuple[Tensor, Tensor, Tensor]) -> None:
    """What the update that `result` stands for is made of, until `result` is gone."""
    key = id(result)
    _updates[key] = parts
    weakref.finalize(result, _updates.pop, key, None)


def serves(block: Any, xs: Tensor, small: bool = False) -> bool:
    """A gated residual with an inject projection, one sequence of prefill rows (with `small`, 2 to MIN_TOKENS - 1
    rows of a fixed count: the speculative verify, the MTP block's catch-up), on gfx11."""
    if not (_enabled and ACTIVE) or not hasattr(block, "inject") or len(xs.shape) != 4 or int(xs.max_shape[0]) != 1:
        return False
    dev = xs.device
    if not isinstance(dev, str) or not amd_custom_kernels_supported(dev) or _is_rdna4(dev) or _is_cdna(dev):
        return False
    count, dim = int(xs.shape[2]), int(xs.shape[3])
    if dim % THREADS or (count * dim // THREADS) % count:
        return False
    if small:  # one row (decoding) keeps tinygrad's path: a workgroup a row is no faster there (8 us a call)
        return SMALL and isinstance(xs.shape[1], int) and 2 <= int(xs.shape[1]) < MIN_TOKENS
    return int(xs.max_shape[1]) >= MIN_TOKENS


def _few_rows(block: Any, xs: Tensor, sublayer: Any) -> tuple[Tensor, Tensor | None]:
    """`GatedResidual.__call__` for a few rows: the stream norm, the normalised streams (float32, as tinygrad's
    path has them) and the inject gates in one kernel, and the residual update of a gated residual before it in the
    block in that kernel too (FUSE_UPDATE); the projections and the mix as tinygrad computes them."""
    parts = _updates.pop(id(xs), None) if FUSE_UPDATE else None
    before = None
    if parts is not None:
        xs, before = parts[0], parts[1:]
    else:
        xs = xs.contiguous()
    xn, gates, invs, xs = norm_inject(block, xs, False, before, half=False)
    count, dim = int(xs.shape[2]), int(xs.shape[3])
    low = block.down(xn)
    normed = xs * invs.unsqueeze(-1) * block.norm.weight.reshape(count, dim)
    mixed = (block.up((low / block.count).silu()).sigmoid().reshape(xs.shape) * normed).mean(2)
    out, aux = sublayer(mixed)
    result = xs + out.unsqueeze(2) * gates.unsqueeze(-1)
    if FUSE_UPDATE:
        _remember(result, (xs, out, gates))
    return result, aux


def _serves_block(block: Any, x: Tensor) -> bool:
    """A block with gated residuals over one sequence of a fixed number of prefill rows (at least MIN_TOKENS)."""
    hc = block.config.hc
    if not (FUSE_BLOCKS and FUSE_UPDATE and _enabled and ACTIVE) or hc is None or not hc.low_rank:
        return False
    if len(x.shape) != 4 or int(x.max_shape[0]) != 1:
        return False
    rows = x.shape[1]
    return isinstance(rows, int) and rows >= MIN_TOKENS


def _block_call(block: Any, x: Tensor, start_pos: Any, idx_mask: Tensor | None, tokens: Tensor | None) -> Any:
    """`FFNBlock.__call__` (tinygrad.llm.model, pinned commit) for a block with gated residuals in prefill. When the
    feed-forward's norm kernel forms the streams (FUSE_UPDATE), the block's function returns the parts of its last
    residual update, the feed-forward's output and its gates, instead of their sum with the streams; the streams
    are written by that norm kernel into a buffer the caller provides (a value the function returned would be
    copied into the call's own storage, 1.1 ms a block). The block returns the sum, unrealized, with its parts
    remembered (`_remember`). A block that receives such a sum passes the parts into its function, and its first
    norm kernel forms the streams: the sum is not written out by a pass of its own between two blocks. Other readers
    of a block's result (the head's mix, the MTP block, the block that adds the n-gram embedding first) compute the
    sum as before."""
    # a block that adds the n-gram embedding first takes the sum; its parts are forgotten, so that nothing inside the
    # block's function reads them beside the sum made of them (a cycle in tinygrad's ordering of the writes)
    parts = _updates.pop(id(x), None)
    if hasattr(block, "ple"):
        parts = None
    block._init_state(x)
    if hasattr(block, "ple"):
        block.ple._init_state(x)
    meta: dict[str, bool] = {}
    B, T, count, dim = x.shape
    # the streams after the attention's update, written by the feed-forward's norm kernel into storage of the caller's
    target = Tensor.empty(B * T, count * dim, dtype=dtypes.float32, device=x.device)
    _stream_targets[id(block.hc_ffn)] = target

    @function(precompile=True, allow_implicit=True)  # type: ignore[untyped-decorator]
    def _run(x: Any, start_pos: Any, idx_mask: Any, tokens: Any, parts: Any) -> Any:
        if parts is not None:
            x = parts[0] + parts[1].unsqueeze(2) * parts[2].unsqueeze(-1)
            _remember(x, parts)
        if hasattr(block, "ple"):
            x = x + block.ple(x, start_pos)

        def attend(h: Tensor) -> tuple[Tensor, Tensor | None]:
            h = block.attn_norm(h)
            mask = block._indexer_mask(h, start_pos, idx_mask)
            return block._attention(h, start_pos, mask), mask

        x, idx_mask = block.hc_attn(x, attend)
        result, _ = block.hc_ffn(x, lambda h: (block._feed_forward(block.ffn_norm(h), tokens), None))
        found = _updates.pop(id(result), None)
        written = _stream_targets.pop(id(block.hc_ffn), None) is not target  # registered above: popped, it was taken
        meta["parts"], meta["mask"] = found is not None and written, idx_mask is not None
        # the streams stay in `target`; the output and the gates are written into the call's outputs
        outs = (found[1].contiguous(), found[2].contiguous()) if found and written else (result.contiguous(),)
        return outs + ((idx_mask,) if idx_mask is not None else ())

    ret = _run(None if parts is not None else x, start_pos, idx_mask, tokens, parts)
    _stream_targets.pop(id(block.hc_ffn), None)
    outs = ret if isinstance(ret, tuple) else (ret,)
    mask = outs[-1] if meta["mask"] else None
    if not meta["parts"]:
        return outs[0], mask
    out, gates = outs[:2]
    xs = Tensor(target.uop.after(out.uop)).reshape(B, T, count, dim)  # read after the call that wrote it
    result = xs + out.unsqueeze(2) * gates.unsqueeze(-1)
    _remember(result, (xs, out, gates))
    return result, mask


def install() -> None:
    """Route GatedResidual calls in prefill through `norm_inject`, and blocks with them through `_block_call`
    (once per process)."""
    global _enabled
    _enabled = True
    block_cls = llm_model.FFNBlock
    if not getattr(block_cls.__call__, "_tinyllm_hc", False):
        block_original = block_cls.__call__

        def block_call(
            self: Any, x: Tensor, start_pos: Any, idx_mask: Tensor | None = None, tokens: Tensor | None = None
        ) -> Any:
            if _serves_block(self, x):
                return _block_call(self, x, start_pos, idx_mask, tokens)
            return block_original(self, x, start_pos, idx_mask, tokens)

        block_call._tinyllm_hc = True  # type: ignore[attr-defined]
        block_cls.__call__ = block_call
    cls = llm_model.GatedResidual
    if getattr(cls.__call__, "_tinyllm_hc", False):
        return
    original = cls.__call__

    def __call__(self: Any, xs: Tensor, sublayer: Any) -> tuple[Tensor, Tensor | None]:
        if serves(self, xs, small=True):
            return _few_rows(self, xs, sublayer)
        if not serves(self, xs):
            return original(self, xs, sublayer)  # type: ignore[no-any-return]
        from tinyllm.tg.kernels import gemm

        B, T = xs.shape[:2]
        # the down projection reads its activations by tile when it is a layer of the tiled kernel (gemm.py)
        ggml_type = gemm.takes_blocked(self.down, T, xs.device)
        # those calls (whole blocks of rows) also take the residual update of the sublayer before into the norm
        # kernel; smaller calls compute as they did
        fuse = FUSE_UPDATE and ggml_type is not None
        parts = _updates.pop(id(xs), None) if fuse else None
        before = None
        target = None
        if parts is not None:  # xs is the sum the gated residual before returned: this norm kernel computes it
            xs, before = parts[0], parts[1:]
            target = _stream_targets.pop(id(self), None)
        else:
            xs = xs.contiguous()  # the streams once in memory: the norm and the residual update read them
        xn, gates, invs, xs = norm_inject(self, xs, ggml_type is not None, before, target=target)
        if ggml_type is None:
            low = self.down(xn)
        else:
            low = gemm.blocked_linear(self.down, ggml_type, xn, int(T)).reshape(B, T, -1)
        mixed = mix(self, (low / self.count).silu(), xs, invs, xn if ggml_type is not None else None)
        out, aux = sublayer(mixed)
        result = xs + out.unsqueeze(2) * gates.unsqueeze(-1)
        if fuse:
            _remember(result, (xs, out, gates))
        return result, aux

    __call__._tinyllm_hc = True  # type: ignore[attr-defined]
    cls.__call__ = __call__
