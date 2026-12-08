"""Batched draft and verify of Qwen3.8-Flash-Next's sessions (docs/07, step C5): one call drafts K tokens for each
of B sessions with the MTP block, and one call verifies each session's K + 1 rows (its last token and its drafts),
each session at its own position, on its own state. Flash-Next's own copy of `tinyllm.sessions.qwen4_verify` (C4's,
for Qwen4-35B-A3B, whose architecture Flash-Next shares), over Flash-Next's copies of C3's modules (`flash_batch`,
`flash_delta`), so that a change for one model never moves the other.

The verify (`verify`) is `tinyllm.sessions.flash_batch.forward` with R = K + 1 rows a session instead of one: the
rows go through the model as one sequence of B x R tokens wherever a row's result depends on that row alone (the
embedding, the gated residuals, the norms, every projection, the experts and the head), and what reads or writes a
session's state runs a session at a time on its R rows:
- the attention blocks: the session's caches written at its R positions, its block keys recomputed for the blocks
  those positions fall in, and its R queries' selection and attention (the kernels a one-session verify runs);
- the DeltaNet blocks: each row's convolution window (the session's previous inputs and the rows before it), the
  convolution, norms and gates on C3's kernels of fixed code over all the rows (`flash_delta`), and a scan of the
  session's R rows from its state (`_scan_kernel`), which leaves the state as it was;
- the n-gram layer's convolution, over the session's previous inputs and its R rows.

The rollback is inside the same program. After the head, each session's rows are sampled and n_b, the count of its
drafts that match, is known on the device. The program then writes each session's state after its row n_b
(`commit`):
- a DeltaNet block's recurrent state: the scan again from the state it started from, over the session's R rows with
  the rows past n_b made exact no-ops (beta 0 and decay 1: the state times 1 plus 0), written in place;
- the convolution states (DeltaNet and n-gram): the window's rows after row n_b;
- what the MTP block reads of the verify (`_vh`): the R rows' streams, as a one-session verify keeps them.
Nothing is restored later and no buffer of a verify outlives its call, so a session can leave the batch after any
call. Attention needs nothing: a rejected row's entries lie past the session's position and are written over.

The drafts (`drafts`) are `tinyllm.tg.upstream.UpstreamSession._chain` for B sessions: the MTP block's catch-up over
each session's previous verify rows (the cache written for all of them, the feed-forward for its last accepted row),
then K - 1 steps of one row a session; each draft the draft head's most likely token, the head read once for all
the sessions.

The rows the shared part runs on are padded (`padded`): over 8 rows, a count that is not a multiple of 16 sends
every quantized projection and the head to tinygrad's decode kernel with one row a wave, each row reading the
weights again (`amd_gguf._quant_decode_kernel`: `token_tile` is the row count up to 8 rows, else 1), where a
multiple of 16 runs on the matrix-core kernels. The extra rows copy the last real row (a copy routes to the same
experts), go through the shared part only, and are dropped: what touches a session reads its real rows.

A row's bits must not depend on its place in the call, as in C3: the custom kernels that touch a session's state run
a session at a time, the per-row arithmetic beside them runs once over all the rows on searched kernels that keep
rows alike or on C3's kernels of fixed code. The sampler too (`_sample_rows`): the log-sum-exp and the draw run once
over all the rows, and only the top-k (exact) a row at a time. Decision 3 of docs/07: a request's text may depend on
how many requests decode beside it.

Nothing here is model code that a session's own calls run: this module reads the model's modules and the sessions'
tensors, and its programs are its own.
"""

from __future__ import annotations

import functools
import operator
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from tinygrad import Tensor, UOp, dtypes, function
from tinygrad.dtype import AddrSpace
from tinygrad.llm import model as llm_model
from tinygrad.llm.kernels.amd import WARP_SIZE, warp_reduce
from tinygrad.llm.model import GatedDeltaNetBlock, apply_rope
from tinygrad.uop.ops import AxisType, KernelInfo

from tinyllm.sessions import flash_batch as qb
from tinyllm.sessions import flash_delta
from tinyllm.tg import embedding as tl_embedding
from tinyllm.tg import speculative as spec
from tinyllm.tg.kernels import deltafuse
from tinyllm.tg.kernels import hc as tl_hc
from tinyllm.tg.kernels import qsa as tl_qsa
from tinyllm.tg.kernels.topk import topk
from tinyllm.tg.sampler import CANDIDATES, PARAMS

# what the programs take of a session: C3's, and what the MTP block reads of the last verify
STATE = (*qb.STATE, "_vh")
ROW_TILE = flash_delta.ROW_TILE
DECODE_ROWS = 8  # tinygrad's decode kernel reads a weight once for up to this many rows
MMA_ROWS = 16  # the matrix-core kernels take multiples of this many rows


def padded(rows: int) -> int:
    """The rows the shared part of a call of `rows` runs on: up to DECODE_ROWS as they are, else the next multiple
    of MMA_ROWS (between, each row would read every quantized weight again)."""
    return rows if rows <= DECODE_ROWS or rows % MMA_ROWS == 0 else -(-rows // MMA_ROWS) * MMA_ROWS


def _pad_rows(t: Tensor, P: int) -> Tensor:
    """t with its rows (axis 1) padded to P with copies of its last row."""
    T = int(t.shape[1])
    if P == T:
        return t
    last = t[:, T - 1 : T]
    return t.cat(last.expand(*(P - T if i == 1 else s for i, s in enumerate(last.shape))), dim=1)


def state_keys(contexts: Any) -> list[tuple[int, str]]:
    """The keys (`flash_batch.Row.of`) of the session tensors the programs take, in the order of `contexts.places`."""
    return [(id(p.owner), p.name) for p in contexts.places if p.name in STATE]


@dataclass
class Rollback:
    """What a verify leaves for `commit`, which writes it once each session's count of accepted drafts is known."""

    R: int
    # each DeltaNet block: (its sessions' recurrent states, the scan's operands (q, k, v, beta, alpha, kq))
    scans: list[tuple[list[Tensor], tuple[UOp, ...]]] = field(default_factory=list)
    # each convolution: (its sessions' states, the windows (B, hist + R, channels))
    windows: list[tuple[list[Tensor], Tensor]] = field(default_factory=list)


# ---- the scan of a session's rows -------------------------------------------------------------------------------


@functools.cache
def _scan_kernel(
    core: UOp | None,
    q: UOp,
    k: UOp,
    v: UOp,
    beta: UOp,
    alpha: UOp,
    kq: UOp,
    src: UOp,
    dst: UOp | None,
    start_pos: UOp,
    first: int,
    count: int,
    key_heads: int,
) -> UOp:
    """C3's `flash_delta._step_kernel` over `count` tokens of one session: rows first .. first + count - 1 of the
    batched operands (q, k (rows, key heads, key dim), kq (rows, key heads), v (rows, heads, value dim), beta, alpha
    (rows, heads)), from the state in `src` (zero at position 0). With `core` ((heads, rows, value dim)) each row's
    output is written there and the state is not; with `dst` the state after the last row is written there and no
    output. The verify runs the first, the rollback the second over the same operands: the same code, so the state
    it writes after a row is the one the verify's outputs came from."""
    assert (core is None) != (dst is None)
    heads, value_dim = int(v.shape[1]), int(v.shape[2])
    key_dim = int(q.shape[-1])
    assert key_dim % 32 == 0 and value_dim % ROW_TILE == 0 and heads % key_heads == 0
    assert first + count <= int(v.shape[0])
    src = src.reshape(heads, value_dim, key_dim)
    if dst is not None:
        dst = dst.reshape(heads, value_dim, key_dim)

    bh_row = UOp.range(heads * value_dim // ROW_TILE, 0, AxisType.GLOBAL)
    lane = UOp.range(32, 1, axis_type=AxisType.LOCAL)
    bh, row_base = bh_row // (value_dim // ROW_TILE), (bh_row % (value_dim // ROW_TILE)) * ROW_TILE
    kh = bh % key_heads
    rows_, cols = tuple(row_base + i for i in range(ROW_TILE)), tuple(lane + i * 32 for i in range(key_dim // 32))
    current = UOp.alloc((ROW_TILE * key_dim // 32,), dtypes.float32, addrspace=AddrSpace.REG)
    initial = start_pos.eq(0)
    current = current.after(
        current.store(UOp.stack(*(initial.where(0, src[bh, r, col].float()) for r in rows_ for col in cols)))
    )
    token = UOp.range(count, 2)
    at = token + first
    keys = tuple(k[at, kh, col].load() for col in cols)
    queries = tuple(q[at, kh, col].load() for col in cols)
    updates, stores = [], []
    for row_idx, r in enumerate(rows_):
        previous = tuple(current.after(token)[row_idx * key_dim // 32 + i].load() for i in range(key_dim // 32))
        decayed = tuple(x * alpha[at, bh].load() for x in previous)
        bv = beta[at, bh].load()
        state_k = warp_reduce(
            sum((x * y for x, y in zip(decayed, keys, strict=True)), UOp.const(0, dtypes.float32)), full_wave=True
        )
        delta = (v[at, bh, r].load() - state_k) * bv
        updates += [x + delta * y for x, y in zip(decayed, keys, strict=True)]
        if core is not None:
            state_q = warp_reduce(
                sum((x * y for x, y in zip(decayed, queries, strict=True)), UOp.const(0, dtypes.float32)),
                full_wave=True,
            )
            stores.append(core[bh, at, r.valid(lane.eq(0))].store(state_q + delta * kq[at, kh].load()))
    step = UOp.group(*stores, current.store(UOp.stack(*updates))).end(token)
    if dst is None:
        return step.end(lane, bh_row).sink(arg=KernelInfo(name="verify_delta_scan", opts_to_apply=()))
    state_stores = (
        dst[bh, r, col].store(current.after(step)[row_idx * key_dim // 32 + i].load().cast(dst.dtype))
        for row_idx, r in enumerate(rows_)
        for i, col in enumerate(cols)
    )
    return UOp.group(*state_stores).end(lane, bh_row).sink(arg=KernelInfo(name="verify_delta_replay", opts_to_apply=()))


def _windows(states: Sequence[Tensor], rows: Tensor, positions: Sequence[Any], R: int) -> Tensor:
    """(B, hist + R, C): each session's convolution state (zeros at its first position), then its R rows (`rows`,
    B x R rows of C, session by session). C3's `_window` with R rows."""
    first = states[0]
    held = qb._initial(positions).where(0, first.cat(*states[1:], dim=0))
    return held.cat(rows.reshape(len(states), R, -1).cast(first.dtype), dim=1).contiguous()


def _after_row(window: Tensor, n: Tensor, hist: int) -> Tensor:
    """(B, hist, C): rows n_b + 1 .. n_b + hist of each session's window (B, hist + R, C), n (B,) int32: the
    convolution state after row n_b. A selection: each output row is its row of the window plus zeros."""
    B, width = int(window.shape[0]), int(window.shape[1])
    wanted = n.reshape(B, 1, 1) + 1 + Tensor.arange(hist).reshape(1, hist, 1)
    pick = Tensor.arange(width).reshape(1, 1, width) == wanted  # (B, hist, width)
    return pick.unsqueeze(-1).where(window.unsqueeze(1), 0).sum(2).cast(window.dtype)


# ---- the verify ------------------------------------------------------------------------------------------------


def _embed(model: Any, tokens: Tensor) -> Tensor:
    """The rows' embeddings (1, T, dim), each looked up on its own: a lookup of several tokens at once is a masked sum
    over the vocabulary (`tinyllm.tg.mtp.embed`)."""
    emb, T = model.token_embd, int(tokens.shape[1])
    tokens = tokens.to(emb.weight.device)
    return Tensor.cat(*(tl_embedding.lookup(emb, tokens[:, i : i + 1]) for i in range(T)), dim=1)


def _freqs(table: Tensor, positions: Sequence[Any], R: int) -> Tensor:
    """The rotation rows of each session's R positions, session by session: (1, B x R, ...)."""
    first = table[positions[0] : positions[0] + R]
    return Tensor.stack(first.cat(*[table[p : p + R] for p in positions[1:]], dim=0))


def verify(
    model: Any, rows: Sequence[qb.Row], tokens: Tensor, positions: Sequence[Any], R: int, table: int
) -> tuple[Tensor, Rollback]:
    """The streams before the final mixer, (1, padded(B x R), count, dim), of tokens (1, B x R) int32: session b's rows
    b R .. b R + R - 1 at positions[b] .. positions[b] + R - 1 (positions[b] a bound variable), on the state in
    rows[b], its n-gram rows read from the host table's slots table + b R ..; and what `commit` writes once the
    accepted counts are known."""
    B = len(rows)
    assert int(tokens.shape[1]) == B * R and len(positions) == B
    hc = model.config.hc
    back = Rollback(R)
    P = padded(B * R)
    x = _pad_rows(_embed(model, tokens).float(), P)
    x = x.unsqueeze(2).expand(1, P, hc.count, x.shape[-1]).contiguous()
    for block in model.blk:
        x = _block(block, x, rows, positions, R, table, back)
    return x, back


def head(model: Any, h: Tensor) -> Tensor:
    """Logits (rows, vocab) float32 of `verify`'s streams (padded rows too), as C3's head (`flash_batch.forward`)."""
    x = model.output_hc.mix(h)[0]
    return model.output(model.output_norm(x))[0].float()


def _block(
    block: Any, xs: Tensor, rows: Sequence[qb.Row], positions: Sequence[Any], R: int, table: int, back: Rollback
) -> Tensor:
    """`FFNBlock.__call__` (pinned commit) for R rows of each of B sessions."""
    if hasattr(block, "ple"):
        xs = xs + _ple(block.ple, xs, rows, positions, R, table, back)
    is_delta = isinstance(block, GatedDeltaNetBlock)

    def attend(h: Tensor) -> tuple[Tensor, None]:
        h = block.attn_norm(h)
        out = _delta(block, h, rows, positions, R, back) if is_delta else attention(block, h, rows, positions, R)
        return out, None

    xs, _ = block.hc_attn(xs, attend)
    return block.hc_ffn(xs, lambda h: (block._feed_forward(block.ffn_norm(h), None), None))[0].contiguous()


def _ple(
    ple: Any, xs: Tensor, rows: Sequence[qb.Row], positions: Sequence[Any], R: int, table: int, back: Rollback
) -> Tensor:
    """The n-gram layer (C3's `flash_batch._ple`) for R rows of each session: its convolution over the session's
    previous inputs and its rows; `commit` writes the state after the accepted rows."""
    B, n = len(rows), len(ple.ple.multipliers)
    T, P = B * R, int(xs.shape[1])
    emb = _pad_rows(ple.table.read(table, T, xs.device).reshape(1, T, -1).float(), P)
    if tl_hc.stream_rms_norm(ple.norm_query, xs, check=True) is None:
        s = (ple.norm_key(ple.key(emb).reshape(xs.shape)) * ple.norm_query(xs)).sum(-1, keepdim=True) * ple.dim**-0.5
    else:
        s = ple._score(emb, xs)
    gated = ple.value(emb).unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()
    states = [row.of(ple, "conv_state") for row in rows]
    window = _windows(states, ple.norm_conv(gated[:, :T]).flatten(2), positions, R)  # (B, hist + R, C)
    back.windows.append((states, window))
    weight = ple.conv1d["weight"]
    taps = (window[:, i * n : i * n + R] * weight[:, i] for i in range(weight.shape[1]))  # `short_conv`'s
    conv = functools.reduce(operator.add, taps).silu()
    return (gated + _pad_rows(conv.reshape(1, T, *gated.shape[2:]), P)).contiguous()


def attention(block: Any, x: Tensor, rows: Sequence[qb.Row], positions: Sequence[Any], R: int) -> Tensor:
    """C3's `flash_batch._attention` for R rows of each session (the MTP block's too): the projections, norms and
    rotations for all the rows, then per session the kernels a one-session call of R rows runs on its caches
    (`tinyllm.tg.kernels.qsa._attention`), then the gated output projection for all the rows."""
    cfg, ind = block.config, block.indexer
    idx = ind.idx
    B = len(rows)
    T, P = B * R, int(x.shape[1])  # x's rows past T: padding (`padded`)
    assert cfg.attn_output_gate and cfg.qk_norm == cfg.head_dim, "Flash-Next's attention: gated output, per-head norms"
    q, k, v = (proj(x)[:, :T] for proj in (block.attn_q, block.attn_k, block.attn_v))
    qg = q.reshape(1, T, cfg.n_heads, 2, cfg.head_dim)
    q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(1, T, cfg.n_heads * cfg.head_dim)
    q = block.attn_q_norm(q.reshape(1, T, cfg.n_heads, cfg.head_dim).transpose(1, 2))
    k = block.attn_k_norm(k.reshape(1, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2))
    v = v.reshape(1, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
    freqs = _freqs(block.freqs_cis, positions, R)
    q = apply_rope(q[..., : cfg.rope_dim], freqs).cat(q[..., cfg.rope_dim :], dim=-1).contiguous()
    k = apply_rope(k[..., : cfg.rope_dim], freqs).cat(k[..., cfg.rope_dim :], dim=-1)
    kv_rows = Tensor.stack(k, v).contiguous()  # (2, 1, kv heads, B R, head dim)
    keys = ind.attn_k(x)[:, :T].contiguous()
    iqs = ind.q_norm(ind.attn_q_b(x)[:, :T].reshape(1, T, idx.n_heads, idx.head_dim))
    iqs = apply_rope(iqs.transpose(1, 2), freqs, idx.rope_interleave).transpose(1, 2).float().contiguous()
    kpool, topb = idx.kpool, idx.top_k // idx.kpool
    weight = ind.k_norm.weight.float()
    outs = []
    for b, (row, pos) in enumerate(zip(rows, positions, strict=True)):
        lo, hi = b * R, (b + 1) * R
        cache = row.of(block, "cache_kv")
        kv = llm_model._update_cache(cache.transpose(0, 1), kv_rows[:, :, :, lo:hi].transpose(0, 1), (pos,), 3)
        kv = kv.transpose(0, 1)
        kg = llm_model._update_cache(row.of(ind, "cache_kg"), keys[:, lo:hi], (pos,), 1)
        blk = tl_qsa.update_block_keys(
            row.of(ind, "cache_blk"), kg, weight, block.freqs_cis, pos, R, R, ind.k_norm.eps, kpool
        )
        sel = tl_qsa.select(iqs[:, lo:hi].contiguous(), blk, pos, R, kpool, topb)
        outs.append(tl_qsa.attend(q[:, :, lo:hi].contiguous(), kv, sel, pos, R, kpool, topb, None))
    attn = outs[0].cat(*outs[1:], dim=2).transpose(1, 2).reshape(1, T, -1)
    return block.attn_output(_pad_rows(attn * gate.sigmoid(), P))


def _delta(block: Any, x: Tensor, rows: Sequence[qb.Row], positions: Sequence[Any], R: int, back: Rollback) -> Tensor:
    """A DeltaNet block for R rows of each of B sessions: the projections for all the rows; each row's convolution
    window (its session's previous inputs and the rows before it); C3's kernels of fixed code over all the rows for
    the convolution, norms and gates; a scan of each session's rows from its state, which it leaves as it was; the
    output norm and gate over all the rows. `commit` writes the states after the accepted rows."""
    ssm = block.config.ssm
    assert not ssm.kda
    B = len(rows)
    T, P = B * R, int(x.shape[1])  # x's rows past T: padding (`padded`)
    heads, v_dim, k_heads, k_dim = block.num_v_heads, block.head_v_dim, block.num_k_heads, block.head_k_dim
    assert k_dim % WARP_SIZE == 0 and v_dim % WARP_SIZE == 0
    x = x.half()
    states = [row.of(block, "conv_state") for row in rows]
    hist = int(states[0].shape[1])
    window = _windows(states, block.attn_qkv(x)[:, :T], positions, R)  # (B, hist + R, channels)
    back.windows.append((states, window))
    # each row's own window, (B R, hist + 1, channels): what C3's kernels read of one row
    per_row = Tensor.cat(*(window[b : b + 1, j : j + hist + 1] for b in range(B) for j in range(R)), dim=0)
    per_row = per_row.contiguous()
    weight = block.ssm_conv1d["weight"].flatten(1).contiguous()
    qn = Tensor.empty(T, k_heads, k_dim, dtype=dtypes.float32, device=x.device)
    kn, kq = Tensor.empty_like(qn), Tensor.empty(T, k_heads, dtype=dtypes.float32, device=x.device)
    fxn = functools.partial(flash_delta._qk_kernel, heads=k_heads, dim=k_dim)
    qn, kn, kq = Tensor.custom_kernel(qn, kn, kq, per_row, weight, fxn=fxn)[:3]
    beta_in = block.ssm_beta(x)[:, :T].contiguous().reshape(T, heads)
    alpha_in = block.ssm_alpha(x)[:, :T].contiguous().reshape(T, heads)
    v = Tensor.empty(T, heads, v_dim, dtype=dtypes.float32, device=x.device)
    beta = Tensor.empty(T, heads, dtype=dtypes.float32, device=x.device)
    alpha = Tensor.empty_like(beta)
    bound = ssm.gate_lower_bound
    fxn = functools.partial(
        flash_delta._v_kernel, first=2 * k_heads * k_dim, lower_bound=None if bound is None else float(bound)
    )
    a = block.ssm_a.contiguous()
    v, beta, alpha = Tensor.custom_kernel(
        v, beta, alpha, per_row, weight, beta_in, alpha_in, block.ssm_dt["bias"].contiguous(), a, fxn=fxn
    )[:3]
    recurrent = [row.of(block, "recurrent_state") for row in rows]
    operands = tuple(t.uop.contiguous() for t in (qn, kn, v, beta, alpha, kq))
    back.scans.append((recurrent, operands))
    core = Tensor.empty(heads, T, v_dim, dtype=dtypes.float32, device=x.device).uop
    for b, (state, pos) in enumerate(zip(recurrent, positions, strict=True)):
        position = Tensor(pos)
        assert position.uop.is_bound_var
        contig = (core, *operands, state.uop.after(position.uop))
        params = tuple(UOp.placeholder_like(t, slot=i) for i, t in enumerate(contig))
        kernel = _scan_kernel(*params, None, position.uop.unbound(), b * R, R, k_heads)
        core = core.after(kernel.call(*contig))
    gate = block.attn_gate(x)[:, :T].float().contiguous().reshape(T, heads * v_dim)
    norm = block.ssm_norm
    z = Tensor.empty(T, heads * v_dim, dtype=dtypes.half, device=x.device)
    fxn = functools.partial(deltafuse._out_kernel, eps=norm.eps, silu=bool(ssm.silu_gate), tile=0)
    z = Tensor.custom_kernel(z, Tensor(core), gate, norm.weight.contiguous(), fxn=fxn)[0]
    return block.ssm_out(_pad_rows(z.cast(x.dtype).reshape(1, T, -1), P))


def commit(back: Rollback, n: Tensor, positions: Sequence[Any], vhs: Sequence[Tensor], h: Tensor) -> list[UOp]:
    """The writes that leave each session as after its row n_b (n (B,) int32 on the device): the recurrent states
    replayed over the accepted rows, the convolution states from their windows, and `_vh` (vhs[b], (1, r + 1,
    count, dim)) from the rows' streams h (1, padded(B R), count, dim), the first R of its rows, the others zero, as
    `UpstreamSession._checked` keeps them. The uops a program's output must come after."""
    R, B = back.R, int(n.shape[0])
    writes: list[UOp] = []
    keep = (Tensor.arange(R).reshape(1, R) <= n.reshape(B, 1)).reshape(B * R, 1)  # rows 0 .. n_b of each session
    for recurrent, (qn, kn, v, beta, alpha, kq) in back.scans:
        kept = (Tensor(beta), 0.0), (Tensor(alpha), 1.0)  # a rejected row: beta 0 and decay 1, an exact no-op
        beta_m, alpha_m = (keep.where(t, value).contiguous().uop for t, value in kept)
        ops = (qn, kn, v, beta_m, alpha_m, kq)
        k_heads = int(qn.shape[1])
        for b, (state, pos) in enumerate(zip(recurrent, positions, strict=True)):
            position = Tensor(pos)
            src = state.uop.after(position.uop)
            contig = (*ops, src, state.uop.after(src))
            params = tuple(UOp.placeholder_like(t, slot=i) for i, t in enumerate(contig))
            kernel = _scan_kernel(None, *params[:7], params[7], position.uop.unbound(), b * R, R, k_heads)
            writes.append(kernel.call(*contig))
    for states, window in back.windows:
        hist = int(states[0].shape[1])
        after = _after_row(window, n, hist).contiguous()
        writes += [state.uop.store(after[b : b + 1].uop) for b, state in enumerate(states)]
    for b, vh in enumerate(vhs):
        streams = h[:, b * R : (b + 1) * R].float()
        extra = int(vh.shape[1]) - R
        assert extra >= 0
        streams = streams.pad(tuple((0, extra) if i == 1 else None for i in range(streams.ndim)))
        writes.append(vh.uop.store(streams.contiguous().uop))
    return writes


def _draw_rows(vals: Tensor, ids: Tensor, params: Tensor) -> Tensor:
    """`tinyllm.tg.sampler._draw` for N rows at once: vals and ids (N, CANDIDATES), params (N, PARAMS); (N,) the
    tokens, each row's in that function's order of operations."""
    temperature, top_k, top_p, min_p, u = (params[:, i : i + 1] for i in range(PARAMS))
    positions = Tensor.arange(CANDIDATES).to(vals.device).reshape(1, CANDIDATES)
    scaled = (vals - vals[:, :1]) / temperature.maximum(1e-6)
    p = scaled.exp() * (positions < top_k).float()
    p = p / p.sum(1, keepdim=True)
    cum = p.cumsum(1)
    keep = ((cum - p) < top_p) & (p >= min_p * p[:, :1])  # the smallest prefix reaching top_p; at least the first
    q = p * keep.float()
    q = q / q.sum(1, keepdim=True)
    choice = (q.cumsum(1) <= u).cast(dtypes.int32).sum(1, keepdim=True).minimum(CANDIDATES - 1)
    return (positions == choice).where(ids, 0).sum(1)


def _sample_rows(logits: Tensor, params: Tensor) -> Tensor:
    """`tinyllm.tg.sampler.sample_row` of N rows, (N, OUTPUT): logits (N, vocab), params (N, PARAMS). The log-sum-exp
    and the draw run once over all the rows: with a row's own kernels (`sample_row` on each row), the first row's
    log-sum-exp came out 1 ulp apart from the other rows' at 6 sessions. The top-k (a custom kernel, exact) runs a
    row at a time."""
    N = int(logits.shape[0])
    rows = logits.float()
    lse = rows.logsumexp(1)
    found = [topk(rows[i], CANDIDATES) for i in range(N)]
    vals, ids = Tensor.stack(*(v for v, _ in found)), Tensor.stack(*(i for _, i in found))
    token = _draw_rows(vals, ids, params)
    return Tensor.cat(token.float().reshape(N, 1), lse.reshape(N, 1), vals, ids.float(), dim=1)


def verify_function(session: Any, keys: Sequence[tuple[int, str]], table: int, B: int, R: int) -> Any:
    """The verify program of B sessions, R rows each: (io_in, io_out, the sessions' tensors at `keys`, B positions).
    io_in (B R (PARAMS + 1),): each row's sampler settings, then its token (the last token, then the K drafts);
    io_out (B R OUTPUT + B,): each row's `sample_row` (`_sample_rows`), then each session's n."""
    model, per = session.model, len(keys)
    vh_key = (id(session), "_vh")

    def run(io_in: Tensor, io_out: Tensor, *rest: Any) -> Tensor:
        grid = io_in.reshape(B, R, PARAMS + 1)
        tokens = grid[:, :, PARAMS].cast(dtypes.int32).reshape(1, B * R)
        rows = qb.rows_from(keys, rest[: per * B])
        positions = rest[per * B :]
        h, back = verify(model, rows, tokens, positions, R, table)
        logits = head(model, h)  # (B R, vocab)
        samples = _sample_rows(logits[: B * R], grid[:, :, :PARAMS].reshape(B * R, PARAMS))  # (B R, OUTPUT)
        n = Tensor.stack(
            *(spec.leading_matches(samples[b * R : (b + 1) * R, 0], grid[b, 1:, PARAMS]) for b in range(B))
        )
        writes = commit(back, n, positions, [row.tensors[vh_key] for row in rows], h)
        out = samples.flatten().cat(n.float()).contiguous()
        return io_out.assign(Tensor(out.uop.after(*writes))).realize()

    return run


# ---- the drafts ------------------------------------------------------------------------------------------------


def _mtp_input(model: Any, mtp: Any, tokens: Tensor, h: Tensor) -> Tensor:
    """`StreamMTPBlock.hidden`'s input to the block, (1, T, count, dim), from tokens (1, T) and streams h."""
    _, T, count, dim = h.shape
    e = _embed(model, tokens).float()
    en = mtp.nextn.enorm(e).unsqueeze(2).expand(1, T, count, dim)
    hn = tl_hc.stream_rms_norm(mtp.nextn.hnorm, h)
    x = en.cat(mtp.nextn.hnorm(h.float()) if hn is None else hn, dim=-1).reshape(1, T * count, 2 * dim)
    return mtp.nextn.eh_proj(x).reshape(1, T, count, dim)


def _pick(t: Tensor, first: int, row: Any) -> Tensor:
    """Row first + row of t along its second axis, kept as an axis of 1 (`row` an int or a bound variable)."""
    return t.shrink(tuple((first + row, first + row + 1) if i == 1 else None for i in range(t.ndim)))


def _mtp_rows(
    mtp: Any,
    x: Tensor,
    tokens: Tensor,
    rows: Sequence[qb.Row],
    positions: Sequence[Any],
    R: int,
    picked: Sequence[Any] | None,
) -> Tensor:
    """`StreamMTPBlock._one_row` over R rows of each session, the attention on each session's caches; with `picked`
    (a row of each session) the feed-forward for those rows alone. (1, B, count, dim). The body is a tinygrad
    `function`, as there: a draft program writes a session's MTP cache once a pass, and the function orders each
    pass's writes before the next pass's reads (in one graph, two writes of one buffer are refused)."""
    B = len(rows)

    @function(precompile=True, allow_implicit=True)  # type: ignore[untyped-decorator]
    def run(x: Tensor, tokens: Tensor, *v: Any) -> Tensor:
        at, chosen = v[:B], v[B:]

        def attend(h: Tensor) -> tuple[Tensor, None]:
            return attention(mtp, mtp.attn_norm(h), rows, at, R), None

        x, _ = mtp.hc_attn(x, attend)
        if chosen:
            x = Tensor.cat(*(_pick(x, b * R, p) for b, p in enumerate(chosen)), dim=1)
            tokens = Tensor.cat(*(_pick(tokens, b * R, p) for b, p in enumerate(chosen)), dim=1)
        return mtp.hc_ffn(x, lambda h: (mtp._feed_forward(mtp.ffn_norm(h), tokens), None))[0].contiguous()

    return run(x, tokens, *positions, *(picked or ()))


def _draft_tokens(session: Any, g: Tensor) -> Tensor:
    """Each session's draft (B,) int32 from the MTP block's streams g (1, B, count, dim): the draft head's most
    likely token (`UpstreamSession._draft_token` without sampling), the head over all the rows at once."""
    B = int(g.shape[1])
    logits = session._draft_head(session.mtp.head(g)).float().reshape(B, -1)
    ids = Tensor.cat(*(topk(logits[b].contiguous(), 1)[1].reshape(1) for b in range(B)))
    return session._token_ids(ids).reshape(B)


def drafts(
    session: Any,
    rows: Sequence[qb.Row],
    vhs: Sequence[Tensor],
    tokens: Tensor,
    prevs: Sequence[Any],
    picked: Sequence[Any],
    positions: Sequence[Any],
    K: int,
) -> Tensor:
    """K drafts of each of B sessions, (B, K) int32 (`UpstreamSession._chain`): the MTP block over each session's
    previous verify rows, tokens (1, B r1) the tokens the main model chose there and vhs[b] (1, r1, count, dim) its
    streams, at prevs[b]: the block's cache written for all of them, the first draft from row picked[b]; then K - 1
    steps of one row a session at positions[b] + j - 1."""
    model, mtp = session.model, session.mtp
    B = len(rows)
    r1 = int(vhs[0].shape[1])
    h = vhs[0].cat(*vhs[1:], dim=1) if B > 1 else vhs[0]  # (1, B r1, count, dim)
    x = _pad_rows(_mtp_input(model, mtp, tokens, h), padded(B * r1))
    g = _mtp_rows(mtp, x, tokens, rows, prevs, r1, picked)
    out = [_draft_tokens(session, g)]
    for j in range(1, K):
        last = out[-1].reshape(1, B)
        at = [p if j == 1 else p + (j - 1) for p in positions]
        g = _mtp_rows(mtp, _mtp_input(model, mtp, last, g), last, rows, at, 1, None)
        out.append(_draft_tokens(session, g))
    return Tensor.stack(*out, dim=1)


def draft_function(session: Any, keys: Sequence[tuple[int, str]], B: int, K: int) -> Any:
    """The draft program of B sessions: (io_in, io_out, the sessions' tensors at `keys`, then B previous verify
    positions, B accepted rows, B positions). io_in (B r1,): each session's `_mtp_tokens`; io_out (B K,): the
    drafts."""
    per = len(keys)
    vh_key = (id(session), "_vh")

    def run(io_in: Tensor, io_out: Tensor, *rest: Any) -> Tensor:
        rows = qb.rows_from(keys, rest[: per * B])
        v = rest[per * B :]
        vhs = [row.tensors[vh_key] for row in rows]
        r1 = int(vhs[0].shape[1])
        tokens = io_in.reshape(1, B * r1).cast(dtypes.int32)
        out = drafts(session, rows, vhs, tokens, v[:B], v[B : 2 * B], v[2 * B : 3 * B], K)
        return io_out.assign(out.float().reshape(B * K)).realize()

    return run


def variables(count: int, max_context: int, rows: int) -> tuple[list[UOp], list[UOp], list[UOp]]:
    """The variables of a batched cycle's sessions: the previous verify's first position, its accepted row (below
    `rows`), and the position of the verify's first row."""
    prev = [UOp.variable(f"draft_prev_{b}", 0, max_context - 1) for b in range(count)]
    row = [UOp.variable(f"draft_row_{b}", 0, rows - 1) for b in range(count)]
    pos = [UOp.variable(f"verify_pos_{b}", 0, max_context - 1) for b in range(count)]
    return prev, row, pos
