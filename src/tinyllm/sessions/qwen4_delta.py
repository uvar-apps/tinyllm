"""The DeltaNet blocks of a batched step (`tinyllm.sessions.qwen4_batch`): B rows of B sessions, each row one token
of its own session, computed so that a row's bits do not depend on its place in the call.

tinygrad's kernels for the convolution, the norms and the gates over B rows are BEAM-searched, and a search may
vectorize over the rows: the rows of one vector then round apart (rows 1 to 3 of a four-wide vector differed from
row 0 in the values, at 8 rows; at 2 rows a key head's queries differed at one step), and two sessions given one
prompt part after a few steps. Here kernels of fixed code (`opts_to_apply=()`, no search) take the rows as a grid
dimension, so every row runs the same code:

- `_qk_kernel`, a wave per row and key head: the convolution and SiLU of the head's query and key channels over the
  row's window (its session's previous inputs, then the row's), both norms, and their dot product, as
  `tinyllm.tg.kernels.deltafuse`'s `delta_qk` computes a prefill's.
- `_v_kernel`, a wave per row and value head: the convolution and SiLU of the head's value channels, and the head's
  beta and decay.
- `_step_kernel`, a launch per row on its session's recurrent state: `tinyllm.tg.kernels.deltanet`'s one-token scan
  with the row's operands read from the batched buffers (value head h reads key head h % key heads, as
  deltafuse's scan does). The row is a constant of the kernel: the rows' kernels differ in their indices only.
- deltafuse's `_out_kernel` with the rows as its tokens: the norm of the scan's outputs times the output gate.

The arithmetic runs in float32, as deltafuse's prefill kernels: the rows round apart from one-row decoding's
(tinygrad's kernels in the state's dtype). Decision 3 of docs/07: with more than one session, a request's text may
depend on how many requests decode beside it.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

from tinygrad import Tensor, UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.llm.kernels.amd import WARP_SIZE, warp_reduce
from tinygrad.uop.ops import AxisType, KernelInfo, Ops

from tinyllm.tg.kernels import deltafuse

ROW_TILE = 4  # value rows of the state a workgroup of the scan takes, as deltanet's scan


def _conv(window: UOp, weight: UOp, row: UOp, channel: UOp, width: int) -> UOp:
    """SiLU of the convolution at one row and channel: the taps in order over the row's window."""
    total = None
    for i in range(width):
        term = window[row, i, channel].load().cast(dtypes.float32) * weight[channel, i].load().cast(dtypes.float32)
        total = term if total is None else total + term
    assert total is not None
    return total.silu()


@functools.cache
def _qk_kernel(qn: UOp, kn: UOp, kq: UOp, window: UOp, weight: UOp, heads: int, dim: int) -> UOp:
    """Queries and keys of every row and key head: convolution, SiLU, the l2 norm tinygrad writes as an RMS norm over
    the head divided by sqrt(dim), the queries' further 1 / sqrt(dim), and the dot product of the two."""
    rows, width = int(window.shape[0]), int(window.shape[1])
    qn, kn, kq = qn.reshape(rows, heads, dim), kn.reshape(rows, heads, dim), kq.reshape(rows, heads)
    row, head = UOp.range(rows, 0, AxisType.GLOBAL), UOp.range(heads, 1, AxisType.GLOBAL)
    lane = UOp.range(WARP_SIZE, 2, AxisType.LOCAL)
    cols = [lane + i * WARP_SIZE for i in range(dim // WARP_SIZE)]
    qs = [_conv(window, weight, row, head * dim + c, width) for c in cols]
    ks = [_conv(window, weight, row, (heads + head) * dim + c, width) for c in cols]

    def scale(values: list[UOp], extra: float) -> list[UOp]:
        squares = warp_reduce(sum((v * v for v in values[1:]), values[0] * values[0]), Ops.ADD, full_wave=True)
        inv = (squares / dim + 1e-6 / dim).rsqrt()
        return [v * inv / dim**0.5 * extra if extra != 1.0 else v * inv / dim**0.5 for v in values]

    qs, ks = scale(qs, dim**-0.5), scale(ks, 1.0)
    dot = warp_reduce(sum((a * b for a, b in zip(qs[1:], ks[1:], strict=True)), qs[0] * ks[0]), Ops.ADD, full_wave=True)
    stores = [qn[row, head, c].store(v) for v, c in zip(qs, cols, strict=True)]
    stores += [kn[row, head, c].store(v) for v, c in zip(ks, cols, strict=True)]
    stores.append(kq[row, head.valid(lane.eq(0))].store(dot))
    return UOp.group(*stores).end(lane, head, row).sink(arg=KernelInfo(name="batch_delta_qk", opts_to_apply=()))


@functools.cache
def _v_kernel(
    v: UOp,
    beta: UOp,
    alpha: UOp,
    window: UOp,
    weight: UOp,
    beta_in: UOp,
    alpha_in: UOp,
    bias: UOp,
    a: UOp,
    first: int,
    lower_bound: float | None,
) -> UOp:
    """Values of every row and value head, (rows, heads, dim): convolution and SiLU of the channels from `first` on;
    and each head's beta (the sigmoid of its projection) and decay (exp of the log decay: softplus(g) * a, or with a
    lower bound sigmoid(g * |a|) * bound, g the projection plus the bias)."""
    rows, heads, dim = (int(n) for n in v.shape)
    width = int(window.shape[1])
    row, head = UOp.range(rows, 0, AxisType.GLOBAL), UOp.range(heads, 1, AxisType.GLOBAL)
    lane = UOp.range(WARP_SIZE, 2, AxisType.LOCAL)
    stores = []
    for i in range(dim // WARP_SIZE):
        r = lane + i * WARP_SIZE
        stores.append(v[row, head, r].store(_conv(window, weight, row, first + head * dim + r, width)))
    b = beta_in[row, head].load().cast(dtypes.float32).sigmoid()
    g = alpha_in[row, head].load().cast(dtypes.float32) + bias[head].load().cast(dtypes.float32)
    av = a[head].load().cast(dtypes.float32)
    log_alpha = g.softplus() * av if lower_bound is None else (g * av.abs()).sigmoid() * lower_bound
    stores.append(beta[row, head.valid(lane.eq(0))].store(b))
    stores.append(alpha[row, head.valid(lane.eq(0))].store(log_alpha.exp()))
    return UOp.group(*stores).end(lane, head, row).sink(arg=KernelInfo(name="batch_delta_v", opts_to_apply=()))


@functools.cache
def _step_kernel(
    core: UOp,
    q: UOp,
    k: UOp,
    v: UOp,
    beta: UOp,
    alpha: UOp,
    kq: UOp,
    src: UOp,
    dst: UOp,
    start_pos: UOp,
    row: int,
    key_heads: int,
) -> UOp:
    """`tinyllm.tg.kernels.deltanet._step_kernel` (one token) for row `row` of the batched operands: q, k (rows,
    key heads, key dim), kq (rows, key heads), v (rows, heads, value dim), beta, alpha (rows, heads); the state read
    from `src` and written to `dst` ((1, heads, value dim, key dim), one session's); its outputs written to
    core[:, row] ((heads, rows, value dim), deltafuse's layout), the other rows' kept."""
    heads, rows, value_dim = (int(n) for n in core.shape)
    key_dim = int(q.shape[-1])
    assert key_dim % 32 == 0 and value_dim % ROW_TILE == 0 and 0 <= row < rows and heads % key_heads == 0
    src, dst = (x.reshape(heads, value_dim, key_dim) for x in (src, dst))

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
    token = UOp.range(1, 2)
    at = token + row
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
        state_q = warp_reduce(
            sum((x * y for x, y in zip(decayed, queries, strict=True)), UOp.const(0, dtypes.float32)), full_wave=True
        )
        delta = (v[at, bh, r].load() - state_k) * bv
        updates += [x + delta * y for x, y in zip(decayed, keys, strict=True)]
        stores.append(core[bh, at, r.valid(lane.eq(0))].store(state_q + delta * kq[at, kh].load()))
    step = UOp.group(*stores, current.store(UOp.stack(*updates))).end(token)
    state_stores = (
        dst[bh, r, col].store(current.after(step)[row_idx * key_dim // 32 + i].load().cast(dst.dtype))
        for row_idx, r in enumerate(rows_)
        for i, col in enumerate(cols)
    )
    name = "batch_delta_step"
    return UOp.group(*state_stores).end(lane, bh_row).sink(arg=KernelInfo(name=name, opts_to_apply=()))


def delta(
    block: Any,
    x: Tensor,
    window: Tensor,
    sources: Sequence[UOp],
    recurrent: Sequence[Tensor],
    positions: Sequence[Any],
) -> Tensor:
    """A DeltaNet block's attention for B rows: x (1, B, dim) the rows' inputs, `window` (B, hist + 1, channels) each
    row's convolution window (its session's previous inputs, zero at position 0, then the row's projection),
    `sources[b]` row b's recurrent state as its scan reads it (ordered after what must precede it),
    `recurrent[b]` that state's tensor, positions[b] row b's position (a bound variable)."""
    B = len(recurrent)
    ssm = block.config.ssm
    assert not ssm.kda and int(window.shape[0]) == B
    heads, v_dim, k_heads, k_dim = block.num_v_heads, block.head_v_dim, block.num_k_heads, block.head_k_dim
    assert k_dim % WARP_SIZE == 0 and v_dim % WARP_SIZE == 0
    weight = block.ssm_conv1d["weight"].flatten(1).contiguous()
    qn = Tensor.empty(B, k_heads, k_dim, dtype=dtypes.float32, device=x.device)
    kn, kq = Tensor.empty_like(qn), Tensor.empty(B, k_heads, dtype=dtypes.float32, device=x.device)
    fxn = functools.partial(_qk_kernel, heads=k_heads, dim=k_dim)
    qn, kn, kq = Tensor.custom_kernel(qn, kn, kq, window, weight, fxn=fxn)[:3]
    beta_in = block.ssm_beta(x).contiguous().reshape(B, heads)
    alpha_in = block.ssm_alpha(x).contiguous().reshape(B, heads)
    v = Tensor.empty(B, heads, v_dim, dtype=dtypes.float32, device=x.device)
    beta = Tensor.empty(B, heads, dtype=dtypes.float32, device=x.device)
    alpha = Tensor.empty_like(beta)
    bound = ssm.gate_lower_bound
    fxn = functools.partial(_v_kernel, first=2 * k_heads * k_dim, lower_bound=None if bound is None else float(bound))
    a = block.ssm_a.contiguous()
    v, beta, alpha = Tensor.custom_kernel(
        v, beta, alpha, window, weight, beta_in, alpha_in, block.ssm_dt["bias"].contiguous(), a, fxn=fxn
    )[:3]
    core = Tensor.empty(heads, B, v_dim, dtype=dtypes.float32, device=x.device).uop
    operands = tuple(t.uop.contiguous() for t in (qn, kn, v, beta, alpha, kq))
    for b, (src, state, pos) in enumerate(zip(sources, recurrent, positions, strict=True)):
        position = Tensor(pos)
        assert position.uop.is_bound_var
        src = src.after(position.uop)
        dst = state.uop.after(src)
        contig = (core, *operands, src, dst)
        params = tuple(UOp.placeholder_like(t, slot=i) for i, t in enumerate(contig))
        call = _step_kernel(*params, position.uop.unbound(), b, k_heads).call(*contig)
        core = core.after(call)
    gate = block.attn_gate(x).float().contiguous().reshape(B, heads * v_dim)
    norm = block.ssm_norm
    z = Tensor.empty(B, heads * v_dim, dtype=dtypes.half, device=x.device)
    fxn = functools.partial(deltafuse._out_kernel, eps=norm.eps, silu=bool(ssm.silu_gate), tile=0)
    z = Tensor.custom_kernel(z, Tensor(core), gate, norm.weight.contiguous(), fxn=fxn)[0]
    return block.ssm_out(z.cast(x.dtype).reshape(1, B, -1))
