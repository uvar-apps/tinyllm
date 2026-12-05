"""Qwen4-35B-A3B's copy of the DeltaNet prefill in `tinyllm.tg.kernels.deltafuse`.

Only Qwen4's DeltaNet blocks run this (`tinyllm.qwen4.tg.kernels.hook.Delta`, `tinyllm.qwen4.tg.speculative.SpecDelta`);
every other model runs `tinyllm.tg.kernels.deltafuse`, which this module leaves as it was and reuses for everything
else (its kernels, `serves`, the verify). What differs: the output projection reads its activations by tile on
Qwen4's gemm (`tinyllm.qwen4.tg.kernels.gemm`), which takes BF16 and F16 layers too.
"""

from __future__ import annotations

import functools
from typing import Any

from tinygrad import Tensor, UOp, dtypes

from tinyllm.qwen4.tg.kernels import gemm
from tinyllm.tg.kernels.deltafuse import _out_kernel, _qk_kernel, _v_kernel
from tinyllm.tg.kernels.deltanet import gated_delta_rows


def prefill(block: Any, x: Tensor, start_pos: Any, real: Any = None, mid: int = 0) -> Tensor:
    """`GatedDeltaNetBlock._attention` for a call `serves` accepts. `real` (a bound variable): the rows before it
    are the prompt's and the others padding, exact no-ops for the recurrent state, as tinygrad makes the padding
    of a symbolic chunk (beta 0, decay 1); the convolution state is the one after row `real` - 1. `mid`: the
    recurrent and convolution state after row `mid` - 1 is kept in `block.mid_state` and `block.mid_conv`
    (0: not). Both rows must be at least the convolution's reach into the call."""
    B, T, _ = x.shape
    ssm = block.config.ssm
    assert len(start_pos) == 1 and isinstance(T, int) and B == 1 and not ssm.kda
    pos = start_pos[0]
    assert isinstance(pos, UOp), "the position must be a bound variable"
    heads, v_dim, k_heads, k_dim = block.num_v_heads, block.head_v_dim, block.num_k_heads, block.head_k_dim
    hist, channels = block.ssm_conv_kernel - 1, block.conv_channels
    assert hist <= T and (not mid or mid >= hist)

    x = x.half()
    gate = block.attn_gate(x).float().contiguous().reshape(T, heads * v_dim)
    beta = block.ssm_beta(x).sigmoid().reshape(B, T, heads)
    g = (block.ssm_alpha(x).float() + block.ssm_dt["bias"]).reshape(B, T, heads, -1)
    a, lb = block.ssm_a.reshape(heads, -1), ssm.gate_lower_bound
    log_alpha = g.softplus() * a if lb is None else (g * a.abs()).sigmoid() * lb
    if real is not None:  # padding rows: beta 0 and decay 1
        keep = Tensor.arange(T).reshape(1, T, 1) < Tensor(real)
        beta, log_alpha = keep.where(beta, 0), keep.unsqueeze(-1).where(log_alpha, 0)
    beta, alpha = beta.transpose(1, 2).float(), log_alpha.transpose(1, 2).exp()

    state = block.conv_state
    qkv = block.attn_qkv(x).float().contiguous().reshape(T, channels)
    weight = block.ssm_conv1d["weight"].flatten(1).contiguous()
    position, old = Tensor(pos), state.reshape(hist, channels)
    qn = Tensor.empty(B, k_heads, T, k_dim, dtype=dtypes.float32, device=x.device)
    kn, kq = Tensor.empty_like(qn), Tensor.empty(B, k_heads, T, dtype=dtypes.float32, device=x.device)
    fxn = functools.partial(_qk_kernel, heads=k_heads, dim=k_dim, hist=hist)
    qn, kn, kq = Tensor.custom_kernel(qn, kn, kq, qkv, old, weight, position, fxn=fxn)[:3]
    v = Tensor.empty(B, heads, T, v_dim, dtype=dtypes.float32, device=x.device)
    fxn = functools.partial(_v_kernel, first=2 * k_heads * k_dim, hist=hist)
    v = Tensor.custom_kernel(v, qkv, old, weight, position, fxn=fxn)[0]

    # the previous inputs after the call are its last rows (after the last real row), whatever they were before.
    # Nothing orders a write of the state after the kernels above, which read it as it was (tinygrad's own store
    # reads the window it built from the state). So the stores read the projection as a later state of its buffer,
    # one that follows the first kernel; the scheduler then runs every reader of the earlier state, the second
    # kernel too, before it. Naming both kernels there would order each before the other
    after = Tensor(qkv.uop.after(kq.uop))
    end = T if real is None else real
    stores = [state.uop.store(after[end - hist : end].reshape(B, hist, channels).cast(state.dtype).uop)]
    if mid:
        rows = after[mid - hist : mid].reshape(B, hist, channels).cast(state.dtype)
        stores.append(block.mid_conv.uop.store(rows.uop))

    snapshots = [(mid, block.mid_state.uop)] if mid else []
    stores_ = tuple(stores)
    core = gated_delta_rows(qn, kn, v, beta, alpha, block.recurrent_state.uop, snapshots, position, stores_, kq)
    norm = block.ssm_norm
    # the output projection reads its activations by tile when it is a layer of the tiled kernel (gemm.py)
    ggml_type = gemm.takes_blocked(block.ssm_out, T, x.device)
    tiles = gemm.blocked_shape(T, heads * v_dim)
    z = Tensor.empty(*((T, heads * v_dim) if ggml_type is None else tiles), dtype=dtypes.half, device=x.device)
    tile = 0 if ggml_type is None else tiles[2]
    fxn = functools.partial(_out_kernel, eps=norm.eps, silu=bool(ssm.silu_gate), tile=tile)
    z = Tensor.custom_kernel(z, core, gate, norm.weight.contiguous(), fxn=fxn)[0]
    if ggml_type is None:
        return block.ssm_out(z.cast(x.dtype).reshape(B, T, -1))
    return gemm.blocked_linear(block.ssm_out, ggml_type, z, T).reshape(B, T, -1)
