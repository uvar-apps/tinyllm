"""Qwen4-35B-A3B's copy of the gated residual's prefill path in `tinyllm.tg.kernels.hc`.

Only Qwen4's gated residuals run this (`tinyllm.qwen4.tg.kernels.hook.GatedResidual`); every other model runs
`tinyllm.tg.kernels.hc`, which this module leaves as it was and reuses for everything else: the norm kernel, the
residual updates handed from one norm kernel to the next and the blocks' calls (`_updates`, `_stream_targets` and
the flags are that module's, read when a call is built, so both sides of a hand-off see the same ones).

What differs: the down projection reads its activations by tile, and the up projection forms the mix in its stores,
on Qwen4's gemm (`tinyllm.qwen4.tg.kernels.gemm`), which takes BF16 and F16 layers too.
"""

from __future__ import annotations

from typing import Any

from tinygrad import Tensor, UOp, dtypes

from tinyllm.qwen4.tg.kernels import gemm
from tinyllm.tg.kernels import hc as _hc
from tinyllm.tg.kernels import wmma


def call(block: Any, xs: Tensor, sublayer: Any) -> tuple[Tensor, Tensor | None]:
    """`GatedResidual.__call__` for a prefill call that `tinyllm.tg.kernels.hc.serves` takes (and not as a call of a
    few rows): the body of that module's hook, with Qwen4's gemm and `mix`."""
    B, T = xs.shape[:2]
    # the down projection reads its activations by tile when it is a layer of the tiled kernel (gemm.py)
    ggml_type = gemm.takes_blocked(block.down, T, xs.device)
    # those calls (whole blocks of rows) also take the residual update of the sublayer before into the norm
    # kernel; smaller calls compute as they did
    fuse = _hc.FUSE_UPDATE and ggml_type is not None
    parts = _hc._updates.pop(id(xs), None) if fuse else None
    before = None
    target = None
    if parts is not None:  # xs is the sum the gated residual before returned: this norm kernel computes it
        xs, before = parts[0], parts[1:]
        target = _hc._stream_targets.pop(id(block), None)
    else:
        xs = xs.contiguous()  # the streams once in memory: the norm and the residual update read them
    xn, gates, invs, xs = _hc.norm_inject(block, xs, ggml_type is not None, before, target=target)
    if ggml_type is None:
        low = block.down(xn)
    else:
        low = gemm.blocked_linear(block.down, ggml_type, xn, int(T)).reshape(B, T, -1)
    mixed = mix(block, (low / block.count).silu(), xs, invs, xn if ggml_type is not None else None)
    out, aux = sublayer(mixed)
    result = xs + out.unsqueeze(2) * gates.unsqueeze(-1)
    if fuse:
        _hc._remember(result, (xs, out, gates))
    return result, aux


def mix(block: Any, h: Tensor, xs: Tensor, invs: Tensor, xn: Tensor | None = None) -> Tensor:
    """`tinyllm.tg.kernels.hc.mix` for a Qwen4-35B-A3B block, where BF16 and F16 up projections take the tiled gemm
    too: an up projection that kernel reads (Q8_0, Q6_K, BF16, F16) of whole 128-row blocks forms the mix in its
    stores (`gemm.mix_linear`); with `xn`, from the norm kernel's fp16 streams by tile (`MIX_TILES`)."""
    B, T, count, dim = xs.shape
    weight = block.norm.weight.reshape(count, dim)
    up = block.up
    # the layer's type as the linear hook chooses its kernel on the first call (it adopts the packed weights)
    found = gemm.layer_type(up) if _hc.MIX else None
    R = int(xs.max_shape[1])
    if found is None or (isinstance(T, UOp) and int(B) != 1):  # one sequence: padding comes last
        normed = xs * invs.unsqueeze(-1) * weight
        return (up(h).sigmoid().reshape(xs.shape) * normed).mean(2)
    ggml_type = found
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
            gemm.layer_raw(up, ggml_type),
            ggml_type,
            hx,
            flat_xs,
            invp.float().contiguous().reshape(B * R, count),
            weight.float().contiguous().reshape(count * dim),
            xn if _hc.MIX_TILES and rows is None else None,
        )
    out = out.reshape(B, R, dim)
    return out[:, :T] if isinstance(T, UOp) else out
