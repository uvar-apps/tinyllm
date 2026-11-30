"""Q8_0 linear layers in calls of rows that are not whole blocks of 16 (decoding, the speculative verify, the MTP
block), reading weights repacked once at load into aligned arrays.

A GGUF Q8_0 block is 34 bytes, an fp16 scale and 32 int8 weights, so a block is only halfword-aligned and tinygrad's
decode kernel (`amd_gguf._quant_decode_body`, Q8_0 being one of its HALFWORD_QUANTS) assembles each group's eight
weight words from sixteen halfword loads. `repack` splits the blocks into the int8 weights, 32 bytes a group, and the
scales; the kernels here are tinygrad's (its grid, `amd_gguf._decode_linear`, or `linear_rows`' for short rows) with
the group's weights read as one 32-byte vector and its scale from the scales. The products, their order and the
sums are tinygrad's, so the outputs are the same bit for bit. Cold and alone (`tools/q8_repack_check.py`): the
attention's query projection (12,288 x 2,560) 147.1 -> 136.0 us at one row (246 GB/s), 152.5 -> 142.9 at 5; the
output projections (2,560 x 6,144) 73.7 -> 67.4 and 77.3 -> 68.9.

The repacked arrays are kept beside the GGUF's packed weights, which the matrix-core kernels of whole 16-row blocks
(prefill) read: Qwen3.8-Flash-Next's dense Q8_0 layers take 5.2 GB more. `hook.keep_q8r` makes them before any
program is built or loaded, so saved programs find them as the model's own buffers.

Mirrors `amd_gguf.q8_linear` and `_quant_decode_body`'s Q8_0 arithmetic at the pinned commit; re-check on every
tinygrad bump.
"""

from __future__ import annotations

import functools
from typing import Any

from tinygrad import Tensor, UOp, dtypes
from tinygrad.helpers import prod
from tinygrad.llm.kernels import amd_gguf
from tinygrad.llm.kernels.amd import _amd_load, _is_cdna

from tinyllm.tg.kernels import linear_rows

ENABLED = True  # an attribute: off, the layers keep tinygrad's kernel (the program key does not change)


def repack(packed: Tensor, out_features: int, in_features: int) -> tuple[Tensor, Tensor]:
    """(weights (out, groups, 8) uint32: a group's 32 int8 weights; scales (out, groups) fp16) from tinygrad's
    packed Q8_0 halfwords (`find_packed`'s words: 17 a block, the scale first), realized."""
    groups = in_features // 32
    words = packed.reshape(out_features, groups, 17)
    scales = words[:, :, 0].bitcast(dtypes.half).contiguous()
    pairs = words[:, :, 1:].reshape(out_features, groups, 8, 2).cast(dtypes.uint32)
    weights = (pairs[..., 0] | (pairs[..., 1] << 16)).contiguous()
    return weights.realize(), scales.realize()


def _group_dot(wq: UOp, wd: UOp, xq: UOp, xd: UOp, cdna: bool) -> Any:
    """(token, output, group) -> the group's product, as `_quant_decode_body` computes it for Q8_0."""

    def dot(token: UOp, output: UOp, group: UOp) -> UOp:
        weights = _amd_load(wq[output, group, 0], 8, stream=True)
        xwords = _amd_load(xq[token, group, 0], 8)
        dots = [UOp.const(0, dtypes.int32)] * 2
        for i in range(8):
            dots[i // 4] = amd_gguf._amd_dp4a(weights[i], xwords[i], dots[i // 4], cdna)
        return (dots[0] + dots[1]).float() * wd[output, group].load().float() * xd[token, group]

    return dot


@functools.cache
def _kernel(
    out: UOp, wq: UOp, wd: UOp, xq: UOp, xd: UOp, xs: UOp, out_features: int, in_features: int, short: bool, cdna: bool
) -> UOp:
    """tinygrad's decode grid (out (tokens, out_features, chunks)) or, with `short`, `linear_rows`' (out (tokens,
    out_features, 1)), with the repacked weights."""
    tokens = int(out.shape[0])
    token_tile = tokens if tokens <= 8 else 1  # as `_quant_decode_kernel`
    dot = _group_dot(wq, wd, xq, xd, cdna)
    grid = linear_rows._rows_linear if short else amd_gguf._decode_linear
    return grid(out, out_features, in_features // 32, dot, "linear_q8_0_repacked", token_tile)


def serves(layer: Any, x: Tensor) -> bool:
    """A layer with repacked weights (`hook.keep_q8r`), one device, a fixed row count."""
    return ENABLED and "_tinyllm_q8r" in layer.__dict__ and isinstance(x.numel(), int) and layer.groups == 1


def q8r_linear(layer: Any, x: Tensor) -> Tensor:
    """`layer(x)` as `amd_gguf.q8_linear` computes it for rows that are not whole 16-row blocks."""
    wq, wd = layer._tinyllm_q8r
    in_features, out_features = int(layer.in_features), int(layer.out_features)
    tokens = int(prod(x.shape[:-1]))
    short = linear_rows.serves(layer, x)
    chunks = 1 if short else (in_features + 1023) // 1024
    out = Tensor.empty(tokens, out_features, chunks, dtype=dtypes.float32, device=x.device)
    fxn = functools.partial(
        _kernel, out_features=out_features, in_features=in_features, short=short, cdna=_is_cdna(x.device)
    )
    xq, xd, xs = amd_gguf.q8_quantize(x, tokens, in_features)
    result = Tensor.custom_kernel(out, wq, wd, xq, xd, xs, fxn=fxn)[0]
    result = (result.reshape(tokens, out_features) if short else result.sum(-1)).reshape(*x.shape[:-1], out_features)
    return result if layer.bias is None else result + layer.bias
