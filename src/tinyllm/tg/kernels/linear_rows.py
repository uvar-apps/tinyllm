"""Quantized linear layers with short rows in calls of a few rows (the speculative verify, the MTP block's catch-up):
tinygrad's decode kernel's products, with a wave reading several consecutive output rows.

tinygrad's decode kernel (`amd_gguf._decode_linear`) gives each wave one output row and one chunk of 1,024 inputs,
a lane per group of 32 inputs. A row shorter than 32 groups leaves lanes idle and its wave reads only that row: the
gated residual's up projection (320 inputs, 10 groups) read its 3.5 MB at 158 GB/s on 2 rows and 143 on 5, where
the down projection (10,240 inputs) read 219 and 202 (cold, alone). Here a wave takes 32 // groups consecutive rows,
the lanes reading them as one contiguous stretch (the up projection: 3 rows, 1,020 bytes a wave), and sums each row
over its lanes. Each group's product is tinygrad's (`_quant_decode_body`'s group_dot) and each row is summed by the
same wave reduction over its lanes, each row's lanes at another place in the wave: the outputs came out identical to
tinygrad's in `tools/linear_rows_check.py` and in the verify (`verify_rows_check`'s figures unchanged). Cold and
alone, 5 rows: 24.7 -> 18.8 us (8 rows 27.5 -> 20.2); in the 24k verify 24.6 -> 20.4 us a call, the verify
60.2 -> 59.8 ms.

Rows of 16 groups or fewer (two or more rows a wave), in calls of MIN_ROWS to MAX_ROWS rows with a fixed count, run
here; longer rows, one row (decoding) and 16 rows or more (the matrix-core kernels) keep their kernels. A layout
that spread a long row over a wave's lanes (each lane several groups, the row summed in the wave), or short rows
over a few lanes each, was slower than tinygrad's at every shape tried (`tools/linear_rows_check.py`): fewer
waves, and a load instruction's lanes spread over many rows. `ENABLED = False` sends these calls back.

Mirrors `amd_gguf.q8_linear`, `_quant_decode_kernel` and `_decode_linear` at the pinned commit; re-check on every
tinygrad bump.
"""

from __future__ import annotations

import functools
from typing import Any

from tinygrad import Tensor, UOp, dtypes
from tinygrad.helpers import prod
from tinygrad.llm.kernels import amd_gguf
from tinygrad.llm.kernels.amd import _is_cdna, amd_custom_kernels_supported, warp_reduce
from tinygrad.uop.ops import AxisType, KernelInfo

from tinyllm.tg.kernels import moe_rows

ENABLED = True
MIN_ROWS, MAX_ROWS = 2, 15


def rows_a_wave(groups: int) -> int:
    """How many consecutive output rows of `groups` groups of 32 inputs a wave reads."""
    return 32 // groups if groups <= 32 else 1


def _rows_linear(out: UOp, out_features: int, group_count: int, group_dot: Any, name: str, token_tile: int = 1) -> UOp:
    """`amd_gguf._decode_linear` for rows of at most 16 groups: a wave R = 32 // groups consecutive rows, lane l
    group l % groups of row l // groups, each row summed over its lanes (a masked sum of the wave a row). `out` is
    (tokens, out_features, 1)."""
    rows = rows_a_wave(group_count)
    outputs = int(out.shape[0]) // token_tile * out_features
    wave = UOp.range(-(-outputs // rows), 0, AxisType.GLOBAL)
    lane = UOp.range(32, -1, AxisType.WARP)  # used through // and %: one hardware dimension (a WARP range)
    segment, group = lane // group_count, lane % group_count
    index = wave * rows + segment
    live = (lane < rows * group_count) & (index < outputs)
    index = index.minimum(outputs - 1)
    token, output = index // out_features * token_tile, index % out_features
    stores = []
    for t in range(token_tile):
        value = live.where(group_dot(token + t, output, group), UOp.const(0, dtypes.float32))
        for r in range(rows):
            summed = warp_reduce(segment.eq(r).where(value, UOp.const(0, dtypes.float32)), full_wave=True)
            at = wave * rows + r
            keep = lane.eq(0) if outputs % rows == 0 else lane.eq(0) & (at < outputs)
            at = at.minimum(outputs - 1)
            where = UOp.const(0, dtypes.weakint).valid(keep)
            stores.append(out[at // out_features * token_tile + t, at % out_features, where].store(summed))
    kernel_name = name.replace("linear_", "linear_rows_", 1)
    return UOp.group(*stores).end(wave, lane).sink(arg=KernelInfo(name=kernel_name, opts_to_apply=()))


@functools.cache
def _kernel(out: UOp, raw: UOp, xq: UOp, xd: UOp, xs: UOp, *grids: UOp, **kw: Any) -> UOp:
    """tinygrad's decode kernel body (`_quant_decode_kernel`) building its grid with `_rows_linear`."""
    with moe_rows._decode_linear_as(_rows_linear):
        return amd_gguf._quant_decode_kernel.__wrapped__(out, raw, xq, xd, xs, *grids, **kw)


def serves(layer: Any, x: Tensor) -> bool:
    """A fixed count of MIN_ROWS to MAX_ROWS rows, one device, tinygrad's packed weights of a type its decode kernel
    takes, and output rows that fill whole waves."""
    if not ENABLED or not isinstance(x.numel(), int):
        return False
    tokens = int(prod(x.shape[:-1]))
    if not MIN_ROWS <= tokens <= MAX_ROWS:
        return False
    if layer.groups != 1 or layer.shard_axis is not None or layer.weight.uop.axis is not None:
        return False
    if layer.ggml_type not in amd_gguf.QUANT_NAMES or not amd_custom_kernels_supported(x.device):
        return False
    in_features = int(layer.in_features)
    return in_features % 32 == 0 and rows_a_wave(in_features // 32) >= 2


def rows_linear(layer: Any, x: Tensor) -> Tensor:
    """`layer(x)` for a call `serves` accepts, as `amd_gguf.q8_linear` computes it but for the grid."""
    in_features, out_features, ggml_type = int(layer.in_features), int(layer.out_features), int(layer.ggml_type)
    tokens = int(prod(x.shape[:-1]))
    out = Tensor.empty(tokens, out_features, 1, dtype=dtypes.float32, device=x.device)
    extra = (amd_gguf._iq_grid(x.device, ggml_type),) if ggml_type in moe_rows._GRID_TYPES else ()
    fxn = functools.partial(
        _kernel, out_features=out_features, in_features=in_features, ggml_type=ggml_type, cdna=_is_cdna(x.device)
    )
    srcs = (*amd_gguf.q8_quantize(x, tokens, in_features), *extra)
    result = Tensor.custom_kernel(out, layer.weight, *srcs, fxn=fxn)[0].reshape(*x.shape[:-1], out_features)
    return result if layer.bias is None else result + layer.bias
