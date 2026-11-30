"""Expert layers in calls of a few rows, as the speculative verify makes them: the rows that chose an expert read
its weights at the same time, so memory serves them once.

Decoding one token runs tinygrad's expert kernel (`amd_gguf._moe_decode_kernel`) or `moe_small`'s: a wave per
(token, slot) pair and output row, which reads that pair's expert, the grid ordered pair by pair. A verify of K + 1
tokens runs the same kernels over (K + 1) x 10 pairs, and many of them share an expert: on 4,096 tokens of code
and as many of prose (Qwen3.8-Flash-Next `UD-Q4_K_XL`), 5 consecutive tokens choose 64% distinct experts in a
layer, so 36% of a 5-row call's expert reads repeat one (17% at 2 rows, 44% at 8). Pair by pair, a repeated
expert is read again a whole expert matrix later, long after the cache has dropped it.

The kernels here are the per-pair kernels with their grid in another order: output block first, then pair. The
workgroups that compute the same output rows for all the call's pairs run together, so the pairs that chose the
same expert load the same weight rows at about the same time and the cache serves the later ones. Each wave
computes the products of the per-pair kernel, with the same code. With CHUNKS_IN_WAVE (the default) it also sums
all its row's chunks of 1,024 inputs itself, where the per-pair kernels write a partial sum per chunk and add them
after: the same products in another order, so the rows round differently from decoding's (within 2e-6 of a row's
largest output, `tools/moe_rows_check.py`). Without it the outputs are the same bit for bit.

Calls of MIN_ROWS to MAX_ROWS rows with a fixed count run here: the verify of K + 1 rows and the MTP block's draft
rows. One row (decoding) keeps the per-pair kernels, and 16 rows or more `moe_mm`'s grouped kernels.
`ENABLED = False` sends these calls back to the per-pair kernels (an attribute, so the program key stays the same).

Mirrors `amd_gguf.moe_linear`, `_moe_decode_kernel` and `_decode_linear` at the pinned commit; re-check on every
tinygrad bump.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable, Iterator
from typing import Any

from tinygrad import Tensor, UOp, dtypes
from tinygrad.llm.kernels import amd_gguf
from tinygrad.llm.kernels.amd import _is_cdna, amd_custom_kernels_supported, warp_reduce
from tinygrad.uop.ops import AxisType, KernelInfo

from tinyllm.tg.kernels import moe_small

ENABLED = True
# each wave walks its output row's chunks of 1,024 inputs itself, instead of a wave a chunk and a sum after: more
# of the row in flight per wave, no partial sums. The rows round differently from the per-pair kernels' (another
# summing order)
CHUNKS_IN_WAVE = True
MIN_ROWS, MAX_ROWS = 2, 15  # 16 rows and more run on moe_mm (MIN_TOKENS)
GroupDot = Callable[[UOp, UOp, UOp], UOp]  # (pair, output, group) -> the group's share of the pair's dot product
# the grids tinygrad's IQ decoders read
_GRID_TYPES = (amd_gguf.IQ2_XXS, amd_gguf.IQ2_XS, amd_gguf.IQ3_XXS, amd_gguf.IQ1_S, amd_gguf.IQ3_S, amd_gguf.IQ2_S)


def _output_major(out: UOp, out_features: int, group_count: int, group_dot: GroupDot, name: str) -> UOp:
    """`amd_gguf._decode_linear` (one row a pair, token_tile 1) with the workgroups ordered by output block, then
    pair: a workgroup takes 4 consecutive outputs of one pair (a wave each), a lane one group of 32 inputs, and a
    chunk of the grid's second axis 32 groups."""
    pairs, chunks = int(out.shape[0]), int(out.shape[2])
    rows = math.gcd(out_features, 4)
    block = UOp.range(pairs * out_features // rows, 0, AxisType.GLOBAL)
    wave = UOp.range(rows, 3, AxisType.LOCAL)
    pair, output = block % pairs, block // pairs * rows + wave
    if chunks == 1 and group_count > 32:  # CHUNKS_IN_WAVE: the wave walks its row's chunks itself
        lane = UOp.range(32, 2, AxisType.LOCAL)

        def part(c: int) -> UOp:
            group = lane + c * 32
            if (c + 1) * 32 <= group_count:
                return group_dot(pair, output, group)
            masked = group_dot(pair, output, group.minimum(group_count - 1))
            return (group < group_count).where(masked, UOp.const(0, dtypes.float32))

        value = functools.reduce(lambda a, b: a + b, (part(c) for c in range((group_count + 31) // 32)))
        index = UOp.const(0, dtypes.weakint).valid(lane.eq(0))
        store = out[pair, output, index].store(warp_reduce(value, full_wave=True).cast(out.dtype))
        return store.end(block, wave, lane).sink(arg=KernelInfo(name=name, opts_to_apply=()))
    chunk, lane = UOp.range(chunks, 1, AxisType.GLOBAL), UOp.range(32, 2, AxisType.LOCAL)
    group = lane + chunk * 32
    value = (group < group_count).where(
        group_dot(pair, output, group.minimum(group_count - 1)), UOp.const(0, dtypes.float32)
    )
    store = out[pair, output, chunk.valid(lane.eq(0))].store(warp_reduce(value, full_wave=True).cast(out.dtype))
    return store.end(block, wave, chunk, lane).sink(arg=KernelInfo(name=name, opts_to_apply=()))


@contextlib.contextmanager
def _decode_linear_as(linear: Callable[..., UOp]) -> Iterator[None]:
    """`amd_gguf`'s kernel bodies building their kernel with `linear` instead of `_decode_linear`."""
    original = amd_gguf._decode_linear
    amd_gguf._decode_linear = linear
    try:
        yield
    finally:
        amd_gguf._decode_linear = original


def _linear(out: UOp, out_features: int, group_count: int, group_dot: GroupDot, name: str, token_tile: int = 1) -> UOp:
    assert token_tile == 1, "expert kernels take one row a pair"
    return _output_major(out, out_features, group_count, group_dot, name.replace("moe_", "moe_rows_", 1))


@functools.cache
def _quant_kernel(out: UOp, raw: UOp, xq: UOp, xd: UOp, xs: UOp, sel: UOp, *grids: UOp, **kw: Any) -> UOp:
    """tinygrad's packed types: `amd_gguf._moe_decode_kernel` itself, its grid output-major."""
    with _decode_linear_as(_linear):
        return amd_gguf._moe_decode_kernel.__wrapped__(out, raw, xq, xd, xs, sel, *grids, **kw)


@functools.cache
def _small_kernel(
    out: UOp, raw: UOp, x: UOp, sel: UOp, out_features: int, in_features: int, ggml_type: int, x_share: int
) -> UOp:
    """`moe_small`'s types: its per-group arithmetic, the grid output-major."""
    experts = int(raw.shape[0]) // moe_small.expert_words(ggml_type, out_features, in_features)

    def expert(pair: UOp) -> UOp:
        return sel[pair].cast(dtypes.weakint).maximum(0).minimum(experts - 1)

    dot = moe_small.group_dot(raw, x, ggml_type, out_features, in_features, expert, lambda pair: pair // x_share)
    return _output_major(out, out_features, in_features // 32, dot, "moe_rows_" + moe_small.NAMES[ggml_type])


def serves(layer: Any, sel: Tensor, small: tuple[int, Tensor] | None) -> bool:
    """Whether this call runs here: a fixed count of MIN_ROWS to MAX_ROWS rows of one sequence, on one device, and
    weights that `moe_small` (`small`, from `moe_small.find_small`) or tinygrad's packed kernels serve."""
    if not ENABLED or not isinstance(sel.shape[1], int) or int(sel.shape[0]) != 1:
        return False
    if not MIN_ROWS <= int(sel.shape[1]) <= MAX_ROWS:
        return False
    if layer.weight.uop.axis is not None or hasattr(layer, "bias") or layer.weight_scale_inv is not None:
        return False
    if not (layer.use_custom_quant and amd_custom_kernels_supported(layer.weight.device)):
        return False
    if small is not None:
        return True
    if layer.ggml_type is None:
        layer.set_quantized()  # as `ExpertWeights.__call__` does at a layer's first call
    return layer.ggml_type is not None and layer.ggml_type in amd_gguf.QUANT_NAMES


def rows_linear(layer: Any, small: tuple[int, Tensor] | None, sel: Tensor, x: Tensor) -> Tensor:
    """`ExpertWeights.__call__` for a call `serves` accepts: sel (1, T, k), x (1, T, 1 or k, in) -> (1, T, k, out)."""
    B, T, slots = (int(s) for s in sel.shape[-3:])
    in_features, x_slots = int(x.shape[-1]), int(x.shape[-2])
    out_features = int(layer.weight.shape[1])
    chunks = 1 if CHUNKS_IN_WAVE else (in_features + 1023) // 1024
    out = Tensor.empty(B * T * slots, out_features, chunks, dtype=dtypes.float32, device=x.device)
    flat_sel = sel.cast(dtypes.int32).flatten()
    common = dict(out_features=out_features, in_features=in_features, x_share=slots // x_slots)
    if small is not None:  # as moe_small.moe_small_linear: fp32 activations
        ggml_type, raw = small
        xf = x.float().reshape(B * T * x_slots, in_features // 32, 32).contiguous()
        fxn = functools.partial(_small_kernel, ggml_type=ggml_type, **common)
        result = Tensor.custom_kernel(out, raw, xf, flat_sel, fxn=fxn)[0]
    else:  # as amd_gguf.moe_linear (one device): activations rounded to int8 per group of 32
        ggml_type = int(layer.ggml_type)
        xq, xd, xs = amd_gguf.q8_quantize(x.contiguous(), B * T * x_slots, in_features)
        extra = (amd_gguf._iq_grid(x.device, ggml_type),) if ggml_type in _GRID_TYPES else ()
        fxn = functools.partial(_quant_kernel, ggml_type=ggml_type, cdna=_is_cdna(x.device), ndev=1, **common)
        result = Tensor.custom_kernel(out, layer.packed, xq, xd, xs, flat_sel, *extra, fxn=fxn)[0]
    return result.sum(-1).reshape(B, T, slots, out_features)
