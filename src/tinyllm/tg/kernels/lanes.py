"""Sums (and maxima) across a wave's lanes with DPP moves: `tinygrad.llm.kernels.amd.warp_reduce` for masks below 16.

`warp_reduce` combines lane l with lane l ^ mask for each mask through `ds_swizzle`, which goes through local memory.
DPP's row_xmask moves the same lanes inside a row of 16 with a vector instruction, so the same lanes are combined in
the same order and the results are the same bits. In the grouped QSA attention (`qsa._attend_group`, the softmax's
row maxima and sums) a 2,048-row call at 16k positions took 140.8 -> 128.9 ms in the model. The DeltaNet scan's sums
over a row's 4 lanes gained nothing in the model (106.9 -> 106.5 ms), and back-to-back runs of the scan alone were
no faster (2.48 ms with ds_swizzle, 2.80-3.18 with DPP), so it keeps `warp_reduce`."""

from __future__ import annotations

from tinygrad import UOp
from tinygrad.dtype import dtypes
from tinygrad.llm.kernels.amd import warp_reduce
from tinygrad.uop.ops import Ops

DPP = True  # off: warp_reduce's ds_swizzle, for comparison


def xor_reduce(val: UOp, masks: tuple[int, ...] = (8, 4, 2, 1), op: Ops = Ops.ADD) -> UOp:
    """`warp_reduce(val, op, masks=masks)` with DPP row_xmask moves (every mask below 16); val is float32."""
    if not DPP:
        return warp_reduce(val, op, masks=masks)
    if val.op is Ops.INDEX:
        val = val.load()
    for mask in masks:
        assert 0 < mask < 16, "row_xmask stays within a row of 16 lanes"
        moved = UOp.native(
            f"__builtin_amdgcn_update_dpp(0, {{0}}, {0x160 | mask}, 0xf, 0xf, false)",
            shape=val.shape, dtype=dtypes.int32, fmt=True,
        )  # fmt: skip
        val = val.alu(op, moved.call(val.bitcast(dtypes.int32)).bitcast(val.dtype))
    return val
