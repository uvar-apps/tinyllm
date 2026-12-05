"""Qwen4-35B-A3B's DeltaNet blocks under speculative decoding, and its verify buffers made together.

`tinyllm.tg.speculative.SpecDeltaNetBlock` is reused as it is; `SpecDelta` puts Qwen4's kernel paths under it
(`tinyllm.qwen4.tg.kernels.hook.Delta`) and sends its padded prefill calls to Qwen4's DeltaNet prefill. `allocate` and
`allocate_mid` make the same buffers as the blocks' methods of those names, left for one `realize_all`: every
`realize` walks all live tensors' graphs (`tinyllm.qwen4.tg.shard`).
"""

from __future__ import annotations

from typing import Any

from tinygrad import Tensor
from tinygrad.llm.model import GatedDeltaNetBlock

from tinyllm.qwen4.tg.kernels import deltafuse as q4_deltafuse
from tinyllm.qwen4.tg.kernels.hook import Delta
from tinyllm.tg.kernels import deltafuse
from tinyllm.tg.speculative import SpecDeltaNetBlock, SpecPLELayer


class SpecDelta(SpecDeltaNetBlock, Delta):
    """`SpecDeltaNetBlock` over Qwen4's DeltaNet paths: its prefill calls reach `Delta._attention`, and its padded
    calls Qwen4's prefill where `tinyllm.tg.kernels.deltafuse.serves`."""

    def _padded(self, x: Tensor, start_pos: Any) -> Tensor:
        real, mid = self.padding
        if deltafuse.serves(self, x):  # the same, with tinyllm's kernels around the scan
            return q4_deltafuse.prefill(self, x, start_pos, real, mid)
        return super()._padded(x, start_pos)


def recurrent_blocks(model: Any) -> list[SpecDelta]:
    """Turn the model's DeltaNet blocks into `SpecDelta`s (same state and weights) and return them."""
    blocks = [b for b in model.blk if isinstance(b, GatedDeltaNetBlock)]
    for b in blocks:
        b.__class__ = SpecDelta
    return blocks


def realize_all(tensors: list[Tensor]) -> list[Tensor]:
    """`tensors` realized in one call, returned."""
    if tensors:
        tensors[0].realize(*tensors[1:])
    return tensors


def allocate(block: Any, rows: int, device: str, batch: int = 1) -> list[Tensor]:
    """`block.allocate(rows, device, batch)` for a `SpecDeltaNetBlock` or a `SpecPLELayer`, the buffers returned
    unrealized."""
    made: list[Tensor] = []

    def zeros(*shape: int) -> Tensor:
        made.append(Tensor.zeros(*shape, device=device).contiguous())
        return made[-1]

    if isinstance(block, SpecPLELayer):
        block.conv_window = zeros(batch, block.hist + rows, block.count * block.dim)
        return made
    assert isinstance(block, SpecDeltaNetBlock)
    state = (batch, block.num_v_heads, block.head_v_dim, block.head_k_dim)
    if block.rows_together:
        kh, h, k, v = block.num_k_heads, block.num_v_heads, block.head_k_dim, block.head_v_dim
        block.snapshots, block.base, block.replay_core = [], zeros(*state), zeros(batch, h, rows, v)
        block.keep = (zeros(batch, kh, rows, k), zeros(batch, kh, rows, k), zeros(batch, h, rows, v),
                      zeros(batch, h, rows), zeros(batch, h, rows), zeros(batch, kh, rows))  # fmt: skip
    else:
        block.snapshots = [zeros(*state) for _ in range(rows - 1)]
    block.conv_window = zeros(batch, block.ssm_conv_kernel - 1 + rows, block.conv_channels)
    return made


def allocate_mid(block: Any, device: str, batch: int = 1) -> list[Tensor]:
    """`block.allocate_mid(device, batch)` for a `SpecDeltaNetBlock` or a `SpecPLELayer`, the buffers returned
    unrealized."""
    if isinstance(block, SpecPLELayer):
        block.mid_conv = Tensor.zeros(batch, block.hist, block.count * block.dim, device=device).contiguous()
        return [block.mid_conv]
    assert isinstance(block, SpecDeltaNetBlock)
    state = (batch, block.num_v_heads, block.head_v_dim, block.head_k_dim)
    block.mid_state = Tensor.zeros(*state, device=device).contiguous()
    conv = (batch, block.ssm_conv_kernel - 1, block.conv_channels)
    block.mid_conv = Tensor.zeros(*conv, device=device).contiguous()
    return [block.mid_state, block.mid_conv]
