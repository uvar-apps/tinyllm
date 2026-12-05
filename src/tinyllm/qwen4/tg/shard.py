"""tinygrad's `gguf_shard` with a file's tensors realized in one call, and `loading`, which has `Transformer.from_gguf`
use it.

Every `Tensor.realize` walks the graphs of all live tensors (`Tensor.schedule_with_vars`, `_apply_map_to_tensors`),
so realizing a file's tensors one at a time costs more with each tensor already loaded. On Qwen4-35B-A3B's
`UD-Q4_K_XL` file tinygrad's `gguf_shard` made 1,053 realizes and took 15.5 s, against 8.7 to 12.1 s in one call
(docs/05-qwen4-35b-a3b.md, section 16). The buffers and their bytes are the same either way.

Mirrors `tinygrad.llm.gguf.gguf_shard` at the pinned commit, its one `realize` a tensor aside; re-check on every
tinygrad bump.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import tinygrad.llm.model as llm_model
from tinygrad import Device, Tensor
from tinygrad.helpers import prod
from tinygrad.llm import gguf as tg_gguf


def gguf_shard(
    entries: dict[str, tuple[Tensor, tuple[int, ...], int]],
    devices: tuple[str, ...],
    shard_map: dict[str, int] | None = None,
    repeats: dict[str, int] | None = None,
) -> dict[str, Tensor]:
    """`tinygrad.llm.gguf.gguf_shard`: the parsed `entries` on `devices`, a tensor in `shard_map` sharded on the given
    axis and the others copied to every device, a tensor in `repeats` first cut into `len(devices) // repeats` row
    blocks that are each repeated `repeats` times; the packed tensors realized together."""
    n, packed, shard_map = len(devices), {}, shard_map or {}
    for name, r in (repeats or {}).items():
        data, shape, typ = entries[name]
        if n % r or shape[0] % (n // r):
            raise ValueError(f"{name}: can't repeat {shape} {r} times over {n} devices")
        data = data.to("CPU").reshape(n // r, -1).repeat_interleave(r, 0).flatten()
        entries[name] = (data, (shape[0] * r, *shape[1:]), typ)
    for name, (data, shape, typ) in entries.items():
        if (axis := shard_map.get(name)) is None:
            packed[name] = data.shard(devices)
        else:
            if shape[axis] % n or (axis == len(shape) - 1 and shape[axis] // n % tg_gguf._GGML_QUANT.get(typ, (1,))[0]):
                raise ValueError(f"{name}: can't split {shape} on axis {axis} over {n} devices")
            parts = (data.to("CPU") if prod(shape[:axis]) > 1 else data).reshape(*shape[:axis], n, -1)
            packed[name] = parts.permute(axis, *range(axis), axis + 1).shard(devices, 0)
    if packed:
        first, *rest = packed.values()
        first.realize(*rest)
    for d in devices:
        Device[d].allocator.free_cache()

    def decode(name: str, shape: tuple[int, ...], typ: int) -> Tensor:
        # looked up at the call: tinyllm replaces it for the types it adds (`kernels.moe_small`)
        decoded = tg_gguf.ggml_data_to_tensor(packed[name].flatten(), prod(shape), typ)
        if (axis := shard_map.get(name)) is None:
            return decoded.reshape(shape)
        local = decoded.reshape(n, *shape[:axis], shape[axis] // n, *shape[axis + 1 :])
        return local.permute(*range(1, axis + 1), 0, *range(axis + 1, local.ndim)).reshape(shape)

    return {name: decode(name, shape, typ) for name, (_, shape, typ) in entries.items()}


@contextlib.contextmanager
def loading() -> Iterator[None]:
    """tinygrad's `Transformer.from_gguf` loading a file through `gguf_shard` here while inside."""
    original = llm_model.gguf_shard
    llm_model.gguf_shard = gguf_shard
    try:
        yield
    finally:
        llm_model.gguf_shard = original
