"""Fused weights (Qwen4-35B-A3B), split into the separate weights the pinned tinygrad reads.

Where two matrix products read the same input, the converter that made Qwen4's GGUF files writes their weights as one
tensor: the first weight's rows, then the second's (llama.cpp `src/models/qwen4exp.cpp`, `create_merged`). Qwen3.8-
Flash-Next's files, of the same architecture, keep them apart, and the pinned tinygrad knows only those names:

- `attn_qkv_gate`: a DeltaNet block's `attn_qkv` (two key widths and the value width), then `attn_gate` (the value
  width, `ssm.inner_size`);
- `ssm_beta_alpha`: `ssm_beta`, then `ssm_alpha` (a row per value head each, `ssm.time_step_rank`);
- `hc_attn_down_inject`, `hc_ffn_down_inject`: the gated residual's `down` (`hyper_connection.low_rank` rows), then
  `inject` (a row per stream, `hyper_connection.count`). llama.cpp scales the fused product by 1 / streams before it
  splits it, as it scales each separate product, so the rows are the separate weights as they are.

`loading` splits each fused entry as tinygrad's `gguf_parse` returns it into the two entries a Flash-Next file has.
The parts are byte ranges of the mapped file, with no copy, still in the file's type, so tinyllm's kernels serve them
as they serve any other layer of that type. `inject` is the exception: it is decoded to float32, as Flash-Next's file
stores it, because the mixer kernel reads it as a matrix (`tinyllm.tg.kernels.hc`), which a quantized layer's packed
words are not; tinygrad then keeps it in fp16, as it keeps Flash-Next's.

The MTP block of the `UD-Q8_K_XL` file stores its experts in BF16, which no expert kernel reads (decoding, the verify,
prefill), so `loading` also re-encodes an MTP block's float experts as Q8_0 on the device (`mtp_experts_as_q8_0`), as
Gufo re-encodes the types its kernels lack at upload. The block only drafts: this changes which drafts are kept, never
the output. The main blocks' experts stay as the file has them.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import tinygrad.llm.model as llm_model
from tinygrad import Device, Tensor, dtypes
from tinygrad.llm.gguf import ggml_data_to_tensor

Entry = tuple[Tensor, tuple[int, ...], int]  # tinygrad's parsed tensor: (its bytes, shape, GGML type)

# fused name: (the first weight's name, the second's)
FUSED = {
    "attn_qkv_gate": ("attn_qkv", "attn_gate"),
    "ssm_beta_alpha": ("ssm_beta", "ssm_alpha"),
    "hc_attn_down_inject": ("hc_attn_down", "hc_attn_inject"),
    "hc_ffn_down_inject": ("hc_ffn_down", "hc_ffn_inject"),
}
_NAME = re.compile(rf"^(blk\.\d+\.)({'|'.join(FUSED)})\.weight$")
_EXPERTS = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
F32, F16, Q8_0, BF16 = 0, 1, 8, 30  # GGML types


def rows(kv: Mapping[str, Any], fused: str) -> tuple[int, int]:
    """The rows of the two weights in a fused tensor, from the file's metadata."""
    arch = kv["general.architecture"]
    if fused == "attn_qkv_gate":
        value, keys = int(kv[f"{arch}.ssm.inner_size"]), int(kv[f"{arch}.ssm.group_count"])
        return 2 * keys * int(kv[f"{arch}.ssm.state_size"]) + value, value
    if fused == "ssm_beta_alpha":
        heads = int(kv[f"{arch}.ssm.time_step_rank"])
        return heads, heads
    return int(kv[f"{arch}.hyper_connection.low_rank"]), int(kv[f"{arch}.hyper_connection.count"])


def as_f32(data: Tensor, shape: tuple[int, ...], typ: int) -> Entry:
    """An entry of `shape` in GGML type `typ` (its bytes `data`) as a float32 entry, decoded on the host."""
    n = int(np.prod(shape))
    values = ggml_data_to_tensor(data.to("CPU"), n, typ).float().numpy().astype(np.float32).reshape(-1)
    return Tensor(values.view(np.uint8), device="CPU"), shape, F32


def split(kv: Mapping[str, Any], entries: dict[str, Entry]) -> dict[str, Entry]:
    """`entries` with each fused tensor replaced by its two weights, in place in the order (others unchanged)."""
    out: dict[str, Entry] = {}
    for name, entry in entries.items():
        if (m := _NAME.match(name)) is None:
            out[name] = entry
            continue
        prefix, fused = m.groups()
        data, shape, typ = entry
        first, second = rows(kv, fused)
        if len(shape) != 2 or shape[0] != first + second:
            raise ValueError(f"{name}: {shape[0]} rows, not the {first} + {second} the file's metadata gives")
        row_bytes = int(data.shape[0]) // shape[0]
        a, b = (f"{prefix}{part}.weight" for part in FUSED[fused])
        out[a] = (data[: first * row_bytes], (first, shape[1]), typ)
        tail: Entry = (data[first * row_bytes : (first + second) * row_bytes], (second, shape[1]), typ)
        out[b] = as_f32(*tail) if b.endswith("_inject.weight") and typ != F32 else tail
    return out


def quantize_q8_0(values: Tensor) -> Tensor:
    """`values` (a multiple of 32) as GGML Q8_0 blocks, 34 bytes each (uint8), with ggml's reference rounding
    (`quantize_row_q8_0_ref`): d = max |x| / 127, code = round(x / d), halves away from zero; d stored in fp16."""
    x = values.float().reshape(-1, 32)
    d = x.abs().max(-1) / 127
    v = x * (d != 0).where(1 / d, 0).unsqueeze(-1)
    codes = ((v.abs() + 0.5).floor() * v.sign()).cast(dtypes.int8).bitcast(dtypes.uint8)
    return d.cast(dtypes.float16).bitcast(dtypes.uint8).reshape(-1, 2).cat(codes, dim=-1).flatten()


def mtp_experts_as_q8_0(kv: Mapping[str, Any], entries: dict[str, Entry]) -> dict[str, Entry]:
    """`entries` with the MTP blocks' BF16 and F16 expert tensors re-encoded as Q8_0, made on the default device."""
    arch = kv.get("general.architecture")
    mtp = int(kv.get(f"{arch}.nextn_predict_layers", 0))
    if not mtp:
        return entries
    first = int(kv[f"{arch}.block_count"]) - mtp
    for name, (data, shape, typ) in entries.items():
        m = _EXPERTS.match(name)
        if m is None or int(m.group(1)) < first or typ not in (BF16, F16) or shape[-1] % 32:
            continue
        values = ggml_data_to_tensor(data.to(Device.DEFAULT), int(np.prod(shape)), typ)
        entries[name] = (quantize_q8_0(values).contiguous().realize(), shape, Q8_0)
    return entries


@contextlib.contextmanager
def loading() -> Iterator[None]:
    """tinygrad's `Transformer.from_gguf` reading a file's fused tensors `split` while inside (a file without any
    reads as before), and an MTP block's float experts as Q8_0 (`mtp_experts_as_q8_0`)."""
    parse = llm_model.gguf_parse

    def split_parse(*args: Any, **kwargs: Any) -> Any:
        kv, entries = parse(*args, **kwargs)
        return kv, mtp_experts_as_q8_0(kv, split(kv, entries))

    llm_model.gguf_parse = split_parse
    try:
        yield
    finally:
        llm_model.gguf_parse = parse
