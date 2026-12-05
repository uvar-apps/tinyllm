"""Qwen4-35B-A3B's MTP block: the block in the model's own file (`blk.40`), and its draft head.

Qwen4 carries its MTP block in the main GGUF, where Qwen3.8-Flash-Next ships its block in a file of its own
(`tinyllm.tg.mtp.load_streams`). The block is that module's `StreamMTPBlock` (one sparse-attention layer with
residual streams), here with Qwen4's kernel paths (`StreamMTP`). `tinyllm.tg.mtp` is reused as it is for the
block's code and the Q4_0 quantizer; `load` and `draft_head` are Qwen4's.
"""

from __future__ import annotations

import re
from typing import Any

from tinygrad import Tensor, nn
from tinygrad.llm.kernels.amd import Linear
from tinygrad.llm.model import Transformer

from tinyllm.qwen4.tg.kernels.hook import Attention
from tinyllm.tg.mtp import StreamMTPBlock, _capture_unused, quantize_q4_0


class StreamMTP(StreamMTPBlock, Attention):
    """`StreamMTPBlock` with Qwen4's attention and feed-forward paths (`tinyllm.qwen4.tg.kernels.hook`)."""


def load(path: str, max_context: int | None, realize: bool) -> tuple[Transformer, dict[str, Any], StreamMTP | None]:
    """`Transformer.from_gguf` plus the MTP block in the same file, or None for a GGUF without one."""
    unused: dict[str, Tensor] = {}
    with _capture_unused(unused):
        model, kv = Transformer.from_gguf(path, max_context, realize=realize)
    arch = kv["general.architecture"]
    if int(kv.get(f"{arch}.nextn_predict_layers", 0)) != 1:
        return model, kv, None
    if model.config.hc is None:
        raise ValueError(f"{path}: an MTP block of a model without residual streams is not Qwen4-35B-A3B's")
    prefix = f"blk.{model.config.num_blocks}."
    weights = {k[len(prefix) :]: v for k, v in unused.items() if k.startswith(prefix)}
    # residual streams: `from_gguf` named the head's mixer as its own
    weights = {re.sub(r"^nextn\.hc_head_", "nextn.hc_head.", k): v for k, v in weights.items()}
    return model, kv, _stream_block(model, weights, path, realize)


def _stream_block(model: Any, weights: dict[str, Tensor], path: str, realize: bool) -> StreamMTP:
    """A `StreamMTP` from its tensors under the block's own names (`weights` is consumed)."""
    if not weights:
        raise ValueError(f"{path} has no tensors of block {model.config.num_blocks}")
    block = StreamMTP(model.config)

    # Qwen4's UD-Q8_K_XL stores the block's shared expert gate as (1, 2,048), its main blocks' and the other file's as
    # (2,048,): a weight that only differs by axes of 1 takes the block's shape
    def squeezed(shape: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(d for d in shape if d != 1)

    for name, param in nn.state.get_state_dict(block).items():
        have = weights.get(name)
        if have is not None and have.shape != param.shape and squeezed(have.shape) == squeezed(param.shape):
            weights[name] = have.reshape(param.shape)
    nn.state.load_state_dict(block, weights, verbose=False, consume=True, realize=False)
    if weights:
        raise ValueError(f"{path}: tensors the MTP block has no place for: {sorted(weights)[:5]}")
    # the mixers' inject weights (count x count * dim) as float32, as the main model's file stores its own: the
    # mixer kernel reads them as a matrix (tinyllm.tg.kernels.hc), which a quantized layer's packed words are not
    for mixer in (block.hc_attn, block.hc_ffn):
        mixer.inject.weight = mixer.inject.weight.float().contiguous().realize()
    if realize:
        params = nn.state.get_parameters(block)
        for p in params:
            p.replace(p.contiguous())
        Tensor.realize(*params)
    return block


def _take(weight: Tensor, ids: tuple[int, ...]) -> Tensor:
    """Rows `ids` of `weight` in as few pieces as they allow: a slice for each run of consecutive ids, an expand
    for each run of one id repeated. On AMD a packed head stays a lazy decode graph, and each piece takes its own
    copy of it: one piece a row put 37 copies of Qwen4's Q6_K decode in one kernel, which took 80 s to build."""
    pieces, i = [], 0
    while i < len(ids):
        j = i + 1
        if j < len(ids) and ids[j] == ids[i]:
            while j < len(ids) and ids[j] == ids[i]:
                j += 1
            pieces.append(weight[ids[i] : ids[i] + 1].expand(j - i, -1))
        else:
            while j < len(ids) and ids[j] == ids[j - 1] + 1:
                j += 1
            pieces.append(weight[ids[i] : ids[j - 1] + 1])
        i = j
    return pieces[0].cat(*pieces[1:]) if len(pieces) > 1 else pieces[0]


def draft_head(output: Any, rows: int | None = None, extra: tuple[int, ...] = ()) -> Any:
    """`tinyllm.tg.mtp.draft_head`, with the rows of `extra` quantized apart (`_take`) and their Q4_0 blocks put after
    the others'. The same head: Q4_0 rows are packed one after another."""
    from tinyllm.tg.kernels import q4

    weight = quantize_q4_0(output.weight if rows is None else output.weight[:rows])
    if extra:  # Q4_0 rows are packed one after another: the extra rows' blocks follow the others'
        weight = weight.cat(quantize_q4_0(_take(output.weight, extra))).contiguous().realize()
    out_features = (int(output.weight.shape[0]) if rows is None else rows) + len(extra)
    head = Linear(int(output.in_features), out_features, bias=False)
    head.weight = weight
    head._tinyllm_q4 = (q4.GGML_Q4_0, head.weight)
    head._tinyllm_kernel = "q4"  # tinyllm.tg.kernels.hook: run it with the Q4_0 kernel
    return head
