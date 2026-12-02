"""Qwen3.8's multi-token prediction (MTP) block, the draft model for speculative decoding (plan, phase 3).

Qwen3.8 GGUFs carry one extra block after the main layers (`<arch>.nextn_predict_layers` = 1, `blk.64` on the
27B) that tinygrad.llm leaves unloaded. It is one gated-attention layer of the main architecture with its own KV
cache and three extra norms and a projection, and it shares the main model's token embedding and output head
(llama.cpp, `src/models/qwen35.cpp`, `graph_mtp`):

    x = eh_proj(concat(enorm(embed(token)), hnorm(h)))      # h: the main model's output-normed hidden
    x = attention block (attn_norm, gated attention with its own KV cache, residual, ffn_norm, SiLU FFN, residual)
    g = shared_head_norm(x)                                  # the next draft step's h
    logits = output(g)                                       # the main model's head

Row i of the MTP sequence pairs the main model's hidden at position i with the token at position i + 1, and
predicts the token at i + 2. RoPE sees index i; attention depends only on position differences, so this matches
llama.cpp's convention of index i + 1.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from tinygrad import Device, Tensor, dtypes, function, nn
from tinygrad.llm.gguf import gguf_parse, gguf_shard
from tinygrad.llm.kernels.amd import Linear
from tinygrad.llm.model import GatedResidual, GroupedRMSNorm, Transformer, TransformerBlock

from tinyllm.tg.embedding import lookup
from tinyllm.tg.kernels import hc as tl_hc

EMBED_APART = 16  # calls of 2 up to this many tokens look each one up on its own (`embed`)


def embed(model: Any, tokens: Tensor) -> Tensor:
    """`model.token_embd(tokens)` for tokens (B, T). tinygrad's embedding is a masked sum over the vocabulary that
    its scheduler turns into a gather for one token but not for a few: 8 tokens of Qwen3.8-Flash-Next's 248,320-row
    table took 540 us, eight one-token lookups 97 us, with the same values. Calls of up to EMBED_APART tokens (the
    MTP block's 8-row catch-up, a verify of 8 or 16 rows) take the lookups one by one. Each goes through
    `tinyllm.tg.embedding.lookup`, which decodes only the rows it reads of a codebook (IQ) table."""
    emb, T = model.token_embd, tokens.shape[1]
    tokens = tokens.to(emb.weight.device)
    if isinstance(T, int) and 1 < T <= EMBED_APART:
        return Tensor.cat(*(lookup(emb, tokens[:, i : i + 1]) for i in range(T)), dim=1)
    return lookup(emb, tokens)


def _row(t: Tensor, row: Any) -> Tensor:
    """Row `row` of `t` along its second axis, kept as an axis of 1."""
    return t.shrink(tuple((row, row + 1) if i == 1 else None for i in range(t.ndim)))


class _NextN:
    def __init__(self, dim: int, eps: float) -> None:
        self.eh_proj = Linear(2 * dim, dim, bias=False)
        self.enorm, self.hnorm, self.shared_head_norm = (nn.RMSNorm(dim, eps) for _ in range(3))


class MTPBlock(TransformerBlock):  # type: ignore[misc]
    """The nextn block: a main-model attention layer plus the projection that feeds it."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.nextn = _NextN(config.dim, config.norm_eps)

    def hidden(self, model: Any, tokens: Tensor, h: Tensor, start_pos: tuple[Any, ...], row: Any = None) -> Tensor:
        """The block's output after `shared_head_norm` for `tokens` (B, T) paired with main hiddens `h` (B, T, D);
        with `row`, that row's alone (B, 1, D)."""
        e = embed(model, tokens).float()
        x = self.nextn.eh_proj(self.nextn.enorm(e).cat(self.nextn.hnorm(h.float()), dim=-1))
        x, _ = self(x, start_pos, None, tokens)
        return self.nextn.shared_head_norm(x if row is None else _row(x, row))

    def head(self, x: Tensor) -> Tensor:
        """What the output head reads: `hidden`'s result as it is."""
        return x


def quantize_q4_0(weight: Tensor, step: int | None = None) -> Tensor:
    """`weight` (out, in) as Q4_0 blocks, as the uint16 halfwords tinyllm's Q4_0 kernel reads (ggml's reference
    rounding: d = the signed value of largest magnitude / -8, code = min(15, trunc(x / d + 8.5))). `step` rows at a
    time, all at once by default: one pass over the 27B's head takes about a second, sixteen take 15 (scheduling)."""
    out_features, in_features = weight.shape
    assert in_features % 32 == 0
    step = step or out_features
    parts = []
    for lo in range(0, out_features, step):
        x = weight[lo : min(lo + step, out_features)].float().reshape(-1, 32)
        top, bottom = x.max(-1), x.min(-1)
        d = (top.abs() >= bottom.abs()).where(top, bottom) / -8
        inv = (d != 0).where(1 / d, 0)
        q = (x * inv.unsqueeze(-1) + 8.5).floor().clip(0, 15).cast(dtypes.uint8)
        nibbles = q[:, :16] | (q[:, 16:] << 4)
        scale = d.cast(dtypes.float16).bitcast(dtypes.uint8).reshape(-1, 2)
        parts.append(scale.cat(nibbles, dim=-1).flatten().contiguous().realize())
    return Tensor.cat(*parts).bitcast(dtypes.uint16).contiguous().realize()


def draft_head(output: Any, rows: int | None = None, extra: tuple[int, ...] = ()) -> Any:
    """A cheaper copy of the output head for drafting: Q4_0, and only the first `rows` tokens when given (token
    ids in a BPE vocabulary roughly follow frequency; a draft of a token outside them is simply rejected), then the
    rows of the tokens in `extra` (the special tokens, which sit at the end of the vocabulary: row rows + i drafts
    token extra[i]).

    Drafting reads the whole head once per draft, 1 GB in Q6_K on the 27B's UD-Q4_K_XL and 2.5 GB in BF16 on its
    UD-Q8_K_XL; the verify still uses the real head, so this changes acceptance, never the output."""
    from tinyllm.tg.kernels import q4

    weight = output.weight if rows is None else output.weight[:rows]
    if extra:
        weight = weight.cat(*(output.weight[t : t + 1] for t in extra))
    head = Linear(int(output.in_features), int(weight.shape[0]), bias=False)
    head.weight = quantize_q4_0(weight)
    head._tinyllm_q4 = (q4.GGML_Q4_0, head.weight)
    head._tinyllm_kernel = "q4"  # tinyllm.tg.kernels.hook: run it with the Q4_0 kernel
    return head


@contextlib.contextmanager
def _capture_unused(store: dict[str, Tensor]) -> Iterator[None]:
    """While loading a model, keep the state-dict entries the model has no place for (the MTP block's)."""
    original = nn.state.load_state_dict

    def load_state_dict(model: Any, state_dict: dict[str, Tensor], *args: Any, **kwargs: Any) -> Any:
        ret = original(model, state_dict, *args, **kwargs)
        if kwargs.get("consume"):
            store.update(state_dict)  # what is left after the model took its own entries
        return ret

    nn.state.load_state_dict = load_state_dict
    try:
        yield
    finally:
        nn.state.load_state_dict = original


def load(path: str, max_context: int | None, realize: bool) -> tuple[Transformer, dict[str, Any], MTPBlock | None]:
    """`Transformer.from_gguf` plus the MTP block, or None for a GGUF without one."""
    unused: dict[str, Tensor] = {}
    with _capture_unused(unused):
        model, kv = Transformer.from_gguf(path, max_context, realize=realize)
    arch = kv["general.architecture"]
    if int(kv.get(f"{arch}.nextn_predict_layers", 0)) != 1:
        return model, kv, None
    prefix = f"blk.{model.config.num_blocks}."
    weights = {k[len(prefix) :]: v for k, v in unused.items() if k.startswith(prefix)}
    block = MTPBlock(model.config)
    nn.state.load_state_dict(block, weights, verbose=False, consume=True, realize=False)
    if realize:
        params = nn.state.get_parameters(block)
        for p in params:
            p.replace(p.contiguous())
        Tensor.realize(*params)
    return model, kv, block


class _StreamNextN:
    """`nextn` of a model with residual streams: the projection (applied per stream) and the head's mixer."""

    def __init__(self, config: Any) -> None:
        dim, count = config.dim, config.hc.count
        self.eh_proj = Linear(2 * dim, dim, bias=False)
        self.enorm = nn.RMSNorm(dim, config.norm_eps)
        self.hnorm = GroupedRMSNorm(count, dim, config.norm_eps)
        self.hc_head = GatedResidual(config, inject=False)


class StreamMTPBlock(TransformerBlock):  # type: ignore[misc]
    """Qwen3.8-Flash-Next's MTP block (llama.cpp b12675, `src/models/qwen4exp.cpp`, `graph_mtp`): one sparse-attention
    layer of the main architecture, with its own experts, caches and residual mixers, fed per stream by

        x_s = eh_proj(concat(enorm(embed(token)), hnorm(h)_s))    # h: the main model's streams before its final mixer

    Its streams are the next draft step's h; the token comes from the main model's head over `head(x)`, the block's
    own final mixer. The block ships in a GGUF of its own (`load_streams`)."""

    def __init__(self, config: Any) -> None:
        super().__init__(replace(config, ple=None))
        self.nextn = _StreamNextN(config)

    def hidden(self, model: Any, tokens: Tensor, h: Tensor, start_pos: tuple[Any, ...], row: Any = None) -> Tensor:
        """The block's streams (B, T, count, D) for `tokens` (B, T) paired with the main model's streams `h`.

        With `row` (an int or a bound variable), that row's streams alone (B, 1, count, D): every row still writes
        the attention cache, but the feed-forward, whose output only the next draft reads, runs for that row. The
        catch-up over the previous verify's rows (8, of which the last accepted one drafts) and the passes that only
        fill the cache (a prefill call, a copied block) then run the experts of one row, as Gufo's "final-tile
        catch-up" does: in a draft program at 24k, 1.3 ms of experts for 8 rows against 0.24 for one."""
        B, T, count, dim = h.shape
        e = embed(model, tokens).float()
        en = self.nextn.enorm(e).unsqueeze(2).expand(B, T, count, dim)
        hn = tl_hc.stream_rms_norm(self.nextn.hnorm, h)  # one kernel in prefill calls
        x = en.cat(self.nextn.hnorm(h.float()) if hn is None else hn, dim=-1).reshape(B, T * count, 2 * dim)
        x = self.nextn.eh_proj(x).reshape(B, T, count, dim)
        if row is None:
            x, _ = self(x, start_pos, None, tokens)
            return x
        return self._one_row(x, start_pos, tokens, row)

    def _one_row(self, x: Tensor, start_pos: tuple[Any, ...], tokens: Tensor, row: Any) -> Tensor:
        """`FFNBlock.__call__` (tinygrad.llm.model, pinned commit) with the residual streams cut to `row` between
        the attention and the feed-forward. The body is a tinygrad `function`, as there: that orders this call's
        writes of the attention cache before the next call's reads of it."""
        self._init_state(x)

        @function(precompile=True, allow_implicit=True)  # type: ignore[untyped-decorator]
        def _run(x: Tensor, start_pos: tuple[Any, ...], tokens: Tensor, row: Any) -> Tensor:
            def attend(h: Tensor) -> tuple[Tensor, Tensor | None]:
                h = self.attn_norm(h)
                mask = self._indexer_mask(h, start_pos, None)
                return self._attention(h, start_pos, mask), mask

            x, _ = self.hc_attn(x, attend)
            x, tokens = _row(x, row), _row(tokens, row)
            return self.hc_ffn(x, lambda h: (self._feed_forward(self.ffn_norm(h), tokens), None))[0].contiguous()

        return _run(x, start_pos, tokens, row)

    def head(self, x: Tensor) -> Tensor:
        """What the output head reads: the block's streams (B, T, count, D) mixed into one (B, T, D)."""
        return self.nextn.hc_head.mix(x)[0]


def load_streams(model: Any, path: str, realize: bool) -> StreamMTPBlock:
    """The MTP block of a model with residual streams from its own GGUF (`mtp-*.gguf`: one block after the main
    model's, with or without the embedding and head it shares with the main model)."""
    kv, entries = gguf_parse(path)
    arch = kv["general.architecture"]
    if int(kv.get(f"{arch}.nextn_predict_layers", 0)) != 1:
        raise ValueError(f"{path} carries no MTP block")
    prefix = f"blk.{model.config.num_blocks}."
    state = gguf_shard({k: v for k, v in entries.items() if k.startswith(prefix)}, (Device.DEFAULT,))
    weights = {}
    for key, value in state.items():  # the names `Transformer.from_gguf` gives a block's tensors (pinned commit)
        name = re.sub(r"^(hc_attn|hc_ffn)_", r"\1.", key[len(prefix) :])
        name = re.sub(r"^nextn\.hc_head_", "nextn.hc_head.", name)
        name = name.replace("indexer.q_proj", "indexer.attn_q_b").replace("indexer.k_proj", "indexer.attn_k")
        weights[name] = value.cast("float16") if dtypes.is_float(value.dtype) else value
    if not weights:
        raise ValueError(f"{path} has no tensors of block {model.config.num_blocks}")
    block = StreamMTPBlock(model.config)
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
