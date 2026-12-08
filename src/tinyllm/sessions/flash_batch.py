"""Batched plain decoding of Qwen3.8-Flash-Next's sessions (docs/07, step C5): one call decodes a token for each of
B sessions, each at its own position, on its own state. Flash-Next's own copy of `tinyllm.sessions.qwen4_batch`
(C3's, for Qwen4-35B-A3B, which has Flash-Next's architecture, `qwen4exp`), so that a change for one model never
moves the other; the one difference is Flash-Next's block selection (`tinyllm.tg.kernels.qsa.select`).

The B rows go through the model as one sequence of B tokens wherever a row's result depends on that row alone:
the embedding, the gated residuals, the norms, every projection, the experts and the head. Those layers read their
weights once for all the rows, which is what batching saves (docs/07, 13.5). The kernels they take are the ones a
verify of B rows takes (the hook chooses by row count).

What reads or writes a session's state runs a row at a time, on that session's tensors (`Row`) at that row's position:
- the n-gram layer's convolution (its rows read from the host table's batch slots, `table_slot`);
- the attention blocks' caches, the indexer's keys and block keys, the selection and the attention. These are the
  kernels a one-row decode of Flash-Next runs (`tinyllm.tg.kernels.qsa._attention`: one row takes neither the
  grouped attention nor the tiled output projection);
- each DeltaNet block's convolution state and recurrent step (`tinyllm.sessions.flash_delta`).

A row's bits must not depend on its place in the call. Float arithmetic over all the rows in one tinygrad kernel can
break that: a BEAM search may vectorize over the rows, and the rows of one vector then round apart. So the
per-row arithmetic beside the custom kernels runs once over all the rows where the searched kernels kept the rows
alike (`_window`, the rotary rows from a gathered table, the n-gram layer's score and convolution: on Qwen4 two
sessions on one prompt stayed identical at 2, 4 and 8 rows, `tools/batch_probe.py`), and the DeltaNet's convolution,
norms and
gates, where they did not, on kernels of fixed code that take the rows as a grid dimension. A row's own copies and
the custom kernels that read or write its session's state run a row at a time.

A session's tensors are the program's inputs (`STATE`, `state_of`, `rows_from`): one program of B rows serves any B
sessions, given their buffers at each call, and none of them is one of the program's own buffers.

Nothing here is model code that a session's own calls run: this module reads the model's modules and the sessions'
tensors (`tinyllm.sessions.Contexts`), and builds its own programs.
"""

from __future__ import annotations

import functools
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from tinygrad import Tensor, UOp
from tinygrad.llm import model as llm_model
from tinygrad.llm.model import GatedDeltaNetBlock, apply_rope

from tinyllm.sessions import flash_delta
from tinyllm.tg import embedding as tl_embedding
from tinyllm.tg.kernels import hc as tl_hc
from tinyllm.tg.kernels import qsa as tl_qsa


@dataclass
class Row:
    """One session's tensors, by the module that holds them and the attribute's name (`tinyllm.sessions.Place`)."""

    tensors: dict[tuple[int, str], Tensor]

    def of(self, owner: Any, name: str) -> Tensor:
        return self.tensors[(id(owner), name)]


# the attributes that hold what a batched call reads and writes of a session (`Row`): passed to its program as
# inputs, so that one program serves any sessions, each call given their buffers
STATE = ("cache_kv", "cache_kg", "cache_blk", "recurrent_state", "conv_state")


def state_keys(contexts: Any) -> list[tuple[int, str]]:
    """The keys (`Row.of`) of the session tensors a batched call takes, in the order of `contexts.places`."""
    return [(id(p.owner), p.name) for p in contexts.places if p.name in STATE]


def state_of(contexts: Any, index: int, keys: Sequence[tuple[int, str]]) -> list[Tensor]:
    """Session `index`'s tensors at `keys`."""
    by_key = {(id(p.owner), p.name): t for p, t in zip(contexts.places, contexts.contexts[index].tensors, strict=True)}
    return [by_key[k] for k in keys]


def rows_from(keys: Sequence[tuple[int, str]], flat: Sequence[Tensor]) -> list[Row]:
    """The rows of a call given its sessions' tensors one after the other (`state_of` for each row)."""
    n = len(keys)
    return [Row(dict(zip(keys, flat[b : b + n], strict=True))) for b in range(0, len(flat), n)]


def table_slot(max_context: int, row: int) -> int:
    """The n-gram host table's slot that row `row` of a batched call reads: the table has a slot per position and is
    shared by the sessions, so two sessions at one position would share one. A batched call's rows take the slots
    past the context instead (the table has `max_context + chunk` of them)."""
    return max_context + row


def forward(model: Any, rows: Sequence[Row], tokens: Tensor, positions: Sequence[Any], table: int) -> Tensor:
    """Logits (B, vocab) float32 of tokens (1, B) int32, row b at position positions[b] (a bound variable) on the
    state in rows[b]. The n-gram rows are read from the host table's slots table .. table + B - 1."""
    B = len(rows)
    assert int(tokens.shape[1]) == B == len(positions)
    hc = model.config.hc
    x = tl_embedding.lookup(model.token_embd, tokens.to(model.token_embd.weight.device)).float()
    x = x.unsqueeze(2).expand(1, B, hc.count, x.shape[-1]).contiguous()
    for block in model.blk:
        x = _block(block, x, rows, positions, table)
    x = model.output_hc.mix(x)[0]
    return model.output(model.output_norm(x))[0].float()


def _block(block: Any, xs: Tensor, rows: Sequence[Row], positions: Sequence[Any], table: int) -> Tensor:
    """`FFNBlock.__call__` (pinned commit) for B rows of B sessions."""
    attention = _delta if isinstance(block, GatedDeltaNetBlock) else _attention
    if hasattr(block, "ple"):
        xs = xs + _ple(block.ple, xs, rows, positions, table)

    def attend(h: Tensor) -> tuple[Tensor, None]:
        return attention(block, block.attn_norm(h), rows, positions), None

    xs, _ = block.hc_attn(xs, attend)
    return block.hc_ffn(xs, lambda h: (block._feed_forward(block.ffn_norm(h), None), None))[0].contiguous()


def _initial(positions: Sequence[Any]) -> Tensor:
    """(B, 1, 1): whether each row is its sequence's first position (a convolution's state then counts as zeros)."""
    return Tensor.stack(*[Tensor(p).eq(0) for p in positions]).reshape(len(positions), 1, 1)


def _window(states: Sequence[Tensor], rows: Tensor, positions: Sequence[Any]) -> Tensor:
    """`tinygrad.llm.model.rolling_window` (pinned commit) for one new row of each of B sequences: (B, hist + 1, C),
    each sequence's state (zeros at its first position) then its row (`rows`, B rows of C)."""
    first = states[0]
    held = _initial(positions).where(0, first.cat(*states[1:], dim=0))
    return held.cat(rows.reshape(len(states), 1, -1).cast(first.dtype), dim=1).contiguous()


def _ple(ple: Any, xs: Tensor, rows: Sequence[Row], positions: Sequence[Any], table: int) -> Tensor:
    """The n-gram layer (`PLELayer.__call__`, pinned commit, with the scores of `SpecPLELayer._score` where a one-row
    decode takes them), all the rows at once; each row's convolution state is its session's."""
    B, n = len(rows), len(ple.ple.multipliers)
    emb = ple.table.read(table, B, xs.device).reshape(1, B, -1).float()
    if tl_hc.stream_rms_norm(ple.norm_query, xs, check=True) is None:
        s = (ple.norm_key(ple.key(emb).reshape(xs.shape)) * ple.norm_query(xs)).sum(-1, keepdim=True) * ple.dim**-0.5
    else:
        s = ple._score(emb, xs)
    gated = ple.value(emb).unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()
    states = [row.of(ple, "conv_state") for row in rows]
    hist = int(states[0].shape[1])
    window = _window(states, ple.norm_conv(gated).flatten(2), positions)
    stores = [state.uop.store(window[b : b + 1, 1 : 1 + hist].uop) for b, state in enumerate(states)]
    weight = ple.conv1d["weight"]
    taps = (window[:, i * n : i * n + 1] * weight[:, i] for i in range(weight.shape[1]))  # `short_conv`'s
    conv = functools.reduce(operator.add, taps).silu()
    return Tensor((gated + conv.reshape(gated.shape)).contiguous().uop.after(*stores))


def _attention(block: Any, x: Tensor, rows: Sequence[Row], positions: Sequence[Any]) -> Tensor:
    """`tinyllm.tg.kernels.qsa._attention` for B rows of B sessions: the projections, norms and rotations for
    all the rows, then per row the kernels a one-row decode runs on its session's caches, then the gated output
    projection for all the rows."""
    cfg, ind = block.config, block.indexer
    idx = ind.idx
    B = len(rows)
    assert cfg.attn_output_gate and cfg.qk_norm == cfg.head_dim, "Flash-Next's attention: gated output, per-head norms"
    q, k, v = block.attn_q(x), block.attn_k(x), block.attn_v(x)
    qg = q.reshape(1, B, cfg.n_heads, 2, cfg.head_dim)
    q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(1, B, cfg.n_heads * cfg.head_dim)
    q = block.attn_q_norm(q.reshape(1, B, cfg.n_heads, cfg.head_dim).transpose(1, 2))
    k = block.attn_k_norm(k.reshape(1, B, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2))
    v = v.reshape(1, B, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
    # the rows as one sequence of B tokens at the rows' positions (`Transformer.forward`'s rotation table rows)
    freqs = Tensor.stack(
        block.freqs_cis[positions[0] : positions[0] + 1].cat(
            *[block.freqs_cis[p : p + 1] for p in positions[1:]], dim=0
        )
    )
    q = apply_rope(q[..., : cfg.rope_dim], freqs).cat(q[..., cfg.rope_dim :], dim=-1).contiguous()
    k = apply_rope(k[..., : cfg.rope_dim], freqs).cat(k[..., cfg.rope_dim :], dim=-1)
    kv_rows = Tensor.stack(k, v).contiguous()  # (2, 1, kv heads, B, head dim)
    keys = ind.attn_k(x).contiguous()
    iqs = ind.q_norm(ind.attn_q_b(x).reshape(1, B, idx.n_heads, idx.head_dim))
    iqs = apply_rope(iqs.transpose(1, 2), freqs, idx.rope_interleave).transpose(1, 2).float().contiguous()
    kpool, topb = idx.kpool, idx.top_k // idx.kpool
    weight = ind.k_norm.weight.float()
    outs = []
    for b, (row, pos) in enumerate(zip(rows, positions, strict=True)):
        cache = row.of(block, "cache_kv")
        kv = llm_model._update_cache(cache.transpose(0, 1), kv_rows[:, :, :, b : b + 1].transpose(0, 1), (pos,), 3)
        kv = kv.transpose(0, 1)
        kg = llm_model._update_cache(row.of(ind, "cache_kg"), keys[:, b : b + 1], (pos,), 1)
        blk = tl_qsa.update_block_keys(
            row.of(ind, "cache_blk"), kg, weight, block.freqs_cis, pos, 1, 1, ind.k_norm.eps, kpool
        )
        sel = tl_qsa.select(iqs[:, b : b + 1].contiguous(), blk, pos, 1, kpool, topb)
        outs.append(tl_qsa.attend(q[:, :, b : b + 1].contiguous(), kv, sel, pos, 1, kpool, topb, None))
    attn = outs[0].cat(*outs[1:], dim=2).transpose(1, 2).reshape(1, B, -1)
    return block.attn_output(attn * gate.sigmoid())


def _delta(block: Any, x: Tensor, rows: Sequence[Row], positions: Sequence[Any]) -> Tensor:
    """A DeltaNet block for B rows of B sessions: the projections for all the rows, each row's convolution window
    (its session's previous inputs, then the row's projection) built at once, each session's convolution state
    stored from it, and the rest on kernels that run every row's code alike (`tinyllm.sessions.flash_delta`)."""
    x = x.half()
    states = [row.of(block, "conv_state") for row in rows]
    hist = int(states[0].shape[1])
    window = _window(states, block.attn_qkv(x), positions)  # (B, width, channels)
    recurrent = [row.of(block, "recurrent_state") for row in rows]
    # each row's scan follows its session's convolution state store (which reads the window, so after it)
    sources = [
        state.uop.after(conv.uop.store(window[b : b + 1, 1 : 1 + hist].uop))
        for b, (state, conv) in enumerate(zip(recurrent, states, strict=True))
    ]
    return flash_delta.delta(block, x, window, sources, recurrent, positions)


def positions(count: int, max_context: int) -> list[UOp]:
    """The variables of a batched call's positions, one a row."""
    return [UOp.variable(f"batch_pos_{b}", 0, max_context - 1) for b in range(count)]
