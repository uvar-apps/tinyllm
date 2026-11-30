"""Sampling inside the decode program, for the common settings (plan, phase 1 item 9).

The host sampler needs the whole row of logits, 1 MB per token, and the copy plus the sampling cost about 1 ms of
host time per token at full CPU clock and three times that once the CPU clocks down under a sustained GPU load
(docs/01-research-findings.md, section 5.6). This sampler runs after the output head and returns one small
vector instead: the chosen token, the log-sum-exp of the row, and the CANDIDATES largest logits with their ids,
from which the host derives log-probabilities.

It applies, in the host sampler's order (`tinyllm.engine.sampling`): top-k (at most CANDIDATES), temperature,
top-p and min-p on the renormalized top-k distribution, then a draw with a uniform number the host passes in from
the request's own generator, so a seed reproduces. Temperature 0 with u = 0 picks the largest logit, lowest id
first, as argmax does. Penalties and logit bias need the whole row and stay on the host.

Speculative decoding samples its drafts with the same filters (`draft_row`) and, for sampled requests, accepts
them by speculative sampling on the host (`speculative_accept`, Leviathan et al. 2023, Chen et al. 2023): the
host recomputes both distributions from the candidates (`candidates`), as the device computes them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from tinygrad import Tensor, dtypes

from tinyllm.tg.kernels.topk import topk

CANDIDATES = 32
PARAMS = 5  # temperature, top_k, top_p, min_p, u
OUTPUT = 2 + 2 * CANDIDATES  # token, log-sum-exp, candidate logits, candidate ids (as floats: ids < 2**24)


def _draw(vals: Tensor, ids: Tensor, params: Tensor) -> Tensor:
    """The token drawn from the candidates (`vals` descending, their `ids`) with `params`."""
    temperature, top_k, top_p, min_p, u = (params[i] for i in range(PARAMS))
    positions = Tensor.arange(CANDIDATES).to(vals.device)
    scaled = (vals - vals[0]) / temperature.maximum(1e-6)
    p = scaled.exp() * (positions < top_k).float()
    p = p / p.sum()
    cum = p.cumsum()
    keep = ((cum - p) < top_p) & (p >= min_p * p[0])  # the smallest prefix reaching top_p; at least the first
    q = p * keep.float()
    q = q / q.sum()
    choice = (q.cumsum() <= u).cast(dtypes.int32).sum().minimum(CANDIDATES - 1)
    return (positions == choice).where(ids, 0).sum()


def sample_row(logits: Tensor, params: Tensor) -> Tensor:
    """`logits`: one row (any shape with V elements); `params`: (PARAMS,) float32. Returns (OUTPUT,) float32."""
    row = logits.reshape(-1).float()
    lse = row.logsumexp(0)
    vals, ids = topk(row, CANDIDATES)
    token = _draw(vals, ids, params)
    return Tensor.cat(token.float().reshape(1), lse.reshape(1), vals, ids.float())


def draft_row(logits: Tensor, params: Tensor, inv_t: Tensor, ids_of: Any = None) -> Tensor:
    """A draft drawn from the draft head's `logits` with `params` (their own settings: temperature 0 and u = 0
    give the most likely token), in `sample_row`'s layout but with, instead of the log-sum-exp, the most likely
    token's probability over the whole row at 1 / `inv_t` (a (1,) tensor, the request's temperature): how sure the
    draft head is, which decides whether a chain continues. `ids_of` maps the head's rows to token ids."""
    row = logits.reshape(-1).float()
    vals, ids = topk(row, CANDIDATES)
    ids = ids if ids_of is None else ids_of(ids)
    token = _draw(vals, ids, params)
    sure = ((row - vals[0]) * inv_t).exp().sum().reciprocal()
    return Tensor.cat(token.float().reshape(1), sure.reshape(1), vals, ids.float())


def candidates(rows: np.ndarray, settings: Any) -> tuple[np.ndarray, np.ndarray]:
    """The distribution `sample_row` or `draft_row` drew from, on the host: the candidates' ids (int64) and their
    probabilities (float32, in the device's order of operations; filtered out: 0), from a row of their output and
    the settings (temperature, top_k, top_p, min_p) it was drawn with; or for R rows and R rows of settings, (R,
    CANDIDATES) of each (one call for a cycle's rows: the host's time is the cycle's)."""
    out = np.asarray(rows)
    table = np.asarray(settings, dtype=np.float32).reshape(-1, np.shape(settings)[-1])[:, :4]
    vals = out.reshape(-1, out.shape[-1])[:, 2 : 2 + CANDIDATES].astype(np.float32)
    ids = out.reshape(-1, out.shape[-1])[:, 2 + CANDIDATES : 2 + 2 * CANDIDATES].astype(np.int64)
    temperature, top_k, top_p, min_p = (table[:, i : i + 1] for i in range(4))
    scaled = (vals - vals[:, :1]) / np.maximum(temperature, np.float32(1e-6))
    p = np.exp(scaled) * (np.arange(CANDIDATES) < top_k).astype(np.float32)
    p = p / p.sum(axis=1, keepdims=True, dtype=np.float32)
    cum = np.cumsum(p, axis=1, dtype=np.float32)
    keep = ((cum - p) < top_p) & (p >= min_p * p[:, :1])
    q = p * keep.astype(np.float32)
    q = q / q.sum(axis=1, keepdims=True, dtype=np.float32)
    return (ids[0], q[0]) if out.ndim == 1 else (ids, q)


def residual(
    target: tuple[np.ndarray, np.ndarray], proposal: tuple[np.ndarray, np.ndarray] | None, draft: int
) -> np.ndarray:
    """What a rejected draft is replaced from: max(0, p - q) over the target's candidates, normalized (float64);
    `proposal` None is a point mass at `draft`. When rounding leaves nothing (p = q), the target itself."""
    ids, p = target[0], target[1].astype(np.float64)
    if proposal is None:
        q = (ids == draft).astype(np.float64)
    else:  # the proposal's probability at each of the target's candidates
        q = ((ids[:, None] == proposal[0][None, :]) * proposal[1][None, :].astype(np.float64)).sum(1)
    rest = np.maximum(p - q, 0.0)
    total = rest.sum()
    out: np.ndarray = rest / total if total > 0 else p / p.sum()
    return out


def speculative_accept(
    drafts: Sequence[int],
    proposals: Sequence[tuple[np.ndarray, np.ndarray] | None],
    targets: Sequence[tuple[np.ndarray, np.ndarray]],
    accepts: Sequence[float],
    replaces: Sequence[float],
) -> tuple[int, int | None]:
    """Speculative sampling over one chain of m drafts: draft j, drawn from `proposals[j]` (ids, probabilities;
    None: a point mass, as a draft taken without sampling), is accepted with probability min(1, p(d) / q(d)) under
    `targets[j]`, the distribution the main model's row j samples from (row j sees the drafts before j). The first
    rejected one is replaced by a draw from `residual`. Each token produced is then distributed as one-token
    decoding would sample it. `accepts` and `replaces` are uniform numbers, independent of the drafts' and of
    each other. Returns n, the drafts accepted, and the token at row n, or None when all m were accepted (row m's
    own sample is then the next token)."""
    for j, d in enumerate(drafts):
        ids, p = targets[j]
        p_d = float(p[ids == d].sum())
        proposal = proposals[j]
        if proposal is None:
            q_d = 1.0
        else:
            q_ids, q = proposal
            q_d = float(q[q_ids == d].sum())
        if q_d <= 0 or accepts[j] * q_d < p_d:  # q_d = 0 only by rounding at the edge of the kept set
            continue
        rest = residual(targets[j], proposal, d)
        choice = min(int((np.cumsum(rest) <= replaces[j]).sum()), len(rest) - 1)
        while rest[choice] <= 0:  # u at the very top of the range: the last token with weight
            choice -= 1
        return j, int(ids[choice])
    return len(drafts), None
