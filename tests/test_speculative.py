"""Pieces of speculative decoding that run on the CPU: the draft head's quantizer, the acceptance count, the
sampler settings that keep speculation and one-token decoding drawing the same tokens, and speculative sampling's
acceptance rule."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from fakes import DeviceCountingRunner
from ggufgen import qwen35_kv, write_gguf

from tinyllm.engine.sampling import Sampler, SamplingParams
from tinyllm.tg.sampler import CANDIDATES, candidates, residual, speculative_accept


def _q4_0_reference(w: np.ndarray) -> bytes:
    """ggml's quantize_row_q4_0_ref."""
    out = bytearray()
    for block in w.astype(np.float32).reshape(-1, 32):
        i = int(np.argmax(np.abs(block)))
        d = np.float32(block[i]) / np.float32(-8)
        inv = np.float32(1) / d if d else np.float32(0)
        q = np.minimum(15, np.trunc(block * inv + np.float32(8.5))).astype(np.uint8)
        out += np.float16(d).tobytes() + (q[:16] | (q[16:] << 4)).astype(np.uint8).tobytes()
    return bytes(out)


def test_draft_head_quantizer_matches_ggml() -> None:
    from tinyllm.tg import Tensor
    from tinyllm.tg.mtp import quantize_q4_0

    rng = np.random.default_rng(0)
    w = (rng.standard_normal((40, 96)) * rng.uniform(0.01, 3, (40, 1))).astype(np.float16)
    w[3, :32] = 0  # an all-zero block
    raw = quantize_q4_0(Tensor(w), step=16).numpy()
    assert raw.dtype == np.uint16 and raw.size == 40 * 96 // 32 * 9
    assert raw.tobytes() == _q4_0_reference(w)


@pytest.mark.parametrize(
    ("sampled", "drafts", "expected"),
    [([5, 6, 7, 9], [5, 6, 7], 3), ([5, 6, 8, 9], [5, 6, 7], 2), ([4, 6, 7, 9], [5, 6, 7], 0), ([5, 0], [5], 1)],
)
def test_leading_matches(sampled: list[int], drafts: list[int], expected: int) -> None:
    from tinyllm.tg import Tensor
    from tinyllm.tg.speculative import leading_matches

    n = leading_matches(Tensor(np.asarray(sampled, np.float32)), Tensor(np.asarray(drafts, np.float32)))
    assert int(n.item()) == expected


def test_device_rows_depend_on_the_position_only() -> None:
    params = SamplingParams(temperature=0.8, top_k=20, top_p=0.9, seed=3)
    a, b = Sampler(params), Sampler(params)
    rows = a.device_rows(4)
    assert [r[:4] for r in rows] == [[0.8, 20.0, 0.9, 0.0]] * 4
    for row in rows[:2]:  # one-token decoding of the same positions draws the same numbers
        assert b.device_params() == row
        b.accept(0)
    assert b.device_rows(2) == rows[2:]
    assert len({r[4] for r in rows}) == 4 and all(0 <= r[4] < 1 for r in rows)
    assert Sampler(SamplingParams(temperature=0)).device_rows(2) == [[0.0, 1.0, 1.0, 0.0, 0.0]] * 2
    unseeded = Sampler(SamplingParams()), Sampler(SamplingParams())
    assert unseeded[0].device_rows(1) != unseeded[1].device_rows(1)


def test_speculative_rows_add_two_numbers_to_the_device_rows() -> None:
    params = SamplingParams(temperature=0.8, top_k=20, top_p=0.9, seed=3)
    rows, draws = Sampler(params).speculative_rows(5)
    assert rows == Sampler(params).device_rows(5) and draws.shape == (5, 2)
    assert np.all((draws >= 0) & (draws < 1)) and len({*draws.reshape(-1), *(r[4] for r in rows)}) == 15
    greedy, _ = Sampler(SamplingParams(temperature=0)).speculative_rows(2)
    assert greedy == [[0.0, 1.0, 1.0, 0.0, 0.0]] * 2


SETTINGS = (1.0, 20.0, 0.95, 0.0)  # pi's: the GGUF's defaults


def _row(rng: np.random.Generator, ids: np.ndarray, scale: float) -> np.ndarray:
    """One device sampler row (token, log-sum-exp, candidate logits descending, their ids) of random logits."""
    vals = np.sort(rng.standard_normal(CANDIDATES) * scale)[::-1]
    return np.concatenate([[ids[0], 0.0], vals, ids]).astype(np.float32)


def _produced(target: tuple[np.ndarray, np.ndarray], proposal: tuple[np.ndarray, np.ndarray]) -> dict[int, float]:
    """The exact distribution of the token a draft drawn from `proposal` leaves at its row: accepted with
    probability min(1, p / q), else replaced from `residual`."""
    out: dict[int, float] = defaultdict(float)
    (p_ids, p), (q_ids, q) = target, proposal
    for d, q_d in zip(q_ids.tolist(), q.astype(np.float64).tolist(), strict=True):
        if q_d <= 0:
            continue
        a = min(1.0, float(p[p_ids == d].sum()) / q_d)
        out[d] += q_d * a
        for i, r in zip(p_ids.tolist(), residual(target, proposal, d).tolist(), strict=True):
            out[i] += q_d * (1 - a) * r
    return out


@pytest.mark.parametrize("case", ["shuffled", "disjoint", "equal", "flat draft", "sharp draft", "overlap"])
def test_speculative_sampling_leaves_the_target_distribution(case: str) -> None:
    rng = np.random.default_rng(["shuffled", "disjoint", "equal", "flat draft", "sharp draft", "overlap"].index(case))
    ids = rng.permutation(5000)[:CANDIDATES].astype(np.float32)
    target_row = _row(rng, ids, 2.0)
    other = {
        "shuffled": rng.permutation(ids),  # the same tokens, ranked differently
        "disjoint": ids + 5000,  # none in common: every draft is rejected
        "equal": ids,
        "flat draft": rng.permutation(ids),
        "sharp draft": rng.permutation(ids),
        "overlap": np.concatenate([ids[:10], ids[10:] + 5000]),
    }[case]
    scale = {"flat draft": 0.3, "sharp draft": 6.0}.get(case, 2.0)
    proposal_row = target_row if case == "equal" else _row(rng, other, scale)
    target, proposal = candidates(target_row, SETTINGS), candidates(proposal_row, SETTINGS)
    produced = _produced(target, proposal)
    expected = dict(zip(target[0].tolist(), target[1].astype(np.float64).tolist(), strict=True))
    for token in set(produced) | set(expected):
        assert produced.get(token, 0.0) == pytest.approx(expected.get(token, 0.0), abs=1e-6), token


def test_speculative_accept_tests_each_draft_and_replaces_the_first_rejected() -> None:
    rng = np.random.default_rng(5)
    ids = rng.permutation(5000)[:CANDIDATES].astype(np.float32)
    targets = [candidates(_row(rng, ids, 2.0), SETTINGS) for _ in range(3)]
    proposals = [candidates(_row(rng, rng.permutation(ids), 2.0), SETTINGS) for _ in range(3)]
    drafts = []  # each proposal's most likely token that the target keeps too
    for (p_ids, p), (q_ids, q) in zip(targets, proposals, strict=True):
        drafts.append(next(int(d) for d in q_ids[np.argsort(-q)] if p[p_ids == d].sum() > 0))
    ratios = [
        float(p[i == d].sum() / q[q_i == d].sum())
        for (i, p), (q_i, q), d in zip(targets, proposals, drafts, strict=True)
    ]
    below = [min(r, 1.0) * 0.999 for r in ratios]
    assert speculative_accept(drafts, proposals, targets, below, [0.5] * 3) == (3, None)
    for u in (0.0, 0.3, 0.999):  # the second rejected: replaced from its residual, by the inverse of its CDF
        accepts = [below[0], min(ratios[1], 1.0) * 1.001 if ratios[1] < 1 else 2.0, below[2]]
        n, token = speculative_accept(drafts, proposals, targets, accepts, [0.5, u, 0.5])
        rest = residual(targets[1], proposals[1], drafts[1])
        assert n == 1 and token == int(targets[1][0][np.searchsorted(np.cumsum(rest), u, side="right")])
        assert rest[targets[1][0] == token].sum() > 0
    # a draft taken without sampling is a point mass: accepted with probability p(draft), else never it again
    p_ids, p = targets[0]
    top = int(p_ids[0])
    assert speculative_accept([top], [None], [targets[0]], [float(p[0]) * 0.999], [0.5]) == (1, None)
    n, token = speculative_accept([top], [None], [targets[0]], [float(p[0]) * 1.001], [0.999999])
    assert n == 0 and token is not None and token != top


def test_host_candidates_draw_what_the_device_sampler_draws() -> None:
    rng = np.random.default_rng(9)
    rows, table = [], []
    for trial in range(300):
        logits = (rng.standard_normal(400) * rng.uniform(0.5, 4)).astype(np.float32)
        settings = [float(rng.choice([0.0, 0.6, 1.0, 1.5])), float(rng.integers(1, 33)), 0.9 if trial % 2 else 1.0]
        settings += [0.05 if trial % 3 == 0 else 0.0, float(rng.random())]
        row = DeviceCountingRunner._sample(logits, settings)
        ids, q = candidates(row, settings)
        choice = min(int((np.cumsum(q) <= settings[4]).sum()), CANDIDATES - 1)
        assert int(ids[choice]) == int(row[0]), (trial, settings)
        assert q.sum() == pytest.approx(1.0, abs=1e-5) and np.all(q[int(settings[1]) :] == 0)
        rows.append(row)
        table.append(settings)
    ids, probs = candidates(np.stack(rows), table)  # a cycle's rows in one call: each row's own result
    for row, settings, i, q in zip(rows, table, ids, probs, strict=True):
        one = candidates(row, settings)
        assert np.array_equal(one[0], i) and np.array_equal(one[1], q)


def test_serve_drafts_only_with_an_mtp_block(tmp_path: Path) -> None:
    from tinyllm.server.serve import has_mtp

    kv = qwen35_kv()
    assert has_mtp(write_gguf(tmp_path / "mtp.gguf", kv, []))
    kv["qwen35.nextn_predict_layers"] = 0
    assert not has_mtp(write_gguf(tmp_path / "plain.gguf", kv, []))


def test_serve_defaults_flash_next_to_its_own_context(tmp_path: Path) -> None:
    """Without --ctx, Qwen3.8-Flash-Next (qwen4exp) serves at the context its file states; other models at 32,768."""
    from tinyllm.server.serve import DEFAULT_CTX, default_context

    flash = {"general.architecture": "qwen4exp", "qwen4exp.context_length": 262144}
    assert default_context(write_gguf(tmp_path / "flash.gguf", flash, [])) == 262144
    assert default_context(write_gguf(tmp_path / "flash-bare.gguf", {"general.architecture": "qwen4exp"}, [])) == 32768
    other = qwen35_kv()
    other["qwen35.context_length"] = 262144
    assert default_context(write_gguf(tmp_path / "other.gguf", other, [])) == DEFAULT_CTX == 32768


def test_serve_finds_an_mtp_block_shipped_apart_from_the_model(tmp_path: Path) -> None:
    from tinyllm.server.serve import find_mtp

    kv = qwen35_kv()
    kv["qwen35.nextn_predict_layers"] = 0
    for folder in ("UD-Q4_K_XL", "MTP"):
        (tmp_path / "model" / folder).mkdir(parents=True)
    model = write_gguf(tmp_path / "model" / "UD-Q4_K_XL" / "model.gguf", kv, [])
    assert find_mtp(model) is None
    block = {**kv, "qwen35.nextn_predict_layers": 1}
    other = {k.replace("qwen35", "other"): v for k, v in block.items()} | {"general.architecture": "other"}
    write_gguf(tmp_path / "model" / "MTP" / "mtp-other-shared-Q8_0.gguf", other, [])  # another architecture
    write_gguf(tmp_path / "model" / "MTP" / "mtp-model-plain.gguf", kv, [])  # no MTP block
    assert find_mtp(model) is None
    full = write_gguf(tmp_path / "model" / "MTP" / "mtp-model-Q8_0.gguf", block, [])
    assert find_mtp(model) == full
    small = write_gguf(tmp_path / "model" / "MTP" / "mtp-model-shared-Q4_K_M.gguf", block, [])
    assert find_mtp(model) == small
    shared = write_gguf(tmp_path / "model" / "mtp-model-shared-Q8_0.gguf", block, [])
    assert find_mtp(model) == shared


def test_copied_block_source_is_the_longest_then_latest_earlier_occurrence(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """`UpstreamSession._copy_source`: the tokens after an earlier occurrence of the text's last tokens. The
    occurrence that matches furthest back wins, then the latest; one with too few tokens after it does not count."""
    from types import SimpleNamespace

    from tinyllm.tg import upstream

    monkeypatch.setattr(upstream, "COPY_MATCH", 3)
    copy = 4

    def source(tokens: list[int]) -> list[int] | None:
        *text, token = tokens  # `token` is sampled and not yet in the text
        held = np.zeros(len(text) + copy + 1, dtype=np.int32)
        held[: len(text)] = text
        s = SimpleNamespace(copy=copy, pos=len(text), _text=held)
        found = upstream.UpstreamSession._copy_source(s, token)  # type: ignore[arg-type]
        return None if found is None else [int(t) for t in found]

    a, b = [1, 2, 3], [7, 8, 9]
    assert source([*a, 40, 41, 42, 43, 50, 51, *a]) == [40, 41, 42, 43]
    assert source([*a, 40, 41, 42, 43, 50, 51, 1, 2, 4]) is None  # the last tokens never occurred
    assert source([*a, 40, 41, 42, 43, *a, 60, 61, 62, 63, 5, *a]) == [60, 61, 62, 63]  # the latest of two
    # 9 before `a` at the first occurrence and at the end, not at the second: the longer match wins
    assert source([9, *a, 40, 41, 42, 43, 5, *a, 60, 61, 62, 63, 9, *a]) == [40, 41, 42, 43]
    assert source([*a, 40, 41, 42, 43, 6, *b, 70, 71, 72, *b]) == [70, 71, 72, 7]  # into the repeat itself
    assert source([*a, 40, 41, 42, 43, 6, *b, 70, *b]) is None  # the four tokens after `b` would pass the text's end
    assert source([*a, 40, 41, *a]) is None
