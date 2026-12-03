"""YaRN (tinyllm.tg.yarn): the table tinygrad computes against Hugging Face's formula, the keys a session loads
with, and which contexts serve accepts."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tinyllm.tg import yarn as tl_yarn  # first: tinyllm.tg picks tinygrad's device before tinygrad is imported

Transformer, YaRNConfig = tl_yarn.llm_model.Transformer, tl_yarn.llm_model.YaRNConfig
precompute_freqs_cis = tl_yarn.llm_model.precompute_freqs_cis

# Qwen3.8's (and Qwen3.5's) rotary settings: 64 of 256 head dimensions, base 10,000,000, trained for 262,144
DIM, BASE, NATIVE = 64, 10_000_000.0, 262_144


def hf_yarn(dim: int, base: float, factor: float, original: int) -> tuple[np.ndarray, float, int, int]:
    """Hugging Face transformers' `_compute_yarn_parameters` (beta_fast 32, beta_slow 1, truncated correction range,
    attention factor from `get_mscale`), in float64: the inverse frequencies, the attention factor and the range."""

    def correction_dim(rotations: float) -> float:
        return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(correction_dim(32.0)), 0)
    high = min(math.ceil(correction_dim(1.0)), dim - 1)
    pos_freqs = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    extrapolation, interpolation = 1.0 / pos_freqs, 1.0 / (factor * pos_freqs)
    ramp = np.clip(
        (np.arange(dim // 2, dtype=np.float64) - low) / ((high + 0.001 if low == high else high) - low), 0, 1
    )
    keep = 1 - ramp  # Hugging Face's inv_freq_extrapolation_factor
    return interpolation * (1 - keep) + extrapolation * keep, 0.1 * math.log(factor) + 1.0, low, high


def test_qwen38_ramp_spans_pairs_14_to_22() -> None:
    _, _, low, high = hf_yarn(DIM, BASE, 4.0, NATIVE)
    assert (low, high) == (14, 22)


@pytest.mark.parametrize("factor", [1.5625, 2.0, 4.0])
def test_tinygrad_table_is_hugging_face_yarn(factor: float) -> None:
    inv_freq, attention, _, _ = hf_yarn(DIM, BASE, factor, NATIVE)
    end = 4096
    table = precompute_freqs_cis.__wrapped__(DIM, end, BASE, yarn=YaRNConfig(factor, NATIVE, 32.0, 1.0)).numpy()
    angles = np.arange(end, dtype=np.float64)[:, None] * inv_freq[None, :]
    expected = np.concatenate([np.cos(angles), np.sin(angles)], axis=1) * attention
    assert table.shape == (end, DIM)
    np.testing.assert_allclose(table[:16], expected[:16], atol=1e-5)  # the frequencies and the scale themselves
    np.testing.assert_allclose(table, expected, atol=3e-3)  # float32 angles up to 4,095 radians


def test_factor_one_is_the_native_table() -> None:
    native = precompute_freqs_cis.__wrapped__(DIM, 512, BASE).numpy()
    one = precompute_freqs_cis.__wrapped__(DIM, 512, BASE, yarn=YaRNConfig(1.0, NATIVE, 32.0, 1.0)).numpy()
    np.testing.assert_array_equal(native, one)


def _kv(**more: object) -> dict[str, object]:
    return {
        "general.architecture": "qwen4exp",
        "qwen4exp.context_length": NATIVE,
        "qwen4exp.rope.freq_base": BASE,
        **more,
    }


def test_check_takes_a_context_past_the_native_one_only_through_yarn() -> None:
    assert tl_yarn.check(_kv(), NATIVE, None) is None
    assert tl_yarn.check(_kv(), 32768, None) is None
    with pytest.raises(ValueError, match="add --yarn dynamic"):
        tl_yarn.check(_kv(), NATIVE + 1, None)
    scaling = tl_yarn.check(_kv(), 409_600, "fixed")
    assert scaling == tl_yarn.Scaling(NATIVE, "fixed")
    assert scaling is not None and scaling.largest(409_600) == 1.5625
    with pytest.raises(ValueError, match="above the model's native"):
        tl_yarn.check(_kv(), NATIVE, "fixed")
    with pytest.raises(ValueError, match="already scales"):
        tl_yarn.check(_kv(**{"qwen4exp.rope.scaling.type": "yarn"}), 409_600, "fixed")
    with pytest.raises(ValueError, match="rotary positions"):
        tl_yarn.check({"general.architecture": "qwen4exp", "qwen4exp.context_length": NATIVE}, 409_600, "fixed")
    with pytest.raises(ValueError, match="one of"):
        tl_yarn.check(_kv(), 409_600, "linear")
    assert tl_yarn.check({"general.architecture": "x"}, 10**6, None) is None  # no native context: nothing to say


def test_amended_keys_pin_the_original_context() -> None:
    keys = tl_yarn.amended(_kv(), tl_yarn.Scaling(NATIVE, "fixed"), 1_048_576)
    assert keys["qwen4exp.context_length"] == 1_048_576
    assert keys["qwen4exp.rope.scaling.type"] == "yarn"
    assert keys["qwen4exp.rope.scaling.factor"] == 4.0
    assert keys["qwen4exp.rope.scaling.original_context_length"] == NATIVE


@pytest.mark.model
def test_loading_gives_tinygrad_the_context_and_yarn(dev_model: Path) -> None:
    capped, kv = Transformer.from_gguf(str(dev_model), 409_600, realize=False)
    assert kv["qwen35.context_length"] == NATIVE and capped.max_context == NATIVE and capped.config.yarn is None
    with tl_yarn.loading(tl_yarn.Scaling(NATIVE, "fixed"), 409_600):
        model, kv = Transformer.from_gguf(str(dev_model), 409_600, realize=False)
    assert model.max_context == 409_600 and kv["qwen35.context_length"] == 409_600
    assert model.config.yarn == YaRNConfig(1.5625, NATIVE, 32.0, 1.0, None)
    assert (model.config.rope_dim, model.config.rope_theta) == (DIM, BASE)
    again, _ = Transformer.from_gguf(str(dev_model), 409_600, realize=False)  # the patch is gone after the block
    assert again.max_context == NATIVE


def test_reference_llama_cpp_takes_the_record_yarn() -> None:
    import sys

    from tinyllm.oracle.llamacpp import ReferenceServer

    plain = ReferenceServer(Path("m.gguf"), Path(sys.executable), 262_144)
    assert "--rope-scaling" not in plain.cmd
    server = ReferenceServer(Path("m.gguf"), Path(sys.executable), 524_288, yarn={"mode": "fixed", "native": NATIVE})
    at = server.cmd.index("--rope-scaling")
    assert server.cmd[at : at + 6] == ["--rope-scaling", "yarn", "--rope-scale", "2.0", "--yarn-orig-ctx", "262144"]
    assert server.cmd[server.cmd.index("-c") + 1] == "524288"
    dynamic = ReferenceServer(Path("m.gguf"), Path(sys.executable), 524_288, yarn={"mode": "dynamic", "native": NATIVE})
    assert "--rope-scaling" not in dynamic.cmd  # its prompts within the native context: the native rotation


# ---- dynamic ----


def test_dynamic_factor_is_native_then_the_smallest_whole_cover() -> None:
    scaling, context = tl_yarn.Scaling(NATIVE, "dynamic"), 1_000_000  # at most 3.81...
    assert tl_yarn.factor_for(scaling, context, 1) == 1.0
    assert tl_yarn.factor_for(scaling, context, NATIVE) == 1.0
    assert tl_yarn.factor_for(scaling, context, NATIVE + 1) == 2.0
    assert tl_yarn.factor_for(scaling, context, 2 * NATIVE + 1) == 3.0
    assert tl_yarn.factor_for(scaling, context, 3 * NATIVE + 1) == context / NATIVE
    assert tl_yarn.factor_for(scaling, 409_600, 300_000) == 1.5625
    assert tl_yarn.amended(_kv(), scaling, context) == {**_kv(), "qwen4exp.context_length": context}


def _randn(shape: tuple[int, ...], seed: int) -> Any:
    from tinygrad import Tensor

    return Tensor(np.random.default_rng(seed).standard_normal(shape).astype(np.float32))


def _rope(x: Any, table: Any) -> Any:
    return tl_yarn.llm_model.apply_rope(x, table)


def _ulps(a: np.ndarray, b: np.ndarray) -> float:
    """The largest difference of two arrays of rotated halves (..., rope), in units of the last place of each rotary
    pair's length in `b` (a rotation moves a pair's error between its two values)."""
    b32 = b.astype(np.float32)
    half = b32.shape[-1] // 2
    length = np.hypot(b32[..., :half], b32[..., half:])
    spacing = np.spacing(np.concatenate([length, length], axis=-1).astype(np.float16)).astype(np.float32)
    return float(np.max(np.abs(a.astype(np.float32) - b32) / np.maximum(spacing, 2.0**-24)))


@pytest.mark.parametrize(("before", "after"), [(1.0, 2.0), (2.0, 4.0), (3.0, 1.0)])
def test_rerotated_keys_are_keys_rotated_at_the_new_factor(before: float, after: float) -> None:

    n, native = 4096, 1024
    old = tl_yarn.table(DIM, n, BASE, None, before, native).realize()
    new = tl_yarn.table(DIM, n, BASE, None, after, native).realize()
    keys = _randn((1, 2, n, DIM), 1).realize()
    stored = _rope(keys, old).cast("half")
    turned = tl_yarn.rerotated(stored.float(), old, new).cast("half").numpy()
    direct = _rope(keys, new).cast("half").numpy()
    assert _ulps(turned, direct) <= 2  # within two halves' last places of keys written at the new factor


def test_rotation_rewrites_tables_in_place_and_rotates_every_cached_key() -> None:
    from types import SimpleNamespace

    from tinygrad import Tensor

    native, context, kpool, head = 256, 1024, 4, 128
    scaling = tl_yarn.Scaling(native, "dynamic")
    block = SimpleNamespace()
    # the model's own native table, a hair off what `table` computes (tinygrad made it inside the first call)
    made = tl_yarn.table(DIM, context + 31, BASE, None, 1.0, native) * (1 + 2.0**-20)
    block.freqs_cis = made.contiguous().realize()
    block.cache_kv = _randn((2, 1, 2, context, head), 2).cast("half").contiguous().realize()
    cache_blk = _randn((1, 128, context // kpool), 3).contiguous().realize()
    block.indexer = SimpleNamespace(idx=SimpleNamespace(kpool=kpool), cache_blk=cache_blk)
    other = SimpleNamespace(freqs_cis=block.freqs_cis)  # a block of the same table that has no cache
    buffers = [block.freqs_cis.uop.buffer, block.cache_kv.uop.buffer, cache_blk.uop.buffer]
    native_table, kv, blk = block.freqs_cis.numpy(), block.cache_kv.numpy(), cache_blk.numpy()
    rotation = tl_yarn.Rotation(scaling, context, DIM, BASE, lambda: [block, other])

    rotation.ensure(native)
    assert rotation.factor == 1.0 and rotation.changes == 0
    rotation.ensure(10, reach=native + 1)  # the prompt being run ends past the native context
    assert rotation.factor == 2.0 and rotation.changes == 1
    assert [block.freqs_cis.uop.buffer, block.cache_kv.uop.buffer, cache_blk.uop.buffer] == buffers
    two = tl_yarn.table(DIM, context + 31, BASE, None, 2.0, native).numpy()
    np.testing.assert_array_equal(block.freqs_cis.numpy(), two)
    old, new = Tensor(native_table[:context]), Tensor(two[:context])
    expected = tl_yarn.rerotated(Tensor(kv[0, ..., :DIM]).float(), old, new).cast("half").numpy()
    np.testing.assert_array_equal(block.cache_kv.numpy()[0, ..., :DIM], expected)
    np.testing.assert_array_equal(block.cache_kv.numpy()[0, ..., DIM:], kv[0, ..., DIM:])  # past the rotary part
    np.testing.assert_array_equal(block.cache_kv.numpy()[1], kv[1])  # the values
    rows = slice(0, context, kpool)
    turned = tl_yarn.rerotated(Tensor(blk[:, :DIM].transpose(0, 2, 1)), old[rows], new[rows]).numpy()
    np.testing.assert_allclose(cache_blk.numpy()[:, :DIM], turned.transpose(0, 2, 1), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(cache_blk.numpy()[:, DIM:], blk[:, DIM:])

    rotation.ensure(3 * native + 1)
    assert rotation.factor == 4.0  # at most context / native
    rotation.ensure(5)  # a short request again: the model's own native table, bit for bit
    assert rotation.factor == 1.0 and rotation.changes == 3
    np.testing.assert_array_equal(block.freqs_cis.numpy(), native_table)
    assert _ulps(block.cache_kv.numpy()[0, ..., :DIM], kv[0, ..., :DIM]) <= 4  # three rounds of rounding


def test_rotation_waits_for_the_first_call() -> None:
    from types import SimpleNamespace

    rotation = tl_yarn.Rotation(tl_yarn.Scaling(256, "dynamic"), 1024, DIM, BASE, lambda: [SimpleNamespace()])
    rotation.ensure(10, reach=900)
    assert rotation.factor == 1.0 and rotation.changes == 0
