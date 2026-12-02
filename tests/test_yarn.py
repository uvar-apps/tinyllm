"""YaRN (tinyllm.tg.yarn): the table tinygrad computes against Hugging Face's formula, the keys a session loads
with, and which contexts serve accepts."""

from __future__ import annotations

import math
from pathlib import Path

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
    with pytest.raises(ValueError, match="add --yarn fixed"):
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
