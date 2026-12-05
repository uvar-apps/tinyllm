"""A file's tensors and a model's buffers realized together (tinyllm.qwen4.tg.shard,
tinyllm.qwen4.tg.speculative.realize_all): the same tensors as one realize each, in one call."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tinyllm.qwen4.tg import shard as tl_shard  # first: tinyllm.tg picks tinygrad's device before tinygrad is imported
from tinyllm.qwen4.tg import speculative as spec

Tensor = tl_shard.Tensor
F32, Q8_0 = 0, 8  # GGML types


def _entries() -> dict[str, Any]:
    """An F32 tensor and a Q8_0 one, as tinygrad's `gguf_parse` gives them: their bytes, shape and type."""
    rng = np.random.default_rng(0)
    f32 = rng.standard_normal((4, 64)).astype(np.float32)
    scales = rng.uniform(1e-3, 2e-2, 16).astype(np.float16)
    quants = rng.integers(-127, 128, (16, 32), dtype=np.int8)
    q8 = b"".join(s.tobytes() + q.tobytes() for s, q in zip(scales, quants, strict=True))  # 8 rows of 64
    return {
        "a.weight": (Tensor(f32.view(np.uint8).reshape(-1), device="CPU"), (4, 64), F32),
        "b.weight": (Tensor(np.frombuffer(q8, dtype=np.uint8).copy(), device="CPU"), (8, 64), Q8_0),
    }


def _counting(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    realize = Tensor.realize

    def counted(self: Any, *lst: Any, **kw: Any) -> Any:
        calls[0] += 1
        return realize(self, *lst, **kw)

    monkeypatch.setattr(Tensor, "realize", counted)
    return calls


@pytest.mark.parametrize(
    ("devices", "shard_map", "repeats"),
    [(("CPU",), None, None), (("CPU:0", "CPU:1"), {"b.weight": 0}, {"a.weight": 2})],
    ids=["one device", "two devices"],
)
def test_gguf_shard_gives_tinygrads_tensors_in_one_realize(
    monkeypatch: pytest.MonkeyPatch, devices: tuple[str, ...], shard_map: Any, repeats: Any
) -> None:
    from tinygrad.llm.gguf import gguf_shard

    expected = {k: v.numpy() for k, v in gguf_shard(_entries(), devices, shard_map, repeats).items()}
    calls = _counting(monkeypatch)
    got = tl_shard.gguf_shard(_entries(), devices, shard_map, repeats)
    assert calls[0] == 1
    assert got.keys() == expected.keys()
    for name, tensor in got.items():
        np.testing.assert_array_equal(tensor.numpy(), expected[name], err_msg=name)


def test_loading_puts_tinygrads_gguf_shard_back() -> None:
    import tinygrad.llm.model as llm_model

    original = llm_model.gguf_shard
    with tl_shard.loading():
        assert llm_model.gguf_shard is tl_shard.gguf_shard
    assert llm_model.gguf_shard is original


def test_buffers_realized_together_stay_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _counting(monkeypatch)
    a, b = spec.realize_all([Tensor.zeros(2, 3).contiguous(), Tensor.zeros(2, 3).contiguous()])
    assert calls[0] == 1
    a.assign(Tensor.ones(2, 3)).realize()
    assert a.numpy().sum() == 6 and b.numpy().sum() == 0


def test_gguf_shard_decodes_with_the_decoder_tinyllm_installs(monkeypatch: pytest.MonkeyPatch) -> None:
    from tinygrad.llm import gguf as tg_gguf

    seen: list[int] = []
    original = tg_gguf.ggml_data_to_tensor

    def decoder(t: Any, n: int, ggml_type: int) -> Any:  # as `kernels.moe_small.install_decoders` puts one in
        seen.append(ggml_type)
        return original(t, n, ggml_type)

    monkeypatch.setattr(tg_gguf, "ggml_data_to_tensor", decoder)
    tl_shard.gguf_shard(_entries(), ("CPU",))
    assert sorted(seen) == [F32, Q8_0]
