"""Qwen4's fused weights (tinyllm.qwen4.tg.fused) split into Flash-Next's separate ones, the files `tinyllm serve`
hands to Qwen4's own code (tinyllm.qwen4.handles), and Qwen4's serving settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import _find

from tinyllm.qwen4.tg import fused as tl_fused  # first: tinyllm.tg picks tinygrad's device before tinygrad is imported

Tensor = tl_fused.Tensor

QWEN4 = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
FLASH_NEXT = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
Q8_0, BLOCK = 8, 34  # GGML type, bytes of 32 weights


def _kv(**more: Any) -> dict[str, Any]:
    # Qwen4-35B-A3B's sizes: value width 4,096 (32 heads), 16 key heads of 128, residual rank 256, 4 streams
    kv = {
        "general.architecture": "qwen4exp",
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.ssm.inner_size": 4096,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.time_step_rank": 32,
        "qwen4exp.hyper_connection.low_rank": 256,
        "qwen4exp.hyper_connection.count": 4,
    }
    return {**kv, **more}


def _f32_entry(values: np.ndarray) -> tl_fused.Entry:
    data = np.ascontiguousarray(values, dtype=np.float32)
    return Tensor(data.view(np.uint8).reshape(-1), device="CPU"), tuple(data.shape), tl_fused.F32


def _q8_0(rows: int, width: int, seed: int) -> tuple[bytes, np.ndarray]:
    """Random Q8_0 rows and their values."""
    rng = np.random.default_rng(seed)
    blocks = rows * width // 32
    scales = rng.uniform(1e-3, 2e-2, blocks).astype(np.float16)
    quants = rng.integers(-127, 128, (blocks, 32), dtype=np.int8)
    raw = b"".join(s.tobytes() + q.tobytes() for s, q in zip(scales, quants, strict=True))
    return raw, (scales.astype(np.float32)[:, None] * quants.astype(np.float32)).reshape(rows, width)


def _bytes(entry: tl_fused.Entry) -> bytes:
    return bytes(entry[0].to("CPU").numpy().tobytes())


def test_rows_of_each_fused_tensor_follow_the_metadata() -> None:
    kv = _kv()
    assert tl_fused.rows(kv, "attn_qkv_gate") == (8192, 4096)  # q and k of 16 x 128 each, v of 4,096; the gate
    assert tl_fused.rows(kv, "ssm_beta_alpha") == (32, 32)
    assert tl_fused.rows(kv, "hc_attn_down_inject") == (256, 4)
    assert tl_fused.rows(kv, "hc_ffn_down_inject") == (256, 4)


def test_split_gives_the_first_rows_then_the_rest_under_flash_next_names() -> None:
    kv = _kv(**{"qwen4exp.ssm.time_step_rank": 2})
    fused = np.arange(4 * 8, dtype=np.float32).reshape(4, 8)
    other = _f32_entry(np.ones((3, 8)))
    out = tl_fused.split(kv, {"blk.0.attn_norm.weight": other, "blk.0.ssm_beta_alpha.weight": _f32_entry(fused)})
    assert list(out) == ["blk.0.attn_norm.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"]
    assert out["blk.0.attn_norm.weight"] is other
    for name, part in (("blk.0.ssm_beta.weight", fused[:2]), ("blk.0.ssm_alpha.weight", fused[2:])):
        assert out[name][1:] == ((2, 8), tl_fused.F32)
        assert _bytes(out[name]) == part.tobytes()


def test_quantized_parts_stay_packed_and_inject_becomes_float32() -> None:
    kv = _kv(**{"qwen4exp.hyper_connection.low_rank": 3})
    raw, values = _q8_0(3 + 4, 64, seed=0)
    entry = (Tensor(np.frombuffer(raw, dtype=np.uint8).copy(), device="CPU"), (7, 64), Q8_0)
    out = tl_fused.split(kv, {"blk.5.hc_ffn_down_inject.weight": entry})
    down, inject = out["blk.5.hc_ffn_down.weight"], out["blk.5.hc_ffn_inject.weight"]
    assert down[1:] == ((3, 64), Q8_0) and _bytes(down) == raw[: 3 * 2 * BLOCK]  # the file's bytes, no copy made
    assert inject[1:] == ((4, 64), tl_fused.F32)
    assert np.array_equal(np.frombuffer(_bytes(inject), dtype=np.float32).reshape(4, 64), values[3:])


def test_rows_that_do_not_add_up_are_refused() -> None:
    entry = _f32_entry(np.zeros((65, 8)))
    with pytest.raises(ValueError, match="65 rows, not the 32 \\+ 32"):
        tl_fused.split(_kv(), {"blk.0.ssm_beta_alpha.weight": entry})


def _q8_0_reference(w: np.ndarray) -> bytes:
    """ggml's quantize_row_q8_0_ref."""
    out = bytearray()
    for block in w.astype(np.float32).reshape(-1, 32):
        d = np.float32(np.abs(block).max()) / np.float32(127)
        inv = np.float32(1) / d if d else np.float32(0)
        x = block * inv
        q = (np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))).astype(np.int8)  # roundf: halves away from zero
        out += np.float16(d).tobytes() + q.tobytes()
    return bytes(out)


def _bf16_entry(values: np.ndarray) -> tl_fused.Entry:
    """BF16 bytes of float32 `values` (cut to bfloat16), and the values they hold."""
    words = (np.ascontiguousarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return Tensor(words.view(np.uint8).reshape(-1), device="CPU"), tuple(values.shape), tl_fused.BF16


def test_q8_0_encoding_matches_ggml() -> None:
    rng = np.random.default_rng(2)
    w = (rng.standard_normal((6, 64)) * rng.uniform(0.01, 3, (6, 1))).astype(np.float32)
    w[1, :32] = 0  # an all-zero block
    w[2, :32] = 0
    w[2, :5] = [127, 2.5, -2.5, 0.5, -0.5]  # d = 1: exact halves, which round away from zero (3, -3, 1, -1)
    raw = tl_fused.quantize_q8_0(Tensor(w)).numpy()
    assert raw.dtype == np.uint8 and raw.size == 6 * 64 // 32 * BLOCK
    assert raw.tobytes() == _q8_0_reference(w)
    assert list(raw[4 * BLOCK + 2 : 4 * BLOCK + 7].view(np.int8)) == [127, 3, -3, 1, -1]


def test_mtp_experts_become_q8_0_and_the_main_blocks_stay() -> None:
    rng = np.random.default_rng(3)
    values = rng.standard_normal((4, 8, 64)).astype(np.float32)
    kv = _kv(**{"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1})
    entries = {
        "blk.3.ffn_up_exps.weight": _bf16_entry(values),
        "blk.40.ffn_up_exps.weight": _bf16_entry(values),
        "blk.40.ffn_gate_shexp.weight": _bf16_entry(values[0]),
    }
    before = dict(entries)
    out = tl_fused.mtp_experts_as_q8_0(kv, dict(entries))
    assert out["blk.3.ffn_up_exps.weight"] is before["blk.3.ffn_up_exps.weight"]
    assert out["blk.40.ffn_gate_shexp.weight"] is before["blk.40.ffn_gate_shexp.weight"]
    experts = out["blk.40.ffn_up_exps.weight"]
    held = (np.ascontiguousarray(values).view(np.uint32) & 0xFFFF0000).view(np.float32)  # what BF16 keeps
    assert experts[1:] == ((4, 8, 64), Q8_0) and _bytes(experts) == _q8_0_reference(held)
    assert tl_fused.mtp_experts_as_q8_0(_kv(), dict(entries)) == entries  # no MTP block: nothing changes


def test_loading_splits_inside_and_restores_tinygrad_after() -> None:
    parse = tl_fused.llm_model.gguf_parse
    with tl_fused.loading():
        assert tl_fused.llm_model.gguf_parse is not parse
    assert tl_fused.llm_model.gguf_parse is parse


def _qwen4() -> Path:
    path = _find(QWEN4)
    if path is None:
        pytest.skip(f"{QWEN4} not found")
    return path


def test_qwen4_file_splits_into_flash_next_tensors() -> None:
    from tinygrad.llm.gguf import gguf_parse

    kv, entries = gguf_parse(str(_qwen4()))
    out = tl_fused.split(kv, entries)
    assert not [n for n in out if tl_fused._NAME.match(n)]
    assert len(out) == len(entries) + 2 * 30 + 2 * 41  # qkv/gate and beta/alpha of 30 DeltaNet blocks, 2 mixers x 41
    assert out["blk.0.attn_qkv.weight"][1:] == ((8192, 2048), Q8_0)
    assert out["blk.0.attn_gate.weight"][1:] == ((4096, 2048), Q8_0)
    assert out["blk.0.ssm_beta.weight"][1:] == out["blk.0.ssm_alpha.weight"][1:] == ((32, 2048), Q8_0)
    assert out["blk.3.hc_attn_down.weight"][1:] == ((256, 8192), Q8_0)
    assert out["blk.40.hc_ffn_down.weight"][1:] == ((256, 8192), 13)  # the MTP block's mixers: Q5_K
    assert out["blk.40.hc_ffn_inject.weight"][1:] == ((4, 8192), tl_fused.F32)
    # inject: the last 4 rows of the fused tensor, decoded
    data, (rows, width), _ = entries["blk.3.hc_attn_down_inject.weight"]
    row = width // 32 * BLOCK
    tail = bytes(data[256 * row : rows * row].to("CPU").numpy().tobytes())
    blocks = np.frombuffer(tail, dtype=np.uint8).reshape(-1, BLOCK)
    scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    expect = (scales * blocks[:, 2:].copy().view(np.int8).astype(np.float32)).reshape(4, width)
    got = np.frombuffer(_bytes(out["blk.3.hc_attn_inject.weight"]), dtype=np.float32).reshape(4, width)
    assert np.array_equal(got, expect)


def test_serve_hands_qwen4_files_to_qwen4s_own_code(tmp_path: Path) -> None:
    """`tinyllm.qwen4.handles`: `qwen4exp` at 2,048 wide; Qwen3.8-Flash-Next (2,560) and the rest are not."""
    from ggufgen import write_gguf

    from tinyllm import qwen4

    def handles(name: str, kv: dict[str, Any]) -> bool:
        return qwen4.handles(write_gguf(tmp_path / name, kv, []))

    assert handles("qwen4.gguf", _kv())
    assert not handles("flash-next.gguf", _kv(**{"qwen4exp.embedding_length": 2560}))
    assert not handles("no-width.gguf", {"general.architecture": "qwen4exp"})
    assert not handles("qwen35.gguf", {"general.architecture": "qwen35", "qwen35.embedding_length": 2048})
    assert not handles("shard.gguf", {"split.no": 1})


@pytest.mark.parametrize("name", [QWEN4, FLASH_NEXT])
def test_serve_hands_the_local_files_to_their_own_code(name: str) -> None:
    from tinyllm import qwen4

    path = _find(name)
    if path is None:
        pytest.skip(f"{name} not found")
    assert qwen4.handles(path) == (name == QWEN4)


def test_serve_settings_of_qwen4() -> None:
    import tinyllm.qwen4.serve
    from tinyllm.qwen4.tg import session

    serve = tinyllm.qwen4.serve

    assert serve.DRAFTS == 2  # the block's drafts past the second are rarely right (docs/05, Q4)
    assert serve.COPY > 0 and serve.EXTEND > 0 and serve.CHUNK == 2048 and serve.BEAM == 2
    assert session.DRAFT_HEAD == "q4:98304"


def test_tinyllm_serve_hands_a_qwen4_file_to_qwen4s_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`tinyllm.server.serve.main` -> `tinyllm.qwen4.run` -> `tinyllm.qwen4.serve.main`, with the same arguments."""
    import argparse

    from ggufgen import write_gguf

    import tinyllm.qwen4.serve
    from tinyllm.server import serve

    seen: list[tuple[Any, Path]] = []

    def main(args: Any, path: Path) -> int:
        seen.append((args, path))
        return 7

    monkeypatch.setattr(tinyllm.qwen4.serve, "main", main)
    path = write_gguf(tmp_path / "qwen4.gguf", _kv(), [])
    args = argparse.Namespace(model=str(path))
    assert serve.main(args) == 7 and seen == [(args, path)]
