"""Qwen3.8-Flash-Next's sessions (`tinyllm.sessions.flash`): the session attributes the host code changes between
calls, all classified; the attributes a session object has in each mode; what the sessions refuse; and the dispatch
of `tinyllm serve --sessions N` to Flash-Next's module."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "tinyllm"


def _changed(path: Path, classes: set[str]) -> set[str]:
    """Attributes of `self` that methods of `classes` other than the constructors rebind or change in place (a copy
    of tests/test_sessions.py's, for Flash-Next's session class)."""
    tree = ast.parse(path.read_text())
    out: set[str] = set()
    mutators = {"append", "extend", "clear", "pop", "insert", "remove", "update", "add", "discard"}
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in classes):
        for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
            if fn.name in ("__init__", "_init_speculative"):
                continue
            for node in ast.walk(fn):
                targets: list[ast.expr] = []
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                    targets = [node.target]
                elif isinstance(node, ast.Delete):
                    targets = list(node.targets)
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in mutators:
                    targets = [node.func.value]
                for target in targets:
                    for t in ast.walk(target):
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                            out.add(t.attr)
    return out


def test_every_flash_session_attribute_changed_between_calls_is_classified() -> None:
    import tinyllm.tg  # noqa: F401  (chooses tinygrad's device before the session's modules import tinygrad)
    from tinyllm.sessions import flash

    changed = _changed(SRC / "tg" / "upstream.py", {"UpstreamSession"})
    # written before a call and read before the next; settings and objects whose attributes `places` covers
    scratch = {"_decode_in", "_io", "_logits_host", "_sampled_host", "_prefetcher", "_inputs", "_input_ids", "model"}
    assert changed - set(flash.HOST) - scratch == set()


def test_every_runner_attribute_is_shared_or_a_sessions() -> None:
    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions import flash

    changed = _changed(SRC / "runner" / "upstream.py", {"UpstreamRunner"})
    # the session object is shared, and what the runner changes on it is the session's (`HOST`); the warm-up's
    # times are set once, before the sessions are made
    assert changed - set(flash.RUNNER_OWN) == {"session", "warmup_seconds", "warmup_stages"}
    assert not set(flash.RUNNER_OWN) & set(flash.RUNNER_SHARED)


def _session(speculative: int = 4, copy: int = 15, dflash: Any = None, rotation: Any = None) -> SimpleNamespace:
    return SimpleNamespace(speculative=speculative, copy=copy, dflash=dflash, _rotation=rotation)


def test_host_names_follow_the_session_objects_mode() -> None:
    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions import flash

    assert flash.host_names(_session()) == flash.HOST
    assert "_text" not in flash.host_names(_session(copy=0))
    drafter = flash.host_names(_session(copy=0, dflash=object()))
    assert "_mtp_tokens" not in drafter and "_text" not in drafter and "last_drafted" in drafter
    plain = flash.host_names(_session(speculative=0, copy=0))
    assert plain == tuple(n for n in flash.HOST if n not in flash.SPECULATIVE)
    assert {"pos", "trace", "_history", "_slots"} <= set(plain)


def test_the_session_objects_one_factor_is_refused() -> None:
    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions import flash

    assert flash.unsupported(_session()) == []
    assert flash.unsupported(_session(dflash=object())) == []
    assert any("YaRN" in p for p in flash.unsupported(_session(rotation=object())))


def test_programs_that_never_run_in_a_mode_are_unused() -> None:
    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions import flash

    mtp = SimpleNamespace(_ple=object(), pads=True)
    drafter = SimpleNamespace(_ple=object(), pads=False)
    assert flash.unused(mtp, "cycle") and flash.unused(drafter, "cycle")
    assert not flash.unused(mtp, "state out of a call") and flash.unused(drafter, "state out of a call")
    assert not flash.unused(drafter, "verify")
    assert set(flash.UNUSED) == {"cycle", "state out of a call"}


def test_an_item_of_a_list_is_a_place() -> None:
    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions import flash

    cache = ["layer 0", "layer 1"]
    item = flash._Item(cache, 1)
    assert item.item == "layer 1"
    item.item = "session 2's layer 1"
    assert cache == ["layer 0", "session 2's layer 1"]
    with pytest.raises(AttributeError):
        item.other = 1


def test_dynamic_yarn_makes_the_rotation_a_sessions_own() -> None:
    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions import flash

    assert flash.host_names(_session(rotation=object()))[-1] == "_rotation"
    assert "_rotation" not in flash.host_names(_session())


def _yarn_block(positions: int, rope: int, native: int) -> Any:
    from tinygrad import Tensor

    from tinyllm.tg import yarn as tl_yarn

    table = tl_yarn.table(rope, positions, 10000.0, None, 1.0, native).contiguous().realize()
    import numpy as np

    values = np.random.default_rng(7).standard_normal((2, 1, 2, positions, rope + 4)).astype(np.float32)
    keys = Tensor(values).contiguous().realize()  # the rotary part first
    return SimpleNamespace(freqs_cis=table, cache_kv=keys)


def test_a_factor_change_rotates_the_backed_positions_only_and_tables_follow_bit_for_bit() -> None:
    import numpy as np

    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions.flash_yarn import SessionRotation
    from tinyllm.tg import yarn as tl_yarn

    positions, rope, native, backed = 64, 8, 16, 32
    block = _yarn_block(positions, rope, native)
    native_table = block.freqs_cis.numpy().copy()
    before = block.cache_kv.numpy().copy()
    scaling = tl_yarn.Scaling(native, "dynamic")
    model = tl_yarn.Rotation(scaling, positions, rope, 10000.0, lambda: [block])
    first = SessionRotation.first(model, lambda: [block])
    first.tables.contexts = SimpleNamespace(active=0, pool=SimpleNamespace(backed=lambda index: backed))
    first.ensure(40)  # 40 positions: factor 3 (of at most 4)
    assert first.factor == 3.0 and first.tables.factor == 3.0
    after = block.cache_kv.numpy()
    third = tl_yarn.table(rope, positions, 10000.0, None, 3.0, native).numpy()
    np.testing.assert_array_equal(block.freqs_cis.numpy(), third)
    # past the backed positions nothing is touched; before them only the rotary part of the keys, rotated again
    np.testing.assert_array_equal(after[:, :, :, backed:], before[:, :, :, backed:])
    np.testing.assert_array_equal(after[1], before[1])
    np.testing.assert_array_equal(after[0, :, :, :backed, rope:], before[0, :, :, :backed, rope:])
    from tinygrad import Tensor

    old, new = Tensor(native_table[:backed]), Tensor(third[:backed])
    expected = tl_yarn.rerotated(Tensor(before[0, :, :, :backed, :rope]), old, new).numpy()
    np.testing.assert_allclose(after[0, :, :, :backed, :rope], expected, rtol=1e-6, atol=1e-6)
    # another session starts at factor 1: the tables follow it, the model's own bit for bit, and back
    second = first.fresh()
    assert second.factor == 1.0 and second.tables is first.tables
    first.tables.follow(second.factor)
    np.testing.assert_array_equal(block.freqs_cis.numpy(), native_table)
    first.tables.follow(first.factor)
    np.testing.assert_array_equal(block.freqs_cis.numpy(), third)
    assert first.tables.writes == 2


def test_zeroing_writes_its_positions_only_from_rows_of_one_position() -> None:
    import numpy as np

    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions import flash

    rng = np.random.default_rng(3)
    from tinygrad import Tensor

    layouts = [((2, 1, 2, 64, 8), 3), ((2, 1, 2, 64, 8), 3), ((1, 1, 64, 8), 2)]
    values = [rng.standard_normal(shape).astype(np.float32) for shape, _ in layouts]
    tensors = [Tensor(v).contiguous().realize() for v in values]
    regions = [SimpleNamespace(tensor=t, axis=a, length=64) for t, (_, a) in zip(tensors, layouts, strict=True)]
    zeroing = flash.Zeroing(regions, 16)  # type: ignore[arg-type]
    # one row per shape, a position long, shared by the regions of that shape
    assert sorted(tuple(r.shape) for r in zeroing.rows) == [(1, 1, 1, 8), (2, 1, 2, 1, 8)]
    for at in (32, 0, 48):  # run, captured, replayed
        zeroing(at)
    for t, v, (_, axis) in zip(tensors, values, layouts, strict=True):
        want = v.copy()
        for at in (32, 0, 48):
            index: list[Any] = [slice(None)] * v.ndim
            index[axis] = slice(at, at + 16)
            want[tuple(index)] = 0
        np.testing.assert_array_equal(t.numpy(), want)
    with pytest.raises(ValueError):
        flash.Zeroing(regions, 24)


def _args(**changes: Any) -> argparse.Namespace:
    from tinyllm.server import serve

    parser = argparse.ArgumentParser()
    serve.add_parser(parser.add_subparsers())
    args = parser.parse_args(["serve", "model.gguf", "--sessions", "2"])
    for name, value in changes.items():
        setattr(args, name, value)
    return args


def _dispatch(monkeypatch: pytest.MonkeyPatch, arch: str, qwen4: bool, **changes: Any) -> str:
    """The message `tinyllm serve` ends with for a model of `arch` (Qwen4-35B-A3B's own when `qwen4`)."""
    from tinyllm import qwen4 as q4
    from tinyllm.server import serve
    from tinyllm.weights import resolve

    monkeypatch.setattr(resolve, "find_model", lambda name: Path(name))
    monkeypatch.setattr(serve, "architecture", lambda path: arch)
    monkeypatch.setattr(q4, "handles", lambda path: qwen4)
    with pytest.raises(SystemExit) as e:
        serve.main(_args(**changes))
    return str(e.value)


def test_sessions_are_refused_for_models_other_than_flash_next_and_qwen4(monkeypatch: pytest.MonkeyPatch) -> None:
    message = _dispatch(monkeypatch, "qwen35", False)
    assert "Qwen4-35B-A3B and Qwen3.8-Flash-Next only" in message
