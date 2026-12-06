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


def test_a_drafter_and_dynamic_yarn_are_refused() -> None:
    import tinyllm.tg  # noqa: F401
    from tinyllm.sessions import flash

    assert flash.unsupported(_session()) == []
    assert any("DFlash2" in p for p in flash.unsupported(_session(dflash=object())))
    assert any("YaRN" in p for p in flash.unsupported(_session(rotation=object())))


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


def test_flash_next_sessions_refuse_a_drafter_and_dynamic_yarn_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "--draft-model" in _dispatch(monkeypatch, "qwen4exp", False, draft_model="drafter.gguf")
    assert "--yarn dynamic" in _dispatch(monkeypatch, "qwen4exp", False, yarn="dynamic")
