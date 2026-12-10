"""The version is written in pyproject.toml, src/ugollm/__init__.py (`ugollm --version`) and uv.lock: all three must
agree, and match the release tag (`phase-2.1` is version 2.1)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import ugollm

ROOT = Path(__file__).resolve().parents[1]


def test_the_version_is_the_same_everywhere() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["version"] == ugollm.__version__
    locked = [p for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"] if p["name"] == "ugollm"]
    assert [p["version"] for p in locked] == [ugollm.__version__]
