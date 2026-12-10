"""The version is written in pyproject.toml, src/ugollm/__init__.py (`ugollm --version`) and uv.lock, and shown by the
README's install line and the website: all must agree, and match the release tag (`phase-2.1` is version 2.1)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import ugollm

ROOT = Path(__file__).resolve().parents[1]


def test_the_version_is_the_same_everywhere() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["version"] == ugollm.__version__
    locked = [p for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"] if p["name"] == "ugollm"]
    assert [p["version"] for p in locked] == [ugollm.__version__]


def test_the_readme_and_the_website_show_the_version() -> None:
    version = ugollm.__version__
    number = r"([0-9]+(?:\.[0-9]+)*)"
    tags = re.findall(r"@phase-" + number, (ROOT / "README.md").read_text())
    assert tags and set(tags) == {version}
    for page in [*sorted((ROOT / "site").glob("*.html")), ROOT / "tools" / "site" / "og-card.html"]:
        text = page.read_text()
        assert set(re.findall(r"phase-" + number, text)) <= {version}, page.name
        revs = re.findall(r"Rev (?:<b>)?" + number, text)
        assert revs and set(revs) == {version}, page.name
        assert set(re.findall(r"ugollm " + number, text)) <= {version}, page.name
    assert f'"softwareVersion": "{version}"' in (ROOT / "site" / "index.html").read_text()
