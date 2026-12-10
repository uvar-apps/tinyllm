"""The website in site/ (published by .github/workflows/pages.yml): every local link, picture and anchor resolves,
and every public page carries the tags search engines read and is in the sitemap. Runs locally, like every other
check: nothing is validated on GitHub."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
BASE = "https://uvar-apps.github.io/ugollm/"
PAGES = sorted(SITE.glob("*.html"))
PUBLIC = [p for p in PAGES if p.name != "404.html"]


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.refs: list[str] = []
        self.ids: set[str] = set()
        self.meta: dict[str, str] = {}
        self.links: dict[str, str] = {}
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if "id" in a:
            self.ids.add(a["id"])
        for key in ("href", "src"):
            if key in a:
                self.refs.append(a[key])
        if tag == "meta":
            name = a.get("name") or a.get("property")
            if name:
                self.meta[name] = a.get("content", "")
        if tag == "link" and "rel" in a:
            self.links[a["rel"]] = a.get("href", "")
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data


def parse(path: Path) -> Page:
    page = Page()
    page.feed(path.read_text())
    return page


def local_target(page: Path, ref: str) -> tuple[Path, str] | None:
    """The file and anchor a reference points to inside site/, or None for an outside address."""
    if re.match(r"^(https?:|mailto:|data:)", ref):
        return None
    path, _, anchor = ref.partition("#")
    path = path.partition("?")[0]
    if path.startswith("/ugollm/"):
        target = SITE / path.removeprefix("/ugollm/")
    elif path.startswith("/"):
        pytest.fail(f"{page.name}: {ref} leaves the site's /ugollm/ path")
    elif path == "":
        target = page
    else:
        target = page.parent / path
    if target.is_dir() or path.endswith("/") or path == "./":
        target = target / "index.html"
    return target.resolve(), anchor


def test_the_site_has_its_pages() -> None:
    assert {p.name for p in PAGES} >= {"index.html", "guide.html", "performance.html", "404.html"}
    assert (SITE / ".nojekyll").exists()


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_local_reference_resolves(page: Path) -> None:
    for ref in parse(page).refs:
        resolved = local_target(page, ref)
        if resolved is None:
            continue
        target, anchor = resolved
        assert target.is_file(), f"{page.name}: {ref} -> missing {target}"
        assert SITE.resolve() in target.parents, f"{page.name}: {ref} leaves site/"
        if anchor:
            assert anchor in parse(target).ids, f"{page.name}: {ref} -> no id {anchor!r} in {target.name}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_relative_links_only_outside_the_404_page(page: Path) -> None:
    # GitHub serves 404.html at any depth, so its links are absolute; every other page links relatively.
    absolute = [r for r in parse(page).refs if r.startswith("/")]
    if page.name == "404.html":
        assert absolute
    else:
        assert absolute == [], f"{page.name}: {absolute}"


@pytest.mark.parametrize("page", PUBLIC, ids=lambda p: p.name)
def test_public_pages_carry_search_tags(page: Path) -> None:
    p = parse(page)
    url = BASE if page.name == "index.html" else BASE + page.name
    assert p.title.strip()
    assert len(p.meta.get("description", "")) >= 50
    assert p.links.get("canonical") == url
    assert p.meta.get("og:url") == url
    assert p.meta.get("og:image") == BASE + "img/og.png"
    assert "robots" not in p.meta


def test_the_404_page_is_not_indexed() -> None:
    assert parse(SITE / "404.html").meta.get("robots") == "noindex"


def test_the_sitemap_lists_every_public_page() -> None:
    listed = set(re.findall(r"<loc>([^<]+)</loc>", (SITE / "sitemap.xml").read_text()))
    assert listed == {BASE if p.name == "index.html" else BASE + p.name for p in PUBLIC}


def test_the_social_card_exists() -> None:
    card = (SITE / "img" / "og.png").read_bytes()
    assert card[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = int.from_bytes(card[16:20], "big"), int.from_bytes(card[20:24], "big")
    assert (width, height) == (1200, 630)
