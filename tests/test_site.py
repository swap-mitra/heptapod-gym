"""The landing page (site/index.html) repeats facts from the README; these tests keep them equal."""

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
REPO = "https://github.com/swap-mitra/heptapod-gym"
VOID = {"meta", "link", "img", "source", "br", "input"}
# The Pages workflow copies these next to the page.
FROM_ASSETS = {"demo.gif", "poster.png"}


class Page(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__()
        self.loads: list[str] = []  # what the browser fetches by itself
        self.rows: list[list[str]] = []
        self.text = {"run": "", "ask": ""}
        self._open: list[str | None] = []
        self._cell = False
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "link" and attr["rel"] != "canonical":
            self.loads.append(attr["href"])
        self.loads += [attr[name] for name in ("src", "srcset", "poster") if name in attr]
        if tag == "tr":
            self.rows.append([])
        if tag in ("td", "th"):
            self._cell = True
            self.rows[-1].append("")
        if tag not in VOID:
            self._open.append(attr.get("id"))

    def handle_endtag(self, tag):
        self._open.pop()
        if tag in ("td", "th"):
            self._cell = False

    def handle_data(self, data):
        if self._cell:
            self.rows[-1][-1] += data
        for name in self.text:
            if name in self._open:
                self.text[name] += data


@pytest.fixture(scope="module")
def html() -> str:
    return (ROOT / "site" / "index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def page(html) -> Page:
    return Page(html)


def readme_table(heading: str) -> list[list[str]]:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split(f"## {heading}\n")[1].split("\n## ")[0]
    table = [[cell.strip() for cell in re.sub(r"[*`]", "", line).strip("|").split("|")] for line in section.splitlines() if line.startswith("|")]
    assert len(table) > 2
    return [table[0], *table[2:]]


def test_results_equal_the_readme(page):
    assert page.rows == readme_table("Training results") + readme_table("Baselines")


def test_start_box(page):
    commands = page.text["run"].strip().splitlines()
    assert 1 <= len(commands) <= 3
    assert commands[0].startswith("docker run ") and commands[0].endswith(" ghcr.io/swap-mitra/heptapod-gym")
    assert REPO in page.text["ask"]
    assert len(page.text["ask"].split()) <= 60


def test_loads_only_its_own_files(page, html):
    loads = page.loads + re.findall(r"url\([\"']?([^\"')]+)", html)
    assert "demo.gif" in loads
    for path in loads:
        assert not re.match(r"(?:[a-z]+:)?//", path), f"{path} is on another site"
        assert (ROOT / ("assets" if path in FROM_ASSETS else "site") / path).is_file(), f"{path} is missing"
    assert not re.search(r"@import|fetch\(|sendBeacon|XMLHttpRequest", html)
