"""Her inquiries settle nothing unless two counted sources are read, and which pages are read was left to the search.

MEASURED 20 December 2026: of 64 inquiries she had kept, none was answered. Of 288 results for 24 everyday topics, 51 were
Bing's own redirects and could not be opened, 14 were Wikipedia asking her to come back in ten seconds, and the pages read
were the first four, whatever they were.
"""
from __future__ import annotations

import asyncio
import types

import pytest

from core.epistemics.what_she_has_verified import best_to_read_first
from core.runtime import what_a_host_has_left
from core.search import pages_read_whole
from core.search.page_text import _html_to_text

WIKIPEDIA, SIMPLE = "https://en.wikipedia.org/wiki/Granite", "https://simple.wikipedia.org/wiki/Granite"
BRITANNICA, SHOP, STONES = "https://www.britannica.com/science/granite", "https://granite-worktops.example/", "https://stones.example/"


def test_pages_that_can_settle_it_come_first_one_of_each_publisher():
    assert best_to_read_first([SHOP, WIKIPEDIA, SIMPLE, STONES, BRITANNICA]) == [WIKIPEDIA, BRITANNICA, SIMPLE, SHOP, STONES]
    assert best_to_read_first([]) == []


class _Pipeline:
    """Reads every page but one, which asks to be let alone for a while the first time."""

    def __init__(self, url, wait):
        self.url, self.wait, self.asked = url, wait, []

    async def _fetch_pages(self, hits, *, deep):
        self.asked.append([hit.url for hit in hits])
        if len(self.asked) == 1:
            what_a_host_has_left.heard_from(self.url, 429, {"Retry-After": str(self.wait)})
            hits = [hit for hit in hits if hit.url != self.url]
        return [types.SimpleNamespace(url=hit.url) for hit in hits]


@pytest.fixture
def slept(monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(pages_read_whole.asyncio, "sleep", sleep)
    monkeypatch.setattr(what_a_host_has_left, "_HOSTS", {})
    return waits


def _read(pipeline, **patience):
    rows = [(url, "", "") for url in (WIKIPEDIA, BRITANNICA)]
    return [page.url for page in asyncio.run(pages_read_whole.pages_from_browser_results(rows, pipeline=pipeline, **patience))]


def test_a_host_that_says_when_to_come_back_is_asked_again_then(slept):
    pipeline = _Pipeline(WIKIPEDIA, 10)
    assert _read(pipeline, patience_s=45.0) == [WIKIPEDIA, BRITANNICA], "in the order they were found"
    assert pipeline.asked == [[WIKIPEDIA, BRITANNICA], [WIKIPEDIA]] and slept == [pytest.approx(10, abs=0.5)]


@pytest.mark.parametrize("wait, patience", [(10, {}), (600, {"patience_s": 45.0})])
def test_a_wait_longer_than_she_has_is_not_waited(slept, wait, patience):
    pipeline = _Pipeline(WIKIPEDIA, wait)
    assert _read(pipeline, **patience) == [BRITANNICA]
    assert len(pipeline.asked) == 1 and not slept


def test_the_sources_own_line_breaks_are_spaces_as_a_browser_shows_them():
    page = "<p>Beekeeping (or <i>apiculture</i>, from\nLatin: apis + culture\n) is the maintenance\nof bee colonies.</p><p>Next.</p>"
    assert _html_to_text(page) == "Beekeeping (or apiculture , from Latin: apis + culture ) is the maintenance of bee colonies.\nNext."
    assert _html_to_text("<p>Run:</p><pre>make it\nmake test</pre>") == "Run:\nmake it\nmake test"
    assert _html_to_text("<dl><dt>Type</dt><dd>Igneous rock</dd></dl><hr>Below") == "Type\nIgneous rock\nBelow"
    assert _html_to_text("first line\nsecond line") == "first line\nsecond line", "text that is no markup keeps its lines"
