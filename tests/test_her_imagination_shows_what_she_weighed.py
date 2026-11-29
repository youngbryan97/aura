"""The ways she could go, in her Imagine panel, are her own choices' ways, weighed by what she has learned of acts.

28 November 2026 the panel's "Ways she could have gone" were names fixed in the imagination engine's code (memory_bridge,
direct_answer, ...), pulled near-evenly (entropy 0.99, stability margin 0.01), and its counterfactual probes and novel
thoughts were sentence templates with one word put in. Aura, that day: "I don't think I have a good internal signal for
'this is the right next move' versus 'this is merely a reasonable one.'"
"""
from __future__ import annotations

from pathlib import Path

import pytest

from core.agency import what_she_does_next
from core.agency.what_she_does_next import CameOf, Option, WhatSheDoesNext
from interface.routes.system import _what_she_weighed

STATIC = Path(__file__).resolve().parents[1] / "interface" / "static"


async def _nothing() -> CameOf:
    return CameOf()


@pytest.fixture
def chooser(tmp_path, monkeypatch):
    from core.rebuilding import her_build_writes

    held = WhatSheDoesNext(tmp_path / "c.json", seed=3)
    monkeypatch.setattr(what_she_does_next, "get_what_she_does_next", lambda: held)
    monkeypatch.setattr(her_build_writes, "governed", lambda *a, **k: None)
    return held


def _offered():
    return [Option(f"{kind}:0", kind, f"{kind} something", does=_nothing) for kind in ("find_out", "tell", "make")]


def test_before_she_has_chosen_there_is_nothing_to_show(chooser):
    assert _what_she_weighed() == {}


def test_the_ways_are_her_last_choices_with_how_often_each_was_the_best(chooser):
    for _ in range(30):
        picked = chooser.choose(_offered())
        if picked is not None:
            option, chosen = picked
            chooser.learn(chosen, CameOf(got=0.9 if option.kind == "find_out" else 0.2))
    weighed = _what_she_weighed()
    ways = weighed["ways"]
    assert ways[0]["chosen"] is True and not any(way["chosen"] for way in ways[1:])
    assert {way["what"] for way in ways} == {option.what for option in _offered()}
    assert abs(sum(way["likely_best"] for way in ways) - 1.0) < 0.01
    assert all(way["loses"] >= 0.0 and way["unsure"] >= 0.0 for way in ways)
    (first, *_rest) = weighed["what_if"]
    assert {"chose", "came_to", "expected", "instead", "instead_expected"} <= set(first)
    assert first["instead"] != first["chose"]


def test_the_panel_shows_her_ways_and_what_if_and_no_template_thoughts():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    script = (STATIC / "aura.js").read_text(encoding="utf-8")
    assert "WAYS SHE COULD GO" in page and "WHAT IF" in page
    assert "NOVEL THOUGHTS" not in page and "COUNTERFACTUAL PROBES" not in page
    assert "renderWays((payload && payload.she_weighed) || {})" in script
    assert "frame.novel_thoughts" not in script and "frame.counterfactuals" not in script
