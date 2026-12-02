"""A guide keeps as a thing, or as a name for who she is or what she acts on, only what names something in the place:
not a time, an amount, a manner or a page (core/cognition/what_a_sentence_asks.py things_there).

Her 90 kept guides held "same time", "the way", "a try", "minutes" and a wiki's name as things to get or keep clear of,
and "good job", "keep it low" and "in air" as who she is (2 December 2026). A place to go is no thing to act on, and is
not weighed so.
"""
from __future__ import annotations

import pytest

from core.cognition.a_guide_to_a_place import Guide

pytestmark = pytest.mark.unit

SAID = ["Catch the falling pianos.", "Avoid the snow monster.", "Collect extra turns.", "Grab the high score.",
        "Use the arrow keys to move the penguin."]


def _read(said: list[str]) -> Guide:
    guide = Guide(place="A place")
    guide._goals_and_things_from(said)
    guide._names_from(said)
    return guide


@pytest.mark.model
def test_what_names_no_thing_in_the_place_is_not_kept_as_one():
    from core.cognition.evidence_relevance import prewarm_evidence_relevance

    try:
        prewarm_evidence_relevance()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    guide = _read(SAID)
    assert guide.things == {"falling pianos": "meet", "snow monster": "avoid"}
    assert "extra turns" not in guide.names.get("get", []) and guide.names.get("me") == ["penguin"]


def test_without_her_encoder_held_what_the_words_name_is_kept_as_before(monkeypatch):
    monkeypatch.setattr("core.cognition.evidence_relevance.semantic_routing_ready", lambda: False)
    guide = _read(SAID)
    assert guide.things["extra turns"] == "meet" and guide.things["high score"] == "meet"


def test_a_place_to_go_is_not_weighed_as_a_thing_to_act_on(monkeypatch):
    monkeypatch.setattr("core.cognition.what_a_sentence_asks.things_there", lambda phrases: [False] * len(phrases))
    guide = _read(["Get your ball into the hole in as few shots as you can."])
    assert "hole" in guide.names.get("goal", []) and not guide.things
