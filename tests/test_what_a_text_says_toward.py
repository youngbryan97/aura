"""The statements of a text that bear on a goal are read by grammar and meaning (core/cognition/what_a_text_says_toward.py)."""
from __future__ import annotations

import pytest

from core.cognition import what_a_text_says_toward as reader


def _ready() -> None:
    from core.cognition.evidence_relevance import prewarm_evidence_relevance
    from core.language.english_grammar import prewarm_english_grammar

    try:
        prewarm_english_grammar()
        prewarm_evidence_relevance()
    except RuntimeError as exc:
        pytest.skip(f"her grammar or encoder is not available here: {exc}")


@pytest.mark.model
def test_only_clauses_that_state_something_are_kept_and_the_nearest_come_first():
    _ready()
    text = "\n".join([
        "Home | About | Sign in",
        "Learn more",
        "Do octopuses dream?",
        "The octopus has three hearts and blue blood.",
        "The shop delivers every order within five days.",
        "Two of an octopus's hearts pump blood through its gills.",
    ])
    found = reader.statements_toward("How many hearts does an octopus have?", text, at_most=8)
    assert found is not None
    assert set(found) == {
        "The octopus has three hearts and blue blood.",
        "The shop delivers every order within five days.",
        "Two of an octopus's hearts pump blood through its gills.",
    }
    assert found[-1] == "The shop delivers every order within five days."
    assert reader.statements_toward("How many hearts does an octopus have?", text, at_most=1) == [found[0]]


def test_nothing_is_read_without_a_goal_or_room():
    assert reader.statements_toward("", "The octopus has three hearts.", at_most=8) == []
    assert reader.statements_toward("hearts", "The octopus has three hearts.", at_most=0) == []


def test_without_her_grammar_the_text_is_not_read(monkeypatch):
    monkeypatch.setattr("core.language.english_grammar.parse", lambda text, *a, **k: None)
    assert reader.statements_toward("hearts", "The octopus has three hearts.", at_most=8) is None
