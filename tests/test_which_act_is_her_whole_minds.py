"""Which act she takes is her whole mind's, and what came of it tells each faculty of hers what it is worth.

Until 2 December 2026 the act her model named was the act she took wherever her look ahead had no view of it, and her
model planned the acts after it. Now the act is asked of her whole mind (core/agency/which_act_she_takes.py): each
faculty that can say something of the acts answers, each counts by how often it has been borne out on choices of acts,
and her model is heard, scored and decides nothing.
"""
from __future__ import annotations

import asyncio
import random

import pytest

from core.agency import which_act_she_takes as which
from core.agency.deliberate_action import ActionOption, Attempt, Expectation, Verdict, confirm, deliberate
from core.cognition import a_decision_asked_of_her_mind as mind
from core.runtime.what_she_learned import recall

pytestmark = pytest.mark.unit


class _Graph:
    """A record of consequences holding only what a test gives it."""

    def __init__(self, rows: dict | None = None) -> None:
        self.rows = dict(rows or {})

    def query_consequences(self, action, params=None):
        return list(self.rows.get(action, []))

    def record_outcome(self, *_how, **_said):
        return None


def _options(*names: str) -> list[ActionOption]:
    return [ActionOption(name=name, detail=f"press {name}", expectation=Expectation(changed=True)) for name in names]


def _voice(name: str):
    async def says(_objective, _evidence):
        return f"I will press {name}."

    return says


def _taken(options, *, think=None, **how) -> str | None:
    settled = asyncio.run(deliberate("raise the number", "a board", options, think=think, lived=False,
                                     announce=False, **how))
    return settled.chosen.name if settled.chosen is not None else None


def test_whatever_her_voice_names_she_takes_what_she_would_without_it():
    pick = random.Random(2)
    for _ in range(24):
        names = tuple(f"act{n}" for n in range(pick.randint(2, 5)))
        options = _options(*names)
        foresight = {name: (round(pick.uniform(-1, 1), 2), "") for name in names if pick.random() < 0.5}
        history = [Attempt(option=pick.choice(names), expected="", verdict=Verdict(held=pick.random() < 0.5,
                                                                                    observed_change=True))
                   for _ in range(pick.randint(0, 3))]
        rows = {name: [{"outcome": "it moved", "success": pick.random() < 0.5, "context": ""}
                       for _ in range(pick.randint(0, 3))] for name in names}
        how = {"foresight": foresight, "history": history, "graph": _Graph(rows)}
        without = _taken(options, **how)
        assert without is not None
        assert {_taken(options, think=_voice(name), **how) for name in names} == {without}


def test_where_her_look_ahead_sees_one_act_lead_somewhere_she_takes_it():
    assert _taken(_options("up", "down", "left"), think=_voice("left"), foresight={"down": (0.4, "it keeps order")},
                  graph=_Graph()) == "down"


def test_an_act_that_just_failed_is_not_taken_again_over_one_that_did_not():
    failed = [Attempt(option="up", expected="", verdict=Verdict(held=False, observed_change=False))]
    assert _taken(_options("up", "down"), history=failed, graph=_Graph()) == "down"


def test_a_faculty_borne_out_more_counts_more(monkeypatch):
    """Observed reliability weighs a predicted improvement against staying put in a stable world."""
    options = [*_options("a"), ActionOption(name="b", waits_s=2.0, expectation=Expectation(changed=False))]
    for right, wrong in ((which.WHERE_EACH_LEADS, which.WHAT_WAITING_COSTS),
                         (which.WHAT_WAITING_COSTS, which.WHERE_EACH_LEADS)):
        record = {which.WHICH_ACT: {"faculties": {right: [45, 50], wrong: [20, 50]}}}
        monkeypatch.setattr(mind, "_kept", lambda record=record: record)
        expected = "a" if right == which.WHERE_EACH_LEADS else "b"
        assert _taken(options, foresight={"a": (0.9, "")}, graph=_Graph()) == expected


def test_what_came_of_an_act_scores_each_faculty_that_had_a_view():
    options = _options("up", "down")
    settled = asyncio.run(deliberate("raise the number", "a board", options, think=_voice("up"), lived=False,
                                     announce=False, foresight={"up": (0.9, ""), "down": (0.1, "")}, graph=_Graph()))
    assert settled.chosen.name == "up" and settled.heard is not None
    confirm(settled, "a board with 2", "a board with 4", graph=_Graph())
    faculties = recall(mind.KEPT)[which.WHICH_ACT]["faculties"]
    # The outcome credits the native faculty that evaluated the effect.
    assert faculties[which.WHERE_EACH_LEADS] == [1, 1]
    assert set(faculties) == {which.WHERE_EACH_LEADS}
    # Told again, nothing is counted twice.
    confirm(settled, "a board with 2", "a board with 4", graph=_Graph())
    assert recall(mind.KEPT)[which.WHICH_ACT]["faculties"][which.WHERE_EACH_LEADS] == [1, 1]


def test_the_voice_receives_the_settled_act_and_cannot_change_its_verification():
    from core.agency.deliberate_action import CHOOSING_FROM

    observable = Expectation(contains=("confirmed",))
    options = [ActionOption(name="up", expectation=observable), *_options("down")]
    seen = []

    async def words(objective, evidence):
        seen.append((CHOOSING_FROM.get(), objective, evidence))
        return "I choose up because the screen will say denied."

    settled = asyncio.run(deliberate(
        "raise the number", "a board", options, think=words, lived=False,
        announce=False, foresight={"up": (1.0, ""), "down": (0.0, "")}, graph=_Graph(),
    ))
    assert settled.chosen is options[0] and settled.expected is observable
    assert seen[0][0] == ("up",)
    assert "Decided action: up" in seen[0][2]
    assert confirm(settled, "pending", "confirmed", graph=_Graph()).verdict.held


def test_a_way_of_waiting_is_taken_only_where_the_world_waits_too():
    slow = ActionOption(name="slow down", detail="let my voice catch up", waits_s=4.0,
                        expectation=Expectation(changed=False))
    options = [*_options("up"), slow]
    assert _taken(options, foresight={"up": (0.5, "")}, graph=_Graph()) == "slow down"
    assert _taken(options, foresight={"up": (0.5, "")}, graph=_Graph(), world_moves_per_s=1.0) == "up"


def test_an_act_that_needs_words_is_not_taken_on_her_mind_alone():
    """Words were what let her take an act that throws away live work, and words decide nothing now."""
    over = ActionOption(name="start over", detail="raise the number from the start", needs_words=True)
    assert _taken([*_options("up"), over], think=_voice("start over"), graph=_Graph()) == "up"
    assert _taken([over], think=_voice("start over"), graph=_Graph()) is None


@pytest.mark.parametrize("rejected", [("blocked",), ("first", "blocked", "third")])
def test_an_excluded_action_stays_out_of_the_fallback_and_follow_ons(monkeypatch, rejected):
    monkeypatch.setattr(mind, "_ANSWERERS", mind._ANSWERERS.copy())
    monkeypatch.setattr(mind, "_RESTS_ON", mind._RESTS_ON.copy())
    monkeypatch.setattr(mind, "_READS_WORDS", mind._READS_WORDS.copy())

    @mind.answers("observed control state", kinds=(which.WHICH_ACT,))
    async def excludes(_asked):
        return mind.Answer("observed control state", rules_out=frozenset(rejected))

    options = _options("first", "blocked", "third")
    history = [Attempt(option="earlier", expected="", verdict=Verdict(held=True, observed_change=True))]
    settled = asyncio.run(deliberate(
        "raise the number", "a board", options, think=None, lived=False,
        announce=False, history=history, graph=_Graph(),
    ))
    if len(rejected) == len(options):
        assert settled.chosen is None and settled.reason == "every option was ruled out"
        assert not settled.then
    else:
        assert settled.heard.chosen is None
        assert settled.chosen.name == "first"
        assert [option.name for option in settled.then] == ["third"]
