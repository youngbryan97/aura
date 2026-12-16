"""Language reading can describe a choice without changing its control."""
from __future__ import annotations

import asyncio

import pytest

from core.self import how_her_words_stand as reading
from core.self.where_i_stand import Lean
from core.skills.sovereign_browser import SovereignBrowserSkill as S
from core.skills.sovereign_browser_one_question import words_for_measured_answer

pytestmark = pytest.mark.unit


def _row(left: str = "gets work done right away", right: str = "procrastinates"):
    asks = f"{left} " + " ".join(f"[{n}]" for n in range(1, 6)) + f" {right}"
    return [
        {"group": "Q21", "role": "radio", "name": "Q21", "value": str(n), "asks": asks,
         "selector": f"#Q21V{n}"}
        for n in range(1, 6)
    ]


def _item(options, index: int = 4, facing: float = 0.0, toward: float = 1.0):
    return {
        "group": "Q21",
        "options": options,
        "index": index,
        "count": len(options),
        "lean": Lean(toward=toward, first=0.0, second=0.0, measured=True, facing=facing),
        "first": "gets work done right away",
        "second": "procrastinates",
    }


def test_without_a_reader_nothing_is_read(monkeypatch):
    monkeypatch.setattr(reading, "_reader", lambda: None)
    assert not reading.can_read_her_words()
    assert reading.where_her_words_put_her("I do it at once.", "now", "later") is None


def test_a_sentence_that_denies_one_side_is_placed_on_the_other(monkeypatch):
    # Entailment less contradiction: the first side borne out, the second denied.
    monkeypatch.setattr(reading, "_how_far_it_bears_out", lambda words, hyps: [0.9, -0.85])
    toward = reading.where_her_words_put_her("I don't procrastinate.", "gets work done", "procrastinates")
    assert toward == pytest.approx(-0.875)


def test_narration_names_the_measured_choice():
    words, parts = words_for_measured_answer(S, _item(_row(), index=4))
    assert "5 of 5" in words
    assert "5 of 5" in parts["chose"]


def test_narration_cannot_retarget_the_measured_control(monkeypatch):
    clicked: list[str] = []
    skill = S()

    async def _interact(_browser, _url, actions, **_k):
        clicked.extend(action.selector for action in actions)
        return {"ok": True, "action_report": [{"ok": True}]}

    async def _held(*_a, **_k):
        return None

    async def _said():
        return "words", {"said": "words"}, "#Q21V1"

    monkeypatch.setattr(skill, "_handle_interact", _interact)
    monkeypatch.setattr(skill, "_say_out_loud", lambda *_a, **_k: None)
    monkeypatch.setattr(skill, "_hold_for_reading", _held)
    from core.skills.sovereign_browser import BrowserAction

    asyncio.run(skill._make_each_move(None, [(BrowserAction(type="click", selector="#Q21V5"), _said)]))
    assert clicked == ["#Q21V5"]


def test_she_is_not_told_the_record_s_place_when_her_words_decide(monkeypatch):
    seen: dict[str, str] = {}
    monkeypatch.setattr(reading, "can_read_her_words", lambda: True)

    async def _asked(self_, prompt, mind, **_k):
        seen["prompt"] = prompt
        return '{"each": {"Q21": "I take it at once."}}', S._HER_OWN_LANE

    monkeypatch.setattr(S, "_asked_of_her", _asked)
    item = _item(_row(), index=4)
    asyncio.run(S()._her_thinking_about("take it", [item], "mind", about=item))
    assert "5 of 5" not in seen["prompt"]
    assert "procrastinates" in seen["prompt"]


def test_a_statement_is_held_against_its_own_denial(monkeypatch):
    asked: list[list[str]] = []

    def _borne(words, hyps):
        asked.append(list(hyps))
        return [0.0, -0.9]  # neither entailed nor denied, but the denial is contradicted

    monkeypatch.setattr(reading, "_how_far_it_bears_out", _borne)
    assert reading.whether_her_words_bear_it_out("I take the extra load.", "I carry extra work.") == pytest.approx(0.45)
    assert asked == [["I carry extra work.", "It is not true that I carry extra work."]]
    reading.whether_her_words_bear_it_out("x", "When playing, I care.")
    assert asked[-1][1] == "It is not true that when playing, I care."
