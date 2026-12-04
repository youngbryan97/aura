"""An open question holds every answer its sources told at once, weighed by the sources that told it, until a checked
answer rules the rest out, and what ruled each out is kept (core/epistemics/inquiry_engine.py, F25).

Bryan, 3 December 2026: "assume all of those meanings are true at the same time and only bias their direction based
on reality". F25: what one source says is set against others that do not come from it; the picture shows what was
ruled out and why.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict

import pytest

from core.epistemics.checked_answer import AnswerEvidence, Reading
from core.epistemics.inquiry_engine import (
    THE_ANSWER,
    InquiryEngine,
    OpenQuestion,
    _held,
    possible_answers,
    settled_by_check,
    told_answer,
)

pytestmark = pytest.mark.unit


def _asked() -> OpenQuestion:
    now = time.time()
    return OpenQuestion("q1", "Where is the tallest tower?", "general", 0.5, now, now)


def test_every_answer_told_is_held_at_once_and_weighed_by_how_many_sources_told_it() -> None:
    q = _asked()
    told_answer(q, "Dubai", "the web (a.example)", 0.6)
    told_answer(q, "Shanghai", "her library (doc 7)", 0.6)
    told_answer(q, "Dubai", "the web (b.example)", 0.6)
    standing = dict(possible_answers(q))
    assert set(standing) == {"Dubai", "Shanghai"} and standing["Dubai"] > standing["Shanghai"]
    assert "Possible answers: Dubai" in q.to_context_snippet()
    held = _held(q)
    assert [came for _n, _v, came in held.proposed] == ["the web (a.example)", "her library (doc 7)"]


def test_a_checked_answer_rules_the_rest_out_and_says_why() -> None:
    q = _asked()
    told_answer(q, "Dubai", "the web (a.example)", 0.6)
    told_answer(q, "Shanghai", "her library (doc 7)", 0.6)
    evidence = AnswerEvidence(q.question, "Dubai", (Reading("https://a.example/tower", "d1", "828 m"),))
    settled_by_check(q, evidence)
    assert possible_answers(q) == [("Dubai", 1.0)]
    assert _held(q).why_not(THE_ANSWER, "Shanghai") == ["checked against https://a.example/tower"]


def test_what_is_held_is_kept_with_the_question_and_read_back(tmp_path) -> None:
    q = _asked()
    told_answer(q, "Dubai", "the web (a.example)", 0.6)
    told_answer(q, "Shanghai", "her library (doc 7)", 0.6)
    engine = InquiryEngine.__new__(InquiryEngine)
    back = engine._restore_question(json.loads(json.dumps(asdict(q))))
    assert possible_answers(back) == possible_answers(q)
    # A record that does not read is no answers proposed, not a broken question.
    broken = engine._restore_question({**json.loads(json.dumps(asdict(q))), "possible": {"blocks": "nonsense"}})
    assert possible_answers(broken) == []
