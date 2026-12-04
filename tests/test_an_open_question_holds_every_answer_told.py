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
    calibrated,
    possible_answers,
    reliability_of,
    settled_by_check,
    told_answer,
)

pytestmark = pytest.mark.unit


def _asked() -> OpenQuestion:
    now = time.time()
    return OpenQuestion("q1", "Where is the tallest tower?", "general", 0.5, now, now)


def test_every_answer_told_is_held_at_once_and_weighed_by_how_many_sources_told_it() -> None:
    q = _asked()
    told_answer(q, "Dubai", "the web (a.example)", 0.6, where="web", address="a.example", digest="d1")
    told_answer(q, "Shanghai", "her library (doc 7)", 0.6, where="library", address="doc 7", digest="d2")
    told_answer(q, "Dubai", "the web (b.example)", 0.6, where="web", address="b.example", digest="d3")
    standing = dict(possible_answers(q))
    assert set(standing) == {"Dubai", "Shanghai"} and standing["Dubai"] > standing["Shanghai"]
    # Sources no check has scored give no chances, only the answers.
    assert "Possible answers: Dubai; Shanghai (sources not yet checked)" in q.to_context_snippet({})
    held = _held(q)
    assert [came for _n, _v, came in held.proposed] == ["the web (a.example)", "her library (doc 7)"]


def test_a_checked_answer_rules_the_rest_out_and_says_why() -> None:
    q = _asked()
    told_answer(q, "Dubai", "the web (a.example)", 0.6)
    told_answer(q, "Shanghai", "her library (doc 7)", 0.6)
    evidence = AnswerEvidence(q.question, "The checked height identifies Dubai.", (Reading("https://a.example/tower", "d1", "828 m"),), candidate="Dubai")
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


def test_a_telling_met_again_in_a_later_round_is_not_weighed_twice() -> None:
    """Advice of 3 December 2026: deduplicate across successive inquiry cycles before the weights mean anything."""
    q = _asked()
    assert told_answer(q, "Dubai", "the web (a.example)", 0.6, where="web", address="a.example", digest="d1")
    once = possible_answers(q)
    told_answer(q, "Shanghai", "her library (doc 7)", 0.6, where="library", address="doc 7", digest="d2")
    before = possible_answers(q)
    assert not told_answer(q, "Dubai", "the web (a.example)", 0.6, where="web", address="a.example", digest="d1")
    assert possible_answers(q) == before and len(q.told) == 2 and once


def test_a_check_calibrates_only_independent_tellings_with_exact_candidate_values() -> None:
    engine = InquiryEngine.__new__(InquiryEngine)
    engine._reliability, engine._questions, engine._settled = {}, [], []
    q = _asked()
    engine._questions.append(q)
    tellings = (
        ("Dubai", "web", "https://a.example/t#old", "first"),
        ("Dubai", "library", "library:original", "independent"),
        ("Shanghai", "memory", "memory:other", "other"),
    )
    for answer, source, address, digest in tellings:
        told_answer(q, answer, source, 0.6, where=source, address=address, digest=digest)
    assert not calibrated(q, engine._reliability)
    engine._settle_checked_question(q, AnswerEvidence(
        q.question, "The checked height identifies Dubai.",
        (Reading("https://a.example/t#new", "updated"),), candidate="Dubai",
    ))
    assert engine._reliability == {"library": [1, 1], "memory": [0, 1]}
    assert reliability_of(engine._reliability, "web") == (0.5, 0)
    assert not calibrated(q, engine._reliability)


def test_verification_prose_cannot_grade_candidates_or_become_a_new_candidate() -> None:
    engine = InquiryEngine.__new__(InquiryEngine)
    engine._reliability, engine._questions, engine._settled = {}, [], []
    q = _asked()
    engine._questions.append(q)
    told_answer(q, "Dubai", "library", 0.6, where="library", address="library:doc", digest="d")
    engine._settle_checked_question(q, AnswerEvidence(
        q.question, "A documentary records the building height.", (Reading("https://a.example/t", "other"),),
    ))
    assert engine._reliability == {}
    assert possible_answers(q) == [("Dubai", 1.0)]


def test_an_address_and_material_each_prevent_duplicate_weight() -> None:
    q = _asked()
    assert told_answer(q, "Dubai", "original", 0.8, where="web", address="https://a.example/x#one", digest="d1")
    assert not told_answer(q, "Dubai", "mirror", 0.8, where="library", address="library:mirror", digest="d1")
    assert not told_answer(q, "Dubai", "updated", 0.8, where="web", address="https://a.example/x#two", digest="d2")
    assert not told_answer(q, "Shanghai", "model", 0.99, where="her own model", address="model:one", digest="m")
    assert len(q.told) == 1
    assert possible_answers(q) == [("Dubai", 1.0)]


def test_the_order_sources_told_their_answers_in_does_not_change_what_they_come_to() -> None:
    """Advice of 3 December 2026: a value proposed later must be weighed as the rest were. Proposed at the weight of
    the least likely, the answer told second came out four to one over one told as often by as good a source."""
    one, other = _asked(), _asked()
    told_answer(one, "Dubai", "the web (a.example)", 0.8, where="web", address="a.example", digest="d1")
    told_answer(one, "Shanghai", "her library (doc 7)", 0.8, where="library", address="doc 7", digest="d2")
    told_answer(other, "Shanghai", "her library (doc 7)", 0.8, where="library", address="doc 7", digest="d2")
    told_answer(other, "Dubai", "the web (a.example)", 0.8, where="web", address="a.example", digest="d1")
    for q in (one, other):
        assert dict(possible_answers(q)) == pytest.approx({"Dubai": 0.5, "Shanghai": 0.5})
    # Told again by another page, it leads, and every answer held was weighed by every telling.
    told_answer(one, "Dubai", "the web (b.example)", 0.8, where="web", address="b.example", digest="d3")
    held = _held(one)
    assert held.exact() and possible_answers(one)[0][0] == "Dubai"
