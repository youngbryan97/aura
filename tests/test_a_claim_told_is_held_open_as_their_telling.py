"""A claim about the world that a person tells her is held open in her inquiries as their telling, and her sources
settling it scores how often that person is right (core/epistemics/inquiry_engine.py, InquiryEngine.hear_a_claim)."""
from __future__ import annotations

import asyncio
import hashlib
from threading import Lock
from types import SimpleNamespace

import pytest

from core.cognition.what_a_person_tells import CLAIM, SELF, Telling
from core.epistemics.checked_answer import AnswerEvidence, Reading
from core.epistemics.inquiry_engine import (
    HOLDS,
    InquiryEngine,
    a_person,
    how_much_a_check_would_teach,
    possible_answers,
)

pytestmark = pytest.mark.unit


def _engine(tmp_path) -> InquiryEngine:
    engine = InquiryEngine.__new__(InquiryEngine)
    engine._questions = []
    engine._settled = []
    engine._reliability = {}
    engine._db_path = tmp_path / "inquiry_journal.json"
    engine._epistemic = None
    engine._journal_writer = Lock()
    engine._research_task = None
    engine.running = False
    return engine


def test_a_claim_is_held_open_with_the_teller_as_its_source(tmp_path):
    engine = _engine(tmp_path)
    q = engine.hear_a_claim("The ferry leaves at nine.", "Sam")
    assert q is not None and q.domain == "told_claim" and q.question == "The ferry leaves at nine."
    assert [(t["where"], t["answer"]) for t in q.told] == [(a_person("Sam"), HOLDS)]
    assert q.urgency == pytest.approx(1.0), "a person never checked: a check would teach the most"
    assert [answer for answer, _ in possible_answers(q)] == [HOLDS]


def test_the_same_claim_from_someone_else_is_the_same_question_with_a_second_telling(tmp_path):
    engine = _engine(tmp_path)
    first = engine.hear_a_claim("The ferry leaves at nine.", "Sam")
    again = engine.hear_a_claim("The  ferry leaves at nine.", "Sam")
    other = engine.hear_a_claim("The ferry leaves at nine.", "Ana")
    assert first is again is other
    assert sorted(t["where"] for t in first.told) == sorted([a_person("Sam"), a_person("Ana")])


def test_a_legacy_case_fold_cannot_score_a_teller_against_a_different_claim(tmp_path):
    engine = _engine(tmp_path)
    upper = "US limits apply to every package."
    lower = "Us limits apply to every package."
    legacy = engine.hear_a_claim(upper, "Sam")
    legacy.id = "told-claim:" + hashlib.sha256(upper.lower().encode()).hexdigest()[:16]
    legacy.told[0]["digest"] = hashlib.sha256(f"Sam\n{upper}".encode()).hexdigest()
    legacy.told.append({**legacy.told[0], "where": a_person("Ana"), "address": "conversation:Ana",
                        "digest": hashlib.sha256(f"Ana\n{lower}".encode()).hexdigest()})
    engine._save()
    restored = _engine(tmp_path)
    restored._load()

    the_lower = restored.hear_a_claim(lower, "Ana")
    the_upper = restored.hear_a_claim(upper, "Sam")
    assert the_upper.id == legacy.id and the_lower.id != the_upper.id
    proof = AnswerEvidence(upper, "The measured limit applies.",
                           (Reading("library:checked", "test-digest"),), claim_value="holds")
    restored._settle_checked_question(the_upper, proof)
    assert restored._reliability_record() == {a_person("Sam"): [1, 1]}
    assert restored.get_active_question() is the_lower


def test_each_further_claim_from_one_person_is_worth_less_to_check(tmp_path):
    engine = _engine(tmp_path)
    urgencies = [engine.hear_a_claim(f"Claim number {i} is true.", "Sam").urgency for i in range(5)]
    assert urgencies == sorted(urgencies, reverse=True) and urgencies[0] > urgencies[-1]
    assert engine.hear_a_claim("Someone new says this.", "Ana").urgency == pytest.approx(1.0)


def test_overflow_claims_give_up_a_research_slot_and_keep_their_evidence(tmp_path):
    engine = _engine(tmp_path)
    for i in range(InquiryEngine.MAX_ACTIVE + 3):
        engine.hear_a_claim(f"Claim number {i} is true.", "Sam")
    assert engine.get_status()["active_questions"] == InquiryEngine.MAX_ACTIVE
    assert engine.get_status()["queued_questions"] == 3
    newcomer = engine.hear_a_claim("A first claim from someone else.", "Ana")
    assert newcomer.status == "open"
    assert engine.get_status()["queued_questions"] == 4
    assert all(q.told for q in engine._questions)


def test_settling_the_claim_scores_the_person_who_told_it(tmp_path):
    engine = _engine(tmp_path)
    q = engine.hear_a_claim("The ferry leaves at nine.", "Sam")
    refuted = AnswerEvidence(q.question, "Independent sources refute this claim.",
                             (Reading("https://example.org/timetable", "d1", "The ferry leaves at ten."),),
                             claim_value="refuted")
    engine._settle_checked_question(q, refuted)
    assert engine._reliability_record()[a_person("Sam")] == [0, 1]
    assert how_much_a_check_would_teach(engine._reliability_record(), a_person("Sam")) < 1.0
    assert engine.get_status()["how_often_each_source_was_right"][a_person("Sam")] == {"right": 0, "of": 1}
    assert engine.hear_a_claim("The ferry leaves at ten.", "Sam").told[0]["reliability"] == repr(1.0 / 3.0)


def test_nothing_is_held_for_an_empty_or_overlong_claim(tmp_path):
    engine = _engine(tmp_path)
    assert engine.hear_a_claim("   ", "Sam") is None
    assert engine.hear_a_claim("x" * 501, "Sam") is None
    assert engine._questions == []


def test_her_learning_hands_each_claim_told_to_her_inquiries(monkeypatch, tmp_path):
    from core.learning.continuous_learning import ContinuousLearningEngine

    inquiries = _engine(tmp_path)
    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        lambda name, default=None: inquiries if name == "inquiry_engine" else default,
    )
    monkeypatch.setattr(
        "core.cognition.what_a_person_tells.what_a_person_tells",
        lambda turn, *, by: [Telling("I'm a carpenter.", by, SELF, ()),
                             Telling("The ferry leaves at nine.", by, CLAIM, ())],
    )
    kept: list[dict] = []
    learning = ContinuousLearningEngine.__new__(ContinuousLearningEngine)
    learning.knowledge = SimpleNamespace(add_knowledge=lambda **written: kept.append(written) or "id")
    learning.logger = SimpleNamespace(debug=lambda *a, **k: None)

    asyncio.run(learning._extract_knowledge_async("I'm a carpenter. The ferry leaves at nine.", "", "Sam"))

    assert len(kept) == 2
    assert [q.question for q in inquiries._questions] == ["The ferry leaves at nine."]
    assert inquiries._db_path.exists(), "the record is written"
