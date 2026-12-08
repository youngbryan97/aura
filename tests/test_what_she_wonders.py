"""The questions a text of hers raises are read by grammar and meaning, and those about the world are held open in her
inquiries until her sources settle them, when the question she is shown wondering is answered
(core/cognition/what_she_wonders.py, core/epistemics/inquiry_engine.py InquiryEngine.wonder).

A sentence of her reply holding "what", "how", "why", "wonder" or "curious" before a question mark was kept as a question
she was curious about until 7 December 2026, in a table nothing answered. Every sentence here is invented.
"""
from __future__ import annotations

import asyncio
import hashlib
from threading import Lock

import pytest

from core.cognition.what_she_wonders import (
    THE_PEOPLE_TALKING,
    THE_WORLD,
    WHAT_WAS_SAID,
    hold_what_she_wonders,
    questions_raised,
)
from core.epistemics.checked_answer import AnswerEvidence, Reading
from core.epistemics.inquiry_engine import InquiryEngine

pytest.importorskip("spacy")


def _parsed() -> bool:
    from core.language.english_grammar import parse

    return parse("Why does ice float?") is not None


pytestmark = [pytest.mark.unit, pytest.mark.skipif(not _parsed(), reason="no grammar to read them by here")]


def _no_entailment(premise: str, hypothesis: str) -> str | None:
    return None


def _wonder_is_not_knowing(premise: str, hypothesis: str) -> str:
    """A stand-in for her reader of entailment: wondering is not knowing, and knowing is not."""
    return "entailment" if "wonder" in premise and "do not know" in hypothesis else "contradiction"


def _put_to(text: str, reads=_no_entailment) -> list[tuple[str, str]]:
    return [(one.words, one.put_to) for one in questions_raised(text, reads=reads) or ()]


def test_whom_a_question_is_put_to_is_read_off_its_persons_and_what_it_points_at():
    assert _put_to("Why does ice float on water?") == [("Why does ice float on water?", THE_WORLD)]
    assert _put_to("What would you like to do next?") == [("What would you like to do next?", THE_PEOPLE_TALKING)]
    assert _put_to("Did I get the chapter order right?")[0][1] == THE_PEOPLE_TALKING
    assert _put_to("Why did that happen?")[0][1] == WHAT_WAS_SAID
    assert _put_to("Did they ever fix it?")[0][1] == WHAT_WAS_SAID
    assert _put_to("What happened?")[0][1] == WHAT_WAS_SAID, "a question that names nothing is about what is at hand"


def test_a_pronoun_with_something_before_it_in_the_question_stands_for_that():
    assert _put_to("Where did the Romans get their concrete?")[0][1] == THE_WORLD
    assert _put_to("Can dolphins recognise themselves in a mirror?")[0][1] == THE_WORLD


def test_a_statement_or_an_exclamation_raises_no_question():
    assert _put_to("That's how bees find their way home.") == []
    assert _put_to("How lovely to hear from you!") == []
    assert _put_to("Here's what I found about tide pools.") == []


def test_a_clause_its_speaker_says_she_does_not_know_is_a_question_she_raises():
    raised = questions_raised("I wonder whether crows can recognise faces.", reads=_wonder_is_not_knowing)
    assert [(one.words, one.embedded, one.put_to) for one in raised] == [
        ("whether crows can recognise faces", True, THE_WORLD)]
    assert questions_raised("I know how the engine works now.", reads=_wonder_is_not_knowing) == []
    assert questions_raised("I wonder whether crows can recognise faces.", reads=_no_entailment) == [], (
        "without her reader of entailment only questions put as questions are read"
    )


class _Knowledge:
    def __init__(self) -> None:
        self.asked: list[str] = []
        self.answered: list[tuple[str, str]] = []

    def ask_question(self, question: str, importance: float = 0.5) -> str:
        self.asked.append(question)
        return hashlib.sha256(question.encode()).hexdigest()[:16]

    def answer_question(self, q_id: str, answer: str) -> None:
        self.answered.append((q_id, answer))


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


def test_only_her_questions_about_the_world_are_held_as_wonderings(tmp_path):
    knowledge, inquiries = _Knowledge(), _engine(tmp_path)
    reply = ("Tide pools are lovely. What would you like to see next? Why do anemones close when touched? "
             "Is it still raining there?")
    wondered = asyncio.run(hold_what_she_wonders(reply, knowledge=knowledge, inquiries=inquiries))
    assert wondered == ["Why do anemones close when touched?"]
    assert knowledge.asked == wondered
    assert [q.question for q in inquiries._questions] == wondered
    assert inquiries._db_path.exists(), "the record is written"


def test_a_wondering_raised_again_grows_more_urgent(tmp_path):
    inquiries = _engine(tmp_path)
    first = inquiries.wonder("Why do anemones close when touched?")
    assert first is not None and first.urgency == pytest.approx(0.5) and first.domain == "wondered"
    again = inquiries.wonder("Why do anemones  close when touched?")
    assert again is first and first.urgency == pytest.approx(2 / 3)
    assert inquiries.wonder("   ") is None


def test_a_wondering_her_sources_settle_is_answered_where_she_was_shown_wondering(monkeypatch, tmp_path):
    knowledge, inquiries = _Knowledge(), _engine(tmp_path)
    question = "Why do anemones close when touched?"
    asyncio.run(hold_what_she_wonders(question, knowledge=knowledge, inquiries=inquiries))
    q, = inquiries._questions
    evidence = AnswerEvidence(question, "They close to protect their tentacles.",
                              (Reading("https://example.org/anemones", "d" * 64, "close to protect"),))
    monkeypatch.setattr("core.epistemics.inquiry_engine.checked_answer", lambda asked: evidence)
    monkeypatch.setattr("core.container.ServiceContainer.get",
                        lambda name, default=None: knowledge if name == "knowledge_graph" else default)

    asyncio.run(inquiries._research_question(q))

    assert inquiries._questions == []
    assert knowledge.answered == [(hashlib.sha256(question.encode()).hexdigest()[:16], evidence.answer)]


def test_her_reply_keeps_what_they_asked_and_her_wonderings_and_no_message_speaks_as_her(monkeypatch, tmp_path):
    from core.orchestrator.mixins.learning_evolution import LearningEvolutionMixin

    kept: list[dict] = []
    knowledge, inquiries = _Knowledge(), _engine(tmp_path)
    knowledge.add_knowledge = lambda **written: kept.append(written)  # type: ignore[attr-defined]
    knowledge.remember_person = lambda *a, **k: None  # type: ignore[attr-defined]
    monkeypatch.setattr("core.cognition.what_a_person_tells.the_name_they_tell", lambda said: "")
    monkeypatch.setattr("core.orchestrator.mixins.learning_evolution.ServiceContainer.get",
                        lambda name, default=None: inquiries if name == "inquiry_engine" else default)

    class _Her(LearningEvolutionMixin):
        knowledge_graph = knowledge
        user_identity = {"name": "Sam"}

    asyncio.run(_Her()._learn_from_exchange("What do anemones eat?", "Mostly small fish. Why do they glow, though?"))
    assert [row["content"] for row in kept] == ["Sam asked: What do anemones eat?"]
    assert knowledge.asked == [], "a question leaning on what was said is not one to look up"

    kept.clear()
    asyncio.run(_Her()._learn_from_exchange("[System] Reflection: I wonder about the stars.", "Do you?"))
    assert not any(row.get("type") == "reflection" for row in kept), "a person's words are never kept as her thought"
