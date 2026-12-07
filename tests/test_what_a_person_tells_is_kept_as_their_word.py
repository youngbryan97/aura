"""What a person tells her is read by her readers and kept as their word; her model extracts nothing from the exchange,
and her own reply is not read (core/cognition/what_a_person_tells.py, core/learning/continuous_learning.py).

Until 6 December 2026 her model was asked to "extract factual knowledge" from each exchange, her reply included, and
every fact it wrote was kept as a fact.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.cognition.what_a_person_tells import CLAIM, LIKES, SELF, Telling

pytestmark = pytest.mark.unit


class _Knowledge:
    def __init__(self) -> None:
        self.kept: list[dict] = []

    def add_knowledge(self, **written):
        self.kept.append(written)
        return "id"


def _engine(monkeypatch, tellings):
    from core.learning.continuous_learning import ContinuousLearningEngine

    async def no_model(*_a, **_k):
        raise AssertionError("her model was asked to extract facts")

    engine = ContinuousLearningEngine.__new__(ContinuousLearningEngine)
    engine.knowledge = _Knowledge()
    engine.logger = SimpleNamespace(debug=lambda *a, **k: None)
    engine.orchestrator = SimpleNamespace(cognitive_engine=SimpleNamespace(generate=no_model, think_structured=no_model))
    read: list[tuple[str, str]] = []

    def reader(turn, *, by):
        read.append((turn, by))
        return tellings

    monkeypatch.setattr("core.cognition.what_a_person_tells.what_a_person_tells", reader)
    return engine, read


def test_what_the_person_told_is_kept_as_theirs_and_her_reply_is_not_read(monkeypatch):
    tellings = [Telling("I'm a carpenter.", "Sam", SELF, (("a carpenter", "the words to be"),)),
                Telling("I love sailing.", "Sam", LIKES, (("sailing", "the words to love"),)),
                Telling("The ferry leaves at nine.", "Sam", CLAIM, (("The ferry", "the one who leaves"),))]
    engine, read = _engine(monkeypatch, tellings)
    asyncio.run(engine._extract_knowledge_async("I'm a carpenter. I love sailing. The ferry leaves at nine.",
                                                "Your reply, which is not read.", "Sam"))
    assert read == [("I'm a carpenter. I love sailing. The ferry leaves at nine.", "Sam")]
    contents = [k["content"] for k in engine.knowledge.kept]
    assert contents == ["Sam said: I'm a carpenter.", "Sam said: I love sailing.", "Sam said: The ferry leaves at nine."]
    assert [k["type"] for k in engine.knowledge.kept] == ["user_message", "preference", "user_message"]
    assert engine.knowledge.kept[2]["metadata"]["claim_status"] == "unverified"
    assert "claim_status" not in engine.knowledge.kept[0]["metadata"]


@pytest.mark.model
def test_her_readers_say_what_a_turn_tells_and_set_aside_what_asks_her():
    from core.cognition.evidence_relevance import prewarm_evidence_relevance
    from core.cognition.what_a_person_tells import what_a_person_tells
    from core.language.english_grammar import prewarm_english_grammar

    try:
        prewarm_english_grammar()
        prewarm_evidence_relevance()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    told = what_a_person_tells("I'm a carpenter from Leeds. I love sailing. Is it going to rain? Open the calendar, "
                               "please.", by="Sam")
    assert [(t.kind, t.said) for t in told] == [(SELF, "I'm a carpenter from Leeds."), (LIKES, "I love sailing.")]
    assert ("sailing", "the words to love") in told[1].about


def _reading(monkeypatch, nearest: str, clearly: bool, follows):
    """Her readers stood in for: the encoder finds the one sentence nearest ``nearest``, clearly or not, and the
    inference reader finds it follows from what each kind says by ``follows`` (None where it is not to hand)."""
    import numpy as np

    from core.cognition import what_a_person_tells as tells

    names = list(tells.TELLS)
    row = np.full(len(names), 0.1)
    row[names.index(nearest)] = 0.5
    row[(names.index(nearest) + 1) % len(names)] = 0.49 if not clearly else 0.1
    monkeypatch.setattr(tells, "_sentences", lambda turn: [turn])
    monkeypatch.setattr(tells, "_asks_her", lambda _s: False)
    monkeypatch.setattr(tells, "_own_margin", lambda _kinds: 0.2)
    monkeypatch.setattr(tells, "_own_bar", lambda: 0.98)
    monkeypatch.setattr("core.cognition.what_a_sentence_asks.nearness_to", lambda said, _kinds: np.array([row]))
    monkeypatch.setattr("core.cognition.what_each_input_is.held_in", lambda _s, _by: [])
    monkeypatch.setattr("core.epistemics.what_her_record_refutes.how_far_each_follows",
                        lambda _s, _hyps: None if follows is None else list(follows))
    return tells


@pytest.mark.parametrize(("nearest", "clearly", "follows", "kept"), [
    # Placed clearly by her encoder: the inference reader is not needed.
    (SELF, True, None, SELF),
    # Not clearly: placed where it follows from what a kind says as surely as the kinds' own examples do.
    (SELF, False, (0.2, 0.99, -1.0, -1.0), LIKES),
    # Or where it follows more than it is contradicted from the kind her encoder found it nearest.
    (SELF, False, (0.6, 0.1, -1.0, -1.0), SELF),
    # The two readers disagree and neither is sure: let go.
    (LIKES, False, (0.6, 0.1, -1.0, -1.0), None),
    # Nearest nothing to keep, and nothing follows as surely as the examples: let go.
    ("nothing to keep", False, (0.6, 0.1, -1.0, -1.0), None),
    # Contradicted more than it follows from the nearest kind: let go.
    (SELF, False, (-0.2, -0.5, -1.0, -1.0), None),
    # The inference reader is not to hand: what the encoder cannot place clearly is let go.
    (SELF, False, None, None),
])
def test_what_her_encoder_cannot_place_is_placed_by_her_inference_reader_or_let_go(monkeypatch, nearest, clearly,
                                                                                 follows, kept):
    tells = _reading(monkeypatch, nearest, clearly, follows)
    told = tells.what_a_person_tells("A sentence a person says.", by="Sam")
    assert [t.kind for t in told] == ([] if kept is None else [kept])


@pytest.mark.parametrize(("forward", "back", "replaced"), [
    ([-0.9, 0.4], [-0.8], [0]),   # contradicts the first and is contradicted by it: replaces it; adds to the second
    ([-0.9, 0.4], [0.1], []),     # read one way only it contradicts, the other way it does not: replaces nothing
    ([-0.4, -0.3], [-0.9], []),   # contradicts neither as far as it must
])
def test_a_newer_word_replaces_only_what_it_contradicts_both_ways(monkeypatch, forward, back, replaced):
    from core.cognition.what_a_person_tells import what_it_replaces

    def follows(premise, hypotheses):
        return forward if premise == "said now" else back

    monkeypatch.setattr("core.epistemics.what_her_record_refutes.how_far_each_follows", follows)
    assert what_it_replaces("said now", ["told first", "told second"]) == replaced


def test_with_no_inference_reader_nothing_is_said_to_be_replaced(monkeypatch):
    from core.cognition.what_a_person_tells import what_it_replaces

    monkeypatch.setattr("core.epistemics.what_her_record_refutes.how_far_each_follows", lambda *_a: None)
    assert what_it_replaces("said now", ["told first"]) is None
    assert what_it_replaces("said now", []) == []


@pytest.mark.model
def test_her_inference_reader_finds_a_reversal_replaces_and_an_addition_does_not():
    from core.cognition.what_a_person_tells import what_it_replaces

    replaced = what_it_replaces("I prefer coffee over tea.", ["I prefer tea over coffee.", "I live in York."])
    if replaced is None:
        pytest.skip("her inference reader is not available here")
    assert replaced == [0]
    assert what_it_replaces("I like rock too.", ["I like jazz."]) == []
