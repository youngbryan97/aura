"""What she holds is worked out from her evidence, and her model writes none of it (core/epistemics/opinion_engine.py,
core/knowledge/source_comprehension.py).

Her model wrote each opinion's position and confidence until 2 December 2026, and what it wrote was kept as hers and
held against pushback. A claim she reads is placed against her beliefs by her reader of entailment; how sure she is
follows from how many of them bore it out and how many went against it; on a topic, what she holds is what she
believes of it.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from core.epistemics.opinion_engine import READ_FROM, OpinionEngine, how_sure

pytestmark = pytest.mark.unit


class _NoModel:
    async def generate(self, *_args, **_kwargs):
        raise AssertionError("her model was asked what she holds")


def _engine(tmp_path) -> OpinionEngine:
    return OpinionEngine(orchestrator=SimpleNamespace(cognitive_engine=_NoModel()), db_path=tmp_path / "opinions.json")


def test_how_sure_she_is_follows_from_what_bore_it_out_and_what_went_against_it():
    assert how_sure(0, 0) == 0.5
    assert how_sure(1, 0) == pytest.approx(2 / 3) and how_sure(3, 0) == pytest.approx(0.8)
    assert how_sure(2, 2) == 0.5 and how_sure(0, 1, against=True) == pytest.approx(2 / 3)


def test_a_reading_leaves_her_holding_it_or_holding_it_false_and_a_view_she_has_not_reached_holds_nothing(tmp_path):
    engine = _engine(tmp_path)
    held = asyncio.run(engine.form_opinion("Spaced practice beats cramming.", disposition="agree",
                                           grounds=["Spaced practice beats massed practice."], bore_out=2))
    assert held.position == "Spaced practice beats cramming." and held.confidence == 0.75
    assert held.read_from == READ_FROM and held.grounds == ["Spaced practice beats massed practice."]
    against = asyncio.run(engine.form_opinion("Penguins live at the North Pole.", disposition="disagree",
                                              went_against=1))
    assert against.position == "Not so: Penguins live at the North Pole." and against.confidence == pytest.approx(0.667)
    assert asyncio.run(engine.form_opinion("Octopuses have three hearts.", disposition="curious")) is None


def test_on_a_topic_she_holds_what_she_believes_of_it_and_nothing_where_she_believes_nothing(tmp_path, monkeypatch):
    import core.cognition.evidence_relevance as relevance
    import core.runtime.service_access as access

    rows = [{"source": "sleep", "relation": "helps", "target": "memory", "confidence": 0.9},
            {"source": "sleep", "relation": "restores", "target": "attention", "confidence": 0.95},
            {"source": "paris", "relation": "is_capital_of", "target": "france", "confidence": 0.99}]
    beliefs = SimpleNamespace(get_strong_beliefs=lambda _at: rows)
    monkeypatch.setattr(access, "optional_service", lambda *_names, **_k: beliefs)
    # Her encoder stood in for: what bears on the topic is what speaks of sleep.
    monkeypatch.setattr(relevance, "assess_evidence_alignments",
                        lambda topic, said: [SimpleNamespace(relevant="sleep" in one) for one in said])
    engine = _engine(tmp_path)
    held = asyncio.run(engine.form_opinion("sleep"))
    assert held.position == "sleep restores attention" and held.confidence == 0.95
    assert held.grounds == ["sleep restores attention", "sleep helps memory"] and held.bore_out == 2
    monkeypatch.setattr(relevance, "assess_evidence_alignments", lambda topic, said: [SimpleNamespace(relevant=False)] * len(said))
    assert asyncio.run(engine.form_opinion("tides")) is None


def test_an_opinion_her_model_wrote_is_left_when_she_reads_what_she_held(tmp_path):
    kept = tmp_path / "opinions.json"
    kept.write_text(json.dumps([
        {"id": "1", "topic": "twitter", "position": "Twitter is the worst.", "confidence": 0.95, "reasoning": "",
         "formed_at": 1.0, "last_updated": 1.0},
        {"id": "2", "topic": "sleep", "position": "sleep helps memory", "confidence": 0.9, "reasoning": "",
         "formed_at": 1.0, "last_updated": 1.0, "grounds": ["sleep helps memory"], "bore_out": 1,
         "read_from": READ_FROM},
    ]))
    engine = OpinionEngine(db_path=kept)
    assert engine.query("sleep") is not None and engine.query("twitter", fuzzy=False) is None


def test_a_claim_is_placed_against_what_she_holds_by_entailment_and_counted(monkeypatch):
    import core.epistemics.what_her_record_refutes as record
    from core.knowledge.source_comprehension import assess_stance, comprehend_source

    said = {("Sleep helps memory.", "Sleep has no effect on memory."): "contradiction",
            ("The Earth goes around the Sun.", "The Earth orbits the Sun."): "entailment",
            ("The Earth orbits the Sun.", "The Earth goes around the Sun."): "entailment",
            ("Notes help recall.", "Writing things down helps people remember."): "entailment"}
    monkeypatch.setattr(record, "reading_of", lambda premise, hypothesis: said.get((premise, hypothesis), "neutral"))
    assert assess_stance("Sleep has no effect on memory.", known_beliefs=["Sleep helps memory."])[0] == "contradicts"
    assert assess_stance("The Earth orbits the Sun.", known_beliefs=["The Earth goes around the Sun."])[0] == "repeats"
    assert assess_stance("Writing things down helps people remember.", known_beliefs=["Notes help recall."])[0] == "affirms"
    assert assess_stance("Octopuses have three hearts.", known_beliefs=["Rain falls from clouds."])[0] == "extends"
    monkeypatch.setattr(record, "reading_of", lambda premise, hypothesis: None)
    assert assess_stance("Anything.", known_beliefs=["Something."])[0] == "unassessed"   # no reader: nothing assumed
    monkeypatch.setattr(record, "reading_of", lambda premise, hypothesis: said.get((premise, hypothesis), "neutral"))
    read = comprehend_source(title="Memory", text="Sleep has no effect on memory, researchers found.",
                             known_beliefs=["Sleep helps memory.", "Notes help recall."])
    assert read.went_against + read.bore_out <= 2


@pytest.mark.model
def test_her_reader_of_entailment_places_clear_claims_against_what_she_holds():
    from core.epistemics.what_her_record_refutes import reading_of
    from core.knowledge.source_comprehension import assess_stance

    if reading_of("A cat is an animal.", "A cat is a living thing.") is None:
        pytest.skip("her reader of entailment is not here")
    assert assess_stance("Penguins live at the North Pole.",
                         known_beliefs=["Penguins live in the Southern Hemisphere."])[0] == "contradicts"
    assert assess_stance("Some mushrooms are poisonous.",
                         known_beliefs=["The death cap mushroom can kill people who eat it."])[0] in ("affirms", "repeats")
    assert assess_stance("Dogs can be trained to detect diseases by smell.",
                         known_beliefs=["Bees make honey."])[0] == "extends"


@pytest.mark.model
def test_a_topic_is_what_the_context_speaks_of_that_she_believes_something_of(tmp_path, monkeypatch):
    import core.cognition.evidence_relevance as relevance
    import core.runtime.service_access as access
    from core.language.english_grammar import prewarm_english_grammar

    try:
        prewarm_english_grammar()
    except RuntimeError as exc:
        pytest.skip(f"the grammar of English is not here: {exc}")
    rows = [{"source": "sleep", "relation": "helps", "target": "memory", "confidence": 0.9}]
    monkeypatch.setattr(access, "optional_service", lambda *_names, **_k: SimpleNamespace(get_strong_beliefs=lambda _at: rows))
    monkeypatch.setattr(relevance, "assess_evidence_alignments",
                        lambda topic, said: [SimpleNamespace(relevant="sleep" in topic.lower()) for _one in said])
    engine = _engine(tmp_path)
    picked = asyncio.run(engine._pick_topic("Last night the Moon was bright and I kept thinking about sleep."))
    assert picked == "sleep"                        # the Moon is named first, and she believes nothing of it
    monkeypatch.setattr(relevance, "assess_evidence_alignments", lambda topic, said: [SimpleNamespace(relevant=False)] * len(said))
    assert asyncio.run(engine._pick_topic("Last night the Moon was bright.")) is None


def test_what_she_cares_about_is_touched_by_what_a_reading_means_not_by_its_words(monkeypatch):
    import core.cognition.evidence_relevance as relevance
    from core.knowledge.source_comprehension import SourceComprehension, reading_disposition

    monkeypatch.setattr(relevance, "assess_evidence_alignments",
                        lambda claim, said: [SimpleNamespace(relevant="somewhere to live" in one) for one in said])
    record = SourceComprehension(claim="Rents in the city rose by a third.", stance="extends")
    grounds = reading_disposition(record, values=["people having somewhere to live", "music"]).grounds
    assert "It touches something I care about: people having somewhere to live." in grounds
