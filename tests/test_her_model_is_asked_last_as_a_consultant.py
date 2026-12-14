"""Her model is asked last, as a consultant whose answer is thrown out where a source of hers says otherwise
(core/cognition/asking_her_sources.py consulted, core/cognition/what_i_know_of_a_place.py).

Bryan, 1 December 2026: her model is "a last resort and consultant whose answer can get thrown out if legit sources
disagree with it", asked small, targeted questions; where nothing can check it, it is "I think this may be true", and
it comes after what can be worked out or answered by her whole mind.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.cognition import asking_her_sources as sources

pytestmark = pytest.mark.unit


def _model_says(monkeypatch, answer: str, asked: list[str] | None = None) -> None:
    import core.rebuilding.her_model as her_model

    async def ask(prompt, schema, most):
        if asked is not None:
            asked.append(prompt)
        return SimpleNamespace(answer=answer)

    monkeypatch.setattr(her_model, "ask_her_model", ask)


def _reads(monkeypatch, how: str | None) -> None:
    import core.epistemics.what_her_record_refutes as record

    monkeypatch.setattr(record, "reading_of", lambda premise, hypothesis: how)


def _told(words: str, question: str = "What is it for?"):
    from core.epistemics.what_she_has_verified import source_text_digest

    return [sources.Told(question, sources.WEB, "a page", words, time.time(),
                         "https://www.nasa.gov/lander", source_text_digest(words), publication_passage=words)]


@pytest.mark.parametrize("reading, came_to", [("contradiction", sources.THROWN_OUT), ("entailment", sources.UNCHECKED),
                                              ("neutral", sources.UNCHECKED), (None, sources.UNCHECKED)])
def test_what_her_sources_make_of_its_answer_is_what_it_comes_to(monkeypatch, reading, came_to):
    _model_says(monkeypatch, "You land the craft on the pad.")
    _reads(monkeypatch, reading)
    question = "What is a person there to do?"
    answer, said = asyncio.run(sources.consulted(question, told=_told("Land on the pad.", question)))
    assert said == came_to and (answer == "") == (came_to == sources.THROWN_OUT)


def test_consultation_requires_independent_material_and_publishers(monkeypatch):
    from core.epistemics.what_she_has_verified import source_text_digest

    answer = "You land the craft on the pad."
    _model_says(monkeypatch, answer)
    _reads(monkeypatch, "entailment")
    first, = _told("Land on the pad.")
    second = replace(first, address="https://www.esa.int/training",
                     words="A descent ends on the landing pad.")
    cases = (
        (second, sources.UNCHECKED),
        (replace(second, address="https://science.nasa.gov/training",
                 material_digest=source_text_digest(second.words)), sources.UNCHECKED),
        (replace(second, material_digest=source_text_digest(second.words)), sources.CHECKED),
    )
    for reading, verdict in cases:
        assert asyncio.run(sources.consulted("What is it for?", told=[first, reading])) == (answer, verdict)


@pytest.mark.parametrize("bridge_url", ["https://www.noaa.gov/copy", "https://example.org/copy"])
def test_a_nonvoting_reading_can_connect_two_copies(monkeypatch, bridge_url):
    import core.epistemics.what_her_record_refutes as record
    from core.epistemics.what_she_has_verified import source_text_digest

    answer = "You land the craft on the pad."
    _model_says(monkeypatch, answer)
    neutral = "The full report is available from the authors."
    monkeypatch.setattr(record, "reading_of", lambda premise, _: "neutral" if premise == neutral else "entailment")
    first, = _told("Land on the pad.")
    bridge = replace(first, address=bridge_url, canonical_url=first.address,
                     words=neutral, publication_passage=neutral, material_digest=source_text_digest(neutral))
    second = replace(first, address="https://www.esa.int/training", canonical_url=bridge.address,
                     words="A descent ends on the landing pad.", material_digest=source_text_digest("Reprint"))

    assert asyncio.run(sources.consulted(first.question, told=[first, second])) == (answer, sources.CHECKED)
    assert asyncio.run(sources.consulted(first.question, told=[first, second, bridge])) == (answer, sources.UNCHECKED)


def test_outdated_or_unattributed_sources_cannot_corroborate_a_current_answer(monkeypatch):
    from core.epistemics.what_she_has_verified import source_text_digest

    answer = "Thursday."
    _model_says(monkeypatch, answer)
    _reads(monkeypatch, "entailment")
    first, = _told("The meeting is on Thursday.", "When is the meeting this year?")
    second = replace(first, address="https://www.esa.int/training",
                     material_digest=source_text_digest("An old calendar says Thursday."), at=first.at - 2 * 86400)
    third = replace(first, source=sources.LIBRARY, address="library:document/3",
                    material_digest=source_text_digest("An archived reading says Thursday."))
    assert asyncio.run(sources.consulted("When is the meeting this year?", told=[first, second, third])) == (
        answer, sources.UNCHECKED,
    )


@pytest.mark.parametrize(("publisher", "verdict"), [
    ("https://www.esa.int/guide", sources.CHECKED),
    ("https://science.nasa.gov/guide", sources.UNCHECKED),
])
def test_retained_library_publication_recovers_independent_ancestry(tmp_path, monkeypatch, publisher, verdict):
    from core.epistemics import what_her_record_refutes
    from core.epistemics.what_she_has_verified import source_text_digest
    from core.knowledge import local_corpus

    answer = "Land the craft on the pad."
    original = "A prepared pad provides the craft with a landing surface."
    note = "Pilot field note for the ceramic marker."
    observed = time.time() - 2
    publication = local_corpus.PublishedPassage(original, publisher, source_text_digest(original), observed)
    store = local_corpus.LocalCorpusStore(tmp_path / "library.sqlite3")
    assert store.add_retained_document("Field note", note, artifact_id="landing", publication=publication)
    hit, = store.search("ceramic marker", limit=1)
    monkeypatch.setattr(local_corpus, "get_local_corpus_store", lambda: store)
    _model_says(monkeypatch, answer)
    read = []

    def assess(excerpt, _answer):
        read.append(excerpt)
        return "entailment"

    monkeypatch.setattr(what_her_record_refutes, "reading_of", assess)
    web, = _told("Land on the pad.")
    library = sources.Told(
        web.question, sources.LIBRARY, "Field note", note, time.time(),
        address=f"library:document/{hit.doc_id}", material_digest=source_text_digest(note),
        library_document_id=hit.doc_id,
    )
    assert asyncio.run(sources.consulted(web.question, told=[web, library])) == (answer, verdict)
    assert read == [web.words, original]

    read.clear()
    stale_note = replace(library, material_digest=source_text_digest("This note has changed."))
    assert asyncio.run(sources.consulted(web.question, told=[web, stale_note])) == (answer, sources.UNCHECKED)
    assert read == [web.words]


def test_readings_of_a_different_question_cannot_settle_the_consultation(monkeypatch):
    answer = "Thursday."
    _model_says(monkeypatch, answer)
    _reads(monkeypatch, "contradiction")
    unrelated = _told("The meeting is on Wednesday.", "When is the planning meeting?")
    assert asyncio.run(sources.consulted("When is the review meeting?", told=unrelated)) == (
        answer, sources.UNCHECKED,
    )


def test_a_memory_echo_can_inform_consultation_without_corroborating_it(monkeypatch):
    answer = "You land the craft on the pad."
    _model_says(monkeypatch, answer)
    _reads(monkeypatch, "entailment")
    echo = sources.Told("Lander", sources.MEMORY, "previous answer", answer, 0.0)

    assert asyncio.run(sources.consulted("What is it for?", told=[echo])) == (answer, sources.UNCHECKED)


def test_with_nothing_to_check_it_by_its_answer_is_unchecked_and_a_blank_one_is_nothing(monkeypatch):
    _model_says(monkeypatch, "You land the craft on the pad.")
    _reads(monkeypatch, "contradiction")                                # there is no source for it to contradict
    assert asyncio.run(sources.consulted("What is it for?")) == ("You land the craft on the pad.", sources.UNCHECKED)
    _model_says(monkeypatch, "  ")
    assert asyncio.run(sources.consulted("What is it for?")) == ("", sources.THROWN_OUT)


def test_what_her_sources_said_is_in_the_one_small_question_it_is_asked(monkeypatch):
    asked: list[str] = []
    _model_says(monkeypatch, "x", asked)
    _reads(monkeypatch, None)
    asyncio.run(sources.consulted("What is it for?", knowing="A person is in Lander.", told=_told("Land on the pad.")))
    assert "A person is in Lander." in asked[0] and "Land on the pad." in asked[0] and asked[0].endswith("What is it for?")


def test_a_place_her_own_reading_says_the_end_of_is_not_asked_of_her_model(monkeypatch):
    from core.cognition.a_guide_to_a_place import Guide
    from core.cognition.what_i_know_of_a_place import _consulted_of

    asked: list[str] = []
    _model_says(monkeypatch, "Shoot the aliens.", asked)
    _reads(monkeypatch, None)
    guide = Guide(place="Lander", goals=["Land on the pad."])
    asyncio.run(_consulted_of(guide, "play it", []))
    assert not asked and not guide.unchecked
    lost = Guide(place="Lander")
    asyncio.run(_consulted_of(lost, "play it", []))
    # Asked where nothing of hers says, and kept as what she thinks: not as something to shoot.
    assert asked and lost.unchecked == ["Shoot the aliens."] and not lost.things and not lost.goals
    assert "I think, unchecked" in lost.for_thinking()
