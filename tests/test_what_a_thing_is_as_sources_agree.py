"""What a thing is, where two independent sources put it in the same class (core/epistemics/what_a_thing_is.py)."""
from __future__ import annotations

import time

import pytest

from core.epistemics import what_she_has_verified as verified
from core.epistemics.checked_answer import checked_passage_answer
from core.epistemics.what_a_thing_is import definitions_in, thing_named, what_they_say_of_it

TODAY = time.strftime("%Y-%m-%d")
REFERENCE = "https://en.wikipedia.org/wiki/Subtraction"
OTHER_REFERENCE = "https://www.britannica.com/science/subtraction"
UNRANKED = "https://www.example-lessons.com/subtraction"


@pytest.fixture(autouse=True)
def separate_verified_record(monkeypatch, tmp_path):
    monkeypatch.setattr(verified, "her_verified_facts", lambda: verified.VerifiedFacts(tmp_path / "facts.json"))


def reading(material: str, url: str):
    return verified.SourceReading.from_material(material, url, read_at=TODAY)


def classes(text: str, name: str) -> list[str]:
    head, words, qualifier = thing_named(name)
    return [found for found, _sentence in definitions_in(text, head, words, qualifier)]


@pytest.mark.parametrize("name", ["Subtraction", "Chess engine", "Sync (Unix)", "Blue", "Quantum gravity"])
def test_a_bare_name_asks_what_it_names(name):
    assert thing_named(name) is not None


@pytest.mark.parametrize("asked", ["Who wrote Solaris?", "Subtraction is an operation.", "Copper conducts electricity"])
def test_a_question_or_a_statement_is_not_a_bare_name(asked):
    assert thing_named(asked) is None


def test_the_class_is_the_noun_after_be_with_the_thing_its_subject():
    assert classes("Subtraction is an operation that represents removal of objects from a collection.", "Subtraction") == ["operation"]
    assert classes("An author is the creator of an original work.", "Author") == ["creator"]


def test_what_a_number_counts_is_the_class_and_spelling_is_one_word():
    assert classes("Blue is one of the three primary colours in the RGB colour model.", "Blue") == ["color"]
    assert classes("Blue is one of the three primary colors.", "Blue") == ["color"]


@pytest.mark.parametrize("text", [
    "Sky blue is a popular color in interior design.",          # a subject of its own words names another thing
    "Morning prayer is a common practice.",                      # its head is another thing
    "Eos was the goddess of the dawn.",                          # the past says what was, not what it is
    "The person who inherits the copyright is not the author.",  # not
    "What is the pronunciation of blue?",                        # asked, not said
    "Blue may be a calming colour.",                             # may
])
def test_a_sentence_that_does_not_say_what_the_thing_is_gives_no_class(text):
    name = "Author" if "author" in text else "Morning" if "Morning" in text else "Blue"
    assert classes(text, name) == []


def test_a_title_line_is_not_read_into_the_first_sentence():
    page = "Medical condition\nPain\nPain is an unpleasant sensory and emotional experience."
    assert classes(page, "Pain") == ["experience"]


@pytest.mark.parametrize("open_quote, close_quote", [('"', '"'), ("“", "”"), ("‘", "’")])
def test_a_quoted_definition_spanning_lines_supplies_no_publication_claim(open_quote, close_quote):
    page = (
        f"The example in the old textbook was {open_quote}\nSubtraction is an addition.\n"
        f"That is the claim under discussion.{close_quote}\nSubtraction is an operation."
    )
    assert classes(page, "Subtraction") == ["operation"]
    misleading = (reading(page, REFERENCE), reading(
        f"A misconception follows. {open_quote}\nSubtraction is an addition.\n{close_quote}", OTHER_REFERENCE,
    ))
    assert what_they_say_of_it("Subtraction", misleading) is None
    assert checked_passage_answer("Subtraction is an addition.", misleading) is None


def test_a_checked_assertion_can_span_a_line_wrap():
    claim = "Subtraction is an operation."
    reads = (
        reading("Subtraction is an\noperation.", REFERENCE),
        reading(f"{claim} This lesson includes practice.", OTHER_REFERENCE),
    )
    answer = checked_passage_answer(claim, reads)
    assert answer is not None and answer.claim_value == "holds"


def test_two_independent_sources_that_agree_answer_what_they_say_of_it():
    answer = what_they_say_of_it("Subtraction", (
        reading("Subtraction is an operation that represents removal of objects from a collection.", REFERENCE),
        reading("Subtraction is an arithmetic operation that finds the difference between two numbers.", OTHER_REFERENCE),
    ))
    assert answer is not None and answer.matches("Subtraction")
    assert answer.candidate == "operation"
    assert {row.address for row in answer.readings} == {REFERENCE, OTHER_REFERENCE}


def test_her_checker_answers_a_bare_name_by_what_they_say_of_it():
    answer = checked_passage_answer("Subtraction", (
        reading("Subtraction is an operation that represents removal of objects from a collection.", REFERENCE),
        reading("Subtraction is an arithmetic operation that finds the difference between two numbers.", OTHER_REFERENCE),
    ))
    assert answer is not None and answer.candidate == "operation"


def test_a_reprinted_definition_is_one_origin_even_on_different_pages():
    sentence = ("Subtraction is an operation that represents the removal of objects from a collection "
                "when a known quantity is taken away.")
    first = reading(sentence + " More examples follow.", REFERENCE)
    mirror = reading(sentence + " The handout ends here.", OTHER_REFERENCE)
    assert checked_passage_answer("Subtraction", (first, mirror)) is None
    third = reading("Subtraction is an operation for finding a difference.", "https://www.si.edu/lesson")
    answer = checked_passage_answer("Subtraction", (first, mirror, third))
    assert answer is not None and third.url in {row.address for row in answer.readings}


def test_changed_definition_cannot_be_substituted_for_the_original_material():
    from dataclasses import replace

    first = reading("Subtraction is an operation.", REFERENCE)
    second = reading("A handout gives the schedule.", OTHER_REFERENCE)
    fabricated = "Subtraction is an arithmetic operation."
    for changed in (replace(second, excerpt=fabricated), replace(second, excerpt=fabricated, material=fabricated)):
        assert checked_passage_answer("Subtraction", (first, changed)) is None


def test_a_stale_publication_can_link_fresh_copies_but_cannot_supply_a_definition():
    first = reading("Subtraction is an operation.", REFERENCE)
    second = reading("Subtraction is an arithmetic operation.", OTHER_REFERENCE)
    bridge = verified.SourceReading.from_material(
        "Subtraction is a mathematical operation.", UNRANKED, read_at="2000-01-01",
        canonical_url=REFERENCE, related_urls=(OTHER_REFERENCE,),
    )
    assert checked_passage_answer("Subtraction", (first, second, bridge)) is None


@pytest.mark.parametrize("second", [
    reading("Subtraction is a district of the old town.", OTHER_REFERENCE),                          # another class
    reading("Subtraction is an operation used to find the difference.", UNRANKED),                  # does not count
    reading("Subtraction is an operation used to find the difference.", "https://simple.wikipedia.org/wiki/Subtraction"),  # one publisher
])
def test_no_answer_without_two_counted_publishers_putting_it_in_one_class(second):
    first = reading("Subtraction is an operation that represents removal of objects from a collection.", REFERENCE)
    assert what_they_say_of_it("Subtraction", (first, second)) is None


def test_a_page_about_another_sense_is_not_read_for_a_qualified_name():
    sync = "Sync is a command that writes buffered data to disk."
    assert what_they_say_of_it("Sync (Unix)", (
        reading(sync + " It is part of Unix.", "https://en.wikipedia.org/wiki/Sync_(Unix)"),
        reading(sync + " Our cloud keeps teams together.", "https://www.britannica.com/technology/sync"),
    )) is None
    assert what_they_say_of_it("Sync (Unix)", (
        reading(sync + " It is part of Unix.", "https://en.wikipedia.org/wiki/Sync_(Unix)"),
        reading(sync + " Every Unix system has it.", "https://www.britannica.com/technology/sync"),
    )) is not None


def test_a_saved_definition_keeps_the_sense_witness_separate_from_the_quotation():
    from dataclasses import asdict, replace
    import json

    from core.epistemics.checked_answer import AnswerEvidence

    sync = "Sync is a command that writes buffered data to disk."
    name = "Sync (Unix)"
    answer = what_they_say_of_it(name, (
        reading(sync + " It is part of Unix.", REFERENCE),
        reading(sync + " Every Unix system has it.", OTHER_REFERENCE),
    ))
    assert answer is not None
    saved = AnswerEvidence.of(json.loads(json.dumps(asdict(answer))))
    assert saved.matches(name)
    assert saved.answer == sync
    first, second = saved.readings
    assert first.excerpt == sync and first.artifact["sense_words"] == ["Unix"]
    for edited in (
        replace(saved, answer="It synchronizes cloud backups."),
        replace(saved, question="Sync (Cloud)"),
        replace(saved, candidate="service"),
        replace(saved, readings=(first, first)),
        replace(saved, readings=(replace(first, artifact={**first.artifact, "sense_words": []}), second)),
        replace(saved, readings=(replace(first, artifact=None), replace(second, artifact=None))),
    ):
        assert not edited.matches(edited.question)


def test_a_page_that_names_a_kind_bears_out_one_that_names_what_it_is_a_kind_of():
    """MEASURED 20 December 2026: Wikipedia and Britannica each said what an octopus is, one in each spelling, and an
    inquiry of hers into the octopus ended with nothing."""
    answer = what_they_say_of_it("Octopus", (
        reading("An octopus is a soft-bodied, eight-limbed mollusc of the order Octopoda.", REFERENCE),
        reading("An octopus is a soft-bodied, eight-armed cephalopod mollusk.", OTHER_REFERENCE),
    ))
    assert answer is not None and answer.candidate in ("mollusc", "mollusk")
    answer = what_they_say_of_it("Subtraction", (
        reading("Subtraction is a process of taking one number away from another.", REFERENCE),
        reading("Subtraction is an operation that finds a difference.", OTHER_REFERENCE),
    ))
    assert answer is not None and answer.candidate == "process", "only one of them says it is an operation"


def test_the_more_particular_of_two_things_both_say_is_the_answer():
    animal = "https://www.si.edu/hummingbirds"
    answer = what_they_say_of_it("Hummingbird", (
        reading("Hummingbirds are the only vertebrates that hover.", animal),
        reading("Hummingbirds are birds native to the Americas.", REFERENCE),
        reading("Hummingbirds are small, vibrant birds.", OTHER_REFERENCE),
    ))
    assert answer is not None and answer.candidate == "bird"


def test_what_it_does_is_said_where_no_two_say_what_it_is():
    answer = what_they_say_of_it("Photosynthesis", (
        reading("Photosynthesis releases oxygen.", REFERENCE),
        reading("Photosynthesis is a system. Photosynthesis releases oxygen into the air.", OTHER_REFERENCE),
    ))
    assert answer is not None and answer.candidate == "release oxygen"


def test_a_sentence_is_read_past_its_brackets_and_quoted_with_them():
    page = "Granite (/ˈɡræn.ɪt/, GRAN-it) is a coarse-grained (phaneritic) rock [1]."
    assert classes(page, "Granite") == ["rock"]
    head, words, qualifier = thing_named("Granite")
    assert definitions_in(page, head, words, qualifier) == [("rock", page)]
