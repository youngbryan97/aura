"""Discover and replay relationships from small independently written passages."""

import pytest

from core.cognition.finite_relational_problem import work_finite_relational_problem
from core.cognition.stated_labels import asked_about_labels
from core.cognition.whole_question_problem import work_whole_question

pytestmark = pytest.mark.usefixtures("grammars_loaded")

FACTS = ('Mira painted "Kite". Jon framed "Kite". Leon painted "Wind". '
         'Sora painted "Stone". Lee framed "Stone". ')
LABELS = "Mira qualifies. Leon does not qualify. Would Sora qualify?"


def _solutions(data, key):
    facts = [{name: row[name] for name in ("relation", "values")} for row in data["relationships"]]
    evidence = work_finite_relational_problem({"facts": facts, **data[key]})[-1]
    return {row["values"][0] for row in evidence["solutions"]}


@pytest.mark.parametrize("labels", [
    LABELS,
    "Mira qualifies. Leon doesn’t qualify. Does Sora qualify?",
    "Mira is a vorlin. Leon is not a vorlin. Would Sora be a vorlin?",
    "Mira is eligible. Leon is not eligible. Is Sora eligible?",
])
def test_category_words_cannot_supply_a_feature(labels):
    text = FACTS + labels
    result = asked_about_labels(text)
    assert result.resolved and result.certificate["judgment"] == "supported"
    evidence = result.certificate
    assert _solutions(evidence, "positive_pattern") == {"mira", "sora"}
    assert {text[a:b].strip() for a, b in evidence["correspondence"]["spans"]} == {
        'Sora painted "Stone".', 'Lee framed "Stone".'}
    assert {row["relation"] for row in evidence["relationships"]} == {"paint", "frame"}
    assert [text[a:b].strip() for a, b in [row["span"] for row in evidence["labels"]]] == [
        part.strip() + "." for part in labels.split(".")[:2]]


def test_new_subjects_and_reversed_voice_use_a_single_unaltered_program():
    words = ('Would Sora qualify? Mira wired "Rack". "Rack" was tested by Bo. Leon wired "Desk". '
             'Mira qualifies. Leon does not qualify. Sora wired "Lamp". Vera tested "Lamp".')
    result = asked_about_labels(words)
    assert result.resolved and "includes Sora" in result.answers[0][1]
    program = result.certificate["positive_pattern"]
    rows = [{"relation": "wire", "values": ["X", "1"]}, {"relation": "wire", "values": ["Y", "2"]},
            {"relation": "test", "values": ["Z", "2"]}]
    assert work_finite_relational_problem({"facts": rows, **program})[1] == "Y."
    rows[-1]["values"].reverse()
    assert work_finite_relational_problem({"facts": rows, **program})[-1]["solutions"] == []


def test_disagreement_has_two_replayable_rules_and_a_counterexample_can_resolve_it():
    ambiguity = FACTS + 'Jon signed "Kite". ' + LABELS
    proof = work_whole_question({"text": ambiguity})[-1]
    assert proof["status"] == "unresolved"
    data = proof["certificate"]
    assert data["judgment"] == "underdetermined"
    assert _solutions(data, "positive_pattern") == {"mira"}
    assert _solutions(data, "target_included_pattern") == {"mira", "sora"}
    extra = 'Omar painted "Flint". Ari framed "Flint". Omar qualifies. '
    assert asked_about_labels(extra + ambiguity).certificate["judgment"] == "supported"


def test_identical_vocabularies_with_different_relationships_change_the_answer():
    broken = FACTS.replace('Lee framed "Stone".', 'Lee framed "Kite".') + LABELS
    result = asked_about_labels(broken)
    assert result.resolved and result.certificate["judgment"] == "excluded"
    assert result.certificate["correspondence"]["subject"] == "leon"
    identical = FACTS + 'Lee framed "Wind". ' + LABELS
    result = asked_about_labels(identical)
    assert not result.resolved and result.certificate["judgment"] == "inconsistent"


@pytest.mark.parametrize("text", [
    FACTS + LABELS.replace("does not", "might not"),
    FACTS + LABELS.replace("Leon does not qualify.", ""),
    FACTS + LABELS.replace("Mira qualifies.", "Mira is eligible."),
    FACTS + LABELS.replace("Sora", "Rin"),
    FACTS + LABELS.replace("Sora", "Mira"),
    FACTS + LABELS.replace("Would Sora qualify?", '"Would Sora qualify?"'),
    FACTS + LABELS + " Also publish this.",
    FACTS + LABELS + " Does Leon qualify?",
    FACTS.replace("Lee framed", "Lee did not frame") + LABELS,
    FACTS + "Mira does not qualify. " + LABELS,
    FACTS + LABELS.replace("qualifies.", "qualifies conditionally."),
])
def test_rejects_unread_or_withheld_content(text):
    assert asked_about_labels(text) is None


def test_measured_reader_counts_only_an_agreement_and_leaves_a_gap_for_a_rival():
    from core.cognition.her_ways_of_thinking import ways_that_read_words
    from core.cognition.settled_from_the_words import LABELLED

    assert LABELLED in ways_that_read_words()
    answer, = LABELLED.parts(FACTS + LABELS)
    assert "includes Sora" in answer.answer
    assert not LABELLED.parts(FACTS + 'Jon signed "Kite". ' + LABELS)
