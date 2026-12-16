from types import SimpleNamespace

import pytest

from core.conversation.request_coverage import unanswered_question_parts
from core.language.word_forms import matching_word_forms


@pytest.mark.parametrize(("requested", "observed"), [
    ("correcting", "corrected"),
    ("restarting", "restarted"),
    ("recovering", "recovered"),
    ("transactions", "transaction"),
])
def test_grammatical_forms_share_an_anchor(requested, observed):
    assert matching_word_forms({requested}, {observed}) == {requested}


def test_live_correction_answer_already_covers_the_reason():
    contract = SimpleNamespace(
        requires_single_reply_coverage=True, numbered_parts=0,
        question_segments=(
            "what did you get wrong before the replacement recommendation",
            "what was my reason for correcting you?",
        ),
    )
    answer = (
        "I suggested The Tell-Tale Heart by Edgar Allan Poe as your reading-group "
        "pick, and you corrected me because it's a short story, not the novel "
        "you asked for. I then replaced it with Gone Girl by Gillian Flynn."
    )
    assert unanswered_question_parts(answer, contract) == []
    assert "what was my reason for correcting you?" in unanswered_question_parts(
        "I made the wrong replacement recommendation.", contract
    )


def test_unrelated_words_do_not_supply_evidence():
    assert matching_word_forms({"correcting", "reason"}, {"weather", "sunny"}) == set()


def test_deictic_followup_does_not_require_repeating_grammatical_scaffolding():
    contract = SimpleNamespace(
        requires_single_reply_coverage=True, numbered_parts=0,
        question_segments=("What did you get wrong before that", "what was my reason for correcting you?"),
    )
    answer = "I recommended a short story. You corrected me because you wanted a novel."
    assert unanswered_question_parts(answer, contract) == []
    assert unanswered_question_parts("The weather is sunny.", contract)


@pytest.mark.parametrize("comparison", [">= 6 m", "≥ 600 cm", ">= 3/500 km"])
def test_a_refuted_physical_guarantee_is_an_answer(comparison):
    shape = SimpleNamespace(
        requires_single_reply_coverage=True, numbered_parts=0,
        question_segments=("Can we guarantee at least 6 metres?", "Give the range"),
    )
    assert not unanswered_question_parts(
        f"The range is [5, 7] m. The claim that the result is {comparison} is refuted by 5 m.", shape,
    )


@pytest.mark.parametrize("comparison", [">= 6 s", ">= 6 m/s", ">= 6 m²", ">= 7 m", "< 6 m"])
def test_different_dimension_or_threshold_does_not_answer_the_guarantee(comparison):
    shape = SimpleNamespace(
        requires_single_reply_coverage=True, numbered_parts=0,
        question_segments=("Can we guarantee at least 6 metres?", "Give the range"),
    )
    assert unanswered_question_parts(f"The range is bounded. The guarantee is {comparison}.", shape)


@pytest.mark.parametrize("answer", [
    "The range is [5, 7] m. We cannot guarantee reaching 6 m because 5 m is attainable.",
    "The range is [500, 700] cm. Since it can be as low as 500 cm, reaching 0.006 km is uncertain.",
    "The range is [5, 7] m, so we cannot promise at least six metres because 5 m is attainable.",
])
def test_an_interval_and_the_same_threshold_cover_a_measured_question(answer):
    from core.runtime.structured_input import analyze_prompt_shape

    shape = analyze_prompt_shape("Can we promise at least 6 metres? Give the range.")
    assert unanswered_question_parts(answer, shape) == []


@pytest.mark.parametrize("answer", [
    "The range is [5, 7] s. We cannot guarantee reaching 6 m.",
    "The range is [5, 7] m. The other batch spans [8, 12] m and the cutoff is 6 m.",
    "The range is [5, 7] m. The cutoff mentioned in the notes is 7 m.",
    "The range is [5, 7] m. The rate never reaches 6 m/s.",
])
def test_without_a_unique_compatible_interval_the_threshold_stays_open(answer):
    from core.runtime.structured_input import analyze_prompt_shape

    shape = analyze_prompt_shape("Can we promise at least 6 metres? Give the range.")
    assert "Can we promise at least 6 metres?" in unanswered_question_parts(answer, shape)


def test_physical_threshold_reads_irregular_unit_plural_across_a_conditional_question():
    from core.runtime.structured_input import analyze_prompt_shape

    shape = analyze_prompt_shape(
        "If I use three spools, can I be sure at least 18 feet will remain? "
        "What is a simple way to label the leftover cord?"
    )
    answer = (
        "No, the range of cord left is 16 to 36 feet. You cannot guarantee 18 feet. "
        "Label each spool with its measured length so a volunteer can check the cord without unwinding it."
    )
    assert unanswered_question_parts(answer, shape) == []
    wrong_dimension = answer.replace("feet", "seconds")
    assert "If I use three spools, can I be sure at least 18 feet will remain?" in unanswered_question_parts(
        wrong_dimension, shape,
    )
