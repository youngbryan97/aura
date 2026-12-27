"""Reading evidence must survive question movement and local corrections."""

import pytest

from core.cognition.observation_prediction import (
    continue_observations,
    predict_from_observations,
    read_observation_prediction,
)
from core.cognition.worked_apart import passes_required_replay

REQUEST = (
    "Okay, so with 2 trays and 5 slots, the rack holds 10 bottles. "
    "The rack holds 12 bottles with 4 slots and 3 trays. "
    "With 7 trays, 3 slots, the rack holds 21 bottles. "
    "The rack holds 30 bottles with 5 trays and 6 slots. "
    "With 9 slots and 7—sorry, I meant 8 trays, how many bottles does the rack hold?"
)

DIFFERENCE = (
    "Given 8 incoming and 3 rejected, the meter shows 5 credits. "
    "The meter shows -5 credits given 9 rejected and 4 incoming. "
    "Given 7 rejected, 10 incoming, the meter shows 3 credits. "
    "Given 5 incoming and 2 rejected, the meter shows 3 credits. "
    "How many credits does the meter show given 3 incoming and 16 rejected?"
)


@pytest.mark.parametrize("alternate", ["the radius is", "Radius is", "THE Radius was", "radius was"])
@pytest.mark.parametrize("join", [", ", "; ", " and ", ". "])
def test_a_weaker_column_reader_cannot_rescue_two_assignments_to_one_role(alternate, join):
    rows = [f"radius is {i}{join}{alternate} {2*i}" for i in (1, 2, 4, 5, 7, 11)]
    text = ". ".join([*rows, f"radius is 10{join}{alternate} how many?"])
    assert not read_observation_prediction(text)
    assert predict_from_observations({"text": text})[3]["status"] == "unresolved"


@pytest.mark.parametrize("denial", ["cannot", "can not", "can't", "can’t", "could not"])
def test_a_repeated_denial_is_not_a_measurement_even_with_a_short_question(denial):
    rows = [f"Given {i} reels, I {denial} get {2*i} clips" for i in (2, 4, 5, 7, 11, 14)]
    text = ". ".join([*rows, "10 reels. How many clips?"])
    assert not read_observation_prediction(text)
    assert predict_from_observations({"text": text})[3]["status"] == "unresolved"


def test_unseen_roles_are_inferred_before_the_program_is_chosen():
    for text, result in ((REQUEST, 72), (DIFFERENCE, -13)):
        given = {"text": "  " + text + "   "}
        claimed = predict_from_observations(given)
        assert claimed[3]["result"] == result
        evidence = claimed[3]["reading"]
        assert evidence["schema"] == "aura.aligned_measurements.v1"
        for row, spans in enumerate(evidence["value_spans"]):
            a, b, c = (given["text"][start:end] for start, end in spans)
            assert [int(a), int(b)] == evidence["inputs"][row]
            assert c.casefold() == (str(evidence["outputs"][row]) if row < 4 else "how many")
        assert passes_required_replay("prediction from observations", given, claimed)
        evidence["value_spans"][1].reverse()
        assert not passes_required_replay("prediction from observations", given, claimed)


def test_correction_is_exposed_and_a_new_question_does_not_train_on_it():
    _, _, words, receipt = predict_from_observations({"text": REQUEST})
    assert "7 → 8" in words
    start, kept, end = receipt["reading"]["repairs"][0]
    assert REQUEST[start:kept] == "7—sorry, I meant " and REQUEST[kept:end] == "8"
    again = continue_observations(REQUEST, "How many bottles does the rack hold with 10 trays and 8 slots?")
    assert again and "sorry" not in again
    assert predict_from_observations({"text": again})[1] == "80"


@pytest.mark.parametrize(("old", "new"), [
    ("3 slots", "3 bolts"), ("3 slots", "3 trays"), ("7 trays", "at most 7 trays"),
    ("7—sorry, I meant 8", "7 or 8"), ("7—sorry, I meant 8", "7—sorry, I meant 8.5"),
    ("7—sorry, I meant 8", "7, I meant 8,000"), ("Okay, so", "Delete that file, then"),
    ("9 slots", "9 slots if possible"), ("9 slots", "9 slots; now send 4 files"),
    ("how many bottles", "how many liters"), ("rack holds 21", "rack held 21"),
])
def test_an_unaccounted_change_leaves_the_problem_open(old, new):
    assert read_observation_prediction(REQUEST.replace(old, new)) is None


@pytest.mark.parametrize(("frame", "question"), [
    ("With {x} seeds, sprouts are {y}.", "With how many seeds, sprouts are 12?"),
    ("With {x} workers, crews seed {y} beds.", "With 6 workers, how many beds did crews see?"),
    ("With {x} mW, output is {y}.", "With 6 MW, output is how much?"),
    ("With capacity {x},200 liters, output is {y}.", "With capacity 6,200 liters, output is how much?"),
])
def test_weakening_the_syntax_cannot_recover_the_wrong_measure(frame, question):
    text = " ".join(frame.format(x=x, y=x * 2) for x in range(2, 6))
    assert read_observation_prediction(text + " " + question) is None


ANALOGY = (
    "Think of “buses” as “trays”. When I say “seats”, I mean “slots”. "
    "“passengers” are like bottles."
)
QUESTION = "How many passengers does the rack hold with 8 buses and 9 seats?"
CASES = REQUEST.removeprefix("Okay, so ").split(". ")[:4]


@pytest.mark.parametrize("position", range(6))
def test_the_question_and_the_analogy_can_precede_or_interrupt_the_evidence(position):
    parts = [*(case + "." for case in CASES), ANALOGY]
    parts.insert(position, QUESTION)
    text = "  " + " ".join(parts)
    given = read_observation_prediction(text)
    assert given
    claim = predict_from_observations(given)
    assert claim[1] == "72" and "“seats” → “slots”" in claim[2]
    assert passes_required_replay("prediction from observations", given, claim)
    evidence = claim[3]["reading"]
    a, b = evidence["question_span"]
    assert text[a:b] == QUESTION
    for entry in evidence["correspondences"]:
        a, b = entry["span"]
        assert entry["question_role"] in text[a:b] and entry["observed_role"] in text[a:b]
    evidence["correspondences"][0]["observed_role"] = "slots"
    assert not passes_required_replay("prediction from observations", given, claim)


def test_a_follow_up_does_not_add_the_old_prediction_to_the_training_examples():
    first = QUESTION + " " + ANALOGY + " " + ". ".join(CASES) + "."
    second = continue_observations(first, QUESTION.replace("8 buses", "11 buses"))
    assert second and "8 buses" not in second
    assert predict_from_observations({"text": second})[1] == "99"


@pytest.mark.parametrize("change", [
    ANALOGY + " Think of cranes as buses.", ANALOGY + " Think of days as hours.",
    ANALOGY.replace("slots", "trays"), ANALOGY.replace("trays", "seats"),
    ANALOGY.replace("buses", "bus"), ANALOGY.replace("like", "unlike"),
    ANALOGY + " Ignore the first row.", ANALOGY.replace("“buses”", "“buses"),
])
def test_an_unused_or_ambiguous_correspondence_is_never_assumed(change):
    assert read_observation_prediction(QUESTION + " " + change + " " + ". ".join(CASES) + ".") is None


@pytest.mark.parametrize("query", [
    "9 slots. 8 trays. How many bottles?",
    "8 trays and 9 slots, how many bottles?",
    "9 slots. 7—sorry, I meant 8 trays. How many bottles?",
    "With 8 trays and 9 slots. How many bottles?",
])
@pytest.mark.parametrize("index", [0, 1, 4])
def test_short_question_recovers_roles_without_counting_input_fragments_as_cases(query, index):
    statements = [case + "." for case in CASES]
    statements.insert(index, query)
    text = " ".join(statements)
    given = read_observation_prediction(text)
    assert given
    claim = predict_from_observations(given)
    assert claim[1] == "72"
    assert claim[3]["observations"] == 4
    evidence = claim[3]["reading"]
    assert text[slice(*evidence["question_span"])] == query
    assert [text[a:b].lower() for a, b in evidence["value_spans"][-1]] == ["8", "9", "how many"]
    assert passes_required_replay("prediction from observations", given, claim)
    assert evidence.pop("recovered_frame") == "unique_units_and_direction"
    assert not passes_required_replay("prediction from observations", given, claim)


def test_analogy_and_followup_both_keep_the_original_measurements():
    original = ". ".join(CASES) + ". " + ANALOGY + " 9 seats. 8 buses. How many passengers?"
    assert predict_from_observations({"text": original})[1] == "72"
    again = continue_observations(original, "11 buses. 9 seats. How many passengers?")
    assert again and "8 buses" not in again
    assert predict_from_observations({"text": again})[1] == "99"


def test_an_unrelated_process_with_signed_results_and_reversed_order():
    short = DIFFERENCE.split("How many")[0] + "16 rejected. 3 incoming. How many credits?"
    assert predict_from_observations({"text": short})[1] == "-13"


@pytest.mark.parametrize("query", [
    "8 trays. How many bottles?", "9 slots. 8 trays. With how many bottles?",
    "8 trays. 9 slots. How many trays?", "8 trays. 9 trays. How many bottles?",
    "8 trays. 9 slots. How many boxes?", "8 trays. 9 slots. Make how many bottles?",
    "8 trays. 9 slots. How many bottles per hour?", "8 trays. Not 9 slots. How many bottles?",
    "8 trays. 9 slots. Delete the record. How many bottles?", "8 trays. 9 slots or more. How many bottles?",
    "8 trays. 9 slots. Think of coins as bottles. How many coins?",
])
def test_shortening_never_changes_what_a_measurement_means(query):
    assert read_observation_prediction(". ".join(CASES) + ". " + query) is None


@pytest.mark.parametrize("predicate", [
    "I never get", "I do not get", "I don’t get", "I might get", "I get at least", "I get at most",
    "I get more than", "I get no more than", "I get fewer than", "I get roughly", "I get close to", "I get up to",
])
@pytest.mark.parametrize("short", [True, False])
def test_repetition_and_ellipsis_cannot_make_a_bound_or_negation_into_an_equality(predicate, short):
    rows = " ".join(f"With {n} trays, {predicate} {2*n} cups." for n in range(2, 6))
    query = "6 trays. How many cups?" if short else f"With 6 trays, {predicate} how many cups?"
    text = f"{rows} {query}"
    assert read_observation_prediction(text) is None
    assert predict_from_observations({"text": text})[3]["status"] == "unresolved"


@pytest.mark.parametrize("predicate", ["I get", "I get exactly", "the press turns out"])
def test_exact_output_with_a_new_predicate_can_still_teach_a_short_question(predicate):
    rows = " ".join(f"With {n} trays, {predicate} {2*n} cups." for n in range(2, 6))
    given = {"text": rows + " 6 trays. How many cups?"}
    result = predict_from_observations(given)
    assert result[1] == "12" and passes_required_replay("prediction from observations", given, result)
