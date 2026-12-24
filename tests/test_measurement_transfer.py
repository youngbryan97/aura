"""Transfer a frozen rule through two independently worded measurement frames."""
import pytest

from core.cognition.observation_prediction import (
    continue_observations,
    predict_from_observations,
    read_observation_prediction,
)
from core.cognition.worked_apart import passes_required_replay
from tests.test_prose_observations import REFERENCE

SOURCE = (
    "With 8 arrivals and 3 departures, the log shows 5 changes. "
    "The log shows -5 changes with 9 departures and 4 arrivals. "
    "With 7 departures, 10 arrivals, the log shows 3 changes. "
    "The log shows 3 changes with 5 arrivals and 2 departures. "
    "With 2 arrivals and 4 departures, the log shows -2 changes. "
    "With 3 arrivals and -1 departures, the log shows 4 changes."
)
NEW = (
    "For 3 losses and 10 gains, the gauge shows 7 points. "
    "The gauge shows -4 points for 3 gains and 7 losses."
)
QUERY = "13 gains. 15—sorry, 16 losses. How many points?"
ASK = "How many points does the gauge show for 13 gains and 16 losses?"
TRANSFERRED_MEASUREMENTS = f"{SOURCE} {NEW} {QUERY}"


@pytest.mark.parametrize("reference", [SOURCE, REFERENCE])
@pytest.mark.parametrize("query", [ASK, QUERY, "Think of marks as points. 13 gains. 16 losses. How many marks?"])
def test_the_source_freezes_before_the_sparse_rewording_is_interpreted(reference, query):
    target = f" {NEW} {query}"
    assert read_observation_prediction(target) is None
    text = reference + target
    given = read_observation_prediction(text)
    assert given
    prediction = predict_from_observations(given)
    _, answer, explanation, proof = prediction
    assert answer == "-3" and proof["matching_orders"] == [[1, 0]]
    assert len(proof["observation_receipts"]) == 8
    assert proof["reference_end"] == len(reference)
    assert proof["reverse_execution_sha256"]
    assert text[slice(*proof["reading"]["question_span"])] == (query.split(". ", 1)[-1] if query.startswith("Think") else query)
    assert ("15 → 16" in explanation) == (query == QUERY)
    assert ("marks" in explanation) == query.startswith("Think")
    assert [text[a:b] for a, b in proof["reading"]["value_spans"][1]] == ["7", "3", "-4"]
    assert passes_required_replay("prediction from observations", given, prediction)
    if reference == SOURCE:
        evidence = proof["source_reading"]
        assert [text[a:b] for a, b in evidence["value_spans"][1]] == ["4", "9", "-5"]
        evidence["value_spans"][1].reverse()
    else:
        proof["reading"]["value_spans"][1].reverse()
    assert not passes_required_replay("prediction from observations", given, prediction)


def test_a_measurement_reopens_with_the_same_support_and_fresh_question_spans():
    prior = f"{SOURCE} {NEW} {QUERY}"
    frozen = predict_from_observations({"text": prior})[3]["source_artifact"]
    again = continue_observations(prior, "21 gains. 9 losses. How many points?")
    assert again and "sorry" not in again
    _, answer, _, proof = predict_from_observations({"text": again})
    assert answer == "12" and proof["source_artifact"] == frozen
    bad = prior.replace("-4 points", "4 points")
    failed = predict_from_observations({"text": bad})[3]
    assert failed["status"] == "unresolved" and failed["source_artifact"] == frozen
    assert failed["matching_orders"] == []


@pytest.mark.parametrize(("old", "new"), [
    ("losses", "arrivals"), ("points", "arrivals"), ("gains", "changes"),
    ("10 gains", "10 losses"), ("3 gains", "at most 3 gains"), ("-4 points", "-4 or -3 points"),
    ("shows -4", "never shows -4"), ("13 gains", "13 watts"),
])
def test_a_renaming_cannot_change_shared_roles_or_drop_conditions(old, new):
    text = SOURCE + " " + (NEW + " " + QUERY).replace(old, new)
    assert predict_from_observations({"text": text})[3]["status"] == "unresolved"


@pytest.mark.parametrize(("phrase", "expected"), [
    ("Think of arrivals as losses. 13 gains. 16 arrivals. How many points?", None),
    ("Think of departures as losses. 13 gains. 16 departures. How many points?", -3),
    ("Think of arrivals as points. 13 gains. 16 losses. How many arrivals?", None),
    ("Think of changes as gains. 13 changes. 16 losses. How many points?", None),
])
def test_an_analogy_constrains_both_the_source_and_the_new_measurements(phrase, expected):
    proof = predict_from_observations({"text": f"{SOURCE} {NEW} {phrase}"})[3]
    assert proof.get("result") == expected


@pytest.mark.parametrize("position", range(3))
def test_the_target_question_can_interrupt_the_new_samples_but_never_become_support(position):
    samples = [item + "." for item in NEW.removesuffix(".").split(". ")]
    samples.insert(position, QUERY)
    text = SOURCE.replace("8 arrivals", "6—sorry, 8 arrivals") + " " + " ".join(samples)
    result = predict_from_observations({"text": text})
    assert result[1] == "-3"
    assert "6 → 8" in result[2] and "15 → 16" in result[2]
    assert text[slice(*result[3]["reading"]["question_span"])] == QUERY
    assert passes_required_replay("prediction from observations", {"text": text}, result)


def test_transfer_is_independent_of_entity_names_statement_order_and_the_position_of_the_question():
    from itertools import product

    # Positional alignment gives the opposite sign in half these cases.
    for noun, verb, outcome in (("tank", "holds", "liters"), ("processor", "records", "cycles")):
        for orientation, first, second, where in product(range(2), range(2), range(2), range(3)):
            clauses = []
            for i, (a, b) in enumerate(((10, 3), (3, 7))):
                pair = [f"{a} added", f"{b} removed"]
                if (first, second)[i]:
                    pair.reverse()
                condition = "given " + " and ".join(pair)
                report = f"the {noun} {verb} {a - b} {outcome}"
                words = (condition + ", " + report) if orientation == i else (report + " " + condition)
                clauses.append(words.capitalize() + ".")
            clauses.insert(where, f"8 removed. 19 added. How many {outcome}?")
            case = {"text": SOURCE + " " + " ".join(clauses)}
            guess = predict_from_observations(case)
            assert guess[1] == "11", case
            assert guess[3]["matching_orders"] == ([[1, 0]] if first else [[0, 1]])
            assert passes_required_replay("prediction from observations", case, guess)


def _repeated(frame):
    examples = [(8, 3, 5), (4, 9, -5), (10, 7, 3), (5, 2, 3), (2, 4, -2), (3, -1, 4)]
    return " ".join(frame.format(*values) + "." for values in examples) + " " + frame.format(16, 13, "how many") + "?"


@pytest.mark.parametrize("text", [
    _repeated("When the trim is {} and the trim is {}, the net is {}"),
    _repeated("With {} bolts and {} bolts, the rack holds {} gears"),
    _repeated("The trim is {}. The trim is {}. The net is {}"),
    _repeated("The trim is {} and the trim is {}. The net is {}"),
    _repeated("{} marks and {} marks, yielding {} marks"),
    _repeated("For {} bolts and {} pins, the rack may hold {} gears"),
    SOURCE + " For 3 losses and 10 losses, the gauge shows 7 points. "
    "For 7 losses and 3 losses, the gauge shows -4 points. For 16 losses and 13 losses, the gauge shows how many points?",
    SOURCE + " " + NEW.replace("shows", "may show") + " " + QUERY,
    SOURCE + " " + NEW.replace("shows", "could show") + " " + QUERY,
])
def test_positional_alignment_cannot_turn_denied_measurement_roles_into_inputs(text):
    assert read_observation_prediction(text) is None
    proof = predict_from_observations({"text": text})[3]
    assert proof["status"] == "unresolved" and "result" not in proof


def test_identical_units_are_allowed_when_their_roles_are_different():
    text = _repeated("With {} incoming bolts and {} outgoing bolts, the rack shows {} bolts")
    proof = predict_from_observations({"text": text})[3]
    assert proof["result"] == 3
    assert proof["reading"]["schema"] == "aura.aligned_measurements.v1"


def test_a_container_and_a_question_do_not_assert_possibilities_as_data():
    text = _repeated("With {} incoming bolts and {} outgoing bolts, the can holds {} bolts")
    assert predict_from_observations({"text": text})[3]["result"] == 3
    text = REFERENCE + " When the supply is 16 and the trim is 13, what would be the margin?"
    assert predict_from_observations({"text": text})[3]["result"] == 3


SOURCE_QUESTION = "How many changes does the log show with 7 arrivals and 2 departures?"


@pytest.mark.parametrize("position", range(3))
def test_a_checked_source_can_be_reused_without_its_old_prediction(position):
    samples = [line + "." for line in NEW.removesuffix(".").split(". ")]
    samples.insert(position, QUERY)
    followup = " ".join(samples)
    prior = f"{SOURCE} {SOURCE_QUESTION}"
    assert continue_observations(prior, followup, allow_new_frame=False) is None
    combined = continue_observations(prior, followup)
    assert combined and SOURCE_QUESTION not in combined
    result = predict_from_observations({"text": combined})
    assert result[1] == "-3"
    proof = result[3]
    assert len(proof["observation_receipts"]) == 8
    assert proof["reference_end"] == len(SOURCE)
    assert passes_required_replay("prediction from observations", {"text": combined}, result)
    next_query = "21 gains. 9 losses. How many points?"
    again = continue_observations(combined, next_query)
    assert again
    result = predict_from_observations({"text": again})
    assert result[1] == "12" and result[3]["source_artifact"] == proof["source_artifact"]
    assert continue_observations(combined, "The gauge shows 1 points for 8 gains and 7 losses. " + next_query) is None


@pytest.mark.parametrize(("revision", "expected"), [
    ("What if 11 losses instead?", 2),
    ("Wait, 19 gains instead.", 3),
    ("same except for 4 losses?", 9),
    ("What if the losses were 12?", 1),
    ("What if 10—sorry, 11 losses instead?", 2),
    ("11 looses instead?", None),
    ("11 losses", None),
    ("“What if 11 losses instead?”", None),
    ("What if 11 points instead?", None),
    ("What if 11 losses and 12 gains instead?", 1),
    ("Same except losses were 9 and gains were 17?", 8),
    ("What if 11 losses or 12 gains?", None),
    ("What if 11 losses and 12 losses?", None),
    ("What if 11 losses and 12 points?", None),
    ("What if 11 losses instead? Also publish the result.", None),
])
def test_revisions_change_only_the_named_inputs(revision, expected):
    assert continue_observations(TRANSFERRED_MEASUREMENTS, revision) is None
    amended = continue_observations(TRANSFERRED_MEASUREMENTS, revision, allow_input_revision=True)
    if expected is None:
        assert amended is None
        return
    assert amended and amended.startswith(f"{SOURCE} {NEW} ")
    before = predict_from_observations({"text": TRANSFERRED_MEASUREMENTS})[3]
    result = predict_from_observations({"text": amended})
    assert result[1] == str(expected)
    assert result[3]["source_artifact"] == before["source_artifact"]
    assert passes_required_replay("prediction from observations", {"text": amended}, result)
