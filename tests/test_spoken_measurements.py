"""Follow one measured value through an exact reading, proof and correction."""
import json

import pytest

from core.cognition.native_problem import read_native_request
from core.cognition.observation_prediction import (
    continue_observations,
    measurement_reply,
    predict_from_observations,
    read_input_revision,
)
from core.cognition.worked_apart import passes_required_replay
from core.learning.measurement_words import measurement_text
from core.learning.observed_procedure import (
    verifies_observed_procedure_source,
    work_observed_procedure,
)
from core.learning.prose_observations import named_value_spans, read_named_values, reported_value

PAIRS = (
    "The relay draves minus three to nine and four to sixteen. "
    "It draves zero to zero, five to twenty-five. What does it drave minus seven to?"
)
LOG = (
    "(supply, loss) -> balance:\n"
    "(seven, three) gave four, minus two from (5, seven). "
    "(minus three, nine) → minus twelve; six for (one, minus five)."
)
QUERY = " What's the balance with loss six and supply minus four?"
NOTES = (
    "When the charge is twelve and bias is one, the flux is eleven. "
    "The flux was negative seven when the bias was eight and charge was one. "
    "When the charge was eight and bias was two, the flux was six. "
    "When bias is three and the charge is eleven, the flux is eight."
)


def checked(text):
    task = json.loads(read_native_request(text))
    assert task["inputs"]["text"] == text
    reply = predict_from_observations(task["inputs"])
    assert reply[3]["status"] == "proved", reply[2]
    assert passes_required_replay(task["backend"], task["inputs"], reply)
    return reply[3]


def test_unfamiliar_predicate_keeps_report_and_query_spans():
    proof = checked(PAIRS)
    assert proof["result"] == 49
    evidence = proof["reading"]
    assert [PAIRS[a:b] for row in evidence["value_spans"] for a, b in row] == [
        "minus three", "nine", "four", "sixteen", "zero", "zero", "five", "twenty-five",
    ]
    assert PAIRS[slice(*evidence["question_input"])] == "minus seven"
    revised = continue_observations(PAIRS, "What if the input were eight?", allow_input_revision=True)
    assert revised == PAIRS.replace("minus seven", "8")
    assert checked(revised)["result"] == 64


def test_table_reports_retain_source_spans_in_declared_order():
    source = LOG + QUERY
    receipt = checked(source)
    assert receipt["result"] == -10
    evidence = receipt["reading"]
    assert source[slice(*evidence["question_span"])].strip() == QUERY.strip()
    assert [source[a:b] for a, b in evidence["value_spans"][-1]] == ["minus four", "six", "balance"]
    assert [source[a:b] for a, b in evidence["value_spans"][1]] == ["5", "seven", "minus two"]
    changed = continue_observations(source, "What if loss were twenty two?", allow_input_revision=True)
    assert changed == LOG + QUERY.replace("six", "22")
    assert checked(changed)["result"] == -26


def test_input_correction_preserves_an_internal_conjunction_and_distinct_roles():
    source = NOTES + " What is the flux when charge is one hundred and six and bias is two?"
    assert checked(source)["result"] == 104
    revision = "What if the charge were twenty three and bias were minus six?"
    revised = continue_observations(source, revision, allow_input_revision=True)
    assert revised == NOTES + " What is the flux when charge is 23 and bias is -6?"
    _, _, ask, proof = predict_from_observations({"text": revised})
    assert proof["status"] == "unresolved"
    proposal = proof["proposed_observation"]
    bias, charge = proposal["inputs"]
    assert proposal["fields"] == ["bias", "charge"] and bias < 0
    for observed, answer in [(charge - bias, 29), (charge - abs(bias), 17)]:
        updated = measurement_reply(revised, ask, observed)
        assert checked(updated)["result"] == answer
    assert continue_observations(source, "What if charge were nearly five?", allow_input_revision=True) is None


@pytest.mark.parametrize("source, inputs, expected", [
    (NOTES, "Bias is twenty, charge is minus fifteen.", -35),
    (LOG, "loss=negative eight, supply=seventy three", 81),
])
def test_fresh_inputs_to_kept_procedures(source, inputs, expected):
    status, why, record = work_observed_procedure(source, "observed", apply=False)
    assert status == "checked", why
    assert verifies_observed_procedure_source(source, "observed", record, apply=False, retained_artifact=None)
    status, why, result = work_observed_procedure(inputs, "fresh", apply=True, retained_artifact=record)
    assert status == "checked" and result["result"] == expected, why
    assert verifies_observed_procedure_source(inputs, "fresh", result, apply=True, retained_artifact=record)
    assert not verifies_observed_procedure_source(
        inputs.replace("eight", "nine").replace("fifteen", "sixteen"), "fresh", result,
        apply=True, retained_artifact=record,
    )


@pytest.mark.parametrize("words", [
    "three point seven", "five or seven", "about seven", "seven or so", "at least seven", "seven and a half",
    "seven through nine", "seven to nine", "seven/two", "seven.2", "5.seven", "seven.two", "seven-ish",
    "seven and eight", "seven, save it", "minus minus seven", "‘seven’", "seven hundred million billion",
])
def test_uncertainty_ranges_denials_and_mixed_literals_do_not_become_observations(words):
    assert reported_value(words) is None
    assert read_native_request(PAIRS.replace("nine", words)) is None


def test_no_partial_spans_and_no_approximate_claims():
    view = measurement_text("a: twenty-seven, b: 100")
    assert view.text == "a: 27, b: 100"
    with pytest.raises(ValueError):
        view.span((3, 4))
    assert reported_value("I measured [eight, minus three, one hundred and six].") == (8, -3, 106)
    assert read_native_request(LOG.replace("gave four", "gave about four") + QUERY) is None
    assert read_native_request(PAIRS.replace("relay", "relay might")) is None


def test_cardinal_labels_and_hundreds_conjunctions_do_not_change_fields():
    text = "sensor one is seventy-three and sensor two is minus one hundred and three"
    assert read_named_values(text) == {"sensor one": 73, "sensor two": -103}
    intervals = named_value_spans(text)
    assert text[slice(*intervals["sensor two"])] == "minus one hundred and three"
    assert read_input_revision("What if sensor one were a hundred and two?") == {"sensor one": 102}
    assert reported_value("I got a thousand and five.") == 1005
    assert reported_value("I got a seven.") is None


def test_words_across_a_sparse_transfer_address_the_original_turn():
    source = (
        "With eight arrivals and three departures, the log shows five changes. "
        "The log shows negative five changes with nine departures and four arrivals. "
        "With seven departures, ten arrivals, the log shows three changes. "
        "The log shows three changes with five arrivals and two departures. "
        "With two arrivals and four departures, the log shows minus two changes. "
        "With three arrivals and minus one departures, the log shows four changes."
    )
    target = (
        " For three losses and ten gains, the gauge shows seven points. "
        "The gauge shows minus four points for three gains and seven losses. "
        "Think of marks as points. Thirteen gains. Sixteen losses. How many marks?"
    )
    text = source + target
    proof = checked(text)
    assert proof["result"] == -3 and proof["reference_end"] == len(source)
    reading = proof["reading"]
    assert text[slice(*reading["question_span"])] == "Thirteen gains. Sixteen losses. How many marks?"
    assert text[slice(*reading["correspondences"][0]["span"])] == "Think of marks as points."
    assert [text[a:b] for a, b in reading["value_spans"][1]] == ["seven", "three", "minus four"]
    assert [text[a:b] for a, b in proof["source_reading"]["value_spans"][1]] == [
        "four", "nine", "negative five",
    ]
    assert read_native_request(text.replace("eight arrivals", "roughly eight arrivals")) is None


EXAMPLE = (
    "Hey, in room nine the operator fills two molds. Each holds five tiles. The rack carries ten tiles. "
    "in room 9 the operator fills three molds. Each holds four tiles. The rack carries twelve tiles. "
    "in room nine the operator fills seven molds. Each holds 3 tiles. The rack carries twenty-one tiles. "
    "in room 9 the operator fills five molds. Each holds six tiles. The rack carries thirty tiles. "
    "in room nine the operator fills fourteen — sorry, I meant eight molds. Each holds nine tiles. "
    "The rack carries how many tiles?"
)


def test_passage_tracks_spoken_values_and_the_authorized_correction():
    proof = checked(EXAMPLE)
    assert proof["result"] == 72
    reading = proof["reading"]
    assert [EXAMPLE[a:b] for a, b in reading["value_spans"][-1]] == ["nine", "eight", "nine", "how many"]
    (start, kept, end), = reading["repairs"]
    assert EXAMPLE[start:kept] == "fourteen — sorry, I meant "
    assert EXAMPLE[kept:end] == "eight"
    assert EXAMPLE[:reading["opening_end"]] == "Hey,"


@pytest.mark.parametrize("change", [
    ("fourteen — sorry, I meant eight", "fourteen or eight"),
    ("fourteen — sorry, I meant eight", "fourteen — maybe eight"),
    ("fills seven", "fills around seven"),
    ("holds 3 tiles", "does not hold three tiles"),
    ("fourteen — sorry, I meant eight", "fourteen — sorry, I meant fourteen"),
    ("Hey,", "Just kidding,"),
    ("Hey,", "Mira said,"),
    ("carries how many tiles?", "carries how many tiles? Also turn off the machine."),
])
def test_unaccounted_material_cannot_supply_numeric_readings(change):
    text = EXAMPLE.replace(*change)
    assert read_native_request(text) is None


def test_a_followup_replaces_one_unambiguous_value_in_the_checked_case():
    followup = "Wait, thirteen instead of eight?"
    revised = continue_observations(EXAMPLE, followup, allow_input_revision=True)
    assert revised == EXAMPLE.replace("fourteen — sorry, I meant eight", "13")
    assert checked(revised)["result"] == 117
    assert continue_observations(EXAMPLE, followup) is None
    for words in (
        "Thirteen instead of nine?", "Thirteen instead of fourteen?",
        "Thirteen instead of ten?", "Thirteen instead of eight and close the page.",
        "Roughly thirteen instead of eight?", "“Thirteen instead of eight?”",
    ):
        assert continue_observations(EXAMPLE, words, allow_input_revision=True) is None


def test_replaces_a_complete_question_even_after_an_ellipsis_repair():
    original = EXAMPLE.replace("fourteen — sorry, I meant eight", "fourteen ... make that eight")
    end = original.index("in room nine", original.rindex("thirty tiles."))
    new_question = "in room nine the operator fills thirteen molds. Each holds four tiles. The rack carries how many tiles?"
    revised = continue_observations(original, new_question)
    assert revised == original[:end].rstrip() + " " + new_question
    assert checked(revised)["result"] == 52
