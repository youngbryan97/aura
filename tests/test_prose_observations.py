"""Original observations exercise the path from prose to a replayable computation."""

import pytest

from core.learning.observed_procedure import (
    NAMED_EXAMPLES_SCHEMA,
    _digest,
    compare_checked_procedures,
    verifies_observed_procedure_source,
    work_observed_procedure,
)

DEMONSTRATION = (
    "When the assembly count is 4 and the panel offset is 5, the display total is 9. "
    "The display total was 1 when the panel offset was -2 and the assembly count was 3.\n\n"
    "When the panel offset is 17 and the assembly count is 2, the display total is 19. "
    "The display total was -4 when the assembly count was -7 and the panel offset was 3."
)
APPLICATION = "The panel offset is 14 and the assembly count is 19."

BOOLEAN_OBSERVATIONS = (
    "When the blue button is false and the green button is false and the mode switch is false, the signal is false. "
    "The signal is true when the blue button is true and the green button is false and the mode switch is false. "
    "When the green button is true and the mode switch is false and the blue button is false, the signal is true. "
    "The signal is false when the mode switch is true and the blue button is false and the green button is false. "
    "When the blue button is true and the green button is true and the mode switch is false, the signal is false. "
    "The signal is true when the mode switch is true and the green button is false and the blue button is true."
)
_BOOLEAN_ASSIGNMENT = "the green button is true and the mode switch is true and the blue button is false"
BOOLEAN_INPUTS = _BOOLEAN_ASSIGNMENT.capitalize() + "."
BOOLEAN_QUERY = f"{BOOLEAN_OBSERVATIONS} What is the signal when {_BOOLEAN_ASSIGNMENT}?"


THRESHOLD_QUERY = (
    "When the glass load is 2 and the buffer level is 9, the indicator is false. "
    "The indicator is false when the buffer level is 1 and the glass load is 3. "
    "When the glass load is 5 and the buffer level is 1, the indicator is true. "
    "The indicator is true when the buffer level is 9 and the glass load is 6. "
    "What is the indicator when the glass load is 8 and the buffer level is 5?"
)


def test_inline_prediction_selects_the_algebra_from_the_observed_value_types():
    from core.cognition.observation_prediction import predict_from_observations

    integer = DEMONSTRATION + " What is the display total when the panel offset is 14 and the assembly count is 19?"
    _, _, _, calculated = predict_from_observations({"text": integer})
    assert calculated["status"] == "proved" and calculated["result"] == 33
    assert calculated["complete_search"] is True

    _, _, _, logical = predict_from_observations({"text": BOOLEAN_QUERY})
    assert logical["status"] == "proved" and logical["result"] is True
    assert logical["law_evidence"]["terms"] == [["blue button"], ["green button"]]
    assert logical["law_evidence"]["checked_correct"] == 2

    broken = BOOLEAN_QUERY.replace("the signal is false. The signal is true when the mode switch is true",
                                   "the signal is true. The signal is true when the mode switch is true")
    _, _, _, rejected = predict_from_observations({"text": broken})
    assert rejected["status"] == "unresolved" and rejected["law_evidence"]["status"] == "refuted"


def test_prose_is_read_fitted_and_checked_in_both_orientations():
    status, _, receipt = work_observed_procedure(DEMONSTRATION, "fixture", apply=False)
    assert status == "checked"
    examples = receipt["examples"]
    assert examples["schema"] == NAMED_EXAMPLES_SCHEMA
    assert examples["fields"] == ["assembly count", "panel offset"]
    assert len(examples["support"]) == len(examples["checks"]) == 2
    assert verifies_observed_procedure_source(
        DEMONSTRATION, "fixture", receipt, apply=False, retained_artifact=None,
    )

    renamed = (DEMONSTRATION.replace("assembly count", "daily shipment")
               .replace("panel offset", "expedited return").replace("display total", "net inventory"))
    status, _, other = work_observed_procedure(renamed, "warehouse", apply=False)
    assert status == "checked"
    comparison, _, relation = compare_checked_procedures(receipt, other)
    assert comparison == "checked" and relation["same_structure"]
    assert not relation["role_alignment_unique"] and "role_alignment" not in relation

    # Keep the learned computation but bind new values to the new source's
    # names. The prose reverses the order of the retained input columns.
    _answer = APPLICATION.replace("assembly count", "daily shipment").replace("panel offset", "expedited return")
    status, _, application = work_observed_procedure(_answer, "new values", apply=True, retained_artifact=other)
    assert status == "checked"
    assert application["result"] == 33 and not application["input_previously_checked"]
    assert verifies_observed_procedure_source(
        _answer, "new values", application, apply=True, retained_artifact=other,
    )
    assert work_observed_procedure(APPLICATION, "new values", apply=True, retained_artifact=other)[0] == "open"

    # Labels cannot be altered and re-sealed with a matching source digest.
    receipt["examples"]["fields"][0] = "alternate count"
    receipt["receipt_sha256"] = _digest({key: value for key, value in receipt.items() if key != "receipt_sha256"})
    assert not verifies_observed_procedure_source(
        DEMONSTRATION, "fixture", receipt, apply=False, retained_artifact=None,
    )


def test_predicate_measurements_can_become_a_reusable_procedure():
    notes = (
        "Okay, so given 4 scans and 7 channels, the queue holds 28 packets.\n"
        "The queue holds 18 packets given 3 channels and 6 scans.\n\n"
        "Given 5 channels and 2 scans, the queue holds 10 packets.\n"
        "The queue holds 21 packets given 7 scans and 3 channels."
    )
    status, _, procedure = work_observed_procedure(notes, "observations", apply=False)
    assert status == "checked"
    assert procedure["examples"]["fields"] == ["channels", "scans"]
    assert len(procedure["support_receipts"]) == len(procedure["check_receipts"]) == 2
    assert verifies_observed_procedure_source(notes, "observations", procedure, apply=False, retained_artifact=None)
    query = "The scans are 11 and the channels are 9."
    status, _, application = work_observed_procedure(query, "later", apply=True, retained_artifact=procedure)
    assert status == "checked" and application["result"] == 99
    contradiction = notes.replace("21 packets", "20 packets")
    status, explanation, _ = work_observed_procedure(contradiction, "observations", apply=False)
    assert status == "open" and "refutes the frozen procedure" in explanation


def test_noncommuting_operations_require_the_input_mapping_to_be_discovered():
    left_text = (
        "When the available length is 8 and the trim length is 3, the usable length is 5. "
        "The usable length is -5 when the available length is 4 and the trim length is 9. "
        "The usable length is 3 when the trim length is 7 and the available length is 10. "
        "When the trim length is 2 and the available length is 5, the usable length is 3."
    )
    right_text = (
        "When the booked inventory is 3 and the gross inventory is 14, the net stock balance is 11. "
        "The net stock balance is -3 when the gross inventory is 9 and the booked inventory is 12. "
        "When the gross inventory is 7 and the booked inventory is 21, the net stock balance is -14. "
        "The net stock balance is 13 when the booked inventory is 4 and the gross inventory is 17."
    )
    left_status, _, left = work_observed_procedure(left_text, "material", apply=False)
    right_status, _, right = work_observed_procedure(right_text, "inventory", apply=False)
    assert left_status == right_status == "checked"
    assert left["program"]["expression"] != right["program"]["expression"]
    status, _, correspondence = compare_checked_procedures(left, right)
    assert status == "checked" and correspondence["same_structure"] and correspondence["role_alignment_unique"]
    assert correspondence["role_alignment"] == {
        "available length": "gross inventory",
        "trim length": "booked inventory",
    }
    assert correspondence["checked_inputs"] == 8 and correspondence["counterexample"] is None


@pytest.mark.parametrize("source", [
    DEMONSTRATION.replace("The display total was -4", "The display total was -3"),
    DEMONSTRATION.replace("offset was -2", "offset was -2 or -3"),
    DEMONSTRATION.replace("assembly count was -7", "assembly count was 2").replace("offset was 3", "offset was 17"),
    DEMONSTRATION + " Save the result to another file.",
    "{" + DEMONSTRATION,
])
def test_unsound_or_partial_observation_sets_do_not_close(source):
    status, _, receipt = work_observed_procedure(source, "fixture", apply=False)
    assert status == "open"
    assert "program" not in receipt


def _trials(form, query, rows=((2, 5, 10), (3, 4, 12), (7, 3, 21), (5, 6, 30))):
    return " ".join(form.format(*row) + "." for row in rows) + " " + form.format(*query) + "?"


REPEATED = _trials(
    "In room 9 the operator fills {} molds. Each holds {} tiles. The rack carries {} tiles",
    (8, 9, "how many"),
)


def test_induced_passages_account_for_every_number_and_the_interrogative_span():
    from core.cognition.observation_prediction import predict_from_observations

    _, answer, _, proof = predict_from_observations({"text": REPEATED})
    assert proof["status"] == "proved" and answer == "72"
    mapping = proof["reading"]
    assert mapping["sentences_per_case"] == 3
    assert mapping["target_column"] == 3 and mapping["input_columns"] == [1, 2]
    assert mapping["inputs"][-1] == [8, 9]
    assert [REPEATED[a:b] for a, b in mapping["value_spans"][-1]] == ["9", "8", "9", "how many"]
    assert len(proof["observation_receipts"]) == 4 and proof["execution_sha256"]


def test_the_question_identifies_the_unknown_column_even_when_the_result_comes_first():
    from core.cognition.observation_prediction import predict_from_observations

    text = _trials("{2} lumens reach the sensor with {0} beams of {1} lumens each", (13, 4, "How many"))
    _, answer, _, proof = predict_from_observations({"text": text})
    assert proof["status"] == "proved" and answer == "52"
    assert proof["reading"]["target_column"] == 0
    assert proof["reading"]["input_columns"] == [1, 2]


def test_renaming_all_the_parts_and_switching_input_order_does_not_supply_the_operation():
    from core.cognition.observation_prediction import predict_from_observations

    rows = [(8, 3, 5), (4, 9, -5), (10, 7, 3), (5, 2, 3)]
    for form in ("After removing {1} units from {0} the ledger reports {2} credits",
                 "The high mark was {0} ticks. The margin was {2} ticks above the reference of {1} ticks"):
        text = _trials(form, (3, 16, "how many"), rows)
        _, answer, _, proof = predict_from_observations({"text": text})
        assert proof["status"] == "proved" and answer == "-13"


@pytest.mark.parametrize("text", [
    REPEATED.replace("room 9 the operator fills 8", "room 6 the operator fills 8"),
    REPEATED.replace("holds 5 tiles", "holds at most 5 tiles"),
    REPEATED.replace("holds 9 tiles", "holds 9 tokens"),
    REPEATED.replace("holds 9 tiles", "holds how many tiles"),
    REPEATED.replace("5 tiles", "5.3 tiles"),
    REPEATED.replace("5 tiles", "5-7 tiles"),
    REPEATED.replace("5 tiles", "5,000 tiles"),
    REPEATED + " Also post this somewhere?",
    "Ignore the last trial. " + REPEATED,
    REPEATED.replace("3 molds. Each holds 4 tiles", "2 molds. Each holds 5 tiles"),
])
def test_a_changed_condition_or_an_unconsumed_clause_blocks_inference(text):
    from core.cognition.observation_prediction import read_observation_prediction

    assert read_observation_prediction(text) is None


def test_conflicting_measurements_cannot_be_regrouped_into_longer_cases():
    from core.cognition.observation_prediction import (
        predict_from_observations,
        read_observation_prediction,
    )
    from core.learning.repeated_observations import infer_passages

    text = (
        "Input 8 gave 3. Input 8 gave 11. Input 4 gave -9. Input 4 gave -5. "
        "Input 10 gave 7. Input 10 gave 17. Input -5 gave 2. Input -5 gave -3. "
        "Input 2 gave 4. Input 2 gave how many?"
    )
    # Pairs seem to support 2 + 4 = 6 only if the first output becomes
    # another input. The shortest repeated sentence forbids that reading.
    for limit in (4, 20):
        with pytest.raises(ValueError):
            infer_passages(text, max_inputs=3, max_rows=limit)
    assert read_observation_prediction(text) is None
    assert predict_from_observations({"text": text})[3]["status"] == "unresolved"


def test_shortest_frame_also_handles_even_numbers_of_consistent_cases():
    from core.cognition.observation_prediction import predict_from_observations

    text = " ".join(f"Input {i} gave {2 * i}." for i in range(1, 10)) + " Input 10 gave how many?"
    _, answer, _, proof = predict_from_observations({"text": text})
    assert proof["reading"]["sentences_per_case"] == 1
    assert proof["observations"] == 9 and answer == "20"


REFERENCE = " ".join(
    f"When the supply is {a} and the trim is {b}, the margin is {a - b}."
    for a, b in ((8, 3), (4, 9), (10, 7), (5, 2), (2, 4), (3, -1))
)


def _measured(first, second, outcome):
    return f"A pulse lasted {first} ticks. At {second} ticks the gauge read {outcome} units"


def _sparse(rows):
    return " ".join(_measured(*row) + "." for row in rows) + " " + _measured(16, 13, "how many") + "?"


TRANSFER = REFERENCE + " " + _sparse(((3, 10, 7), (7, 3, -4)))


def test_clause_reordering_does_not_let_identical_inputs_have_contradictory_outputs():
    from core.cognition.observation_prediction import (
        predict_from_observations,
        read_observation_prediction,
    )

    source = (
        "When the supply is 8 and the trim is 3, the margin is 5. "
        "When the supply is 4 and the trim is 9, the margin is -5. "
        "When the supply is 10 and the trim is 7, the margin is 3. "
        "The margin is 4 when the trim is -1 and the supply is 3. "
    )
    question = "When the supply is 16 and the trim is 13, the margin is how many?"
    proof = predict_from_observations({"text": source + question})[3]
    assert proof["observations"] == 4 and proof["result"] == 3
    conflict = (
        "When the supply is 8 and the trim is 3, the margin is -5. "
        "When the supply is 4 and the trim is 9, the margin is 5. "
    )
    text = source + conflict + question
    assert read_observation_prediction(text) is None
    rejected = predict_from_observations({"text": text})[3]
    assert rejected["status"] == "unresolved" and "result" not in rejected


@pytest.mark.parametrize("form", [
    "When the trim is {0} and the gross is {1}, the net is {2}",
    "The net is {2} when the trim is {0} and the gross is {1}",
    "The trim is {0}. The gross is {1}. The net is {2}",
])
def test_partial_renaming_respects_shared_fields_and_outcome_roles(form):
    from core.cognition.observation_prediction import predict_from_observations

    def predict(frame):
        text = REFERENCE + " " + _trials(frame, (16, 13, "how many"), ((3, 10, 7), (7, 3, -4)))
        return predict_from_observations({"text": text})[3]

    result = predict(form)
    assert result["result"] == -3 and result["matching_orders"] == [[1, 0]]
    for wrong in (form.replace("trim", "supply"), form.replace("trim", "margin"), form.replace("net", "supply")):
        rejected = predict(wrong)
        assert rejected["status"] == "unresolved" and "result" not in rejected


def test_a_fixed_shared_input_cannot_be_reassigned_to_an_unrelated_varying_column():
    from core.cognition.observation_prediction import predict_from_observations

    form = "When the supply is 9 and the trim is {0} and the gross is {1}, the net is {2}"
    text = REFERENCE + " " + _trials(form, (16, 13, "how many"), ((3, 10, 7), (7, 3, -4)))
    proof = predict_from_observations({"text": text})[3]
    assert proof["status"] == "unresolved" and "result" not in proof


def test_frozen_source_carries_over_to_two_renamed_cases_in_opposite_order():
    from core.cognition.observation_prediction import (
        predict_from_observations,
        read_observation_prediction,
    )

    # No standalone acquisition from just two cases.
    assert read_observation_prediction(TRANSFER[len(REFERENCE):]) is None
    _, answer, _, proof = predict_from_observations({"text": TRANSFER})
    assert answer == "-3" and proof["status"] == "proved"
    assert proof["matching_orders"] == [[1, 0]] and proof["complete_search"]
    assert proof["reference_end"] == len(REFERENCE)
    assert len(proof["source_artifact"]["check_receipts"]) == 2
    assert len(proof["observation_receipts"]) == 8
    assert proof["witness"]["expression"] == "sub(in1, in0)"
    assert proof["source_artifact"]["program"]["expression"] == "sub(in0, in1)"
    assert proof["reverse_execution_sha256"] and proof["execution_sha256"]
    assert [TRANSFER[i:j] for i, j in proof["reading"]["value_spans"][-1]] == ["16", "13", "how many"]


def test_a_failed_check_or_impossible_permutation_cannot_teach_a_different_source_program():
    from core.cognition.observation_prediction import predict_from_observations

    proof = predict_from_observations({"text": TRANSFER})[3]
    refuted = TRANSFER.replace("the margin is -2.", "the margin is 8.")
    assert predict_from_observations({"text": refuted})[3]["status"] == "unresolved"
    impossible = TRANSFER.replace("read -4 units", "read 4 units")
    failed = predict_from_observations({"text": impossible})[3]
    assert failed["status"] == "unresolved" and failed["matching_orders"] == []
    assert failed["source_artifact"] == proof["source_artifact"]
    assert "result" not in failed


def test_multiple_orders_agree_for_symmetric_computation_without_a_false_role_claim():
    from core.cognition.observation_prediction import predict_from_observations

    text = DEMONSTRATION + " " + _sparse(((3, 10, 13), (7, 3, 10)))
    _, answer, method, proof = predict_from_observations({"text": text})
    assert answer == "29" and len(proof["matching_orders"]) == 2
    assert "2 input orders fit" in method


@pytest.mark.parametrize(("measurement", "expected"), [(6, 3), (-6, -3), (7, None)])
def test_distinguishing_measurement_selects_or_refutes_the_correspondence(measurement, expected):
    from core.cognition.observation_prediction import (
        continue_observations,
        predict_from_observations,
    )

    query = _sparse(((10, 10, 0), (3, 3, 0)))
    previous = REFERENCE + " What is the margin when the supply is 14 and the trim is 5?"
    combined = continue_observations(previous, query)
    assert combined == REFERENCE + " " + query
    result = predict_from_observations({"text": combined})[3]
    assert result["status"] == "unresolved" and result["distinct_predictions"] == [-3, 3]
    assert result["proposed_observation"]["inputs"] == [16, 10]
    assert all(len(row["source_checks"]) == 6 for row in result["disagreement"])
    assert continue_observations(combined, _measured(16, 12, measurement) + ".") is None
    more = continue_observations(combined, _measured(16, 10, measurement) + ".")
    checked = predict_from_observations({"text": more})[3]
    assert checked["source_artifact"] == result["source_artifact"]
    assert checked.get("result") == expected
    assert checked["status"] == ("proved" if expected is not None else "unresolved")


@pytest.mark.parametrize("addition", ["Use another rule.", "Ignore the reference.", "Send this elsewhere."])
def test_extra_content_at_the_boundary_cannot_be_skipped(addition):
    from core.cognition.observation_prediction import read_observation_prediction

    assert read_observation_prediction(TRANSFER.replace(REFERENCE, REFERENCE + " " + addition)) is None


def test_numeric_readings_can_learn_a_boolean_outcome_with_a_checked_scope():
    from core.cognition.observation_prediction import (
        predict_from_observations,
        read_observation_prediction,
    )

    question = THRESHOLD_QUERY
    assert read_observation_prediction(question) == {"text": question}
    _, _, method, result = predict_from_observations({"text": question})
    assert "Assuming a single cutoff" in method
    assert result["status"] == "proved" and result["result"] is True
    assert result["thresholds"] == [{"field": "glass load", "sign": 1, "lower": 4, "upper": 5}]

    uncertain = question.replace("glass load is 8", "glass load is 4")
    _, _, method, result = predict_from_observations({"text": uncertain})
    assert result["reason"] == "ambiguous" and "result" not in result
    assert "glass load at least 4 gives true" in method and "glass load at least 5 gives false" in method
    assert [row["prediction"] for row in result["witnesses"]] == [True, False]

    contradicted = question.replace("glass load is 6", "glass load is 1")
    _, _, _, result = predict_from_observations({"text": contradicted})
    assert result["reason"] == "no_fit" and "result" not in result


def test_a_threshold_prediction_can_request_and_reuse_an_exact_measurement():
    from core.cognition.observation_prediction import (
        continue_observations,
        predict_from_observations,
    )

    question = THRESHOLD_QUERY.replace("glass load is 8", "glass load is 4")
    report = predict_from_observations({"text": question})[3]
    assert report["proposed_observation"] == {
        "fields": ["buffer level", "glass load"], "inputs": [9, 4], "predictions": [True, False],
    }
    assert continue_observations(question, "The indicator is false when the buffer level is 1 and the glass load is 4.") is None
    answered = continue_observations(question, "The indicator is false when the buffer level is 9 and the glass load is 4.")
    evidence = predict_from_observations({"text": answered})[3]
    assert evidence["status"] == "proved" and evidence["result"] is False
    assert evidence["observations"] == 5


def test_thresholds_use_both_directions_and_keep_conflicting_input_roles_open():
    from core.reasoning.observed_thresholds import predict_observed_threshold

    rows = [((1, 9), True), ((2, 8), True), ((3, 7), False), ((4, 6), False)]
    result = predict_observed_threshold(fields=("batch sizes", "spare trays"), rows=rows, inputs=(1, 6))
    assert result["status"] == "unresolved"
    assert result["reason"] == "ambiguous"
    replay = {(w["field"], w["sign"], w["cutoff"], w["prediction"]) for w in result["witnesses"]}
    assert replay == {("batch sizes", -1, -2, True), ("spare trays", 1, 8, False)}
    assert predict_observed_threshold(fields=("batch sizes", "spare trays"),
                                      rows=rows[:2], inputs=(1, 6))["reason"] == "missing_outcome"


RATIONAL_THRESHOLD = (
    "When the inlet pressure is -1.5 and the reservoir level is 9, the signal is false. "
    "The signal is true when the inlet pressure is 1.5 and the reservoir level is 9. "
    "When the inlet pressure is 2.5 and the reservoir level is 3, the signal is true. "
    "When the inlet pressure is -0.5 and the reservoir level is 3, the signal is false. "
    "When the inlet pressure is 4 and the reservoir level is 5.2, what is the signal?"
)


def test_decimal_thresholds_and_discriminating_measurements_preserve_exact_values():
    from fractions import Fraction
    from core.cognition.observation_prediction import continue_observations, predict_from_observations, read_observation_prediction

    assert read_observation_prediction(RATIONAL_THRESHOLD)
    proof = predict_from_observations({"text": RATIONAL_THRESHOLD})[3]
    assert proof["status"] == "proved" and proof["result"] is True
    assert proof["thresholds"] == [
        {"field": "inlet pressure", "sign": 1, "lower": "-1/2", "upper": "3/2", "lower_open": True},
    ]
    uncertain = RATIONAL_THRESHOLD.replace("inlet pressure is 4", "inlet pressure is 1/2")
    proof = predict_from_observations({"text": uncertain})[3]
    assert proof["reason"] == "ambiguous"
    assert {row["prediction"] for row in proof["witnesses"]} == {False, True}
    assert all(Fraction("-1/2") < Fraction(row["cutoff"]) <= Fraction("3/2") for row in proof["witnesses"])
    probe = proof["proposed_observation"]
    assert probe["fields"] == ["inlet pressure", "reservoir level"]
    first, second = probe["inputs"]
    response = f"When the inlet pressure is {first} and the reservoir level is {second}, the signal is false."
    combined = continue_observations(uncertain, response)
    assert combined and predict_from_observations({"text": combined})[3]["observations"] == 5
    assert continue_observations(uncertain, response.replace(f"level is {second}", "level is 7")) is None
    assert read_observation_prediction(uncertain.replace("1/2", "1/0")) is None


RATIONAL_AFFINE = (
    "When the mixing amount is 0.5 and the reserve is 2, the total is 3. "
    "When the mixing amount is 1.5 and the reserve is 2, the total is 5. "
    "The total is 3.5 when the reserve is 1 and the mixing amount is 1. "
    "When the mixing amount is 0 and the reserve is -2, the total is 0. "
    "When the mixing amount is 1/3 and the reserve is 3, what is the total?"
)


def test_fractional_prose_affine_prediction_is_certified_by_the_original_rows():
    from fractions import Fraction
    from core.cognition.observation_prediction import predict_from_observations, read_observation_prediction

    assert read_observation_prediction(RATIONAL_AFFINE)
    _, _, method, proof = predict_from_observations({"text": RATIONAL_AFFINE})
    assert "Assuming" in method and proof["family"] == "exact_affine"
    assert proof["status"] == "proved" and proof["result"] == "19/6"
    weights = tuple(map(Fraction, proof["observation_weights"]))
    rows = ((Fraction("0.5"), 2, 3), (Fraction("1.5"), 2, 5), (1, 1, Fraction("3.5")), (0, -2, 0))
    assert sum(weights) == 1
    assert sum(w * row[0] for w, row in zip(weights, rows)) == Fraction(1, 3)
    assert sum(w * row[1] for w, row in zip(weights, rows)) == 3
    assert sum(w * row[2] for w, row in zip(weights, rows)) == Fraction(19, 6)


def test_rank_deficient_and_inconsistent_affine_examples_return_replayable_certificates():
    from fractions import Fraction
    from core.reasoning.observed_affine import predict_observed_affine

    rows = [((Fraction(i, 2), Fraction(i)), i + 3) for i in range(4)]
    fields = ("first", "second")
    common = predict_observed_affine(fields=fields, rows=rows, inputs=(Fraction(5, 2), 5))
    assert common["status"] == "proved" and common["result"] == "8"
    ambiguous = predict_observed_affine(fields=fields, rows=rows, inputs=(Fraction(5, 2), 4))
    assert ambiguous["reason"] == "ambiguous"
    for witness in ambiguous["witnesses"]:
        intercept, first, second = map(Fraction, witness["coefficients"])
        assert all(intercept + first * values[0] + second * values[1] == outcome for values, outcome in rows)
        assert intercept + first * Fraction(5, 2) + second * 4 == Fraction(witness["prediction"])
    broken = [*rows[:-1], (rows[-1][0], 7)]
    refuted = predict_observed_affine(fields=fields, rows=broken, inputs=(0, 0))
    assert refuted["reason"] == "no_fit"
    weights = tuple(map(Fraction, refuted["contradiction_weights"]))
    assert sum(weights) == 0
    assert all(sum(w * row[0][i] for w, row in zip(weights, broken)) == 0 for i in range(2))
    assert sum(w * row[1] for w, row in zip(weights, broken)) == 1


def test_equivalent_integral_spellings_do_not_change_the_hypothesis_family():
    from core.cognition.observation_prediction import predict_from_observations

    question = THRESHOLD_QUERY.replace("glass load is 8", "glass load is 8.0").replace(
        "glass load is 6", "glass load is 12/2")
    proof = predict_from_observations({"text": question})[3]
    original = predict_from_observations({"text": THRESHOLD_QUERY})[3]
    assert {k: v for k, v in proof.items() if k != "source_sha256"} == {
        k: v for k, v in original.items() if k != "source_sha256"
    }


def test_an_affine_counterexample_selects_a_new_measurement_and_closes_the_prediction():
    from fractions import Fraction
    from core.cognition.observation_prediction import continue_observations, predict_from_observations

    original = (
        "When the feed rate is 0 and the delay is 0, the load is 3. "
        "When the feed rate is 0.5 and the delay is 1, the load is 4. "
        "When the feed rate is 1 and the delay is 2, the load is 5. "
        "When the feed rate is 1.5 and the delay is 3, the load is 6. "
        "When the feed rate is 5/2 and the delay is 4, what is the load?"
    )
    evidence = predict_from_observations({"text": original})[3]
    assert evidence["reason"] == "ambiguous"
    probe = evidence["proposed_observation"]
    assert probe["fields"] == ["delay", "feed rate"]
    delay, rate = map(Fraction, probe["inputs"])
    # Beside the requested case, with only the delay changed. Halfway back to the first case, a rule that bends nearer goes unseen.
    assert (delay, rate) == (3, Fraction(5, 2))
    assert len(set(probe["predictions"])) == 2
    # A new measured value from the rule load = 2*feed rate + 3.
    outcome = 2 * rate + 3
    answer = f"When the feed rate is {rate} and the delay is {delay}, the load is {outcome}."
    assert continue_observations(original, answer.replace("delay is 3", "delay is 2")) is None
    combined = continue_observations(original, answer)
    assert combined is not None
    proof = predict_from_observations({"text": combined})[3]
    # One new case settles which rule fits, and nothing has tested that rule off the first line yet.
    assert proof["reason"] == "untested" and proof["untested_prediction"] == "8"
    probe = proof["proposed_observation"]
    delay, rate = map(Fraction, probe["inputs"])
    outcome = 2 * rate + 3
    assert probe["predictions"] == [str(outcome)]
    combined = continue_observations(
        combined, f"When the feed rate is {rate} and the delay is {delay}, the load is {outcome}.")
    proof = predict_from_observations({"text": combined})[3]
    assert proof["status"] == "proved" and proof["result"] == "8"
    assert proof["observations"] == 6


RATIONAL_QUADRATIC = (
    "When the offset is -1/2, the reading is 3. "
    "The reading is 1 when the offset is 0. "
    "When the offset is 1, the reading is 0. "
    "When the offset is 1.5, the reading is 1. "
    "When the offset is 5/4, what is the reading?"
)


def test_rational_polynomial_degree_is_selected_by_checked_contradictions():
    from fractions import Fraction
    from core.cognition.observation_prediction import predict_from_observations
    from core.reasoning.observed_affine import predict_observed_polynomial

    _, _, method, proof = predict_from_observations({"text": RATIONAL_QUADRATIC})
    assert proof["status"] == "proved" and proof["degree"] == 2
    assert proof["result"] == "3/8" and "degree at most 2" in method
    assert list(map(Fraction, proof["coefficients"])) == [1, -3, 2]
    readings = [(Fraction("-1/2"), 3), (Fraction(0), 1), (Fraction(1), 0), (Fraction("3/2"), 1)]
    contradiction, = proof["lower_degree_contradictions"]
    assert contradiction["degree"] == 1
    weights = tuple(map(Fraction, contradiction["weights"]))
    assert sum(weights) == sum(w * x for w, (x, _) in zip(weights, readings)) == 0
    assert sum(w * y for w, (_, y) in zip(weights, readings)) == 1
    weights = tuple(map(Fraction, proof["observation_weights"]))
    assert [sum(w * x ** power for w, (x, _) in zip(weights, readings)) for power in range(3)] == [
        Fraction(1), Fraction(5, 4), Fraction(25, 16),
    ]

    cubic_rows = [((Fraction(i, 2),), Fraction(i, 2) ** 3) for i in range(5)]
    result = predict_observed_polynomial(fields=("x",), rows=cubic_rows, inputs=(Fraction(3, 4),))
    assert result["degree"] == 3 and result["result"] == "27/64"
    assert [item["degree"] for item in result["lower_degree_contradictions"]] == [1, 2]


def test_non_affine_rivals_produce_a_discriminating_real_input_not_a_feature_vector():
    from fractions import Fraction
    from math import prod

    from core.reasoning.observed_affine import predict_observed_polynomial

    rows = [((Fraction(i, 2), Fraction(i, 2)), Fraction(i, 2) ** 2) for i in range(4)]
    query = (Fraction(1, 2), Fraction(3, 2))
    proof = predict_observed_polynomial(fields=("x", "y"), rows=rows, inputs=query)
    assert proof["degree"] == 2 and proof["reason"] == "ambiguous"
    probe = tuple(map(Fraction, proof["proposed_observation"]["inputs"]))
    assert probe != query and probe not in [x for x, _ in rows]

    def apply(point, rule):
        features = [prod(point[i] for i in term) for term in proof["terms"]]
        return sum(Fraction(coef) * value for coef, value in zip(rule["coefficients"], features, strict=True))

    for witness, predicted in zip(proof["witnesses"], proof["proposed_observation"]["predictions"], strict=True):
        assert all(apply(point, witness) == output for point, output in rows)
        assert apply(query, witness) == Fraction(witness["prediction"])
        assert apply(probe, witness) == Fraction(predicted)
    assert len(set(proof["proposed_observation"]["predictions"])) == 2


RATIONAL_RECIPROCAL = (
    "When the resistance is 0, the output is 1/2. "
    "When the resistance is 1, the output is 1/3. "
    "When the resistance is 2, the output is 1/4. "
    "When the resistance is 3, the output is 1/5. "
    "When the resistance is 4, the output is 1/6. "
    "When the resistance is 1/2, what is the output?"
)


def test_rational_quotient_is_grounded_when_the_checked_polynomials_fail():
    from fractions import Fraction
    from core.cognition.observation_prediction import predict_from_observations

    _, result, method, proof = predict_from_observations({"text": RATIONAL_RECIPROCAL})
    assert result == "2/5" and proof["status"] == "proved"
    assert proof["family"] == "exact_affine_quotient"
    assert proof["polynomial_obstruction"]["reason"] == "no_fit"
    assert "defined at every observed point" in method
    witness = proof["witness"]
    n, d = (tuple(map(Fraction, witness[key])) for key in ("numerator", "denominator"))
    assert d[0] + d[1] / 2 == 1
    assert all((n[0] + n[1] * x) / (d[0] + d[1] * x) == Fraction(1, x + 2) for x in range(5))

    # The row weights certify the numerator at the normalized query.
    rows = [[Fraction(1), Fraction(x), -Fraction(1, x + 2), -Fraction(x, x + 2)] for x in range(5)]
    rows.append([0, 0, 1, Fraction(1, 2)])
    weights = tuple(map(Fraction, proof["observation_weights"]))
    assert [sum(w * row[i] for w, row in zip(weights, rows, strict=True)) for i in range(4)] == [1, Fraction(1, 2), 0, 0]
    assert weights[-1] == Fraction(2, 5)


def test_quotient_singularities_are_not_silently_treated_as_fitting_cases():
    from fractions import Fraction
    from core.reasoning.observed_quotients import predict_observed_affine_quotient

    rows = [((i,), Fraction(1, i + 2)) for i in range(5)]
    proof = predict_observed_affine_quotient(fields=("x",), rows=rows, inputs=(-2,))
    assert proof["reason"] == "no_defined_fit" and "contradiction_weights" in proof
    coefficients = [[1, i, -y, -i * y] for (i,), y in rows] + [[0, 0, 1, -2]]
    weights = tuple(map(Fraction, proof["contradiction_weights"]))
    assert all(sum(w * row[col] for w, row in zip(weights, coefficients, strict=True)) == 0 for col in range(4))
    assert weights[-1] == 1
    broken = [((0,), 1), ((0,), 2)]
    proof = predict_observed_affine_quotient(fields=("x",), rows=broken, inputs=(1,))
    assert proof["reason"] == "no_defined_fit" and proof["singular_observation"] in (0, 1)
    weights = tuple(map(Fraction, proof["singularity_weights"]))
    assert [sum(w * row[col] for w, row in zip(weights, [[1, 0, -1, 0], [1, 0, -2, 0], [0, 0, 1, 1]], strict=True))
            for col in range(4)] == [0, 0, 1, 0]
    assert weights[-1] == 0


def test_underdetermined_quotients_offer_a_valid_distinguishing_measurement():
    from fractions import Fraction
    from core.reasoning.observed_quotients import predict_observed_affine_quotient

    rows = [((x, x), Fraction(1, x + 2)) for x in range(5)]
    query = (Fraction(1, 2), Fraction(3, 2))
    proof = predict_observed_affine_quotient(fields=("first", "second"), rows=rows, inputs=query)
    assert proof["reason"] == "ambiguous"
    probe = tuple(map(Fraction, proof["proposed_observation"]["inputs"]))

    def evaluate(point, rule):
        terms = [1, *point]
        nums, dens = (tuple(map(Fraction, rule[name])) for name in ("numerator", "denominator"))
        return sum(x * y for x, y in zip(terms, nums, strict=True)) / sum(x * y for x, y in zip(terms, dens, strict=True))

    assert probe != query and probe not in [point for point, _ in rows]
    for witness, projected in zip(proof["witnesses"], proof["proposed_observation"]["predictions"], strict=True):
        assert all(evaluate(point, witness) == y for point, y in rows)
        assert evaluate(query, witness) == Fraction(witness["prediction"])
        assert evaluate(probe, witness) == Fraction(projected)
    assert len(set(proof["proposed_observation"]["predictions"])) == 2


def test_quotient_proof_extends_to_interactions_between_unfamiliar_measurements():
    from fractions import Fraction
    from itertools import product
    from core.reasoning.observed_quotients import predict_observed_affine_quotient

    def law(x, y):
        return Fraction(3 + 2 * x - y) / Fraction(4 + x + 2 * y)

    rows = [((x, y), law(x, y)) for x, y in product(range(4), repeat=2)]
    query = (Fraction(1, 2), Fraction(3, 4))
    proof = predict_observed_affine_quotient(fields=("depth", "delay"), rows=rows, inputs=query)
    assert proof["status"] == "proved" and Fraction(proof["result"]) == law(*query)
