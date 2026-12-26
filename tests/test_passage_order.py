"""Changing the order of named reports cannot change their values or create new training data."""

from copy import deepcopy
from itertools import permutations

import pytest

from core.cognition.observation_prediction import (
    continue_observations,
    prediction_from_notes,
    predict_from_observations,
    procedure_examples_from_prediction,
)
from core.learning.observed_procedure import verifies_observed_procedure_source, work_observed_procedure
from core.learning.passage_procedure import passage_inputs, verify_passage
from core.learning.repeated_observations import infer_passages
from tests.test_passage_procedure import acquire

ROWS = ((9, 2), (4, 9), (11, 7), (2, 3), (5, 1), (9, 12))


def reports(orders="0101011"):
    cases = []
    for (a, b), order in zip((*ROWS, (16, 13)), orders, strict=True):
        x, y = f"The reach is {a} marks.", f"The tuck is {b} marks."
        result = f"{a - b} marks." if (a, b) in ROWS else "how many marks?"
        cases.append(" ".join((y, x) if order == "1" else (x, y)) + " The gain is " + result)
    return " ".join(cases)


MIXED = reports()
FRESH = "The tuck is four marks. The reach is eleven marks. The gain is how many marks?"


def test_bind_original_spans_before_solving_or_revising():
    text = MIXED.replace("tuck is 13", "tuck is eight, sorry, thirteen")
    _, answer, _, proof = predict_from_observations({"text": text})
    assert answer == "3" and proof["status"] == "proved"
    reading = proof["reading"]
    assert reading["inputs"] == [list(row) for row in (*ROWS, (16, 13))]
    assert reading["outputs"] == [a - b for a, b in ROWS]
    assert reading["sentence_orders"][-1] == [1, 0, 2]
    assert [text[a:b] for a, b in reading["value_spans"][-1]] == ["16", "thirteen", "how many"]
    revised = continue_observations(text, "Four instead of thirteen?", allow_input_revision=True)
    assert revised == MIXED.replace("tuck is 13", "tuck is 4")
    assert predict_from_observations({"text": revised})[1] == "12"
    assert continue_observations(MIXED, "What if the tuck was seven instead?", allow_input_revision=True) == (
        MIXED.replace("tuck is 13", "tuck is 7")
    )


def separate_reports():
    parts = MIXED.split(". ")
    return tuple(". ".join(parts[i:i + 3]) for i in range(0, 18, 3)), ". ".join(parts[-3:])


def test_each_turn_must_end_at_a_case_boundary_even_if_joining_them_would_work():
    notes, question = separate_reports()
    assert prediction_from_notes(notes, question) == {"text": MIXED}
    # Include one extra assignment in a neighbouring turn. The same
    # joined string cannot authorize inferring an exchange boundary.
    assert prediction_from_notes((*notes[:-2], notes[-2] + ". " + notes[-1]), question) is None
    assert prediction_from_notes(notes[:-1], notes[-1] + ". " + question) is None
    assert prediction_from_notes(notes[1:], question) is None
    assert prediction_from_notes((*notes[:-1], '"' + notes[-1] + '"'), question) is None
    assert prediction_from_notes(notes, question + " Send it.") is None


def test_a_new_source_order_needs_its_own_replay():
    from core.cognition.worked_apart import passes_required_replay

    given = {"text": MIXED}
    claimed = predict_from_observations(given)
    assert passes_required_replay("prediction from observations", given, claimed)
    claimed[3]["reading"]["sentence_orders"][-1] = [0, 1, 2]
    assert not passes_required_replay("prediction from observations", given, claimed)


def test_retained_rule_rebuilds_both_orders_without_keeping_the_question():
    rule = acquire(MIXED)
    examples = rule["examples"]
    assert examples == procedure_examples_from_prediction(reports("0101010"))
    assert "16 marks" not in examples["measurements"] + examples["example"]
    assert passage_inputs(FRESH, examples) == (11, 4)
    status, _, receipt = work_observed_procedure(FRESH, "apply", apply=True, retained_artifact=rule)
    assert status == "checked" and receipt["result"] == 7
    assert verifies_observed_procedure_source(FRESH, "apply", receipt, apply=True, retained_artifact=rule)
    wrong = FRESH.replace("tuck", "reach").replace("reach is eleven", "tuck is eleven")
    assert not verifies_observed_procedure_source(wrong, "apply", receipt, apply=True, retained_artifact=rule)
    damaged = deepcopy(examples)
    damaged["measurements"] = damaged["measurements"].replace("9 marks. The reach is 4", "9 marks. The tuck is 4")
    with pytest.raises(ValueError):
        verify_passage(damaged)


@pytest.mark.parametrize("orders", ["0000001", "0000110", "0010011", "0101001"])
def test_neither_checks_nor_question_can_supply_a_new_order(orders):
    with pytest.raises(ValueError):
        infer_passages(reports(orders), max_inputs=8, max_rows=23)
    with pytest.raises(ValueError):
        procedure_examples_from_prediction(reports(orders))


@pytest.mark.parametrize("bad", [
    MIXED.replace("tuck is 13 marks.", "tuck is 13 grains."),
    MIXED.replace("reach is 16 marks.", "tuck is 16 marks."),
    MIXED.replace("reach is 16 marks.", ""),
    MIXED.replace("tuck is 13", "tuck is about 13"),
    MIXED.replace("The tuck is", "I turn it by"),
    MIXED.replace("The tuck is", "Reach was"),
    MIXED.replace("The tuck is 12 marks. The reach is 9", "The tuck is 2 marks. The reach is 9"),
])
def test_do_not_move_actions_reassign_units_or_admit_conflicting_repeats(bad):
    with pytest.raises(ValueError):
        infer_passages(bad, max_inputs=8, max_rows=23)


def test_only_the_orders_observed_and_checked_are_reusable():
    def render(values, order, end):
        return " ".join(f"{name} is {values[name]}." for name in order) + " " + end

    orders = list(permutations(("Qel", "Voa", "Dax")))
    for first in orders:
        for second in orders:
            if first == second:
                continue
            source = " ".join(render({"Qel": a, "Voa": b, "Dax": i}, (first, second)[i % 2],
                                     f"Yal is {a - b + i}.") for i, (a, b) in enumerate(ROWS))
            for order in orders:
                values = {"Qel": 3, "Voa": -8, "Dax": 7}
                text = source + " " + render(values, order, "Yal is how many?")
                if order not in (first, second):
                    with pytest.raises(ValueError):
                        infer_passages(text, max_inputs=3, max_rows=6)
                    continue
                reading = infer_passages(text, max_inputs=3, max_rows=6)
                assert reading.inputs[-1] == tuple(values[name] for name in first)
                assert reading.sentence_orders[-1] == tuple(first.index(name) for name in order) + (3,)


def test_alternating_cases_cannot_merge_into_a_longer_literal_frame():
    more = MIXED.split("The tuck is 13")[0] + (
        "The reach is 7 marks. The tuck is 4 marks. The gain is 3 marks. "
        "The tuck is 13 marks. The reach is 16 marks. The gain is how many marks?"
    )
    reading = infer_passages(more, max_inputs=8, max_rows=7)
    assert len(reading.outputs) == 7 and reading.inputs[-1] == (16, 13)
    with pytest.raises(ValueError):
        infer_passages(more, max_inputs=8, max_rows=4)
