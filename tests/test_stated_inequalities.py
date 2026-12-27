"""Check quantified claims from the same compiled inequality model."""

from fractions import Fraction
from random import Random

import pytest

from core.cognition.stated_inequalities import asked_about_inequalities
from core.reasoning.linear_arithmetic import (
    FarkasCertificate,
    LinConstraint,
    check_farkas,
    parse_constraint,
    rational_witness,
    verifies_linear_assignment,
)
from core.reasoning.linear_modal import LinearEvidence, LinearQuery, decide_linear_query, verifies_linear_query


@pytest.mark.parametrize(("text", "answer", "certificate"), [
    ("Reserve plus buffer is at most 12. Reserve is at least seven. Must buffer be at most five?", "Yes.", "refutations"),
    ("Reserve plus buffer is at most 12. Reserve is at least seven. Can buffer be six?", "No.", "refutation"),
    ("Reserve plus buffer is at most 12. Reserve is at least seven. Can buffer be exactly five?", "Yes.", "witness"),
    ("Reserve plus buffer is at most 12. Reserve is at least seven. Must buffer be less than five?",
     "No.", "counterexample"),
    ("Can flow be at least 2.5? Flow is greater than two. Flow is less than three.", "Yes.", "witness"),
])
def test_it_answers_the_modal_under_the_same_constraints(text, answer, certificate):
    reading = asked_about_inequalities(text)
    assert reading is not None and reading.resolved and reading.answers[0][1] == answer
    data = reading.certificate
    assert certificate in data
    if certificate in {"witness", "counterexample"}:
        values = {name: Fraction(value) for name, value in data[certificate].items()}
        assert verifies_linear_assignment([LinConstraint.from_dict(row) for row in data["constraints"]], values)
    else:
        proofs = data[certificate] if certificate == "refutations" else [data[certificate]]
        for proof in proofs:
            assert check_farkas([LinConstraint.from_dict(row) for row in proof["constraints"]],
                                FarkasCertificate.from_dict(proof)).verified


def test_inconsistent_premises_are_not_a_successful_answer_by_vacuity():
    reading = asked_about_inequalities("Stock is no more than four. Stock is greater than four. Must stock be five?")
    assert reading is not None and not reading.resolved and "premise_refutation" in reading.certificate


def test_no_assumption_is_filled_in_for_an_unread_condition():
    assert asked_about_inequalities("Cargo is approximately 16. Can cargo be more than 12?") is None
    assert asked_about_inequalities("If fuel runs low, cargo is at most 5. Can cargo be more than 4?") is None
    assert asked_about_inequalities("Torque is at least 5. Must pressure be less than 4?") is None


def test_rational_points_are_reconstructed_and_checked_after_elimination():
    rng = Random(8246)
    for _ in range(60):
        point = {name: Fraction(rng.randrange(-9, 10), rng.randrange(1, 6)) for name in "xyz"}
        rows = []
        for _ in range(9):
            coefficients = tuple((name, Fraction(rng.randrange(-6, 7))) for name in "xyz")
            slack = Fraction(rng.randrange(0, 7), 7)
            rhs = sum(point[name] * coefficient for name, coefficient in coefficients) + slack
            rows.append(LinConstraint(tuple(term for term in coefficients if term[1]), rhs, bool(slack)))
        witness = rational_witness(rows)
        assert witness is not None and verifies_linear_assignment(rows, witness)
    touching = [*parse_constraint("a < 1/2"), *parse_constraint("a >= 1/2")]
    assert rational_witness(touching) is None


@pytest.mark.parametrize("first,second,related", [
    ("lead time", "cool down", "queue time"),
    ("belt travel", "idler travel", "reach"),
    ("reserve", "branch depth", "index"),
])
def test_nested_affine_expressions_keep_the_same_inference_when_roles_change(first, second, related):
    premises = f"Twice ({first} plus {second}) is at most 28. {related} is 2 less than {first}. {related} is at least five."
    necessary = asked_about_inequalities(f"{premises} Must {second} plus two be at most nine?")
    counterexample = asked_about_inequalities(f"{premises} Must {second} plus two be less than nine?")
    assert necessary is not None and necessary.answers[0][1] == "Yes."
    assert counterexample is not None and counterexample.answers[0][1] == "No."
    assert Fraction(counterexample.certificate["counterexample"][second]) == 7


def test_different_meanings_of_an_ungrouped_expression_are_not_interchanged():
    text = "Copper is at least 6. Zinc is at least 4. Must twice copper plus zinc be at least 17?"
    assert asked_about_inequalities(text) is None
    a = asked_about_inequalities(text.replace("twice copper plus zinc", "(twice copper) plus zinc"))
    b = asked_about_inequalities(text.replace("twice copper plus zinc", "twice (copper plus zinc)"))
    assert a is not None and a.answers[0][1] == "No."
    assert b is not None and b.answers[0][1] == "Yes."


def test_structured_queries_reject_evidence_from_different_constraints_or_polarity():
    premises = tuple(parse_constraint("disk + quota <= 17") + parse_constraint("disk >= 13"))
    query = LinearQuery(premises, tuple(parse_constraint("quota <= 4")), "necessary")
    result = decide_linear_query(query)
    assert result is not None and result.conclusion == "necessary" and verifies_linear_query(query, result)

    tighter = LinearQuery(premises, tuple(parse_constraint("quota < 4")), "necessary")
    assert not verifies_linear_query(tighter, result)
    assert not verifies_linear_query(LinearQuery(premises, query.claim, "possible"), result)
    assert not verifies_linear_query(query, LinearEvidence("necessary", {"disk": Fraction(12), "quota": Fraction(4)},
                                                          result.refutations))
    counter = decide_linear_query(tighter)
    assert counter is not None and counter.conclusion == "contingent" and counter.witness["quota"] == 4


def test_two_sided_claims_require_both_directions_and_nonvacuous_premises():
    claim = tuple(parse_constraint("height = 3"))
    query = LinearQuery(claim, claim, "necessary")
    result = decide_linear_query(query)
    assert result is not None and result.conclusion == "necessary" and len(result.refutations) == 2
    assert not verifies_linear_query(query, LinearEvidence("necessary", result.witness, result.refutations[:1]))
    single_side = LinearQuery(claim[:1], claim, "necessary")
    result = decide_linear_query(single_side)
    assert result is not None and result.conclusion == "contingent"
    assert result.witness["height"] < 3
