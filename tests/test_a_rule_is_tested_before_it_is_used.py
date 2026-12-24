"""A rule worked out from cases is an answer only where some case could have shown it wrong."""

import random
from fractions import Fraction

import pytest

from core.cognition.observation_prediction import predict_from_observations
from core.cognition.worked_apart import passes_required_replay
from core.reasoning.observed_affine import cases_beside, predict_observed_polynomial
from core.reasoning.observed_quotients import predict_observed_affine_quotient

SPOKEN = (
    "The kiln needs 41 minutes for 4 bowls and 3 tiles. For 2 tiles and 7 bowls, the kiln needs 58 minutes. "
    "For 5 bowls and 9 tiles, the kiln needs 72 minutes. The kiln needs 91 minutes for 10 bowls and 5 tiles. "
    "For 2 bowls and 6 tiles, the kiln needs 39 minutes. "
    "For 6 bowls and 7, sorry, I meant 8 tiles, how many minutes does the kiln need?"
)


@pytest.mark.parametrize("solver", [predict_observed_polynomial, predict_observed_affine_quotient])
@pytest.mark.parametrize("quantities", [1, 2, 3])
def test_numbers_that_follow_no_rule_get_no_answer(solver, quantities):
    """With as many free numbers as cases a rule fits anything: 200 of 200 were answered before."""
    rng = random.Random(23)
    answered = 0
    for cases in range(4, 9):
        for _ in range(12):
            seen: set[tuple[int, ...]] = set()
            while len(seen) < cases + 1:
                seen.add(tuple(rng.randint(2, 60) for _ in range(quantities)))
            *known, asked = sorted(seen, key=lambda _: rng.random())
            found = solver(fields=tuple("abc"[:quantities]), inputs=asked,
                           rows=[(case, rng.randint(1, 9999)) for case in known])
            answered += found["status"] == "proved"
    assert answered == 0


def test_a_spare_case_along_one_quantity_does_not_test_the_other():
    """Three cases share b = 3, so they test a. Only (10, 11) says anything of b."""
    rows = [((a, b), a * b + 5) for a, b in ((2, 3), (10, 11), (5, 3), (6, 3))]
    found = predict_observed_polynomial(fields=("a", "b"), rows=rows, inputs=(4, 11))
    assert found["reason"] == "untested" and "result" not in found
    probe = found["proposed_observation"]
    case = tuple(map(Fraction, probe["inputs"]))
    # Where the case comes out as the rule expects, the answer stands without any one observation.
    held = predict_observed_polynomial(fields=("a", "b"), rows=[*rows, (case, Fraction(probe["predictions"][0]))], inputs=(4, 11))
    assert held["status"] == "proved" and held["result"] == found["untested_prediction"]
    # Where it does not, the rule is given up.
    refuted = predict_observed_polynomial(fields=("a", "b"), rows=[*rows, (case, case[0] * case[1] + 5)], inputs=(4, 11))
    assert refuted.get("result") != found["untested_prediction"]


def test_where_one_more_case_is_not_enough_she_says_so_and_names_the_first():
    """Six numbers and five cases: any rule of that form still fits after a sixth. She said that one more would do and named none."""
    def outcome(a, b):
        return a * a + 2 * a * b - b * b + 3

    cases = [(27, 46), (30, 76), (40, 26), (11, 16), (30, 25)]
    asked, named = (34, 25), []
    for _ in range(3):
        rows = " ".join(f"When a is {a} and b is {b}, c is {outcome(a, b)}." for a, b in cases)
        _asked, result, why, proof = predict_from_observations({"text": f"{rows} What is c when a is {asked[0]} and b is {asked[1]}?"})
        if proof["status"] == "proved":
            break
        assert proof["reason"] == "untested"
        named.append(("It takes more than one new observation" in why, len(proof["proposed_observation"]["predictions"])))
        cases.append(tuple(map(int, proof["proposed_observation"]["inputs"])))
    assert named == [(True, 0), (False, 1)] and result == str(outcome(*asked))


@pytest.mark.parametrize("parts", [1, 2, 10])
def test_a_case_is_asked_for_in_the_parts_its_quantity_was_seen_in(parts):
    """A case at 1317/256 was asked for where the quantity had been seen in halves."""
    points = [(Fraction(one, parts),) for one in (7, 12, 19, 23)]
    asked = (Fraction(15, parts),)
    for _ in range(4):
        nearest = next(iter(cases_beside(points, asked)))
        assert (nearest[0] * parts).denominator == 1 and nearest not in points
        points.append(nearest)


def test_a_product_that_fits_as_well_keeps_the_question_open():
    """(2, 8), (7, 5), (3, 5), (2, 7) lie on a plane and on a * b + 8, which give 25 and 26."""
    rows = [((a, b), a * b + 8) for a, b in ((2, 8), (7, 5), (3, 5), (2, 7))]
    found = predict_observed_polynomial(fields=("a", "b"), rows=rows, inputs=(3, 6))
    assert found["reason"] == "ambiguous" and found["rival_product"] == [0, 1]
    assert {rule["prediction"] for rule in found["witnesses"]} == {"25", "26"}
    assert len(set(found["proposed_observation"]["predictions"])) == 2


def test_whole_numbers_reach_the_rules_with_numbers_of_their_own():
    given = {"text": SPOKEN}
    claimed = predict_from_observations(given)
    # 7 for each bowl, 4 for each tile, and 1 more.
    assert claimed[1] == "75" and claimed[3]["family"] == "exact_affine"
    assert "7 → 8" in claimed[2] and "Assuming a constant plus a weighted sum" in claimed[2]
    assert claimed[3]["reading"]["schema"] == "aura.aligned_measurements.v1"
    assert passes_required_replay("prediction from observations", given, claimed)


def test_an_untested_rule_is_told_as_one():
    text = ("When the load is 1, the drift is 7. When the load is 2, the drift is 1. When the load is 3, the drift is 90. "
            "When the load is 5, the drift is 4. When the load is 4, what is the drift?")
    asked, answer, words, evidence = predict_from_observations({"text": text})
    assert answer == "an unresolved result" and evidence["reason"] == "untested"
    assert "I can't call it settled" in words and evidence["untested_prediction"] in words


def test_the_next_case_lies_beside_the_requested_one_and_on_both_sides():
    """Cases that all fall short of the question say nothing of a rule that bends in what is left."""
    from fractions import Fraction

    from core.reasoning.observed_affine import cases_beside

    def beside(points, query, many=4):
        points = [tuple(map(Fraction, point)) for point in points]
        return [tuple(map(str, case)) for case, _ in zip(cases_beside(points, tuple(map(Fraction, query))), range(many), strict=False)]

    assert beside([(1, 2), (9, 4), (3, 9)], (5, 6)) == [("4", "6"), ("6", "6"), ("3", "6"), ("7", "6")]
    # The quantity that already has cases on the line goes on, and one seen above nothing stays above it.
    assert beside([(1, 2), (9, 4), (5, 9)], (5, 1)) == [("5", "2"), ("5", "3"), ("5", "4"), ("5", "5")]
    assert beside([("1/2",), ("5/2",)], ("3/2",)) == [("1",), ("2",), ("3",), ("7/2",)]


def test_a_rule_that_bends_beside_the_question_is_seen():
    """The larger of two numbers, with every case she asks for given. She was once told four that all lay before the bend.

    Of 1,200 such rules, 30 were called settled at a wrong value and 773 at the right one. Since 05d392406 her search finishes more
    often, and it is 47 and 980.
    """
    from tools.check_predictions_from_measurements import other_shapes

    found = other_shapes(0, 48)
    assert found.get("wrong", 0) <= 2 and found["right"] > 30
