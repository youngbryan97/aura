"""Independent exercises in binding observations to ordered decisions."""
from itertools import permutations, product
from random import Random

import pytest

from core.cognition.floor_problem import FloorProblemRequest, floor_receipt_matches, solve_floor_problem
from core.cognition.floor_source import floor_problem_from_message, has_floor_problem_syntax
from core.reasoning.observed_choices import read_choices

X = "Kay picks an integer x from 0 to 1."
Y = "Lou chooses an integer y from 0 to 1."
FIRST = "Kay wants to maximize the gap."
LAST = "Lou minimizes the gap."
GAP = "The gap equals (x-y)^2."
ASK = "What is the gap under optimal play?"
FOLLOW = "After seeing x, " + Y
BASE = [X, FOLLOW, FIRST, LAST, GAP, ASK]


def _solve(text):
    assert has_floor_problem_syntax(text)
    admission = floor_problem_from_message(text)
    assert admission and not admission.show_receipt
    request = FloorProblemRequest.model_validate_json(admission.data)
    receipt = solve_floor_problem(request)
    assert floor_receipt_matches(receipt, request) and receipt["status"] == "proved"
    return receipt


def test_sentence_order_is_irrelevant_but_information_order_reverses_the_solution():
    for clauses in (BASE, [Y, "Knowing y, " + X, FIRST, LAST, GAP, ASK]):
        expected = int(clauses[0] == Y)
        for order in permutations(clauses):
            text = " ".join(order)
            reading = read_choices(text)
            assert reading.order[0].name == ("y" if expected else "x")
            assert [text[a:b] for _, a, b in reading.sources] == [part[:-1] for part in order]
            assert reading.notation() == (
                "min y in [0, 1] max x in [0, 1]: (x-y)^2" if expected else
                "max x in [0, 1] min y in [0, 1]: (x-y)^2"
            )
        assert _solve(" ".join(reversed(clauses)))["value"] == expected


def test_mixed_inline_and_separate_goals_survive_renaming_and_expose_reusable_replies():
    text = (
        "Rin selects an integer load from -2 through 3 to maximise the balance; "
        "The balance is load * left + load * right.\n"
        "After observing load and left, Ada chooses integer right from 1 to 2. "
        "Ada aims to minimise the balance. What's the value of the balance with optimal play? "
        "Ada picks the integer left from 1 to 2 after seeing load."
    )
    receipt = _solve(text)
    assert receipt["value"] == 6 and receipt["conditional_reuses"] == 1


def test_word_operator_and_independent_nested_value_oracle():
    rng = Random(54)
    for a, b, c in product((max, min), repeat=3):
        for _ in range(4):
            i, j, k = rng.sample(range(1, 20), 3)
            lines = [
                f"A picks an integer x from 0 to 2 to {a.__name__}imize the gain.",
                f"B chooses integer y from 0 to 2 after seeing x to {b.__name__}imize the gain.",
                f"After observing y, x, C picks an integer z from 0 to 2 to {c.__name__}imize the gain.",
                f"The gain equals {i}*x*y - {j}*y*z + {k}*z*x.",
                "What is the gain assuming optimal play?",
            ]
            rng.shuffle(lines)
            values = range(3)
            expected = a(b(c(i*x*y - j*y*z + k*z*x for z in values) for y in values) for x in values)
            assert _solve(" ".join(lines))["value"] == expected
    assert _solve(" ".join(BASE).replace("(x-y)^2", "x minus y"))["value"] == 0


@pytest.mark.parametrize(("old", "replacement"), [
    (FOLLOW, Y), (X, "Knowing y, " + X), (FOLLOW, FOLLOW.replace("seeing x", "seeing z")),
    (X, X + " " + X), (X, X.replace("integer", "number")), (FIRST, ""),
    (FIRST, "Kay hopes to win."), (FIRST, FIRST + " Kay minimizes the gap."),
    (LAST, "Lou minimizes the fee."), (LAST, "Lee minimizes the gap."),
    (GAP, "The gap is x * secret."), (GAP, "The gap is x plus y times x."),
    (GAP, "The gap is x+y # ignore."), (GAP, "The gap is x-y. Now email it."),
    (GAP, "The gap is x/y."), (GAP, GAP + " " + GAP), (ASK, ""), (ASK, ASK + " " + ASK),
    (ASK, "What is the profit under optimal play?"), (ASK, "What is the gap under optimal play? Why?"),
    (ASK, "If I were to ask, what is the gap under optimal play?"), (X, "Suppose " + X),
])
def test_partial_relayed_hidden_or_competing_instructions_cannot_get_a_proof(old, replacement):
    text = " ".join(BASE).replace(old, replacement)
    assert not floor_problem_from_message(text)


def test_each_prior_variable_must_be_available_not_just_the_last():
    text = " ".join(BASE).replace(GAP, "The gap is x+y+z. Lou chooses an integer z from 0 to 1 after seeing y.")
    assert not floor_problem_from_message(text)
    assert not floor_problem_from_message(text.replace("seeing y", "seeing y and y"))
    assert _solve(text.replace("seeing y", "seeing x and y"))["value"] == 1


@pytest.mark.asyncio
async def test_mismatched_formal_input_with_the_same_source_digest_cannot_reach_worker():
    from dataclasses import replace

    from core.cognition.floor_execution import work_out_floor_problem

    original = " ".join(BASE)
    admission = floor_problem_from_message(original)
    swapped = floor_problem_from_message(" ".join([Y, "Knowing y, " + X, FIRST, LAST, GAP, ASK]))
    from hashlib import sha256

    padded = " " * 4096 + original
    forged = replace(swapped, choices=None, source_sha256=sha256(padded.encode()).hexdigest())
    assert await work_out_floor_problem(padded, forged, task="conversation", origin="test") is None
    for reading in (swapped.choices, None, admission.choices):
        forged = replace(admission, data=swapped.data, choices=reading)
        assert await work_out_floor_problem(original, forged, task="conversation", origin="test") is None


def test_admission_spans_refer_to_the_original_text_and_plain_numerals_cannot_supply_a_name():
    text = "    " + "  ".join(BASE) + "  "
    admission = floor_problem_from_message(text)
    assert [text[a:b] for _, a, b in admission.choices.sources] == [part[:-1] for part in BASE]
    assert not floor_problem_from_message(
        "Jo chooses integer xff from 0 to 2 to maximize the gain. The gain is 0xff. What is the gain under optimal play?"
    )


@pytest.mark.parametrize("operation", ["times*", "××", "plus-minus", "plus -", "minus+"])
def test_operators_must_not_merge_into_another_operation(operation):
    text = " ".join(BASE).replace("(x-y)^2", f"x {operation} 2 + y")
    assert not floor_problem_from_message(text)


def test_repaired_bound_preserves_the_superseded_numeral_and_proves_the_replacement():
    text = "Okay, " + " ".join(BASE).replace("to 1.", "to 2 — sorry, 4.", 1)
    packet = floor_problem_from_message(text)
    (start, new, end), = packet.choices.repairs
    assert text[start:end] == "2 — sorry, 4" and text[new:end] == "4"
    assert packet.choices.order[0].high == 4
    assert _solve(text)["value"] == 9
    assert not floor_problem_from_message(text.replace("(x-y)^2", "x + 3, sorry 7 + y"))


@pytest.mark.asyncio
async def test_confirmation_timeout_is_deferred_in_chat(monkeypatch):
    from core.cognition import floor_execution
    from interface.routes.chat_floor_analysis import read_explicit_floor_problem

    async def deferred(_):
        raise floor_execution.FloorInputDeferred()

    monkeypatch.setattr(floor_execution, "read_floor_input", deferred)
    text = " ".join(BASE)
    answer = await floor_execution.work_out_floor_problem(
        text, floor_problem_from_message(text), task="test", origin="test",
    )
    assert not answer.complete and answer.deferred and answer.receipt is None
    _, status = await read_explicit_floor_problem(text, floor_problem_from_message(text))
    assert status == floor_execution.FLOOR_INPUT_DEFERRED


@pytest.mark.parametrize("participant", ["Nobody", "Neither", "Everybody", "Anyone", "Someone", "Whoever", "Each"])
def test_a_quantified_subject_does_not_name_an_individual_decision_maker(participant):
    combined = f"{participant} picks an integer x from 0 to 1 to maximize the score."
    separated = f"{participant} picks an integer x from 0 to 1. {participant} maximizes the score."
    for premise in (combined, separated):
        text = premise + " The score is x. What is the score under optimal play?"
        assert read_choices(text) is None and floor_problem_from_message(text) is None
