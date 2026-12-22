"""Independent evaluations of Boolean formulas through Aura's native worker."""

from itertools import product
import json
from random import Random

import pytest

from core.cognition.boolean_expression import evaluate_boolean_expression
from core.cognition.native_problem import work_out_native_directive
from core.epistemics.checked_answer import answer_from_specialist


def test_generated_formulas_agree_with_scalar_truth_values():
    random = Random(105)
    names = ("a", "b", "c")

    def generate(depth):
        if not depth or random.random() < 0.2:
            name = random.choice((*names, "true", "false"))
            return name, lambda case: case[name]
        left, a = generate(depth - 1)
        if random.randrange(5) == 0:
            return f"not ({left})", lambda case: not a(case)
        right, b = generate(depth - 1)
        op, evaluate = random.choice((
            ("and", lambda a, b: a and b),
            ("or", lambda a, b: a or b),
            ("->", lambda a, b: (not a) or b),
            ("<->", lambda a, b: a == b),
        ))
        return f"({left}) {op} ({right})", lambda case: evaluate(a(case), b(case))

    # These expressions and their truth values are generated here, with no
    # external evaluation questions or answers.
    for _ in range(256):
        expression, scalar = generate(4)
        evidence = evaluate_boolean_expression({"expression": expression})[3]
        free = evidence["unknown"]
        rows = [{"true": True, "false": False, **dict(zip(free, values))}
                for values in product((False, True), repeat=len(free))]
        expected = [scalar(row) for row in rows]
        assert evidence["assignments"] == len(expected)
        assert evidence["true_assignments"] == sum(expected)
        essential = {name for name in free if any(
            value != scalar({**row, name: not row[name]}) for row, value in zip(rows, expected)
        )}
        assert set(evidence["necessary_inputs"]) == essential
        assert set(evidence["redundant_inputs"]) == set(free) - essential
        for name, pair in evidence["necessary_inputs"].items():
            low, high = pair["false_input"], pair["true_input"]
            assert low[name] is False and high == {**low, name: True}
            assert scalar({"true": True, "false": False, **low}) != scalar({"true": True, "false": False, **high})
        for key, value in (("true_witness", True), ("false_witness", False)):
            case = evidence[key]
            assert (case is not None) == (value in expected)
            if case is not None:
                assert scalar({"true": True, "false": False, **case}) == value


def test_unknowns_may_be_eliminated_by_a_shared_boolean_relation():
    # More than a trillion syntactic leaves if its equivalences were
    # duplicated into an ordinary tree.
    expression = " <-> ".join(["x"] * 44)
    evidence = evaluate_boolean_expression({"expression": expression})[3]
    assert evidence["assignments"] == evidence["true_assignments"] == 2

    controlled = evaluate_boolean_expression({
        "expression": "(interlock and demand) or override",
        "known": {"interlock": False, "override": False},
    })[3]
    assert controlled["assignments"] == 2 and controlled["true_assignments"] == 0
    assert controlled["false_witness"]["interlock"] is False
    assert controlled["redundant_inputs"] == ["demand"]
    assert not controlled["necessary_inputs"]

    # Once the override is known, the sensor cannot affect the output;
    # without it, the sensor may be essential.
    conditional = {"expression": "(sensor and enable) or override", "known": {"override": True}}
    assert evaluate_boolean_expression(conditional)[3]["redundant_inputs"] == ["enable", "sensor"]
    conditional["known"]["override"] = False
    assert set(evaluate_boolean_expression(conditional)[3]["necessary_inputs"]) == {"enable", "sensor"}


def test_large_truth_table_is_exact():
    expression = " or ".join(f"switch{i}" for i in range(16))
    analysis = evaluate_boolean_expression({"expression": expression})[3]
    assert analysis["assignments"] == 65_536
    assert analysis["true_assignments"] == 65_535
    assert not any(analysis["false_witness"].values())
    with pytest.raises(ValueError):
        evaluate_boolean_expression({"expression": expression + " or another"})
    with pytest.raises(ValueError):
        evaluate_boolean_expression({"expression": expression, "known": {"unrelated": True}})


@pytest.mark.asyncio
@pytest.mark.parametrize(("words", "expected"), (
    ("Evaluate the Boolean expression: not false and (true or false).", "true"),
    ("Find the value of this Boolean expression `(true or false) and false`.", "false"),
    ("Evaluate the Boolean expression: (open and clear) or bypass", "both true and false are possible"),
))
async def test_explicit_boolean_requests_use_the_native_worker(words, expected):
    result = await work_out_native_directive(words, within_s=8)
    assert result and result.complete
    assert result.backend == "boolean expression" and result.receipt["answer"] == expected
    retained = json.loads(json.dumps(result.receipt))
    assert answer_from_specialist(words, retained)
    assert answer_from_specialist(words + " Then change the file.", retained) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("words", (
    "Don't evaluate the Boolean expression: true.",
    "Evaluate the Boolean expression: (true",
    "Evaluate the Boolean expression: true. Then read my file.",
    "Evaluate the Boolean expression: __import__('os')",
))
async def test_incomplete_or_non_boolean_requests_do_not_dispatch(words):
    assert await work_out_native_directive(words, within_s=4) is None


@pytest.mark.asyncio
async def test_the_desktop_can_answer_without_model_generation(monkeypatch):
    from tests.test_a_typed_order_question_is_proved_by_her import _asked

    payload = await _asked(monkeypatch, "Evaluate the Boolean expression: true and not false.")
    assert payload["status"] == "native_problem_checked"
    assert "yielded true" in payload["response"]
    assert not payload["live_turn_contract"]["model_generation_used"]


@pytest.mark.asyncio
async def test_a_rehashed_incorrect_result_never_qualifies_as_a_proof():
    from core.agency.autonomous_task_engine import AutonomousTaskEngine
    from core.runtime.chat_delivery_journal import canonical_request_hash

    words = "Evaluate the Boolean expression: true or false."
    result = await work_out_native_directive(words, within_s=8)
    assert result and result.complete
    retained = json.loads(json.dumps(result.receipt))
    assert AutonomousTaskEngine._checked_computation_receipt({"computation_receipt": retained}, words)
    retained["answer"] = "false"
    retained["worker_evidence"]["true_assignments"] = 0
    retained["receipt_sha256"] = canonical_request_hash({k: v for k, v in retained.items() if k != "receipt_sha256"})
    assert not AutonomousTaskEngine._checked_computation_receipt({"computation_receipt": retained}, words)
    assert answer_from_specialist(words, retained) is None
