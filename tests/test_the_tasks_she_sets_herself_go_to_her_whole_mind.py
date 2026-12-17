"""The tasks she sets herself to practise go to her whole mind, and her model is asked nothing.

LIVE 15 December 2026, 05:02 to 09:31 UTC: her curriculum put 38 tasks such as "Compute 317 * 220. Answer with just the
integer." to her model, which answered 8 in the 30 s each had. Every win it had kept since 17 November was a
multiplication. No way of hers read the task, for her arithmetic reader read neither sentence with the other beside it.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.autonomy import autonomous_initiative_loop as loop
from core.brain.verifier_curriculum import CycleReport
from core.cognition.her_ways_of_thinking import the_calculation_asked

pytestmark = pytest.mark.unit

_MULTIPLY = "Compute 317 * 220. Answer with just the integer."
_ORDER = "Fen is older than Dita. Dita is older than Gia. Who is oldest? Answer with just the name."
_OPEN_ORDER = "Fen is older than Gia. Dita is older than Gia. Who is oldest? Answer with just the name."
_FUNCTION = "Create a Python function `record_count(entries)` that returns the length of a finite list of integers."


def test_the_calculation_one_sentence_asks_is_read_beside_how_to_answer():
    assert the_calculation_asked(_MULTIPLY) == {"do": "value", "expression": "317 * 220"}
    assert the_calculation_asked("What is 12 + 5? Answer with only the answer.") == {"do": "value", "expression": "12 + 5"}


def test_two_calculations_or_none_put_no_calculation_to_her():
    assert the_calculation_asked("Compute 2 + 3. Compute 4 * 5.") is None
    assert the_calculation_asked("Which continent contains Peru? Answer with only the answer.") is None
    assert the_calculation_asked(_ORDER) is None


class _Gate:
    def __init__(self) -> None:
        self.calls: list[object] = []

    async def generate(self, *args, **kwargs):
        self.calls.append(args)
        raise AssertionError("her model was asked")


class _Practice:
    def __init__(self) -> None:
        self.answers: list[str] = []
        self.capture: bool | None = None

    async def run_cycle(self, solve, *, k, capture=True):
        self.capture = capture
        for task in (_MULTIPLY, _ORDER, _OPEN_ORDER, _FUNCTION):
            self.answers.append(await solve(task, "math"))
        return CycleReport(proposed=4, solved=sum(bool(answer) for answer in self.answers))


@pytest.mark.asyncio
async def test_a_task_she_set_herself_is_worked_out_by_her_and_what_none_of_her_ways_takes_stays_open(monkeypatch):
    gate, practice = _Gate(), _Practice()
    services = {"verifier_curriculum": practice, "inference_gate": gate}
    monkeypatch.setattr(loop, "optional_service", lambda name, default=None: services.get(name, default))

    await loop.AutonomousInitiativeLoop._curriculum_practice_step(SimpleNamespace(_emit_feed=lambda *a, **k: None))

    assert practice.answers == ["69740", "Fen", "", "```python\ndef record_count(entries):\n    return len(entries)\n```"]
    assert gate.calls == []
    assert practice.capture is False, "what her engines work out is no win of her model's to be trained on"


@pytest.mark.parametrize(("question", "answer"), [
    ("Lake View is deeper than Cedar Basin. Silver Cove is deeper than Lake View. Which is deepest?", "Silver Cove"),
    ("Lake View is deeper than Cedar Basin. Cedar Basin is deeper than Lake View. Which is deepest?", None),
    ("Lake View is deeper than Cedar Basin. Silver Cove is wider than Lake View. Which is deepest?", None),
    ("Lake View is not deeper than Cedar Basin. Which is deepest?", None),
])
def test_comparisons_account_for_order_dimension_and_consistency(question, answer):
    from core.cognition.strict_comparisons import (
        StrictComparisonProblem,
        prove_comparison_order,
        read_strict_comparisons,
    )

    bound = read_strict_comparisons(question)
    assert (prove_comparison_order(StrictComparisonProblem.model_validate(bound)).get("answer") if bound else None) == answer


@pytest.mark.parametrize("question", [
    "Don't write a Python function `small(xs)` that returns the minimum of a non-empty list of integers.",
    "Create a Python function `small(xs)` that returns the minimum of a list of positive integers.",
    "Create a Python function `small(xs)` that returns the minimum of a non-empty list of integers. Run it afterward.",
])
def test_list_function_reader_leaves_unconsumed_instructions_open(question):
    from core.cognition.integer_list_function import read_integer_list_function

    assert read_integer_list_function(question) is None
