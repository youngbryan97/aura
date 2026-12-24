"""Show the checked counterexamples and measurements behind an unresolved prediction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from core.learning.procedure_induction import Program
from core.learning.semantic_program_ir import SemanticValue, semantic_value_to_json

if TYPE_CHECKING:
    from core.cognition.observation_prediction import _Question


def _calculation(program: Program, inputs: tuple[SemanticValue, ...]) -> str:
    """Show one checked witness on the question's actual operands."""
    symbols = {"add": "+", "sub": "−", "mul": "×", "idiv": "//", "mod": "mod"}
    registers = [
        f"({value})" if type(value) is int and value < 0 else str(semantic_value_to_json(value))
        for value in inputs
    ]
    for step in program.instructions:
        args = [registers[i] for i in step.args]
        if step.op in symbols:
            term = f"({args[0]} {symbols[step.op]} {args[1]})"
        elif step.op == "neg":
            term = f"(−{args[0]})"
        elif step.op == "absv":
            term = f"abs({args[0]})"
        else:
            term = f"{step.op.rstrip('_')}({', '.join(args)})"
        registers.append(term)
    return registers[program.result_register]


def disagreement(
    question: _Question, viable: list[tuple[SemanticValue, Program]], source: str, evidence: dict[str, Any],
    *, depth: int,
) -> str:
    """Check two incompatible predictions and, if possible, a different case separating them."""
    from core.learning.observed_procedure import _check, _check_rows
    from core.learning.separating_measurement import separating_measurement

    plan = separating_measurement(
        question.observations, question.inputs, predictions=frozenset(value for value, _ in viable),
        depth=depth,
    ) if question.passage is None or question.passage.ordered_rows else None
    if plan:
        first, second = plan.witnesses
    else:
        first = viable[0]
        second = next(item for item in viable if item[0] != first[0])
    witnesses = []
    for expected, program in (first, second):
        checks = _check_rows(program, question.observations, source)
        result, receipt = _check(program, question.inputs, source)
        if result != expected:
            raise ValueError("The competing prediction failed replay.")
        witnesses.append({"witness": program.to_dict(), "prediction": semantic_value_to_json(expected),
                          "observation_receipts": checks, "execution_sha256": receipt})
    evidence["disagreement"] = witnesses
    detail = (f"Two rules agree on all {len(question.observations)} observations but disagree here. "
              f"One gives `{_calculation(first[1], question.inputs)} = {semantic_value_to_json(first[0])}` "
              f"and the other gives `{_calculation(second[1], question.inputs)} = {semantic_value_to_json(second[0])}`.")
    if plan:
        checked = [_check(program, plan.inputs, source) for _, program in plan.witnesses]
        if checked[0][0] == checked[1][0]:
            raise ValueError("The proposed measurement did not separate the replayed procedures.")
        values = [semantic_value_to_json(item) for item in plan.inputs]
        settings = ", ".join(f"{key} = {v}" for key, v in zip(question.fields, values, strict=True))
        evidence["proposed_observation"] = {
            "fields": list(question.fields), "inputs": values,
            "predictions": [semantic_value_to_json(result) for result, _ in checked],
            "execution_receipts": [receipt for _, receipt in checked],
            "worst_remaining_predictions": plan.worst_remaining,
            "selected_trial": plan.selected_trial,
        }
        return detail + (f" If you can measure `{settings}`, "
                         f"what is the observed value of {question.target}?")
    from core.learning.separating_measurement import pairwise_suggestion

    return detail + pairwise_suggestion(
        question.observations, question.fields, question.inputs, (first, second), source, evidence,
    )
