"""Predict a new named outcome from conditional observations in an ordinary turn."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.learning.procedure_induction import TaskInstance
from core.learning.prose_observations import (
    read_named_values,
    read_observations,
    split_conditional,
    valid_label,
)
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS

_TEXT_LIMIT = 4096
_COMPOSITION_ROUNDS = 2
_OUTCOME = re.compile(r"what\s+(?:is|was|will be|would be)\s+(?:the\s+)?(?P<label>.+)", re.IGNORECASE)


class ObservationPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text: str = Field(min_length=1, max_length=_TEXT_LIMIT)


@dataclass(frozen=True, slots=True)
class _Question:
    target: str
    fields: tuple[str, ...]
    observations: tuple[TaskInstance, ...]
    inputs: tuple[int | bool, ...]


def _read_question(text: str) -> _Question:
    from core.learning.active_procedure import _MAX_ROWS

    examples, separator, question = text.strip().rpartition(".")
    if not separator or not question.rstrip().endswith("?"):
        raise ValueError("The observations need a final question about a new case.")
    condition, outcome = split_conditional(question.strip().removesuffix("?"))
    outcome_question = _OUTCOME.fullmatch(outcome.strip())
    if outcome_question is None:
        raise ValueError("The question must name the outcome it asks for.")
    label = " ".join(outcome_question["label"].casefold().split())
    if not valid_label(label):
        raise ValueError("The question must name a single outcome.")
    fields, target, rows = read_observations(examples, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1)
    values = read_named_values(condition)
    if label != target or values.keys() != set(fields):
        raise ValueError("The question and observations must name the same inputs and outcome.")
    kind = type(rows[0]["output"])
    if (any(type(value) is not kind for value in values.values())
            or any(type(row["output"]) is not kind or any(type(value) is not kind for value in row["inputs"]) for row in rows)):
        raise ValueError("The observations and question must use one exact value type throughout.")
    observed = tuple(TaskInstance(tuple(row["inputs"]), row["output"]) for row in rows)
    if len({row.inputs for row in observed}) != len(observed):
        raise ValueError("Supply distinct observed cases so each observation is counted once.")
    return _Question(label, fields, observed, tuple(values[field] for field in fields))


def read_observation_prediction(said: str) -> dict[str, str] | None:
    """Bind the entire statement or let the ordinary turn handle it."""
    if len(said) > _TEXT_LIMIT or not said.rstrip().endswith("?") or said.count(".") < 4:
        return None
    try:
        _read_question(said)
    except ValueError:
        return None
    return {"text": said}


def _predict_boolean(question: _Question, asked: str, source: str) -> tuple[str, str, str, dict[str, Any]]:
    from core.cognition.boolean_law import derive_boolean_law

    rows = [{"inputs": list(one.inputs), "output": one.output} for one in question.observations]
    check_count = max(2, len(rows) // 3)
    _, _, method, law = derive_boolean_law({
        "variables": list(question.fields), "support": rows[:-check_count], "checks": rows[-check_count:],
        "queries": [list(question.inputs)],
    })
    evidence = {"status": "unresolved", "source_sha256": source, "law_evidence": law}
    if law["status"] != "proved":
        return asked, "an unresolved result", method, evidence
    prediction, = law["predictions"]
    value = prediction["output"]
    evidence.update(status="proved", result=value)
    return asked, str(value).lower(), method, evidence


def predict_from_observations(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Establish consensus over the bounded grammar, then replay a witness."""
    from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
    from core.learning.active_procedure import compile_observation_pool
    from core.learning.observed_procedure import _check, _check_rows
    from core.runtime.chat_delivery_journal import canonical_request_hash

    asked = "a prediction from the stated observations"
    evidence: dict[str, Any] = {"status": "unresolved"}
    try:
        text = ObservationPrediction.model_validate(given).text
        question = _read_question(text)
        asked = f"the predicted {question.target}"
        source = canonical_request_hash({"statement": text})
        if type(question.inputs[0]) is bool:
            return _predict_boolean(question, asked, source)
        rows = tuple(dict.fromkeys([*(one.inputs for one in question.observations), question.inputs]))
        positions = {values: index for index, values in enumerate(rows)}
        pool = compile_observation_pool(rows, depth=_COMPOSITION_ROUNDS)
        checks = [(positions[one.inputs], one.output) for one in question.observations]
        target = positions[question.inputs]
        viable = [(values[target], program) for values, program in pool.hypotheses
                  if type(values[target]) is int
                  and all(type(values[index]) is int and values[index] == observed for index, observed in checks)]
        answers = sorted({result for result, _ in viable})
        evidence.update(source_sha256=source, composition_rounds=_COMPOSITION_ROUNDS,
                        candidate_value_evaluations=pool.evaluated, complete_search=pool.complete,
                        distinct_predictions=answers[:8], prediction_count=len(answers),
                        observations=len(checks))
        if not pool.complete:
            return asked, "an unresolved result", "The bounded search stopped before it established agreement.", evidence
        if not answers:
            return asked, "an unresolved result", "No rule in the searched grammar reproduced every stated observation.", evidence
        if len(answers) > 1:
            return asked, "an unresolved result", (
                f"Rules consistent with the observations disagree on the new case. "
                f"Their predictions include {answers[0]} and {answers[1]}."
            ), evidence
        value, program = viable[0]
        observation_checks = _check_rows(program, question.observations, source)
        verified, execution = _check(program, question.inputs, source)
        if type(verified) is not int or verified != value:
            raise ValueError("The prediction disagrees with the exact replay.")
        evidence.update(status="proved", result=verified, witness=program.to_dict(),
                        observation_receipts=observation_checks, execution_sha256=execution)
        return asked, str(verified), (
            f"Within {_COMPOSITION_ROUNDS} rounds of composing the available operations, every rule defined on the supplied cases that fits "
            f"the {len(checks)} observations gives this value on the new inputs. "
            "The Floor replayed a rule on the observations and the new case."
        ), evidence
    except (ValueError, TypeError, FloorResourceLimit, OutOfFuel, Stuck) as exc:
        return asked, "an unresolved result", str(exc)[:240], evidence
