"""Derive all possible values of a written Boolean expression from its known inputs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.reasoning.natural_deduction import And, Atom, Bot, Formula, Implies, Not, Or, parse

_MAX_FREE = 16
_WORDS = {"true": "true", "false": "false", "not": "~", "and": "&", "or": "|", "implies": "->"}
_WORD = re.compile(r"\b(?:true|false|not|and|or|implies)\b", re.IGNORECASE)
_REQUEST = re.compile(r"(?:please )?(?:evaluate|find the value of) (?:the |this )?boolean expression"
                      r"(?: *: *| +)(?:`([^`\n]+)`|([^\n]+?))[.!?]?", re.IGNORECASE)


def _formula(expression: str) -> Formula:
    """Use the proof system's expression grammar, including its operator precedence."""
    normalized = _WORD.sub(lambda match: _WORDS[match[0].casefold()], expression)
    try:
        return parse(normalized)
    except (IndexError, RecursionError) as exc:
        raise ValueError("incomplete or excessively nested Boolean expression") from exc


def _inputs(formula: Formula) -> set[str]:
    # Equivalence expands to two implications that share subexpressions.
    # Visit each actual node once, even for a chain of equivalences.
    pending = [formula]
    seen = set()
    names = set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Atom):
            names.add(node.name)
        elif isinstance(node, Not):
            pending.append(node.f)
        elif isinstance(node, (And, Or, Implies)):
            pending.extend((node.a, node.b))
    return names


class BooleanExpression(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    expression: str = Field(min_length=1, max_length=4096)
    known: dict[str, bool] = Field(default_factory=dict, max_length=1024)

    @model_validator(mode="after")
    def complete_scope(self) -> BooleanExpression:
        names = _inputs(_formula(self.expression))
        if self.known.keys() - names:
            raise ValueError("a supplied input does not occur in the expression")
        if len(names - self.known.keys()) > _MAX_FREE:
            raise ValueError("too many unknown inputs to derive every possible value")
        return self


def read_boolean_expression(said: str) -> dict[str, Any] | None:
    """Read a complete request for direct Boolean evaluation."""
    match = _REQUEST.fullmatch(said.strip())
    if match is None:
        return None
    expression = (match[1] or match[2]).strip()
    try:
        request = BooleanExpression(expression=expression)
    except ValueError:
        return None
    return request.model_dump(mode="json")


def _truth_values(formula: Formula, inputs: Mapping[str, int], mask: int) -> int:
    """Evaluate a shared formula graph using either one bit or a whole truth table."""
    memo: dict[int, int] = {}

    def evaluate(node: Formula) -> int:
        identity = id(node)
        if identity in memo:
            return memo[identity]
        if isinstance(node, Atom):
            value = inputs[node.name]
        elif isinstance(node, Bot):
            value = 0
        elif isinstance(node, Not):
            value = mask ^ evaluate(node.f)
        elif isinstance(node, And):
            value = evaluate(node.a) & evaluate(node.b)
        elif isinstance(node, Or):
            value = evaluate(node.a) | evaluate(node.b)
        elif isinstance(node, Implies):
            value = (mask ^ evaluate(node.a)) | evaluate(node.b)
        else:
            raise ValueError("unknown formula node")
        memo[identity] = value
        return value

    try:
        return evaluate(formula)
    except RecursionError as exc:
        raise ValueError("the expression is too deeply nested") from exc


def evaluate_boolean_expression(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    request = BooleanExpression.model_validate({key: value for key, value in given.items() if key != "within_s"})
    formula = _formula(request.expression)
    unknown = sorted(_inputs(formula) - request.known.keys())
    rows = 1 << len(unknown)
    mask = (1 << rows) - 1
    inputs = {name: mask if value else 0 for name, value in request.known.items()}
    # In binary assignment order, the i-th variable alternates in blocks of
    # 2**i bits. The quotient constructs the repeated pattern in one operation.
    for index, name in enumerate(unknown):
        block = 1 << index
        inputs[name] = (mask // ((1 << block) + 1)) << block
    table = _truth_values(formula, inputs, mask)
    count = table.bit_count()

    def assignment(rank: int, expected: bool) -> dict[str, bool]:
        values = {**request.known, **{name: bool(rank & (1 << index)) for index, name in enumerate(unknown)}}
        if _truth_values(formula, {name: int(value) for name, value in values.items()}, 1) != int(expected):
            raise ValueError("the truth table's witness did not reproduce")
        return values

    def first(bits: int) -> int:
        return (bits & -bits).bit_length() - 1

    true_case = assignment(first(table), True) if table else None
    false_case = assignment(first(mask ^ table), False) if table != mask else None
    # A variable is necessary precisely when its two cofactors disagree.
    # Compare the rows with just this input flipped, in parallel. Preserve
    # a concrete counterexample whenever removing it changes the answer.
    necessary = {}
    redundant = []
    for index, name in enumerate(unknown):
        stride = 1 << index
        differs = (table ^ (table >> stride)) & (mask ^ inputs[name])
        if not differs:
            redundant.append(name)
            continue
        rank = first(differs)
        low = bool(table & (1 << rank))
        necessary[name] = {
            "false_input": assignment(rank, low),
            "true_input": assignment(rank + stride, not low),
        }
    answer = "true" if count == rows else "false" if count == 0 else "both true and false are possible"
    detail = f"The expression is true in {count} of {rows} possible assignments to its unspecified inputs."
    if true_case is not None and false_case is not None:
        detail += f" For example, {json.dumps(true_case)} gives true and {json.dumps(false_case)} gives false."
    if redundant:
        detail += f" Its value is independent of these unspecified inputs: {', '.join(redundant)}."
    return f"value of {request.expression}", answer, detail, {
        "status": "proved", "unknown": unknown, "assignments": rows, "true_assignments": count,
        "true_witness": true_case, "false_witness": false_case,
        "necessary_inputs": necessary, "redundant_inputs": redundant,
    }
