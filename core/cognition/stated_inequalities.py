"""Bind bounded quantity statements to exact rational possibility and necessity."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from core.cognition.stated_quantities import _ENDS, _EQUAL, _expression
from core.language.quantity_relations import RELATIONS
from core.reasoning.linear_arithmetic import FarkasCertificate, LinConstraint, negate_constraint, verifies_linear_assignment
from core.reasoning.linear_modal import LinearQuery, decide_linear_query

_QUESTION = re.compile(r"(Must|Can)\s+(.+?)\s+be\s+(.+?)\?", re.I)
_PREFIX = re.compile(r"(?P<relation>" + "|".join(sorted(RELATIONS, key=len, reverse=True)) + r")\s+(?P<rhs>.+)")


@dataclass(frozen=True, slots=True)
class InequalityReading:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str
    resolved: bool
    certificate: dict[str, Any]


def _rows(lhs: str, rhs: str) -> tuple[LinConstraint, ...]:
    rhs = " ".join(rhs.casefold().split())
    pattern = _PREFIX.fullmatch(rhs)
    op = RELATIONS[pattern["relation"]][0] if pattern else "=="
    if pattern:
        rhs = pattern["rhs"]
    left, constant = _expression(lhs)
    other, threshold = _expression(rhs)
    left.subtract(other)
    terms = tuple(sorted((name, Fraction(value)) for name, value in left.items() if value))
    swapped = tuple((name, -value) for name, value in terms)
    bound = threshold - constant
    if op == "==":
        return LinConstraint(terms, bound), LinConstraint(swapped, -bound)
    if op in (">", ">="):
        return (LinConstraint(swapped, -bound, op == ">"),)
    return (LinConstraint(terms, bound, op == "<"),)


def _certificate(rows: tuple[LinConstraint, ...], proof: FarkasCertificate) -> dict[str, Any]:
    return {"constraints": [row.to_dict() for row in rows], **proof.to_dict()}


def _point(values: dict[str, Fraction]) -> dict[str, str]:
    return {key: str(value) for key, value in sorted(values.items())}


def asked_about_inequalities(text: str) -> InequalityReading | None:
    """Ground each premise and the modal, then check a witness or refutation."""
    if not 0 < len(text) <= 4096 or text.count("?") != 1:
        return None
    parts = [part.strip() for part in _ENDS.split(text) if part.strip()]
    questions = [part for part in parts if part.endswith("?")]
    if len(questions) != 1 or not 2 <= len(parts) <= 17:
        return None
    question, = questions
    modal = _QUESTION.fullmatch(question)
    if modal is None:
        return None
    premises = []
    try:
        for clause in parts:
            if clause == question:
                continue
            if (statement := _EQUAL.fullmatch(clause)) is None:
                return None
            premises.extend(_rows(statement["left"], statement["right"]))
        goal = _rows(modal[2], modal[3])
    except ValueError:
        return None
    names = {name for row in premises for name, _ in row.coeffs}
    if not names or not {name for row in goal for name, _ in row.coeffs} <= names or len(names) > 8:
        return None

    start = text.rindex(question)
    span = start, start + len(question)
    base = tuple(premises)

    def result(answer: str, how: str, data: dict[str, Any], *, resolved: bool = True) -> InequalityReading:
        return InequalityReading(((span, answer),), how, resolved, data)

    evidence = decide_linear_query(LinearQuery(base, goal, "possible" if modal[1].casefold() == "can" else "necessary"))
    if evidence is None:
        return result("The requested bound remains unresolved.", "The search did not produce a checked conclusion.",
                      {}, resolved=False)
    if evidence.conclusion == "inconsistent":
        return result("The stated constraints are inconsistent.", "A checked combination of the premises gives a contradiction.",
                      {"premise_refutation": _certificate(base, evidence.refutations[0])}, resolved=False)
    assert evidence.witness is not None
    witness = _point(evidence.witness)
    if evidence.conclusion == "possible":
        return result("Yes.", "A rational assignment satisfies the premises and the requested bound together.",
                      {"witness": witness, "constraints": [row.to_dict() for row in (*base, *goal)]})
    if evidence.conclusion == "impossible":
        return result("No.", "Adding the requested bound to the premises gives a checked contradiction.",
                      {"premise_witness": witness, "refutation": _certificate((*base, *goal), evidence.refutations[0])})
    if evidence.conclusion == "contingent":
        violation = next(negate_constraint(row) for row in goal
                         if verifies_linear_assignment((negate_constraint(row),), evidence.witness))
        return result("No.", "A rational assignment satisfies the premises and violates the requested bound.",
                      {"counterexample": witness, "constraints": [row.to_dict() for row in (*base, violation)]})
    refutations = [_certificate((*base, negate_constraint(row)), proof)
                   for row, proof in zip(goal, evidence.refutations, strict=True)]
    return result("Yes.", "Every way to violate the requested bound gives a checked contradiction.",
                  {"premise_witness": witness, "refutations": refutations})
