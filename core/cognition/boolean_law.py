"""Infer an exact low-degree Boolean polynomial from independent observations."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

Label = Annotated[str, Field(min_length=1, max_length=128)]
Bits = Annotated[list[bool], Field(min_length=1, max_length=12)]


class BooleanObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    inputs: Bits
    output: bool


class BooleanLaw(BaseModel):
    """The ordered factors, fitting observations, and a separate evaluation set."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    variables: list[Label] = Field(min_length=1, max_length=12)
    support: list[BooleanObservation] = Field(min_length=2, max_length=512)
    checks: list[BooleanObservation] = Field(min_length=1, max_length=512)
    queries: list[Bits] = Field(default_factory=list, max_length=128)
    max_degree: int = Field(default=3, ge=0, le=3)

    @classmethod
    def from_observed_rows(
        cls, variables: Sequence[str], rows: Sequence[Mapping[str, Any]], *, queries: Sequence[Sequence[bool]] = (),
    ) -> BooleanLaw:
        checks = max(2, len(rows) // 3)
        return cls.model_validate({"variables": list(variables), "support": list(rows[:-checks]),
                                   "checks": list(rows[-checks:]), "queries": [list(row) for row in queries]})


    @model_validator(mode="after")
    def distinguish_observations(self) -> BooleanLaw:
        if len(set(self.variables)) != len(self.variables):
            raise ValueError("each input needs a distinct label")
        rows = [tuple(row.inputs) for row in (*self.support, *self.checks)]
        if any(len(row) != len(self.variables) for row in (*rows, *self.queries)):
            raise ValueError("each observation must contain exactly the declared inputs")
        if len(set(rows)) != len(rows):
            raise ValueError("the fitting and evaluation assignments must be distinct")
        return self


def _rank(bits: list[bool]) -> int:
    return sum(int(value) << index for index, value in enumerate(bits))


def _assignment(rank: int, variables: int) -> list[bool]:
    return [bool(rank & (1 << index)) for index in range(variables)]


def _monomials(variables: int, degree: int) -> tuple[int, ...]:
    return tuple(sum(1 << index for index in indexes)
                 for order in range(degree + 1) for indexes in combinations(range(variables), order))


def _features(rank: int, terms: tuple[int, ...]) -> int:
    return sum(1 << index for index, term in enumerate(terms) if rank & term == term)


# A row of the linear system over GF(2), with its right-hand side and the
# original observation combination that produced it.
type Equation = tuple[int, bool, int]


def _reduce(row: Equation, basis: dict[int, Equation]) -> Equation:
    coefficients, output, origin = row
    while coefficients:
        pivot = coefficients.bit_length() - 1
        if pivot not in basis:
            break
        prior, result, provenance = basis[pivot]
        coefficients ^= prior
        output ^= result
        origin ^= provenance
    return coefficients, output, origin


def _fit(rows: list[BooleanObservation], terms: tuple[int, ...]) -> tuple[dict[int, Equation], int | None]:
    basis = {}
    for index, observed in enumerate(rows):
        row = _reduce((_features(_rank(observed.inputs), terms), observed.output, 1 << index), basis)
        coefficients, output, origin = row
        if coefficients:
            basis[coefficients.bit_length() - 1] = row
        elif output:
            return basis, origin
    return basis, None


def _predict(rank: int, terms: tuple[int, ...], coefficients: int) -> bool:
    return bool((_features(rank, terms) & coefficients).bit_count() % 2)


def derive_boolean_law(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    request = BooleanLaw.model_validate({key: value for key, value in given.items() if key != "within_s"})
    n = len(request.variables)
    asked = "derive a Boolean polynomial from the supplied observations"
    conflicts = []
    for degree in range(min(n, request.max_degree) + 1):
        terms = _monomials(n, degree)
        basis, contradiction = _fit(request.support, terms)
        if contradiction is None:
            break
        conflicts.append({"degree": degree, "inconsistent_observations": [
            index + 1 for index in range(len(request.support)) if contradiction & (1 << index)
        ]})
    else:
        return asked, "the proposed polynomial family is refuted", (
            "The fitting observations imply a contradiction at every allowed polynomial degree."
        ), {"status": "refuted", "conflicts": conflicts}

    evidence = {
        "status": "unresolved", "variables": request.variables, "degree": degree,
        "coefficient_count": len(terms), "support_rank": len(basis), "lower_degree_conflicts": conflicts,
        "support_count": len(request.support),
    }
    if len(basis) < len(terms):
        # A new assignment is useful exactly when its monomial row is outside
        # the span of what she has seen. Its two outcomes distinguish models.
        observed = {_rank(row.inputs) for row in request.support}
        candidate = next((rank for rank in range(1 << n) if rank not in observed
                          and _reduce((_features(rank, terms), False, 0), basis)[0]), None)
        if candidate is not None:
            evidence["next_observation"] = {"inputs": _assignment(candidate, n), "possible_outputs": [False, True]}
        return asked, "more observations are needed", (
            f"Degree {degree} is consistent with the observations, with {len(basis)} independent equations "
            f"for {len(terms)} coefficients. A new independent experiment is required."
        ), evidence

    # Solve the triangular system from low to high coefficients. Every
    # coefficient is constrained by the support, independently of checks.
    coefficients = 0
    for pivot, (row, output, _) in sorted(basis.items()):
        if bool((row & coefficients).bit_count() % 2) != output:
            coefficients |= 1 << pivot
    active = [term for index, term in enumerate(terms) if coefficients & (1 << index)]

    def directly(inputs: list[bool]) -> bool:
        # Substitute into the learned polynomial without the elimination
        # machinery. Each selected conjunction contributes one parity bit.
        return bool(sum(all(value for i, value in enumerate(inputs) if term & (1 << i))
                        for term in active) % 2)

    for row in request.support:
        if directly(row.inputs) != row.output or _predict(_rank(row.inputs), terms, coefficients) != row.output:
            raise ValueError("the fitted polynomial did not reproduce its own observations")
    polynomial = [[name for index, name in enumerate(request.variables) if term & (1 << index)]
                  for term in active]
    evidence["terms"] = polynomial
    evidence["check_count"] = len(request.checks)
    check_results = [{"inputs": row.inputs, "expected": row.output, "predicted": directly(row.inputs)}
                     for row in request.checks]
    evidence["checks"] = check_results
    evidence["checked_correct"] = sum(row["expected"] == row["predicted"] for row in check_results)
    if evidence["checked_correct"] != len(request.checks):
        evidence["status"] = "refuted"
        evidence["counterexample"] = next(row for row in check_results if row["expected"] != row["predicted"])
        return asked, "the fitted polynomial is refuted", "A previously unseen observation disagrees with the frozen candidate.", evidence

    evidence["status"] = "proved"
    evidence["predictions"] = [{"inputs": row, "output": directly(row)} for row in request.queries]
    method = (f"The support determines one polynomial of degree at most {degree} over GF(2), "
              f"using XOR of the selected conjunctions. All {len(request.checks)} independent checks hold. "
              f"The selected terms are {json.dumps(polynomial)}.")
    if evidence["predictions"]:
        method += f" On the new inputs the fitted rule predicts {json.dumps(evidence['predictions'])}."
    return asked, "a uniquely fitted low-degree polynomial that passed the observed checks", method, evidence


class BooleanLawApplication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    law_receipt: dict[str, Any] = Field(max_length=24)
    queries: list[Bits] = Field(min_length=1, max_length=128)


def verified_boolean_law(receipt: Any) -> tuple[BooleanLaw, dict[str, Any]]:
    """Derive the recorded law again before it can be used as a program."""
    from core.runtime.chat_delivery_journal import canonical_request_hash

    if (not isinstance(receipt, dict) or receipt.get("schema") != "aura.native_problem_result.v1"
            or receipt.get("backend") != "boolean law" or receipt.get("complete") is not True
            or receipt.get("status") != "checked"):
        raise ValueError("a retained, checked Boolean law is required")
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if receipt.get("receipt_sha256") != canonical_request_hash(body):
        raise ValueError("the retained law's receipt does not match its contents")
    request = BooleanLaw.model_validate(receipt.get("inputs"))
    replay = derive_boolean_law(request.model_dump())
    observed = tuple(receipt.get(key) for key in ("asked", "answer", "method", "worker_evidence"))
    if replay[3]["status"] != "proved" or canonical_request_hash({"result": replay}) != canonical_request_hash({"result": observed}):
        raise ValueError("the retained law did not reproduce an independently checked candidate")
    return request, replay[3]


def apply_boolean_law(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    application = BooleanLawApplication.model_validate({key: value for key, value in given.items() if key != "within_s"})
    asked = "apply the retained Boolean polynomial to new inputs"
    try:
        law, evidence = verified_boolean_law(application.law_receipt)
        if any(len(row) != len(law.variables) for row in application.queries):
            raise ValueError("the new assignment must contain all the retained law's ordered inputs")
        indices = {name: index for index, name in enumerate(law.variables)}
        terms = [[indices[name] for name in term] for term in evidence["terms"]]
        predictions = [{"inputs": row, "output": bool(sum(all(row[index] for index in term) for term in terms) % 2)}
                       for row in application.queries]
    except (TypeError, ValueError, RecursionError) as exc:
        return asked, "an unresolved application", str(exc), {"status": "unresolved"}
    proof = {"status": "proved", "law_receipt_sha256": application.law_receipt["receipt_sha256"],
             "variables": law.variables, "predictions": predictions}
    return asked, "the computed Boolean values", f"The rechecked law predicts {json.dumps(predictions)}.", proof
