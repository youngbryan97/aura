"""Decide possibility and necessity for conjunctions of rational inequalities."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from core.reasoning.linear_arithmetic import (
    FarkasCertificate,
    LinConstraint,
    check_farkas,
    find_farkas,
    negate_constraint,
    rational_witness,
    verifies_linear_assignment,
)

type Mode = Literal["possible", "necessary"]
type Conclusion = Literal["possible", "impossible", "necessary", "contingent", "inconsistent"]


@dataclass(frozen=True, slots=True)
class LinearQuery:
    premises: tuple[LinConstraint, ...]
    claim: tuple[LinConstraint, ...]
    mode: Mode

    def __post_init__(self) -> None:
        if self.mode not in {"possible", "necessary"} or not self.claim:
            raise ValueError("A linear query needs a mode and a nonempty claim.")


@dataclass(frozen=True, slots=True)
class LinearEvidence:
    conclusion: Conclusion
    witness: dict[str, Fraction] | None = None
    refutations: tuple[FarkasCertificate, ...] = ()


def verifies_linear_query(query: LinearQuery, evidence: LinearEvidence) -> bool:
    """Check the witnesses against this query, including its scope and polarity."""
    premise, claim = query.premises, query.claim
    proof = evidence.refutations
    witness = evidence.witness
    if evidence.conclusion == "inconsistent":
        return witness is None and len(proof) == 1 and check_farkas(premise, proof[0]).verified
    if witness is None or not verifies_linear_assignment(premise, witness):
        return False
    if query.mode == "possible":
        if evidence.conclusion == "possible":
            return not proof and verifies_linear_assignment(claim, witness)
        return (evidence.conclusion == "impossible" and len(proof) == 1
                and check_farkas((*premise, *claim), proof[0]).verified)
    if evidence.conclusion == "contingent":
        return not proof and any(
            all(name in witness for name, _ in row.coeffs) and not verifies_linear_assignment((row,), witness)
            for row in claim
        )
    return (evidence.conclusion == "necessary" and len(proof) == len(claim)
            and all(check_farkas((*premise, negate_constraint(row)), refutation).verified
                    for row, refutation in zip(claim, proof, strict=True)))


def _search(query: LinearQuery) -> LinearEvidence | None:
    premises, claim = query.premises, query.claim
    feasible = rational_witness(premises)
    if feasible is None:
        proof = find_farkas(premises)
        return LinearEvidence("inconsistent", refutations=(proof,)) if proof else None
    if query.mode == "possible":
        together = (*premises, *claim)
        if (witness := rational_witness(together)) is not None:
            return LinearEvidence("possible", witness)
        if proof := find_farkas(together):
            return LinearEvidence("impossible", feasible, (proof,))
        return None
    proofs = []
    for row in claim:
        counterclaim = (*premises, negate_constraint(row))
        if (witness := rational_witness(counterclaim)) is not None:
            return LinearEvidence("contingent", witness)
        if proof := find_farkas(counterclaim):
            proofs.append(proof)
        else:
            return None
    return LinearEvidence("necessary", feasible, tuple(proofs))


def decide_linear_query(query: LinearQuery) -> LinearEvidence | None:
    evidence = _search(query)
    return evidence if evidence is not None and verifies_linear_query(query, evidence) else None
