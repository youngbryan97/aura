"""Check a queried count against simultaneous exact linear equalities.

A solution demonstrates consistency. It does not establish uniqueness.
For that, carry the signed row operations back to the original equalities
and check the two bounds with the separate Farkas kernel.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from core.reasoning.linear_arithmetic import FarkasCertificate, LinConstraint, check_farkas


@dataclass(frozen=True, slots=True)
class CountEquation:
    terms: Mapping[str, int]
    total: int

    def bound(self, sign: int, *, strict: bool = False) -> LinConstraint:
        return LinConstraint(tuple(sorted((name, Fraction(sign * k)) for name, k in self.terms.items())),
                             Fraction(sign * self.total), strict)


def _reduce(equations: Sequence[CountEquation], names: list[str]) -> dict[str, list[Fraction]]:
    # [coefficients | constants | identity]. Each trailing row records
    # the combination of the original premises that produced it.
    rows = [
        [*(Fraction(eq.terms.get(name, 0)) for name in names), Fraction(eq.total),
         *(Fraction(int(i == j)) for j in range(len(equations)))]
        for i, eq in enumerate(equations)
    ]
    basic = {}
    for column, name in enumerate(names):
        i = len(basic)
        pivot = next((j for j in range(i, len(rows)) if rows[j][column]), None)
        if pivot is None:
            continue
        rows[i], rows[pivot] = rows[pivot], rows[i]
        scale = rows[i][column]
        rows[i] = [value / scale for value in rows[i]]
        for j, row in enumerate(rows):
            factor = row[column]
            if i != j and factor:
                rows[j] = [x - factor * y for x, y in zip(row, rows[i], strict=True)]
        basic[name] = i
    return {name: rows[index] for name, index in basic.items()}


def prove_count(equations: Sequence[CountEquation], target: str) -> dict:
    """Return an integer assignment and both checked bounds, or leave open."""
    names = sorted({name for equation in equations for name in equation.terms})
    if (not 1 <= len(equations) <= 24 or not 1 <= len(names) <= 24 or target not in names
            or any(not eq.terms or any(type(x) is not int or abs(x) >= 10**12
                                       for x in (*eq.terms.values(), eq.total)) for eq in equations)):
        raise ValueError("The equations need a named target and bounded whole-number coefficients.")
    basic = _reduce(equations, names)
    if target not in basic or any(c and name != target for name, c in zip(names, basic[target][:len(names)], strict=True)):
        raise ValueError("The equalities leave the requested count undetermined.")
    # Free variables are set to zero only to look for a witness. Failure
    # here is not a proof that no nonnegative integer assignment exists.
    model = {name: basic[name][len(names)] if name in basic else Fraction(0) for name in names}
    if any(value.denominator != 1 or value < 0 for value in model.values()):
        raise ValueError("I could not verify a nonnegative whole count for every quantity.")
    for index, equation in enumerate(equations, 1):
        if sum(model[name] * k for name, k in equation.terms.items()) != equation.total:
            raise ValueError(f"The candidate counts fail the check against relation {index}.")
    answer = int(model[target])
    premises = [eq.bound(sign) for eq in equations for sign in (1, -1)]
    weights = basic[target][len(names) + 1:]
    goal = CountEquation({target: 1}, answer)
    proofs = {}
    for sign, side in ((1, "upper"), (-1, "lower")):
        # A negative coefficient selects the reverse side of that equality.
        multipliers = [(2 * i + int(weight * sign < 0), abs(weight))
                       for i, weight in enumerate(weights) if weight]
        certificate = FarkasCertificate((*multipliers, (len(premises), Fraction(1))))
        constraints = [*premises, goal.bound(-sign, strict=True)]
        if not check_farkas(constraints, certificate).verified:
            raise ValueError("An independent bound check failed.")
        proofs[side] = certificate.to_dict()
    return {
        "result": answer, "assignment": {name: int(value) for name, value in model.items()},
        "bounds": proofs, "used_relations": [i for i, weight in enumerate(weights) if weight],
        "determined": [name for name, row in basic.items() if sum(bool(x) for x in row[:len(names)]) == 1],
    }
