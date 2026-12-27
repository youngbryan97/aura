"""Transport a proof along an exact correspondence of polynomial statements."""
from __future__ import annotations

from dataclasses import dataclass, replace

from core.reasoning.polynomial_consequence import (
    Polynomial,
    PolynomialValue,
    verifies_polynomial_value,
)
from core.reasoning.relational_correspondence import Row, exact_correspondences


@dataclass(frozen=True)
class PolynomialDerivation:
    premises: tuple[Polynomial, ...]
    target: Polynomial
    proof: PolynomialValue


@dataclass(frozen=True)
class TransferredPolynomialValue:
    proof: PolynomialValue
    axes: tuple[int, ...]
    premises: tuple[int, ...]


def _relationships(premises: tuple[Polynomial, ...], target: Polynomial, width: int) -> tuple[Row, ...]:
    rows: list[Row] = [("axis", (f"x{i}",)) for i in range(width)]
    for index, equation in enumerate((*premises, target)):
        name = f"p{index}"
        rows.append(("target" if index == len(premises) else "premise", (name,)))
        for offset, (powers, coefficient) in enumerate(sorted(equation.items())):
            monomial = f"m{index}.{offset}"
            rows.append((f"coefficient={coefficient}", (name, monomial)))
            for i, power in enumerate(powers):
                if power:
                    rows.append((f"power={power}", (monomial, f"x{i}")))
    return tuple(rows)


def transfer_polynomial_proof(
    previous: PolynomialDerivation, premises: tuple[Polynomial, ...], target: Polynomial,
) -> TransferredPolynomialValue | None:
    """Check the target independently after transporting the witness and multipliers."""
    width = len(previous.proof.point)
    if len(premises) != len(previous.premises) or not 1 <= width <= 10 or not 1 <= len(premises) <= 16:
        return None
    if max(sum(map(len, (*previous.premises, previous.target))), sum(map(len, (*premises, target)))) > 72:
        return None
    if any(len(powers) != width or type(c) is not int or not c or c.bit_length() > 256
           for row in (*premises, target) for powers, c in row.items()):
        return None
    if not verifies_polynomial_value(previous.premises, previous.target, previous.proof):
        return None

    old = _relationships(previous.premises, previous.target, width)
    new = _relationships(premises, target, width)
    search = exact_correspondences(old, new, max_mappings=1, work_limit=140_000,
                                   fixed_predicates=True)
    for match in search.mappings:
        axes = tuple(int(match.objects[f"x{i}"][1:]) for i in range(width))
        equations = tuple(int(match.objects[f"p{i}"][1:]) for i in range(len(premises)))
        inverse = tuple(axes.index(i) for i in range(width))

        def rename(powers: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(powers[i] for i in inverse)

        carried = replace(
            previous.proof,
            point=tuple(previous.proof.point[i] for i in inverse),
            multiples=tuple((equations[index], rename(powers), coefficient)
                            for index, powers, coefficient in previous.proof.multiples),
        )
        if verifies_polynomial_value(premises, target, carried):
            return TransferredPolynomialValue(carried, axes, equations)
    return None
