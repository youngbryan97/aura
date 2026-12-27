"""Prove a rational value without silently discarding singular cases."""

from __future__ import annotations

from dataclasses import dataclass

from core.reasoning.polynomial_consequence import (
    Polynomial,
    PolynomialValue,
    prove_polynomial_value,
    verifies_polynomial_value,
)


@dataclass(frozen=True, slots=True)
class QuotientValue:
    defined: PolynomialValue
    result: PolynomialValue


def quotient_system(
    premises: tuple[Polynomial, ...], numerator: Polynomial, denominator: Polynomial, width: int,
) -> tuple[tuple[Polynomial, ...], Polynomial, Polynomial, Polynomial]:
    """Adjoin a fresh coordinate t and form Dt=0 and Dt=N separately."""
    lifted = tuple({(*p, 0): c for p, c in row.items()} for row in premises)
    kernel = {(*p, 1): c for p, c in denominator.items()}
    equation = {**kernel, **{(*p, 0): -c for p, c in numerator.items()}}
    coordinate = {(0,) * width + (1,): 1}
    return lifted, kernel, equation, coordinate


def verifies_quotient_value(
    premises: tuple[Polynomial, ...], numerator: Polynomial, denominator: Polynomial, width: int, proof: QuotientValue,
) -> bool:
    if not 1 <= width <= 9 or not premises or not denominator or proof.defined.value != 0:
        return False
    base, kernel, equation, t = quotient_system(premises, numerator, denominator, width)
    return (verifies_polynomial_value((*base, kernel), t, proof.defined)
            and verifies_polynomial_value((*base, equation), t, proof.result))


def prove_quotient_value(
    premises: tuple[Polynomial, ...], numerator: Polynomial, denominator: Polynomial, width: int,
) -> QuotientValue | None:
    """Every original solution must extend to exactly one quotient.

    If D vanished anywhere, the equation Dt=0 would also admit t=1
    there. A proof forcing t=0 therefore shows D is everywhere nonzero.
    Only then can a proof for Dt=N certify N/D on the original domain.
    """
    if not 1 <= width <= 9 or not premises or not denominator:
        return None
    base, kernel, equation, t = quotient_system(premises, numerator, denominator, width)
    defined = prove_polynomial_value((*base, kernel), t, width + 1)
    if not defined or defined.value != 0:
        return None
    result = prove_polynomial_value((*base, equation), t, width + 1)
    if not result:
        return None
    proof = QuotientValue(defined, result)
    return proof if verifies_quotient_value(premises, numerator, denominator, width, proof) else None
