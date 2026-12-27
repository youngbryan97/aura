"""Explain only the witness and identity that actually passed verification."""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction

from core.reasoning.polynomial_consequence import Polynomial, PolynomialValue, Powers


def _sum(terms: Mapping[Powers, int | Fraction], names: tuple[str, ...]) -> str:
    out = []
    for powers in sorted(terms, key=lambda p: (sum(p), p), reverse=True):
        value = terms[powers]
        if not value:
            continue
        body = r"\,".join(name + (f"^{n}" if n > 1 else "") for name, n in zip(names, powers, strict=True) if n)
        sign = "-" if value < 0 else "+" if out else ""
        magnitude = "" if body and abs(value) == 1 else str(abs(value))
        out.append(sign + magnitude + body)
    return "".join(out) or "0"


def explain_identity(labels: tuple[str, ...], premises: tuple[Polynomial, ...],
                     target: Polynomial, divisor: int, proof: PolynomialValue) -> str:
    witness = ", ".join(f"{label} = {x}" for label, x in zip(labels, proof.point, strict=True))
    names = tuple(label if len(label) == 1 else r"\text{" + label + "}" for label in labels)
    zero = (0,) * len(names)
    residual = {p: Fraction(c) for p, c in target.items()}
    residual[zero] = residual.get(zero, Fraction()) - proof.value
    lhs = _sum(residual, names)
    if proof.power == 2:
        lhs = f"({lhs})^2"
    grouped: dict[int, dict[Powers, Fraction]] = {}
    for i, p, c in proof.multiples:
        grouped.setdefault(i, {})[p] = c
    parts = []
    for i, coefficients in grouped.items():
        factor = _sum(coefficients, names)
        if len(coefficients) > 1:
            factor = f"({factor})"
        factor = {"1": "", "-1": "-"}.get(factor, factor)
        sign = "+" if parts and not factor.startswith("-") else ""
        parts.append(sign + factor + "(" + _sum(premises[i], names) + ")")
    rhs = "".join(parts) or "0"
    content = f"One solution is {witness}."
    if len(lhs) + len(rhs) > 460:
        return f"{content} Combining {len(grouped)} of the stated equations fixes the result for every solution."
    if divisor != 1:
        content += f" Multiplying the requested expression by {divisor} clears its denominators."
    return content + " The premises make every term on the right zero.\n\n$$" + lhs + "=" + rhs + "$$"
