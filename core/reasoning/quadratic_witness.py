"""Exact quadratic coordinates, with independent substitution.

Search uses conjugation and reduction after each product. For verification
we expand each coordinate by the binomial theorem and collect even and
odd powers separately. No rounding or tolerance enters either path.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import comb, isqrt


@dataclass(frozen=True, slots=True)
class Surd:
    base: Fraction
    scale: Fraction
    radicand: int

    def __str__(self) -> str:
        root = f"√({self.radicand})"
        if abs(self.scale) != 1:
            root = f"{abs(self.scale)}·{root}"
        if self.base:
            return f"{self.base} {'+' if self.scale > 0 else '-'} {root}"
        return root if self.scale > 0 else "-" + root


type Scalar = Fraction | Surd
type Row = Mapping[tuple[int, ...], int]


def valid(x: Scalar, bits: int) -> bool:
    if type(x) is Fraction:
        return max(x.numerator.bit_length(), x.denominator.bit_length()) <= bits
    return (type(x) is Surd and type(x.radicand) is int and 1 < x.radicand
            and x.radicand.bit_length() <= bits and isqrt(x.radicand)**2 != x.radicand
            and type(x.base) is type(x.scale) is Fraction and x.scale != 0
            and valid(x.base, bits) and valid(x.scale, bits))


def _pair(x: Scalar, d: int) -> tuple[Fraction, Fraction]:
    if type(x) is Fraction:
        return x, Fraction()
    if x.radicand != d:
        raise ArithmeticError("Multiple independent quadratic extensions.")
    return x.base, x.scale


def _join(a: Fraction, b: Fraction, d: int) -> Scalar:
    return Surd(a, b, d) if b else a


def plus(x: Scalar, y: Scalar) -> Scalar:
    if type(x) is type(y) is Fraction:
        return x + y
    d = x.radicand if type(x) is Surd else y.radicand
    a, b = _pair(x, d)
    c, e = _pair(y, d)
    return _join(a+c, b+e, d)


def multiply(x: Scalar, y: Scalar) -> Scalar:
    if type(x) is type(y) is Fraction:
        return x*y
    d = x.radicand if type(x) is Surd else y.radicand
    a, b = _pair(x, d)
    c, e = _pair(y, d)
    return _join(a*c + b*e*d, a*e + b*c, d)


def divide(x: Scalar, y: Scalar) -> Scalar:
    if type(y) is Fraction:
        return multiply(x, 1/y)
    a, b, d = y.base, y.scale, y.radicand
    norm = a*a - b*b*d
    return multiply(x, Surd(a/norm, -b/norm, d))


def roots(coefficients: dict[int, Scalar], fields: tuple[int, ...]) -> tuple[Scalar, ...]:
    """Prefer an existing basis if the new radical is a rational multiple."""
    c, b, a = (coefficients.get(i, Fraction()) for i in range(3))
    opposite = multiply(Fraction(-1), b)
    if not a:
        return (divide(multiply(Fraction(-1), c), b),)
    disc = plus(multiply(b, b), multiply(Fraction(-4), multiply(a, c)))
    if type(disc) is not Fraction or disc < 0:
        return ()
    root = Fraction(isqrt(disc.numerator), isqrt(disc.denominator))
    if root*root != disc:
        generator = disc.numerator * disc.denominator
        while generator % 4 == 0:
            generator //= 4
        for field in (*fields, generator):
            ratio = disc / field
            factor = Fraction(isqrt(ratio.numerator), isqrt(ratio.denominator))
            if factor*factor == ratio:
                root = Surd(Fraction(), factor, field)
                break
    return tuple(dict.fromkeys(divide(plus(opposite, multiply(Fraction(sign), root)),
                                      multiply(Fraction(2), a)) for sign in (1, -1)))


def evaluate_exact(row: Row, at: tuple[Scalar, ...]) -> Fraction | None:
    """Return a rational result only when the irrational part cancels."""
    # Distinct generators need not be independent. Zero coefficients
    # suffice for cancellation even if we missed a dependency. Never
    # infer that a nonempty remainder implies an irrational value.
    total = {}
    for powers, coefficient in row.items():
        terms = {frozenset(): Fraction(coefficient)}
        for n, x in zip(powers, at, strict=True):
            if not n:
                continue
            if type(x) is Fraction:
                terms = {p: v*x**n for p, v in terms.items()}
                continue
            d = x.radicand
            expanded = [comb(n, j) * x.base**(n-j) * x.scale**j for j in range(n+1)]
            even = sum(v*d**k for k, v in enumerate(expanded[::2]))
            odd = sum(v*d**k for k, v in enumerate(expanded[1::2]))
            output = {}
            for key, u in terms.items():
                output[key] = output.get(key, 0) + u*even
                if odd:
                    shifted = key ^ {d}
                    output[shifted] = output.get(shifted, 0) + u*odd*(d if d in key else 1)
            terms = output
        for key, amount in terms.items():
            total[key] = total.get(key, 0) + amount
    real = total.pop(frozenset(), Fraction())
    return None if any(total.values()) else real
