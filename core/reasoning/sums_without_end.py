"""What a sum that never ends comes to, worked out exactly from its first terms and the rule they all follow.

Two kinds are settled. In the one, each term is a number times the last, or that and a count that goes up evenly beside it
(1 + 2/3 + 3/9 + 4/27 + ...). In the other, the terms cancel one another but for the first few, as those of 1/2 + 1/6 + 1/12 + ... do.
Anything else is left open, and so is a sum that grows past every bound.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = ["sum_without_end"]


def sum_without_end(terms: Sequence[Any], term_at: Any | None = None) -> Any | None:
    """The sum of all the terms that begin as ``terms`` do. ``term_at`` is the term in place k, where that is known, k from nought."""
    return _by_a_ratio(terms) or _by_what_is_left(terms, term_at)


def _by_a_ratio(terms: Sequence[Any]) -> Any | None:
    import sympy as sp

    first, second, third = terms[:3]
    if first == 0:
        return None
    ratio = sp.radsimp(sp.simplify(second / first))
    if all(sp.simplify(other - one * ratio) == 0 for one, other in zip(terms, terms[1:], strict=False)):
        return sp.radsimp(sp.simplify(first / (1 - ratio))) if (1 - abs(ratio)).is_positive else None
    if len(terms) < 4:
        return None  # three terms fix the rule, and a fourth is there to say that it is the rule
    unknown = sp.Symbol("ratio")
    for ratio in sp.roots(first * unknown ** 2 - 2 * second * unknown + third, unknown):
        if ratio == 0 or not (1 - abs(ratio)).is_positive:
            continue
        more = second / ratio - first
        if all(sp.simplify((first + more * at) * ratio ** at - one) == 0 for at, one in enumerate(terms)):
            return sp.simplify(first / (1 - ratio) + more * ratio / (1 - ratio) ** 2)
    return None


def _by_what_is_left(terms: Sequence[Any], term_at: Any | None) -> Any | None:
    """A sum of fractions that cancel: each is taken apart, and what no later term takes away is what is left."""
    import sympy as sp

    if term_at is None or len(getattr(term_at, "free_symbols", ())) != 1 or not term_at.is_rational_function():
        return None
    place, = term_at.free_symbols
    if any(sp.simplify(term_at.subs(place, at) - one) != 0 for at, one in enumerate(terms)):
        return None
    kept: dict[tuple[Any, Any], dict[Any, Any]] = {}
    for part in sp.Add.make_args(sp.apart(sp.together(term_at), place)):
        above, below = sp.fraction(sp.together(part))
        root, power = (below.base, below.exp) if below.is_Pow else (below, sp.S.One)
        scale = sp.S.One
        if below.is_Mul:
            numbers = [one for one in below.args if one.is_number]
            others = [one for one in below.args if not one.is_number]
            if len(others) != 1:
                return None
            scale = sp.Mul(*numbers)
            root, power = (others[0].base, others[0].exp) if others[0].is_Pow else (others[0], sp.S.One)
        line = sp.Poly(root, place) if root.has(place) else None
        if line is None or line.degree() != 1 or above.has(place) or not power.is_Integer:
            return None
        slope, shift = line.all_coeffs()
        begins = shift / slope
        if not begins.is_Rational or begins <= 0:
            return None
        group = kept.setdefault((power, begins - sp.floor(begins)), {})
        group[begins] = group.get(begins, 0) + above / (scale * slope ** power)
    left = sp.S.Zero
    for (power, _), group in kept.items():
        if sp.simplify(sum(group.values())) != 0:
            return None
        low = min(group)
        for begins, share in group.items():
            left -= share * sum(1 / (low + at) ** power for at in range(int(begins - low)))
    return sp.simplify(left)
