"""What follows from things said for every number: a law that holds of a function whatever its letters are, the formula of a sequence,
and a factorial that is known.

A law such as f(xy) = x f(y) holds at every pair of numbers, so it holds at the ones a text names, and each of those is one equation.
"""
from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["by_the_laws", "factorials_undone", "member_by_its_formula"]


def by_the_laws(expression: Any, relations: Sequence[Any]) -> Any | None:
    """The value of an expression in f where laws in two letters or more and some values of f are told: f(xy) = x f(y) and f(1) = 25 give f(79)."""
    import sympy as sp

    applied = sp.core.function.AppliedUndef
    wanted = expression.atoms(applied)
    if len({one.func for one in wanted}) != 1 or expression.free_symbols or any(not isinstance(one, sp.Eq) for one in relations):
        return None
    function = next(iter(wanted)).func
    laws = [one for one in relations if one.free_symbols]
    facts = [one for one in relations if not one.free_symbols]
    if not laws or any({part.func for part in one.atoms(applied)} != {function} for one in relations) or any(len(one.free_symbols) > 3 for one in laws):
        return None
    named = sorted({part.args[0] for one in (*facts, expression) for part in one.atoms(applied) if len(part.args) == 1}, key=sp.default_sort_key)
    if len(named) > 6:
        return None
    rows = [sp.expand(one.lhs - one.rhs) for one in facts]
    for law in laws:
        letters = sorted(law.free_symbols, key=str)
        for values in itertools.product(named, repeat=len(letters)):
            gap = sp.expand((law.lhs - law.rhs).subs(dict(zip(letters, values, strict=True)), simultaneous=True))
            if gap.has(sp.zoo, sp.nan):
                continue
            if gap != 0:
                rows.append(gap)
    parts = sorted({part for row in rows for part in row.atoms(applied)} | wanted, key=sp.default_sort_key)
    names = {part: sp.Dummy() for part in parts}
    try:
        found = sp.linsolve([row.xreplace(names) for row in rows], *names.values())
    except (ValueError, sp.polys.polyerrors.PolynomialError):
        return None
    if not isinstance(found, sp.FiniteSet) or len(found) != 1:
        return None
    came = expression.xreplace(names).subs(dict(zip(names.values(), next(iter(found)), strict=True)))
    return None if came.free_symbols else sp.simplify(came)


def member_by_its_formula(relations: Sequence[Any], given: Mapping[Any, Any]) -> dict[Any, Any]:
    """a_83, where a_n is told of by a formula in n: every member the relations or the question name, by its value. ``given`` holds the symbols named."""
    import sympy as sp

    formulas = {}
    for row in relations:
        if isinstance(row, sp.Eq) and row.lhs.is_Symbol and (found := re.fullmatch(r"([A-Za-z]+)_\{?([a-z])\}?", str(row.lhs))) \
                and row.rhs.free_symbols == {sp.Symbol(found[2])}:
            if found[1] in formulas:
                return {}
            formulas[found[1]] = (sp.Symbol(found[2]), row.rhs)
    out = {}
    for one in given:
        found = re.fullmatch(r"([A-Za-z]+)_\{?(\d{1,6})\}?", str(one))
        if found and found[1] in formulas:
            letter, formula = formulas[found[1]]
            out[one] = formula.subs(letter, int(found[2]))
    return out


def factorials_undone(relation: Any) -> Any:
    """n! = 720 says that n is 6. From 2 on no two factorials are the same, so there is one such number or none."""
    import sympy as sp

    if not isinstance(relation, sp.Eq) or len(relation.free_symbols) != 1:
        return relation
    letter, = relation.free_symbols
    held = [one for one in relation.atoms(sp.factorial) if one.free_symbols]
    if len(held) != 1 or held[0].args[0] != letter:
        return relation
    stands = sp.Dummy()
    gap = sp.expand((relation.lhs - relation.rhs).xreplace({held[0]: stands}))
    if letter in gap.free_symbols or not gap.is_polynomial(stands) or sp.degree(gap, stands) != 1:
        return relation
    value = sp.solve(gap, stands)[0]
    if not value.is_Integer or value < 2:
        return relation
    many, product = 1, 1
    while product < value and many < 2000:
        many += 1
        product *= many
    return sp.Eq(letter, many, evaluate=False) if product == value else sp.false
