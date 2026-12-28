"""An expression under another form: matched to a pattern, turned back to what went into it, taken term by term, and where it is least.

Everything here is exact. What cannot be settled for certain comes back as None.
"""
from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

__all__ = ["by_the_values_given", "digit_after_the_point", "divided_as_polynomials", "grows_past_every_bound", "known_by_an_identity", "over_every_name", "roots_together", "same_whatever_the_letters", "term_with", "touching", "turned_back", "where_it_is_least"]

_POWERS = 64


def same_whatever_the_letters(one: Any, other: Any) -> tuple[Any, ...] | None:
    """What must hold of the letters that only one of the two has, for the two to be the same whatever the letters they share are."""
    import sympy as sp

    shared, others = one.free_symbols & other.free_symbols, one.free_symbols ^ other.free_symbols
    if not shared or not others:
        return None
    try:
        above = sp.fraction(sp.together(one - other))[0]
        rows = sp.Poly(sp.expand(above), *sorted(shared, key=str)).coeffs()
    except (sp.PolynomialError, sp.CoercionFailed):
        return None
    if any(not row.free_symbols and row != 0 for row in rows):
        return None
    return tuple(sp.Eq(row, 0, evaluate=False) for row in rows if row != 0)


def roots_together(equation: Any, letter: Any, names: Sequence[Any]) -> tuple[Any, ...] | None:
    """What holds of all the roots of a polynomial at once, one name for each: their sum, their products by twos, and so on."""
    import itertools

    import sympy as sp

    try:
        written = sp.Poly(sp.fraction(sp.together(equation.lhs - equation.rhs))[0], letter)
    except sp.PolynomialError:
        return None
    if written.degree() != len(names) or len(set(names)) != len(names) or written.free_symbols_in_domain & set(names):
        return None
    first, *rest = written.all_coeffs()
    if not first.is_number:
        return None
    return tuple(sp.Eq(sum(sp.Mul(*some) for some in itertools.combinations(names, size)), (-1) ** size * one / first, evaluate=False)
                 for size, one in enumerate(rest, 1))


def divided_as_polynomials(one: Any, by: Any) -> tuple[Any, Any] | None:
    """The quotient and the remainder of one polynomial by another in the one letter they share."""
    import sympy as sp

    if len(by.free_symbols) != 1:
        return None
    letter, = by.free_symbols
    if letter not in one.free_symbols:
        return None  # one unknown number by another
    try:
        if sp.Poly(by, letter).degree() < 1:
            return None
        over, left = sp.div(sp.Poly(one, letter, field=True), sp.Poly(by, letter, field=True))
        return over.as_expr(), left.as_expr()
    except (sp.PolynomialError, sp.CoercionFailed):
        return None


def by_the_values_given(expression: Any, relations: Sequence[Any]) -> Any | None:
    """What an expression comes to where a function is told of by some of its values: f(3) = 4 and f(5) = 1 give f(f⁻¹(1) − 1)... as far as they reach."""
    import sympy as sp

    there: dict[str, dict[Any, Any]] = {}
    for row in relations:
        if not isinstance(row, sp.Eq) or not isinstance(row.lhs, sp.core.function.AppliedUndef) or len(row.lhs.args) != 1 or row.lhs.args[0].free_symbols or row.rhs.free_symbols:
            return None  # something else is said, and it may bear on this
        name, given, came = str(row.lhs.func), row.lhs.args[0], row.rhs
        if name.endswith("^-1"):
            name, given, came = name.removesuffix("^-1"), came, given
        if there.setdefault(name, {}).setdefault(given, came) != came:
            return None
    for _ in range(40):
        applied = [one for one in expression.atoms(sp.core.function.AppliedUndef) if len(one.args) == 1 and not one.args[0].atoms(sp.core.function.AppliedUndef)]
        if not applied:
            return expression
        for one in applied:
            name, given = str(one.func), sp.simplify(one.args[0])
            back = name.endswith("^-1")
            held = there.get(name.removesuffix("^-1"), {})
            ways = [each for each, came in held.items() if came == given] if back else [held[given]] if given in held else []
            if len(ways) != 1:
                return None
            expression = expression.subs(one, ways[0])
    return None


def turned_back(expression: Any, letter: Any) -> Any | None:
    """The function that undoes this one, in the same letter. A function that takes two numbers to one has none."""
    import sympy as sp

    came = sp.Symbol(f"{letter}_out")
    found = sp.solve(sp.Eq(expression, came), letter)
    if len(found) != 1 or found[0].has(sp.Piecewise) or sp.simplify(expression.subs(letter, found[0]) - came) != 0:
        return None
    return sp.factor(found[0].subs(came, letter)) if found[0].is_rational_function(came) else found[0].subs(came, letter)


def term_with(expression: Any, target: Any) -> Any | None:
    """What stands with ``target`` once the expression is written out, be its powers negative or broken. 1 asks for what stands alone."""
    import sympy as sp

    if any(isinstance(part, sp.Pow) and part.exp.is_number and abs(part.exp) > _POWERS for part in sp.preorder_traversal(expression)):
        return None
    letters = expression.free_symbols
    if len(letters) != 1 or not target.free_symbols <= letters:
        return None
    letter = sp.Dummy("whole", positive=True)
    put = dict.fromkeys(letters, letter)
    found = sp.S.Zero
    for one in sp.Add.make_args(sp.powsimp(sp.expand(sp.powdenest(expression.xreplace(put))))):
        with_letter = one.as_independent(letter, as_Add=False)
        power = sp.simplify(with_letter[1])
        if power != 1 and (power.as_base_exp()[0] != letter or not power.as_base_exp()[1].is_Rational):
            return None
        if power == target.xreplace(put):
            found += with_letter[0]
    return found


def where_it_is_least(expression: Any, letter: Any, *, whole: bool, low: Any = None, high: Any = None, greatest: bool = False) -> Any | None:
    """The one value of the letter, among those it can have, where the expression is least."""
    import sympy as sp

    if expression.free_symbols != {letter}:
        return None
    value = sp.Dummy(letter.name, real=True)
    curve = expression.xreplace({letter: value}) * (-1 if greatest else 1)
    begins, ends = sp.S.NegativeInfinity if low is None else sp.S.Zero + low, sp.S.Infinity if high is None else sp.S.Zero + high
    room = sp.Interval(begins, ends)
    slope = sp.together(sp.diff(curve, value))
    if not slope.is_rational_function(value):
        return None
    turns = sp.real_roots(sp.Poly(sp.fraction(slope)[0], value)) if sp.fraction(slope)[0].has(value) else []
    breaks = [one for one in sp.real_roots(sp.Poly(sp.fraction(slope)[1], value)) if one in sp.Interval(begins, ends)] if sp.fraction(slope)[1].has(value) else []
    if any(one != begins and one != ends for one in breaks):
        return None
    tries = {one for one in turns if one in room}
    tries |= {one for one in (begins, ends) if one.is_finite and one not in breaks}
    if whole:
        tries = {near for one in (*tries, *breaks) for near in (sp.floor(one) - 1, sp.floor(one), sp.ceiling(one), sp.ceiling(one) + 1) if near in room and near not in breaks}
    if not tries:
        return None
    came = {one: sp.simplify(curve.subs(value, one)) for one in tries}
    least = min(came.values(), key=lambda one: float(one))
    where = [one for one, each in came.items() if sp.simplify(each - least) == 0]
    far = [sp.limit(curve, value, end, side) for end, side in ((begins, "+"), (ends, "-")) if not end.is_finite or end in breaks]
    return where[0] if len(where) == 1 and all((one - least).is_extended_positive for one in far) else None


def touching(curve: Any, line: Any, across: Any, up: Any) -> tuple[Any, ...] | None:
    """What must hold for a curve of the second degree and a line to meet in one place and no other."""
    import sympy as sp

    for one, other in ((up, across), (across, up)):
        found = sp.solve(line, one)
        if len(found) != 1:
            continue
        try:
            meets = sp.Poly(sp.expand((curve.lhs - curve.rhs).subs(one, found[0])), other)
        except sp.PolynomialError:
            return None
        if meets.degree() != 2:
            continue
        return sp.Eq(sp.discriminant(meets), 0), sp.Ne(meets.LC(), 0)
    return None


def digit_after_the_point(value: Any, place: int) -> int | None:
    """The digit in that place after the decimal point, however far on it stands."""
    if not value.is_Rational or place < 1:
        return None
    above, below = abs(int(value.p)), int(value.q)
    return (pow(10, place - 1, below) * (above % below) % below) * 10 // below


def over_every_name(expression: Any, names: Sequence[Any], relations: Sequence[Any]) -> Any | None:
    """What an expression comes to that treats all the roots of one polynomial alike, by the relations `roots_together` gives."""
    import itertools

    import sympy as sp

    held = {one.lhs: one.rhs for one in relations if isinstance(one, sp.Eq)}
    comes = [held.get(sum(sp.Mul(*some) for some in itertools.combinations(names, size))) for size in range(1, len(names) + 1)]
    if any(one is None for one in comes) or not expression.free_symbols or not expression.free_symbols <= set(names):
        return None
    parts = []
    for part in sp.fraction(sp.together(expression)):
        try:
            alike, left, elements = sp.symmetrize(sp.expand(part), *names, formal=True)
        except (sp.PolynomialError, sp.CoercionFailed, ValueError):
            return None
        if left != 0:
            return None
        parts.append(sp.expand((sp.S.Zero + alike).subs({name: value for (name, _), value in zip(elements, comes, strict=True)})))
    return sp.radsimp(parts[0] / parts[1]) if sp.simplify(parts[1]) != 0 else None


def known_by_an_identity(relations: Sequence[Any], function: Any, at: Any) -> Any | None:
    """f(at), where all that is said of f is an equation that holds whatever its letter is: f(3x − 1) = x² + 1, f(x) + 2f(1 − x) = 3x²."""
    import sympy as sp

    applied = sp.core.function.AppliedUndef
    laws = [one for one in relations if isinstance(one, sp.Eq) and any(part.func == function for part in one.atoms(applied))]
    if len(laws) != 1 or len(laws[0].free_symbols) != 1 or {part.func for part in laws[0].atoms(applied)} != {function}:
        return None
    law, (letter,) = laws[0], laws[0].free_symbols
    inside = [part.args[0] for part in law.atoms(applied)]
    if any(len(part.args) != 1 for part in law.atoms(applied)):
        return None
    wanted, seen, rows = [at], set(), []
    while wanted and len(seen) < 8:
        value = wanted.pop()
        if value in seen:
            continue
        seen.add(value)
        for one in inside:
            for put in sp.solve(sp.Eq(one, value), letter) if one.has(letter) else []:
                if put.free_symbols:
                    return None
                row = law.subs(letter, put)
                if row in (True, False) or row.has(sp.zoo, sp.nan):
                    continue
                rows.append(row)
                wanted += [sp.simplify(part.args[0]) for part in row.atoms(applied) if sp.simplify(part.args[0]) not in seen]
    if wanted:
        return None
    unknown = {part: sp.Dummy() for row in rows for part in row.atoms(applied)}
    names = {value: next((name for part, name in unknown.items() if sp.simplify(part.args[0] - value) == 0), None) for value in seen}
    put = {part: names[next(value for value in seen if sp.simplify(part.args[0] - value) == 0)] for part in unknown}
    order = list({one for one in names.values() if one is not None})
    found = sp.linsolve([sp.expand(row.lhs - row.rhs).xreplace(put) for row in rows], *order) if order else sp.S.EmptySet
    asked = names.get(at)
    if asked is None or found is sp.S.EmptySet:
        return None
    value = dict(zip(order, next(iter(found)), strict=True))[asked]
    return None if value.free_symbols else sp.simplify(value)


def grows_past_every_bound(expression: Any, letter: Any) -> list[Any] | None:
    """Where a quotient of two polynomials has its vertical asymptotes: the real roots of what is left below once common factors are cancelled."""
    import sympy as sp

    if expression.free_symbols != {letter} or not expression.is_rational_function(letter):
        return None
    below = sp.fraction(sp.cancel(sp.together(expression)))[1]
    if not below.has(letter):
        return []
    found = sp.roots(sp.Poly(below, letter))
    return None if sum(found.values()) != sp.degree(below, letter) else sorted((one for one in found if one.is_real), key=sp.default_sort_key)


def either_side_of_each_bar(equations: Sequence[Any], letter: Any) -> list[Any] | None:
    """Every number that could solve equations with |u| in them: |u| is u or -u, and each way is solved by itself. None where one leaves it open."""
    import sympy as sp

    ways, found = [list(equations)], []
    while ways:
        rows = ways.pop()
        inner = next((bar for row in rows for bar in row.atoms(sp.Abs) if not bar.args[0].has(sp.Abs)), None)
        if inner is not None:
            if len(ways) > 64:
                return None
            ways += [[sp.Eq((row.lhs - row.rhs).xreplace({inner: put}), 0, evaluate=False) for row in rows] for put in (inner.args[0], -inner.args[0])]
            continue
        rows = [one for row in rows if (one := sp.expand(row.lhs - row.rhs)) != 0]
        if not rows:
            return None  # it holds all along one side of a bar
        if any(not one.is_polynomial(letter) for one in rows):
            return None
        common = functools.reduce(sp.gcd, rows)
        if common.has(letter):
            roots = sp.real_roots(sp.Poly(common, letter))
            if any(one.has(sp.CRootOf) for one in roots):
                return None
            found += [one for one in roots if one not in found]
    return found
