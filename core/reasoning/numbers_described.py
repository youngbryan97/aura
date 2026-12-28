"""Numbers that are only described: found, counted and worked with exactly.

A phrase such as "the least three-digit multiple of 7" describes numbers by what holds of them. ``Things`` keeps such a description: which
numbers are meant, the letter that stands for one of them, the bounds they lie in, and every test each has to pass. ``Told`` keeps what a
text states of the letters it uses. From these an expression is worked out where everything stated leaves it one value.

A search goes through whole numbers one after another and is only trusted where the bounds close it, or where the first found is what is
asked for. An equation is solved exactly, and each solution is put back into everything stated before it counts.
"""
from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from typing import Any

from core.reasoning.numbers_that_fit import (
    FURTHEST,
    NoOneValueError,
    Things,
    Told,
    _fits,
    _holds,
    _tidied,
    finite_assignments,
    in_fractions,
    solutions,
)

__all__ = ["OPERATIONS", "NoOneValueError", "Things", "Told", "all_of", "digits_of", "first_of", "known_outright", "least_or_greatest", "of_all", "polynomials_divided", "settled", "settled_in", "solutions"]


logger = logging.getLogger(__name__)


def digits_of(number: Any, base: int = 10) -> list[int]:
    number = abs(int(number))
    if number == 0:
        return [0]
    found = []
    while number:
        number, one = divmod(number, base)
        found.append(one)
    return found[::-1]


def _walk(things: Things, known: dict[Any, Any], *, down: bool = False) -> Iterator[Any]:
    import sympy as sp

    if things.listed is not None:
        numbers: Iterable[Any] = [one for one in things.listed if (things.low is None or one >= things.low) and (things.high is None or one <= things.high)]
    else:
        if not things.whole:
            raise NoOneValueError("not whole numbers")
        low = None if things.low is None else -(-math.ceil(things.low) // things.every) * things.every
        high = None if things.high is None else math.floor(things.high) // things.every * things.every
        if low is not None and high is not None:
            numbers = range(low, high + 1, things.every)[::-1 if down else 1]
        elif low is not None:
            numbers = range(low, low + FURTHEST * things.every, things.every)
        elif high is not None:
            numbers = range(high, high - FURTHEST * things.every, -things.every)
        else:
            raise NoOneValueError("numbers without an end either way")
    constraints = replace(things, listed=None)
    for index, number in enumerate(numbers):
        if index >= FURTHEST:
            raise NoOneValueError("too many candidate values")
        value = sp.Integer(number) if isinstance(number, int) else number
        if _fits(value, constraints, known):
            yield value


def all_of(things: Things, known: dict[Any, Any] | None = None) -> list[Any]:
    """Each of the things described. NoOneValueError where they have no end that is known."""
    if things.listed is None and (things.low is None or things.high is None):
        raise NoOneValueError("numbers without an end")
    if things.listed is None and (things.high - things.low) // things.every > FURTHEST:
        raise NoOneValueError("too many to go through")
    return list(_walk(things, known or {}))


def first_of(things: Things, many: int, *, from_the_top: bool = False, known: dict[Any, Any] | None = None) -> list[Any]:
    """The least ``many`` of them, or the greatest."""
    if things.listed is not None:
        found = sorted(set(all_of(things, known)), reverse=from_the_top)[:many]
    elif (things.high if from_the_top else things.low) is None:
        raise NoOneValueError("no end on the side that is asked for")
    else:
        found = []
        for step, one in enumerate(_walk(things, known or {}, down=from_the_top)):
            found.append(one)
            if len(found) == many or step > FURTHEST:
                break
    if len(found) < many:
        raise NoOneValueError("fewer than are asked for")
    return found


def known_outright(told: Told) -> dict[Any, Any]:
    """The letters a text gives a number to in so many words."""
    import sympy as sp

    return {one.lhs: one.rhs for one in told.relations if isinstance(one, sp.Eq) and one.lhs.is_Symbol and one.rhs.is_number}


def of_all(values: Sequence[Any], name: str) -> Any:
    """One of the ways of making one number of many."""
    return OPERATIONS[name](*values)


def _whole(*numbers: Any) -> None:
    if not all(getattr(one, "is_Integer", False) for one in numbers):
        raise NoOneValueError("not whole numbers")


def _remainder(number: Any, by: Any) -> Any:
    import sympy as sp

    _whole(by)
    if by <= 0:
        raise NoOneValueError("a remainder by nothing")
    return sp.Integer(_modulo(number, int(by)))


def _modulo(number: Any, by: int) -> int:
    """What is left of a whole number, worked out part by part, so that a power too long to write is no trouble."""
    if number.is_Integer:
        return int(number) % by
    if number.is_Add:
        return sum(_modulo(one, by) for one in number.args) % by
    if number.is_Mul and all(one.is_integer for one in number.args):
        left = 1
        for one in number.args:
            left = left * _modulo(one, by) % by
        return left
    if number.is_Pow and number.exp.is_integer and number.exp.is_nonnegative and number.base.is_integer:
        if number.exp.is_Integer:
            return pow(_modulo(number.base, by), int(number.exp), by)
        base, seen = _modulo(number.base, by), {}
        # The powers come round again: where they do is found, and then where the exponent falls in the round.
        value, at = 1 % by, 0
        while value not in seen:
            seen[value] = at
            value, at = value * base % by, at + 1
        start, round_of = seen[value], at - seen[value]
        rest = _modulo(number.exp, round_of)
        exponent = start + (rest - start) % round_of
        return pow(base, exponent, by)
    if number.is_Rational:
        raise NoOneValueError("not a whole number")
    import sympy as sp

    value = sp.simplify(number)
    if value.is_Integer:
        return int(value) % by
    raise NoOneValueError("not a whole number that is worked out")


def _mean(*values: Any) -> Any:
    import sympy as sp

    if not values:
        raise NoOneValueError("the mean needs at least one value")
    return sp.Add(*values) / len(values)


def _geometric_mean(*values: Any) -> Any:
    import sympy as sp

    if not values or any(value.is_nonnegative is not True for value in values):
        raise NoOneValueError("the geometric mean needs nonnegative real operands")
    return sp.root(sp.Mul(*values), len(values))


def _harmonic_mean(*values: Any) -> Any:
    import sympy as sp

    if not values or any(value.is_positive is not True for value in values):
        raise NoOneValueError("the harmonic mean needs positive real operands")
    return 1 / _mean(*(sp.S.One / value for value in values))


def operation_equation(name: str, operands: tuple[Any, ...], expected: Any) -> Any | None:
    """A necessary polynomial relation for a partial operation, for candidate generation only.

    Neither raising to a power nor clearing a denominator preserves
    the domain. The caller must also replay the unchanged operation.
    """
    import sympy as sp

    function = OPERATIONS[name]
    if not 2 <= len(operands) <= 8:
        return None
    if function is _geometric_mean:
        return sp.Eq(sp.Mul(*operands), expected**len(operands), evaluate=False)
    if function is _harmonic_mean:
        # Multiply the defining reciprocal sum by the product, including
        # the cases where a factor is zero. Replay rejects those cases.
        partials = [sp.Mul(*operands[:i], *operands[i+1:]) for i in range(len(operands))]
        return sp.Eq(len(operands)*sp.Mul(*operands), expected*sp.Add(*partials), evaluate=False)
    return None


def _median(*values: Any) -> Any:
    values = sorted(values)
    half = len(values) // 2
    return values[half] if len(values) % 2 else (values[half - 1] + values[half]) / 2


def _mode(*values: Any) -> Any:
    most = max(values.count(one) for one in values)
    found = {one for one in values if values.count(one) == most}
    if len(found) != 1:
        raise NoOneValueError("no one value is there most often")
    return found.pop()


def polynomial_division(one: Any, other: Any) -> bool:
    """A shared indeterminate gives a quotient in its polynomial ring."""
    letters = other.free_symbols
    return len(letters) == 1 and one.free_symbols == letters and one.is_polynomial(*letters) and other.is_polynomial(*letters)


def quotient(one: Any, other: Any) -> Any:
    """What one comes to over the other. Of two polynomials in one letter it is the whole part, whatever remains."""
    import sympy as sp

    if polynomial_division(one, other):
        return sp.div(one, other, *other.free_symbols)[0]
    return one / other


def _table() -> dict[str, Callable[..., Any]]:
    import sympy as sp

    def product(*values: Any) -> Any:
        return sp.Mul(*values)

    def of_wholes(function: Callable[..., Any]) -> Callable[..., Any]:
        def work(*values: Any) -> Any:
            _whole(*values)
            return function(*values)
        return work

    return {
        "sum": lambda *values: sp.Add(*values), "product": product, "difference": lambda one, other: one - other, "quotient": quotient,
        "remainder": _remainder, "greatest common divisor": of_wholes(lambda *values: sp.Integer(math.gcd(*map(int, values)))),
        "least common multiple": of_wholes(lambda *values: sp.Integer(math.lcm(*map(int, values)))), "mean": _mean, "median": _median, "mode": _mode,
        "geometric mean": _geometric_mean, "harmonic mean": _harmonic_mean,
        "range": lambda *values: max(values) - min(values), "square": lambda one: one ** 2, "cube": lambda one: one ** 3, "square root": lambda one: sp.sqrt(one),
        "cube root": lambda one: sp.real_root(one, 3) if one.is_number else sp.cbrt(one), "reciprocal": lambda one: 1 / one, "absolute value": lambda one: sp.Abs(one),
        "factorial": lambda one: sp.factorial(one), "opposite": lambda one: -one, "ratio": lambda one, other: one / other,
    }


class _Table(dict[str, Callable[..., Any]]):
    def __missing__(self, key: str) -> Callable[..., Any]:
        if not self:
            self.update(_table())
            return self[key]
        raise KeyError(key)


OPERATIONS: dict[str, Callable[..., Any]] = _Table()


def settled(expression: Any, told: Told) -> Any:
    """The one value ``expression`` has where everything stated holds."""
    import sympy as sp

    expression = told.with_functions_worked(expression)
    if (points := finite_assignments(told, tuple(expression.free_symbols), targets=(expression,))) is not None:
        results = {sp.simplify(expression.subs(point)) for point in points}
        if len(results) != 1 or (value := results.pop()).is_finite is not True:
            raise NoOneValueError("no common finite value")
        return _plain(value)
    if told.tests or any(isinstance(row, (sp.And, sp.Or, sp.Not)) for row in told.relations):
        from core.reasoning.number_witness import admits

        # A value fixed by a subset of the equalities may still have no
        # witness. Include every dependency of any deferred predicate.
        letters = expression.free_symbols.union(*(row.free_symbols for row in told.relations),
                                                *(keys for keys, _ in told.tests))
        # With no unknowns there is one candidate assignment, the empty
        # map. Likewise, direct assignments can settle every coordinate.
        assigned = known_outright(told)
        points = [assigned] if letters <= assigned.keys() else solutions(told, sorted(letters, key=str))
        if any(not admits(told, point) for point in points):
            raise NoOneValueError("not every condition could be replayed")
        results = {sp.simplify(expression.subs(point)) for point in points}
        if len(results) != 1:
            raise NoOneValueError("no shared value across the alternatives")
        return _plain(results.pop())
    if not expression.free_symbols:
        return _plain(expression)
    # What a letter is said outright to be goes in first.
    outright = _outright(told, expression)
    if not outright.free_symbols:
        return _plain(outright)
    try:
        return _without_the_rest(expression, [_tidied(told.with_functions_worked(one)) for one in told.relations if isinstance(one, sp.Eq)], told)
    except (NoOneValueError, TypeError, AttributeError):
        logger.debug("the equations are not ones that hold of every number")
    try:
        came = solutions(told, sorted(expression.free_symbols, key=str))
    except (NoOneValueError, NotImplementedError):
        for way in (_the_only_number, _at_its_lowest):
            if (one := way(told)) and expression.free_symbols <= set(one):
                return _plain(expression.subs(one))
        return _eliminated(expression, told)
    values: list[Any] = []
    for one in came:
        value = _plain(expression.subs(one))
        if not any(sp.simplify(value - other) == 0 for other in values):
            values.append(value)
    if len(values) != 1:
        raise NoOneValueError("no value" if not values else "more than one value")
    return values[0]


def _the_only_number(told: Told) -> dict[Any, Any] | None:
    """The one real number that everything said of a single letter leaves: |3x + 5| is not above nothing at one place."""
    import sympy as sp

    letters = set().union(*(one.free_symbols for one in told.relations)) if told.relations else set()
    if len(letters) != 1 or told.tests or not any(isinstance(one, (sp.Lt, sp.Le, sp.Gt, sp.Ge)) for one in told.relations):
        return None
    letter, = letters
    region: Any = sp.S.Reals
    for one in told.relations:
        region = region.intersect(sp.solveset(one, letter, sp.S.Reals))
    left = {letter: next(iter(region))} if isinstance(region, sp.FiniteSet) and len(region) == 1 else None
    return left if left and _holds(told, left) else None


def _at_its_lowest(told: Told) -> dict[Any, Any] | None:
    """The one place where an equation of squares holds for real numbers: where a sum that is nowhere below nothing is nothing."""
    import sympy as sp

    if len(told.relations) != 1 or not isinstance(told.relations[0], sp.Eq) or told.tests:
        return None
    gap = sp.expand(told.relations[0].lhs - told.relations[0].rhs)
    letters = sorted(gap.free_symbols, key=str)
    if len(letters) < 2 or not gap.is_polynomial(*letters) or sp.Poly(gap, *letters).total_degree() != 2:
        return None
    bends = sp.hessian(gap, letters)
    if not (bends.is_positive_definite or (-bends).is_positive_definite):
        return None
    flat = sp.solve([sp.diff(gap, one) for one in letters], letters, dict=True)
    return flat[0] if len(flat) == 1 and sp.simplify(gap.subs(flat[0])) == 0 and _holds(told, flat[0]) else None


def _outright(told: Told, expression: Any) -> Any:
    import sympy as sp

    book = {}
    for one in told.relations:
        if isinstance(one, sp.Eq):
            for side, other in ((one.lhs, one.rhs), (one.rhs, one.lhs)):
                if side.is_Symbol and side not in other.free_symbols and side not in book:
                    book[side] = told.with_functions_worked(other)
                    break
    for _ in range(len(book) + 1):
        now = expression.subs(book)
        if now == expression:
            break
        expression = now
    return expression if len(book) == len(told.relations) and not told.tests else sp.Symbol("not settled")


def settled_in(expression: Any, told: Told, letters: Sequence[Any]) -> Any:
    """``expression`` written with ``letters`` alone, by what is stated."""
    import sympy as sp

    expression = told.with_functions_worked(expression)
    others = sorted(expression.free_symbols - set(letters), key=str)
    if not others:
        return expression
    if any(isinstance(row, (sp.And, sp.Or, sp.Not)) for row in told.relations):
        raise NoOneValueError("substitution under alternatives is unresolved")
    equations = [_tidied(told.with_functions_worked(one)) for one in told.relations if isinstance(one, sp.Eq)]
    unknown = sorted(set().union(*(one.free_symbols for one in equations), others) - set(letters), key=str)
    came = sp.solve([one.lhs - one.rhs for one in equations], unknown, dict=True)
    values = {sp.simplify(expression.subs(one)) for one in came}
    if len(values) != 1 or not (value := values.pop()).free_symbols <= set(letters):
        raise NoOneValueError("not settled in those letters")
    return value


#: What the letters nothing settles are tried as, no two of them alike, while one set of numbers that fits is looked for.
_TRIED_AS = (2, 5, 11, 3, 23, 7)


def _some_numbers_fit(told: Told) -> bool:
    """Whether there are numbers at all that are as the text says. "Two positive integers with product 27": 3 and 9 are. Where the letters
    are left open, as many as there are equations are worked out from the rest."""
    import sympy as sp

    from core.reasoning.number_witness import admits

    letters = sorted(set().union(*(one.free_symbols for one in told.relations)) | set(told.things), key=str)
    try:
        return any(all(value.is_number for value in one.values()) for one in solutions(told, letters))
    except (NoOneValueError, NotImplementedError, TypeError, ValueError, AttributeError):
        pass
    equations = [one for one in told.relations if isinstance(one, sp.Eq)]
    if len(letters) > len(_TRIED_AS):
        return False
    for worked_out in itertools.islice(itertools.combinations(letters, len(equations)), 6):
        given = dict(zip((one for one in letters if one not in worked_out), map(sp.Integer, _TRIED_AS), strict=False))
        try:
            for found in sp.solve([one.subs(given) for one in equations], worked_out, dict=True):
                if admits(told, {**given, **found}):
                    return True
        except (NoOneValueError, NotImplementedError, TypeError, ValueError, AttributeError):
            continue
    return False


def _eliminated(expression: Any, told: Told) -> Any:
    """The value of an expression the equations settle though they do not settle its letters."""
    import sympy as sp

    equations = [_tidied(told.with_functions_worked(one)) for one in told.relations if isinstance(one, sp.Eq)]
    apart = [one for one in told.relations if isinstance(one, sp.Ne)]
    if not equations or any(not isinstance(one, (sp.Eq, sp.Ne)) for one in told.relations) or told.tests or any(one in (True, False, sp.true, sp.false) for one in equations):
        raise NoOneValueError("not settled")
    if told.things:
        from core.reasoning.number_witness import affine_point

        if affine_point(told) is None and not _some_numbers_fit(told):
            raise NoOneValueError("no admissible witness for elimination")

    whole = sp.Dummy("w")
    parts, bases = [], [sp.together(one.lhs - one.rhs).as_numer_denom() for one in equations] + [sp.together(expression - whole).as_numer_denom()]
    letters = sorted(set().union(*(above.free_symbols | below.free_symbols for above, below in bases)) - {whole}, key=str)
    if len(letters) > 6 or any(not above.is_polynomial(*letters, whole) or not below.is_polynomial(*letters) for above, below in bases):
        raise NoOneValueError("not polynomials")
    guards = [below for _, below in bases if below.free_symbols] + [one.lhs - one.rhs for one in apart if (one.lhs - one.rhs).is_polynomial(*letters)]
    parts = [above for above, _ in bases]
    extra = [sp.Dummy(f"g{at}") for at in range(len(guards))]
    parts += [guard * one - 1 for guard, one in zip(guards, extra, strict=True)]
    basis = sp.groebner(parts, *extra, *letters, whole, order="lex")
    alone = [one for one in basis.exprs if one.free_symbols == {whole}]
    if not alone:
        raise NoOneValueError("the equations leave it open")
    roots = [one for one in sp.roots(sp.Poly(alone[0], whole)) if one.is_real]
    positive = all(each in told.things and told.things[each].low is not None and told.things[each].low >= 0 for each in expression.free_symbols)
    if positive and sp.Poly(expression, *expression.free_symbols).coeffs() if positive and expression.is_polynomial() else False:
        if min(sp.Poly(expression, *expression.free_symbols).coeffs()) > 0:
            roots = [one for one in roots if one >= 0]
    if len(roots) != 1 or sum(sp.roots(sp.Poly(alone[0], whole)).values()) != sp.Poly(alone[0], whole).degree():
        raise NoOneValueError("more than one value")
    return _plain(roots[0])


def _without_the_rest(expression: Any, equations: Sequence[Any], told: Told) -> Any:
    """The value of an expression where the equations are to hold whatever the letters it leaves out stand for."""
    import sympy as sp

    if not equations or not all(isinstance(one, sp.Eq) for one in equations):
        raise NoOneValueError("no equations")
    rest = sorted(set().union(*(one.free_symbols for one in equations)) - expression.free_symbols, key=str)
    if len(rest) != 1 or rest[0] in told.things:
        raise NoOneValueError("no letter that stands for any number")
    parts: list[Any] = []
    for one in equations:
        gap = sp.expand(one.lhs - one.rhs)
        if not gap.is_polynomial(rest[0]) or sp.degree(gap, rest[0]) < 2:
            raise NoOneValueError("not one that holds of every number")
        parts += [each for each in sp.Poly(gap, rest[0]).all_coeffs() if each != 0]
    came = sp.solve(parts, sorted(expression.free_symbols, key=str), dict=True)
    values = {sp.simplify(expression.subs(one)) for one in came if _holds(replace(told, relations=[each for each in told.relations if not isinstance(each, sp.Eq)]), one) is not False}
    if len(values) != 1 or (value := values.pop()).free_symbols:
        raise NoOneValueError("not settled")
    return _plain(value)


def _plain(value: Any) -> Any:
    import sympy as sp

    if getattr(value, "is_Rational", False):
        return value
    if getattr(value, "is_number", False) and value.has(sp.Pow) and any(one.is_Pow and one.exp.is_Integer and abs(one.exp) > 4000 for one in sp.preorder_traversal(value)):
        return value
    if getattr(value, "is_Matrix", False):
        return value.applyfunc(_plain)
    if value.has(sp.I):
        return sp.simplify(sp.expand_complex(value.doit()))
    if value.has(sp.atan, sp.asin, sp.acos, sp.acot, sp.asec, sp.acsc):
        # The tangent of a sum of angles is a number of the tangents of each.
        value = sp.expand_trig(value)
    came = sp.radsimp(sp.sqrtdenest(sp.simplify(in_fractions(value.doit()))))
    if came.is_number and came.is_real and not came.is_Rational:
        # What a sum of sines or of roots comes to can be a plain number that no rule here shows. It counts only where the two are proved equal.
        about = sp.N(came, 50)
        near = sp.Rational(str(about)).limit_denominator(9_999) if about.is_Float else None
        if near is not None and abs(about - near) < sp.Float(10) ** -30 and (came - near).equals(0):
            return near
    return came


def polynomials_divided(by: Any, number: Any) -> list[Any] | None:
    """What has to hold for one polynomial to go into another without remainder. None where the two share no letter."""
    import sympy as sp

    shared = sorted(by.free_symbols & number.free_symbols, key=str)
    if not shared:
        return None
    letter = max(shared, key=lambda one: (sp.degree(by, one) if by.is_polynomial(one) else 0, str(one)))
    if not by.is_polynomial(letter) or not number.is_polynomial(letter) or sp.degree(by, letter) < 1:
        return None
    left = sp.rem(sp.Poly(number, letter), sp.Poly(by, letter))
    return [sp.Eq(one, 0, evaluate=False) for one in left.all_coeffs() if one != 0]


def _of_a_quadratic(expression: Any, others: Sequence[Any], told: Told, *, greatest: bool) -> Any | None:
    """The one end of an expression of the second degree in several real numbers, of which at most equations of the first degree are told.
    It has a greatest value where every way out from one point goes down, and that is where every slope is nought."""
    import sympy as sp

    letters = sorted(expression.free_symbols | set().union(*(one.free_symbols for one in others)), key=str)
    if len(letters) > 6 or any(not isinstance(one, sp.Eq) for one in told.relations) or any(
            held.whole or held.low is not None or held.high is not None or held.listed is not None for one, held in told.things.items() if one in letters):
        return None
    rows = [one.lhs - one.rhs for one in others]
    if not expression.is_polynomial(*letters) or sp.Poly(expression, *letters).total_degree() != 2 or any(
            not row.is_polynomial(*letters) or sp.Poly(row, *letters).total_degree() != 1 for row in rows):
        return None
    if rows:
        came = sp.solve(rows, letters, dict=True)
        if len(came) != 1:
            return None
        expression = sp.expand(expression.subs(came[0]))
        letters = [one for one in letters if one not in came[0]]
    if not letters:
        return None
    bends = sp.hessian(expression, letters)
    if not (bends.is_negative_definite if greatest else bends.is_positive_definite):
        return None
    flat = sp.solve([sp.diff(expression, one) for one in letters], letters, dict=True)
    return sp.simplify(expression.subs(flat[0])) if len(flat) == 1 else None


def least_or_greatest(expression: Any, told: Told, *, greatest: bool) -> Any:
    """The least or the greatest value of an expression of one letter over all the real numbers it may stand for."""
    import sympy as sp
    from sympy.calculus.util import maximum, minimum

    expression = told.with_functions_worked(expression)
    book = known_outright(told)
    expression = expression.subs(book)
    letters = expression.free_symbols
    others = [one for one in told.relations if isinstance(one, sp.Eq) and one.lhs not in book]
    if len(letters) == 2 and len(others) == 1 and others[0].free_symbols == letters:
        # One letter is given by the other.
        gone = min(letters, key=str)
        came = sp.solve(others[0].lhs - others[0].rhs, gone)
        if len(came) != 1:
            raise NoOneValueError("one letter is not settled by the other")
        kept = [each.subs(gone, came[0]) for each in told.relations if each is not others[0]]
        things = told.things.get(gone)
        if things is not None:
            if things.whole:
                raise NoOneValueError("whole numbers are gone through")
            kept += [sp.Gt(came[0], things.low) if things.tests else sp.Ge(came[0], things.low)] if things.low is not None else []
            kept += [sp.Lt(came[0], things.high) if things.tests else sp.Le(came[0], things.high)] if things.high is not None else []
        return least_or_greatest(expression.subs(gone, came[0]), Told(kept, {one: each for one, each in told.things.items() if one != gone}), greatest=greatest)
    if len(letters) > 1 and not told.tests and (value := _of_a_quadratic(expression, others, told, greatest=greatest)) is not None:
        return _plain(value)
    if len(letters) != 1 or others or told.tests:
        raise NoOneValueError("more than one letter")
    letter, = letters
    things = told.things.get(letter)
    region = sp.S.Reals
    if things is not None:
        if things.whole and things.listed is None and not things.tests and things.every == 1:
            from core.reasoning.integer_polynomial_extreme import polynomial_extreme

            if any(row.free_symbols - {letter} for row in told.relations):
                raise NoOneValueError("bounds use an unsettled quantity")
            rows = list(told.relations)
            if things.low is not None:
                rows.append(sp.Ge(letter, things.low))
            if things.high is not None:
                rows.append(sp.Le(letter, things.high))
            result = polynomial_extreme(expression, letter, rows, greatest=greatest)
            if result is not None:
                return _plain(result.value)
        if things.whole or things.listed is not None:
            raise NoOneValueError("whole numbers are gone through")
        region = sp.Interval(things.low if things.low is not None else -sp.oo, things.high if things.high is not None else sp.oo, bool(things.tests), bool(things.tests))
    for one in told.relations:
        if one.free_symbols == {letter}:
            region = region.intersect(sp.solveset(one, letter, sp.S.Reals))
    real = sp.Symbol("t", real=True)
    value = (maximum if greatest else minimum)(expression.subs(letter, real), real, region)
    if not value.is_finite:
        raise NoOneValueError("no end")
    # An end that is only come near to is none of its values.
    if not sp.solveset(sp.Eq(expression.subs(letter, real), value), real, region):
        raise NoOneValueError("an end that is never met")
    return _plain(value)
