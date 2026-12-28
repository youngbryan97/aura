"""The numbers that a description fits, found among those it leaves open."""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from core.reasoning.forms_of_an_expression import either_side_of_each_bar

#: How far a search with one open end goes, and the most numbers one with two ends goes through.
FURTHEST = 200_000


class NoOneValueError(ValueError):
    """What is stated does not leave one value, or none that is found here."""


class OpenNumberDomain(NoOneValueError):
    """A domain test still needs a coordinate or a function value."""


Test = Callable[[dict[Any, Any]], bool]


@dataclass(frozen=True)
class Things:
    """Numbers described by what holds of them."""

    letter: Any
    whole: bool = True
    tests: tuple[Test, ...] = ()
    low: Any = None
    high: Any = None
    listed: tuple[Any, ...] | None = None
    #: Each of them is a multiple of this.
    every: int = 1
    #: The expression each of them goes into, where they are its divisors and it is not a number yet.
    goes_into: Any = None
    #: Whether the letter is one the text uses.
    named_letter: bool = False
    #: The relations said of the letter, which are among the tests as well.
    said: tuple[Any, ...] = ()
    #: How many of them are meant, where that is said, and whether they follow one another.
    many: int | None = None
    in_a_row: bool = False
    #: The way from one of those that follow one another to the next: 2 for even numbers.
    stride: int = 1
    #: Pairwise inequality applies to the collection, before distributing its predicates.
    distinct: bool = False

    def also(self, *tests: Test, low: Any = None, high: Any = None, **other: Any) -> Things:
        """The same things with more said of them."""
        lows = [one for one in (self.low, low) if one is not None]
        highs = [one for one in (self.high, high) if one is not None]
        return replace(self, tests=self.tests + tests, low=max(lows) if lows else None, high=min(highs) if highs else None, **other)


@dataclass
class Told:
    """What is stated of the letters a text uses."""

    relations: list[Any] = field(default_factory=list)
    things: dict[Any, Things] = field(default_factory=dict)
    tests: list[tuple[frozenset[Any], Test]] = field(default_factory=list)
    functions: dict[str, tuple[tuple[Any, ...], Any]] = field(default_factory=dict)
    #: The roots themselves are asked for, all of them, and not what a letter is.
    every_root: bool = False
    #: Divisors in a function definition, verified after binding the arguments.
    function_guards: dict[str, tuple[Any, ...]] = field(default_factory=dict)

    def with_functions_worked(self, expression: Any) -> Any:
        """``expression`` with every function the text defines put in by its definition."""
        import sympy as sp

        if self.functions and not self.function_guards and not getattr(expression, "free_symbols", None):
            from core.reasoning.exact_ground_rules import UnfinishedRule, evaluate_closed_rule

            try:
                closed = evaluate_closed_rule(expression, self.functions)
            except UnfinishedRule as exc:
                raise NoOneValueError(str(exc)) from exc
            if closed is not None:
                return closed

        for _ in range(12):
            calls = [one for one in getattr(expression, "atoms", lambda *_: ())(sp.core.function.AppliedUndef) if one.func.__name__.removesuffix("^-1") in self.functions]
            if not calls:
                return expression.doit() if getattr(expression, "has", lambda *_: False)(sp.Sum, sp.Product) else expression
            inner = [one for one in calls if not any(other in calls and other != one for other in one.atoms(sp.core.function.AppliedUndef))]
            expression = expression.xreplace({one: self._called(one) for one in inner})
        raise NoOneValueError("a function that goes on calling itself")

    def _called(self, call: Any) -> Any:
        import sympy as sp

        name = call.func.__name__
        key = name.removesuffix("^-1")
        letters, body = self.functions[key]
        if name.endswith("^-1"):
            letter, = letters
            free = sp.Dummy("t")
            found = sp.solve(sp.Eq(body.xreplace({letter: free}), call.args[0]), free)
            if len(found) != 1:
                raise NoOneValueError("an inverse that is not one value")
            self._check_function_domain(key, {letter: found[0]})
            return found[0]
        if len(letters) != len(call.args):
            raise NoOneValueError("a function of another number of things")
        inputs = dict(zip(letters, call.args, strict=True))
        self._check_function_domain(key, inputs)
        return body.subs(inputs, simultaneous=True)

    def _check_function_domain(self, name: str, inputs: dict[Any, Any]) -> None:
        if name not in self.function_guards:
            return
        from core.reasoning.numbers_described import known_outright

        known = known_outright(self)
        for divisor in self.function_guards.get(name, ()):
            if divisor.subs(inputs, simultaneous=True).xreplace(known).is_zero is not False:
                raise NoOneValueError("a function argument may make its definition undefined")


def _fits(value: Any, things: Things, known: dict[Any, Any]) -> bool:
    """Replay every component of a number description at the same point."""
    if things.listed is not None and value not in things.listed:
        return False
    if (value.is_real is False and not things.whole and things.low is None and things.high is None and not things.tests
            and things.every == 1 and things.goes_into is None):
        # Of a letter nothing is said but that it is asked for, so it may stand for any number there is.
        return True
    if things.whole and not value.is_integer or not value.is_real:
        return False
    if things.low is not None and value < things.low or things.high is not None and value > things.high:
        return False
    if things.every != 1 and (value / things.every).is_integer is not True:
        return False
    point = {**known, things.letter: value}
    if things.goes_into is not None:
        if value.is_zero is True or value.is_integer is not True:
            return False
        dividend = things.goes_into
        ratio = (dividend if type(dividend) is int else dividend.subs(point)) / value
        if ratio.is_integer is None:
            raise OpenNumberDomain("the dividend is unresolved")
        if not ratio.is_integer:
            return False
    return all(test(point) for test in things.tests)


def _holds(told: Told, known: dict[Any, Any]) -> bool | None:
    """Whether everything stated holds where the letters stand for these. None where some of it is not settled by them."""
    settled_all = True
    for relation in told.relations:
        came = _so(told.with_functions_worked(relation).subs(known))
        if came is None:
            settled_all = False
        elif not came:
            return False
    for letter, things in told.things.items():
        if letter in known and known[letter].is_number:
            try:
                if not _fits(in_fractions(known[letter]), things, known):
                    return False
            except OpenNumberDomain:
                settled_all = False
    for letters, test in told.tests:
        if letters <= set(known) and all(known[one].is_number for one in letters):
            if not test(known):
                return False
        else:
            settled_all = False
    return True if settled_all else None


def _so(relation: Any) -> bool | None:
    import sympy as sp

    if relation in (True, sp.true):
        return True
    if relation in (False, sp.false):
        return False
    if getattr(relation, "free_symbols", None) or relation.has(sp.core.function.AppliedUndef):
        return None
    if isinstance(relation, sp.Eq):
        gap = relation.lhs - relation.rhs
        near = abs(sp.N(gap, 40))
        if near.is_number and near > sp.Float(10) ** -20:
            return False
        # A difference too small to see that is not shown to be nothing leaves the matter open. It was taken for a refusal, and two of the
        # three roots of a cubic went missing from an answer given as exact.
        if sp.simplify(gap) == 0:
            return True
        gap = sp.expand_trig(gap)  # the sine of twice an arctangent is a fraction of what it is the arctangent of
        return gap.equals(0) if gap.is_algebraic else False
    came = relation.doit()
    if came in (sp.true, sp.false):
        return bool(came)
    came = sp.simplify(relation)
    return bool(came) if came in (sp.true, sp.false) else None


def _bounded_substitution(term: Any) -> int:
    """Bound degree growth before replacing any coordinate by a listed value."""
    import sympy as sp

    if isinstance(term, sp.Symbol):
        return 1
    if isinstance(term, sp.Rational) and max(int(term.p).bit_length(), int(term.q).bit_length()) <= 256:
        return 1
    if isinstance(term, sp.Pow) and isinstance(term.exp, sp.Integer) and abs(term.exp) <= 32:
        cost = abs(int(term.exp)) * _bounded_substitution(term.base)
    elif isinstance(term, (sp.Add, sp.Mul, sp.Rel, sp.And, sp.Or, sp.Not, sp.Abs, sp.Max, sp.Min, sp.Mod)):
        cost = sum(map(_bounded_substitution, term.args))
    else:
        raise NoOneValueError("outside the exact finite expression grammar")
    if cost > 256:
        raise NoOneValueError("expression exceeds the finite substitution budget")
    return cost


def finite_assignments(told: Told, letters: Sequence[Any], *, targets: Sequence[Any] = ()) -> list[dict[Any, Any]] | None:
    """Enumerate complete finite domains jointly, including unrequested coordinates.

    None means this is not a fully enumerated system. An empty list means
    the original predicates ruled out every assignment.
    """
    if not told.things or any(domain.listed is None for domain in told.things.values()):
        return None
    names = tuple(told.things)
    linked = tuple(domain.goes_into for domain in told.things.values()
                   if domain.goes_into is not None and type(domain.goes_into) is not int)
    used = set(letters).union(*(row.free_symbols for row in told.relations), *(keys for keys, _ in told.tests),
                             *(term.free_symbols for term in linked))
    if not used.issubset(names):
        return None
    domains = tuple(told.things[name].listed or () for name in names)
    size = math.prod(map(len, domains))
    if len(names) > 12 or size > 4096:
        raise NoOneValueError("joint finite domain too large")
    cost = sum(map(_bounded_substitution, (*told.relations, *targets, *linked)))
    if cost * size > 65536:
        raise NoOneValueError("too many finite substitutions")
    points = []
    for values in itertools.product(*domains):
        point = dict(zip(names, values, strict=True))
        result = _holds(told, point)
        if result is None:
            raise NoOneValueError("unresolved predicate at a finite point")
        if result:
            points.append(point)
    return points


def replayable_assignments(told: Told, letters: Sequence[Any], *, targets: Sequence[Any] = ()) -> list[dict[Any, Any]] | None:
    """Use one verified finite solution set for both an answer and its domain obligations."""
    if (points := finite_assignments(told, letters, targets=targets)) is not None:
        return points
    if 1 <= len(told.things) <= 8 and all(domain.whole for domain in told.things.values()):
        from core.reasoning.bounded_integer_system import bounded_integer_points

        return bounded_integer_points(told, letters, targets=targets)
    return None


def solutions(told: Told, letters: Sequence[Any]) -> list[dict[Any, Any]]:
    """Every way the letters can stand for numbers that everything stated holds of."""
    import sympy as sp

    finite = replayable_assignments if len(told.things) >= 2 else finite_assignments
    if (points := finite(told, letters)) is not None:
        return points
    if len(told.things) == 1 and (told.tests or any(axis.tests for axis in told.things.values())):
        from core.reasoning.bounded_integer_system import bounded_integer_points

        if (points := bounded_integer_points(told, letters, require_fraction=True)) is not None:
            return points
    told = replace(told, relations=[_tidied(told.with_functions_worked(one)) for one in told.relations])
    if any(isinstance(row, (sp.And, sp.Or, sp.Not)) for row in told.relations):
        return _solutions_of_boolean_region(told, letters)
    equations = [one for one in told.relations if isinstance(one, sp.Eq)]
    if any(one in (False, sp.false) for one in told.relations):
        return []
    if equations and any(one.has(sp.Abs) for one in equations) and len(set().union(*(one.free_symbols for one in equations))) == 1:
        letter, = set().union(*(one.free_symbols for one in equations))
        if set(letters) <= {letter} and (found := either_side_of_each_bar(equations, letter)) is not None:
            return _kept(told, [{letter: one} for one in found], settled_by=True)
    if len(equations) == 1 and len(equations[0].free_symbols) == 1 and (apart := _odd_roots_apart(equations[0])) is not None:
        letter, = equations[0].free_symbols
        return [{letter: one} for one in apart if _holds(replace(told, relations=[each for each in told.relations if each is not equations[0]]), {letter: one}) is not False]
    # Where the letters asked for come out by themselves, the others need not be known.
    if len(equations) == 1 and set(letters) < equations[0].free_symbols and len(letters) == 1:
        alone = _whole_numbers_apart(equations[0], letters[0]) or sp.solve(equations[0].lhs - equations[0].rhs, letters[0])
        if alone and not any(one.free_symbols for one in alone):
            return _kept(told, [{letters[0]: one} for one in alone], settled_by=False)
    unknown = sorted(set().union(*(one.free_symbols for one in equations)) | set(letters), key=str) if equations else sorted(letters, key=str)
    if equations:
        apart = _whole_numbers_apart(equations[0], unknown[0]) if len(equations) == len(unknown) == 1 else None
        came = [{unknown[0]: one} for one in apart] if apart is not None else [dict(one) for one in sp.solve([one.lhs - one.rhs for one in equations], unknown, dict=True)]
    else:
        came = []
    if equations and came and all(set(letters) <= set(one) and not any(value.free_symbols for value in one.values()) for one in came):
        return _kept(told, came, settled_by=True)
    return _searched(told, unknown, equations, came)


def _solutions_of_boolean_region(told: Told, letters: Sequence[Any]) -> list[dict[Any, Any]]:
    """Enumerate a checked finite set of points or an explicitly integral domain."""
    import sympy as sp

    from core.reasoning.real_condition import real_region

    coordinates = set(letters) | set(told.things)
    coordinates.update(*(row.free_symbols for row in told.relations), *(keys for keys, _ in told.tests))
    if len(coordinates) != 1:
        from core.reasoning.affine_alternatives import affine_alternatives

        return affine_alternatives(told, letters)
    letter, = coordinates
    if (region := real_region(told.relations, letter)) is None:
        raise NoOneValueError("unresolved alternatives")
    if region is sp.S.EmptySet:
        return []
    if isinstance(region, sp.FiniteSet):
        points = region
    elif (things := told.things.get(letter)) is not None and things.whole:
        bottom = sp.S.Zero + max(x for x in (region.inf, things.low) if x is not None)
        top = sp.S.Zero + min(x for x in (region.sup, things.high) if x is not None)
        if not bottom.is_finite or not top.is_finite or top - bottom > FURTHEST:
            raise NoOneValueError("the integral alternatives are unbounded")
        points = (point for n in range(int(sp.ceiling(bottom)), int(sp.floor(top)) + 1)
                  if region.contains(point := sp.Integer(n)) is sp.true)
    else:
        raise NoOneValueError("the alternatives describe a region")
    return _kept(told, [{letter: point} for point in points], settled_by=True)


def _kept(told: Told, came: Sequence[dict[Any, Any]], *, settled_by: bool) -> list[dict[Any, Any]]:
    import sympy as sp

    def held(ones: Sequence[dict[Any, Any]]) -> list[dict[Any, Any]]:
        kept = []
        for one in ones:
            holds = _holds(told, one)
            if holds is None and settled_by:
                raise NoOneValueError("something stated is not settled by the solution")
            if holds is not False:
                kept.append(one)
        return kept

    # "Solve x³ = 8" is asked for its 2, and "the roots of x³ = 8" for all three. With powers and logarithms of the letter there may be no
    # end to the others, so only the real ones are given. The others are meant as well where there are no real ones: z⁴ = −4.
    if told.every_root and all(isinstance(row, sp.Eq) and (row.lhs - row.rhs).is_rational_function(*row.free_symbols) for row in told.relations):
        return held(came)
    others = [one for one in came if any(value.is_real is False for value in one.values())]
    return held([one for one in came if one not in others]) or held(others)


def _tidied(equation: Any) -> Any:
    """An equation without what stands on both of its sides, and one of powers of numbers as one of their exponents."""
    import sympy as sp

    if not isinstance(equation, sp.Eq):
        return equation
    letters = equation.free_symbols
    # A root of an odd kind is undone by its power, whatever the sign of what is under it.
    roots = [one for one in sp.preorder_traversal(sp.Tuple(equation.lhs, equation.rhs)) if one.is_Pow and one.exp.is_Rational and one.exp.p == 1 and one.exp.q % 2 and one.exp.q > 1 and one.free_symbols]
    if len(set(roots)) == 1:
        root = sp.Dummy("r")
        without = (equation.lhs - equation.rhs).xreplace({roots[0]: root})
        if without.free_symbols == {root} and len(values := sp.solve(without, root)) == 1:
            return _tidied(sp.Eq(roots[0].base, values[0] ** roots[0].exp.q, evaluate=False))
    exponents = [one for one in sp.preorder_traversal(sp.Tuple(equation.lhs, equation.rhs)) if one.is_Pow and one.exp.free_symbols]
    if exponents and all(one.base.is_number and one.base.is_positive for one in exponents):
        def is_product(side: Any) -> bool:
            return all(one in exponents or one.is_number and one.is_positive for one in sp.Mul.make_args(side))
        if is_product(equation.lhs) and is_product(equation.rhs):
            primes = [one for side in (equation.lhs, equation.rhs) for one in sp.Mul.make_args(side)]
            whole = sum((1 if at < len(sp.Mul.make_args(equation.lhs)) else -1) * (one.exp * _log(one.base) if one in exponents else _log(one)) for at, one in enumerate(primes))
            return sp.Eq(sp.expand(whole), 0, evaluate=False)
    try:
        gap = sp.expand(equation.lhs - equation.rhs)
    except (TypeError, AttributeError):
        return equation
    if gap == 0:
        return sp.true
    if gap.is_number:
        return sp.false if sp.simplify(gap) != 0 else sp.true
    return sp.Eq(gap, 0, evaluate=False) if gap.free_symbols < letters else equation


def _odd_roots_apart(equation: Any) -> list[Any] | None:
    """The solutions of an equation with a cube root, or another odd one, beside other roots. Each odd root is a number of its own that
    its power undoes, so what stands under it may be below nothing. None where there is no such root."""
    import sympy as sp

    whole = sp.Tuple(equation.lhs, equation.rhs)
    roots = {one for one in sp.preorder_traversal(whole) if one.is_Pow and one.exp.is_Rational and one.exp.q > 1 and one.free_symbols}
    odd = sorted((one for one in roots if one.exp.q % 2), key=str)
    if not odd or len(roots) < 2:
        return None
    letter, = equation.free_symbols
    stands = {one: sp.Dummy(f"r{at}", real=True) for at, one in enumerate(odd)}
    parts = [(equation.lhs - equation.rhs).xreplace({one: each ** one.exp.p for one, each in stands.items()}), *(each ** one.exp.q - one.base for one, each in stands.items())]
    came = sp.solve(parts, [letter, *stands.values()], dict=True)
    return list(dict.fromkeys(value for one in came if (value := sp.simplify(one.get(letter, letter))).is_real and not value.free_symbols))


def in_fractions(value: Any) -> Any:
    """``value`` with each decimal in it as the fraction it is written for: 0.3 as 3/10. Everything else in it stays as it was."""
    import sympy as sp

    return value.xreplace({one: sp.Rational(str(one)) for one in value.atoms(sp.Float)})


def _log(number: Any) -> Any:
    import sympy as sp

    return sp.expand_log(sp.log(sp.powsimp(in_fractions(number))), force=True)


def _whole_numbers_apart(equation: Any, letter: Any) -> list[Any] | None:
    """The solutions of an equation in which a number is rounded down or up: the rounded number is gone through, and each is put back."""
    import sympy as sp

    rounded = [one for one in equation.atoms(sp.floor, sp.ceiling) if one.args[0] == letter]
    if len(rounded) != 1 or equation.free_symbols != {letter} or equation.atoms(sp.floor, sp.ceiling) != set(rounded):
        return None
    whole = sp.Dummy("k", integer=True)
    found = []
    for one in sp.solve(equation.lhs.xreplace({rounded[0]: whole}) - equation.rhs.xreplace({rounded[0]: whole}), letter):
        for number in range(-1000, 1001):
            value = one.subs(whole, number)
            if value.is_real and rounded[0].func(value) == number:
                found.append(value)
    return found


def _searched(told: Told, unknown: Sequence[Any], equations: Sequence[Any], came: Sequence[dict[Any, Any]]) -> list[dict[Any, Any]]:
    """Whole numbers that fit, gone through where each letter lies between two ends."""
    import sympy as sp

    spans = {letter: _span(told, letter) for letter in unknown}
    free = [letter for letter, span in spans.items() if span is not None]
    rest = [letter for letter in unknown if spans[letter] is None]
    if not free:
        raise NoOneValueError("the letters are not settled")
    size = math.prod(max(0, spans[one][1] - spans[one][0] + 1) for one in free)
    if not size:
        return []
    if size > FURTHEST:
        raise NoOneValueError("too many to go through")
    from core.reasoning.integer_equation_filter import integer_equation_filter

    fits = integer_equation_filter(free, equations)
    found = []
    for numbers in itertools.product(*(range(spans[one][0], spans[one][1] + 1) for one in free)):
        if fits is not None and not fits(numbers):
            continue
        known: dict[Any, Any] = {one: sp.Integer(value) for one, value in zip(free, numbers, strict=True)}
        if rest:
            left = [one.subs(known) for one in equations]
            if any(one in (False, sp.false) for one in left):
                continue
            left = [one for one in left if one not in (True, sp.true)]
            answers = sp.solve([one.lhs - one.rhs for one in left], rest, dict=True) if left else []
            if any(set(one) != set(rest) or any(value.free_symbols for value in one.values()) for one in answers) or not left:
                raise NoOneValueError("the letters are not settled")
        else:
            answers = [{}]
        for one in answers:
            holds = _holds(told, {**known, **one})
            if holds is None:
                raise NoOneValueError("something stated is not settled")
            if holds:
                found.append({**known, **one})
    return found


def _span(told: Told, letter: Any) -> tuple[int, int] | None:
    import sympy as sp

    things = told.things.get(letter)
    if things is None or not things.whole or things.listed is not None:
        return None
    low = things.low
    high = things.high
    for relation in told.relations:
        if isinstance(relation, (sp.Lt, sp.Le, sp.Gt, sp.Ge)) and relation.free_symbols == {letter}:
            region = relation.as_set()
            inf, sup = region.inf, region.sup
            low = inf if inf.is_finite and (low is None or inf > low) else low
            high = sup if sup.is_finite and (high is None or sup < high) else high
    # Positive numbers in a sum or a product with positive weights are none of them above the whole of it.
    if low is not None and high is None:
        for relation in told.relations:
            if not isinstance(relation, sp.Eq) or letter not in relation.free_symbols:
                continue
            for one, other in ((relation.lhs, relation.rhs), (relation.rhs, relation.lhs)):
                if other.is_number and other.is_real and all((told.things.get(each) or Things(each)).low is not None and told.things[each].low >= 0 for each in one.free_symbols if each in told.things) \
                        and set(one.free_symbols) <= set(told.things):
                    at_least = one.subs({each: told.things[each].low for each in one.free_symbols - {letter}})
                    grown = sp.Poly(at_least, letter) if at_least.is_polynomial(letter) else None
                    if grown is not None and grown.degree() > 0 and all(each >= 0 for each in grown.all_coeffs()) and sp.Poly(one, *one.free_symbols).coeffs() and min(sp.Poly(one, *one.free_symbols).coeffs()) >= 0:
                        top = 1
                        while top < FURTHEST and at_least.subs(letter, top) <= other:
                            top *= 2
                        if at_least.subs(letter, top) <= other:
                            # A work limit never establishes a mathematical bound.
                            continue
                        bottom = -1
                        while top - bottom > 1:
                            middle = (bottom + top) // 2
                            if at_least.subs(letter, middle) <= other:
                                bottom = middle
                            else:
                                top = middle
                        high = bottom if high is None else min(high, bottom)
    if low is None or high is None:
        return None
    return math.ceil(low), math.floor(high)
