"""Count real inputs shared by rational equations, without solving for radicals."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from core.reasoning.numbers_that_fit import NoOneValueError
from core.reasoning.real_condition import real_region


class _RationalFunction:
    """Interpret scoped expressions as polynomial pairs while retaining poles."""

    def __init__(self, letter: Any, functions: Mapping[str, Any]) -> None:
        self.letter = letter
        self.functions = functions
        self.remaining = 512
        self.excluded: list[Any] = []

    def polynomial(self, value: Any) -> Any:
        import sympy as sp

        return self.checked(sp.Poly(value, self.letter, domain=sp.QQ))

    @staticmethod
    def checked(p: Any) -> Any:
        if p.degree() > 64 or any(max(int(c.p).bit_length(), int(c.q).bit_length()) > 512 for c in p.all_coeffs()):
            raise NoOneValueError("polynomial exceeds the exact counting budget")
        return p

    def read(self, term: Any, bindings: Mapping[Any, Any], stack: tuple[str, ...] = ()) -> tuple[Any, Any]:
        import sympy as sp

        self.remaining -= 1
        if self.remaining < 0 or len(stack) > 12:
            raise NoOneValueError("too many terms in a composed polynomial")
        if term in bindings:
            return bindings[term]
        if isinstance(term, sp.Rational):
            return self.polynomial(term), self.polynomial(1)
        if isinstance(term, sp.core.function.AppliedUndef):
            name = term.func.__name__
            if name not in self.functions or name in stack:
                raise ValueError("missing definition or recursive call")
            formals, body = self.functions[name]
            if len(set(formals)) != len(formals) or not all(isinstance(f, sp.Symbol) for f in formals):
                raise ValueError("not a function signature")
            args = (self.read(v, bindings, stack) for v in term.args)
            return self.read(body, dict(zip(formals, args, strict=True)), (*stack, name))
        if isinstance(term, sp.Pow) and term.exp.is_Integer and abs(term.exp) <= 64:
            numerator, denominator = self.read(term.base, bindings, stack)
            power = int(term.exp)
            if power < 0:
                self.excluded.append(numerator)
                numerator, denominator = denominator, numerator
            if max(numerator.degree(), denominator.degree()) * abs(power) > 64:
                raise NoOneValueError("composed degree outside proof budget")
            return self.checked(numerator**abs(power)), self.checked(denominator**abs(power))
        if not isinstance(term, (sp.Add, sp.Mul)):
            raise ValueError("outside the polynomial algebra")
        numerator, denominator = self.read(term.args[0], bindings, stack)
        for arg in term.args[1:]:
            top, bottom = self.read(arg, bindings, stack)
            if term.is_Add:
                numerator = self.checked(numerator * bottom + top * denominator)
            else:
                numerator = self.checked(numerator * top)
            denominator = self.checked(denominator * bottom)
        return numerator, denominator


def real_input_count(letter: Any, relations: Sequence[Any], functions: Mapping[str, Any], *,
                     required_nonzero: Sequence[Any] = ()) -> int | None:
    """Intersect zeros by gcd and remove excluded factors before counting distinct real roots.

    An interval count includes the endpoints. Subtract an endpoint only when it
    is open and is itself a root. None leaves unsupported or infinite sets open.
    """
    import sympy as sp

    if isinstance(letter, sp.Symbol) and len(relations) == 1 and not functions:
        from core.reasoning.monotone_pole_count import count_across_poles

        count = count_across_poles(letter, relations[0], required_nonzero)
        if count is not None:
            return count
    if not isinstance(letter, sp.Symbol) or not 1 <= len(relations) <= 24 or len(required_nonzero) > 24:
        return None
    reader = _RationalFunction(letter, functions)
    bindings = {letter: (reader.polynomial(letter), reader.polynomial(1))}
    common = None
    exclude = []
    bounds = []
    try:
        for divisor in required_nonzero:
            top, _ = reader.read(divisor, bindings)
            exclude.append(top)
        for row in relations:
            if row is sp.true:
                continue
            if row is sp.false:
                return 0
            if not isinstance(row, sp.Rel) or row.free_symbols - {letter}:
                return None
            left, left_denominator = reader.read(row.lhs, bindings)
            right, right_denominator = reader.read(row.rhs, bindings)
            denominator = reader.checked(left_denominator * right_denominator)
            gap = reader.checked(left * right_denominator - right * left_denominator)
            if isinstance(row, sp.Eq):
                if not gap.is_zero:
                    common = gap if common is None else common.gcd(gap)
            elif isinstance(row, sp.Ne):
                exclude.append(gap)
            else:
                # Multiplying by the denominator's square preserves order at
                # every defined input. The pole exclusions are kept separately.
                bounds.append(row.func(reader.checked(gap * denominator).as_expr(), 0))
        if common is None:
            return None
        roots = common.sqf_part()
        for unwanted in (*exclude, *reader.excluded):
            roots = roots.exquo(roots.gcd(unwanted))
        if roots.degree() == 0:
            return 0
        region = real_region(bounds, letter) if bounds else sp.S.Reals
        if region is None:
            return None
        count = 0
        for piece in region.args if isinstance(region, sp.Union) else (region,):
            if piece is sp.S.EmptySet:
                continue
            if isinstance(piece, sp.FiniteSet) and all(v.is_Rational for v in piece):
                count += sum(int(roots.eval(v) == 0) for v in piece)
                continue
            if not isinstance(piece, sp.Interval):
                return None
            if any(end.is_finite and not end.is_Rational for end in (piece.start, piece.end)):
                return None
            count += int(roots.count_roots(piece.start, piece.end))
            for opened, end in ((piece.left_open, piece.start), (piece.right_open, piece.end)):
                if opened and end.is_finite and roots.eval(end) == 0:
                    count -= 1
        return count
    except NoOneValueError:
        raise
    except (ArithmeticError, TypeError, ValueError, sp.PolynomialError, sp.polys.polyerrors.CoercionFailed):
        return None
