"""Count real inputs shared by polynomial equations, without solving for radicals."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from core.reasoning.numbers_that_fit import NoOneValueError
from core.reasoning.real_condition import real_region


class _Polynomial:
    """Interpret a scoped expression directly in QQ[x], bounding each intermediate result."""

    def __init__(self, letter: Any, functions: Mapping[str, Any]) -> None:
        self.letter = letter
        self.functions = functions
        self.remaining = 512

    @staticmethod
    def checked(p: Any) -> Any:
        if p.degree() > 64 or any(max(int(c.p).bit_length(), int(c.q).bit_length()) > 512 for c in p.all_coeffs()):
            raise NoOneValueError("polynomial exceeds the exact counting budget")
        return p

    def read(self, term: Any, bindings: Mapping[Any, Any], stack: tuple[str, ...] = ()) -> Any:
        import sympy as sp

        self.remaining -= 1
        if self.remaining < 0 or len(stack) > 12:
            raise NoOneValueError("too many terms in a composed polynomial")
        if term in bindings:
            return bindings[term]
        if isinstance(term, sp.Rational):
            return self.checked(sp.Poly(term, self.letter, domain=sp.QQ))
        if isinstance(term, sp.core.function.AppliedUndef):
            name = term.func.__name__
            if name not in self.functions or name in stack:
                raise ValueError("missing definition or recursive call")
            formals, body = self.functions[name]
            if len(set(formals)) != len(formals) or not all(isinstance(f, sp.Symbol) for f in formals):
                raise ValueError("not a function signature")
            args = (self.read(v, bindings, stack) for v in term.args)
            return self.read(body, dict(zip(formals, args, strict=True)), (*stack, name))
        if isinstance(term, sp.Pow) and term.exp.is_Integer and 0 <= term.exp <= 64:
            base = self.read(term.base, bindings, stack)
            if base.degree() * int(term.exp) > 64:
                raise NoOneValueError("composed degree outside proof budget")
            return self.checked(base ** int(term.exp))
        if not isinstance(term, (sp.Add, sp.Mul)):
            raise ValueError("outside the polynomial algebra")
        total = self.read(term.args[0], bindings, stack)
        for arg in term.args[1:]:
            part = self.read(arg, bindings, stack)
            total = self.checked(total + part if term.is_Add else total * part)
        return total


def real_input_count(letter: Any, relations: Sequence[Any], functions: Mapping[str, Any]) -> int | None:
    """Intersect zeros by gcd and remove excluded factors before counting distinct real roots.

    An interval count includes the endpoints. Subtract an endpoint only when it
    is open and is itself a root. None leaves unsupported or infinite sets open.
    """
    import sympy as sp

    if not isinstance(letter, sp.Symbol) or not 1 <= len(relations) <= 24:
        return None
    reader = _Polynomial(letter, functions)
    bindings = {letter: sp.Poly(letter, letter, domain=sp.QQ)}
    common = None
    exclude = []
    bounds = []
    try:
        for row in relations:
            if row is sp.true:
                continue
            if row is sp.false:
                return 0
            if not isinstance(row, sp.Rel) or row.free_symbols - {letter}:
                return None
            gap = reader.checked(reader.read(row.lhs, bindings) - reader.read(row.rhs, bindings))
            if isinstance(row, sp.Eq):
                if not gap.is_zero:
                    common = gap if common is None else common.gcd(gap)
            elif isinstance(row, sp.Ne):
                exclude.append(gap)
            else:
                bounds.append(row.func(gap.as_expr(), 0))
        if common is None:
            return None
        roots = common.sqf_part()
        for unwanted in exclude:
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
