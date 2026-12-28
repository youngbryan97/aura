"""Enumerate all points of bounded disjunctions of affine systems."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from core.reasoning.numbers_that_fit import NoOneValueError, Told, _bounded_substitution, _holds


def _branches(relations: Sequence[Any]) -> list[tuple[Any, ...]]:
    """Distribute conjunction over disjunction under a work and branch bound."""
    import sympy as sp

    remaining = 256

    def joined(left: list[tuple[Any, ...]], right: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
        if len(left) * len(right) > 32:
            raise NoOneValueError("too many combinations of alternatives")
        return [a + b for a in left for b in right]

    def collect(node: Any, negate: bool = False) -> list[tuple[Any, ...]]:
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise NoOneValueError("too many conditions in alternatives")
        if node in (sp.true, sp.false):
            return [()] if bool(node) != negate else []
        if isinstance(node, sp.Not):
            return collect(node.args[0], not negate)
        if isinstance(node, (sp.And, sp.Or)):
            conjunction = isinstance(node, sp.And) != negate
            combined: list[tuple[Any, ...]] = [()] if conjunction else []
            for child in node.args:
                branches = collect(child, negate)
                combined = joined(combined, branches) if conjunction else combined + branches
                if len(combined) > 32:
                    raise NoOneValueError("too many alternatives")
            return combined
        if not isinstance(node, sp.Rel):
            raise NoOneValueError("not a comparison in an alternative")
        return [(sp.Not(node) if negate else node,)]

    result: list[tuple[Any, ...]] = [()]
    for relation in relations:
        result = joined(result, collect(relation))
    return result


def affine_alternatives(told: Told, letters: Sequence[Any]) -> list[dict[Any, Any]]:
    """Each feasible branch must have a unique point, which must pass all premises."""
    import sympy as sp
    from sympy.solvers.solveset import NonlinearError

    coordinates = set(letters) | set(told.things)
    coordinates.update(*(row.free_symbols for row in told.relations), *(keys for keys, _ in told.tests))
    if not 1 <= len(coordinates) <= 8 or len(told.relations) > 24:
        raise NoOneValueError("too many coordinates or comparisons in alternatives")
    axes = tuple(sorted(coordinates, key=sp.default_sort_key))
    from core.reasoning.number_witness import admits

    found = {}
    for branch in _branches(told.relations):
        equations = [row.lhs - row.rhs for row in branch if isinstance(row, sp.Eq)]
        if not equations or sum(map(_bounded_substitution, branch)) > 256:
            raise NoOneValueError("an affine branch remains open")
        try:
            matrix, targets = sp.linear_eq_to_matrix(equations, axes)
        except NonlinearError as exc:
            raise NoOneValueError("an alternative has nonlinear equations") from exc
        if any(not isinstance(value, sp.Rational) or max(int(value.p).bit_length(), int(value.q).bit_length()) > 256
               for value in (*matrix, *targets)):
            raise NoOneValueError("an alternative exceeds rational elimination bounds")
        points = sp.linsolve((matrix, targets), axes)
        if points is sp.S.EmptySet:
            continue
        values, = points
        if not all(isinstance(value, sp.Rational) for value in values):
            raise NoOneValueError("an affine alternative is not fixed by its equations")
        point = dict(zip(axes, values, strict=True))
        truth = _holds(told, point)
        if truth is None:
            raise NoOneValueError("could not check an affine point")
        if truth and admits(told, point):
            found[values] = point
    return list(found.values())
