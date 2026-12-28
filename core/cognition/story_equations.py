"""Prove the requested projection of a system built from prose and notation."""
from __future__ import annotations

from typing import TYPE_CHECKING

import sympy as sp

from core.reasoning.number_witness import admits, affine_point
from core.reasoning.numbers_that_fit import Things, Told

if TYPE_CHECKING:
    from core.cognition.sentences_about_amounts import _Story


def connected_to_amounts(story: _Story, target: sp.Expr) -> bool:
    """A formula is evidence here only through the quantities in this story.

    Walk from the request across the equations. Each marked relation has
    to belong to this component, which must include a named amount.
    """
    reachable = set(target.free_symbols)
    previous = -1
    while previous != len(reachable):
        previous = len(reachable)
        for row in story.rules:
            if row.free_symbols & reachable:
                reachable.update(row.free_symbols)
    return bool(reachable.intersection(story.amounts.values())) and all(
        row.free_symbols <= reachable for row in story.formal_rules
    )


def proved_projection(story: _Story, rules: list[sp.Equality], target: sp.Expr,
                      solution: dict[sp.Symbol, sp.Expr]) -> sp.Rational | None:
    """Separate invariance from existence. A single witness proves only existence.

    linsolve has expressed all solutions over the rationals in free
    coordinates. A constant projection is invariant also on the integer
    subset. Require that subset to be nonempty and replay its witness.
    """
    if story.formal_rules and (story.measures or not connected_to_amounts(story, target)):
        return None
    if not target.free_symbols <= solution.keys():
        return None
    projected = sp.expand(target.xreplace(solution))
    if not isinstance(projected, sp.Rational):
        return None
    for row in rules:
        if sp.expand((row.lhs - row.rhs).xreplace(solution)) != 0:
            return None
    domains = {
        letter: Things(letter, whole=kind.split("|")[0] in story.counted or letter in story.whole_numbers,
                       low=sp.S.Zero)
        for (_, kind), letter in story.amounts.items()
    }
    scope = Told(relations=rules, things=domains)
    if any(value.free_symbols for value in solution.values()):
        witness = affine_point(scope)
    else:
        witness = solution
    if witness is None or not admits(scope, witness) or target.xreplace(witness) != projected:
        return None
    return projected
