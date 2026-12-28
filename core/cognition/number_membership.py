"""Bind mathematical set membership to the same coordinates as a prose declaration."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from core.cognition.words_of_numbers import TESTS, Condition, State, holds_where, with_this
from core.reasoning.numbers_that_fit import Things


def _membership(row: Any) -> bool:
    return isinstance(row, tuple) and len(row) == 3 and row[0] == "in"


def has_membership(rows: Sequence[Any]) -> bool:
    return any(map(_membership, rows))


def _intersect(domain: Things, region: Any) -> Things | None:
    import sympy as sp

    name = domain.letter
    if region == sp.S.Integers:
        return replace(domain, whole=True)
    if region in (sp.S.Reals, sp.S.Rationals):
        test = TESTS["real" if region == sp.S.Reals else "rational"]
        return with_this(domain, holds_where(name, test))
    if isinstance(region, sp.Interval) and not region.free_symbols:
        lower, upper = (sp.Gt if region.left_open else sp.Ge), (sp.Lt if region.right_open else sp.Le)
        return with_this(domain, Condition((lower(name, region.start), upper(name, region.end))))
    if isinstance(region, sp.FiniteSet) and 0 < len(region) <= 4096:
        if not all(isinstance(value, sp.Rational) and max(int(value.p).bit_length(), int(value.q).bit_length()) <= 256
                   for value in region):
            return None
        allowed = tuple(value for value in region if domain.listed is None or value in domain.listed)
        if not allowed:
            return None
        return replace(domain, listed=allowed)
    return None


def bind_memberships(
    rows: Sequence[Any], state: State, condition: Callable[[Any], Condition | None],
) -> State | None:
    """A pending symbol list must end in a domain. Other rows must be predicates."""
    import sympy as sp

    if not has_membership(rows) or len(rows) > 32:
        return None
    members: list[Any] = []
    things = dict(state.things)
    spoken = list(state.spoken)
    for row in rows:
        if isinstance(row, sp.Symbol):
            members.append(row)
        elif _membership(row):
            _, symbol, region = row
            if not isinstance(symbol, sp.Symbol) or symbol in members:
                return None
            members.append(symbol)
            if len(set(members)) != len(members):
                return None
            for member in members:
                if str(member) in state.functions:
                    return None
                old = things.get(member, Things(member, whole=False, named_letter=True))
                domain = _intersect(old, region)
                if domain is None:
                    return None
                things[member] = domain
            head = "integer" if all(things[key].whole for key in members) else "number"
            spoken.append((head, tuple(members)))
            members.clear()
        else:
            predicate = condition(row)
            if members or predicate is None:
                return None
            state = state.holding(predicate)
    if members:
        return None
    return replace(state, things=things, spoken=tuple(spoken))
