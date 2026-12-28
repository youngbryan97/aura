"""Ground names of sides in the cyclic boundary of an explicitly labelled polygon."""
from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from typing import Any

from core.cognition.words_of_numbers import PLACE, LeftError, State
from core.reasoning.figures_measured import CORNERS, Figure


def boundary_key(letters: str) -> str:
    """Only rotation and reversal preserve the same labelled polygon boundary."""
    return min(ring[i:] + ring[:i] for ring in (letters, letters[::-1]) for i in range(len(ring)))


def labelled(figure: Figure, vertices: str) -> Figure:
    import sympy as sp

    kind = figure.kind.removeprefix("regular ")
    corners = CORNERS.get(kind)
    if kind in ("equilateral triangle", "right triangle"):
        corners = 3
    elif kind in ("square", "rectangle", "parallelogram", "rhombus", "trapezoid"):
        corners = 4
    if corners is None:
        return replace(figure, called=vertices)
    if corners != len(vertices) or len(set(vertices)) != len(vertices):
        raise LeftError("a labelled polygon needs one name for each distinct vertex")
    sides = figure.named("side")
    ring = boundary_key(vertices)
    if len(sides) not in (1, len(ring)):
        return replace(figure, called=ring)
    edge_names = tuple("".join(sorted((a, b))) for a, b in pairwise(ring + ring[0]))
    segments = tuple((name, sp.Symbol(f"{PLACE}edge{name}", positive=True)) for name in edge_names)
    relations = tuple(sp.Eq(segment, side, evaluate=False) for (_, segment), side in
                      zip(segments, sides * len(segments) if len(sides) == 1 else sides, strict=True))
    return replace(figure, called=ring, boundary=segments, relations=(*figure.relations, *relations))


def bound_segments(statement: Any, state: State) -> Any:
    """Transport an explicit side label into the same expressions as its polygon."""
    import sympy as sp

    if isinstance(statement, tuple):
        return tuple(bound_segments(item, state) for item in statement)
    if not isinstance(statement, sp.Basic):
        return statement
    names = {symbol.name: symbol for symbol in statement.free_symbols
             if len(symbol.name) == 2 and symbol.name.isascii() and symbol.name.isupper() and symbol.is_positive}
    if not names:
        return statement
    context = {name: segment for figure in state.figures for name, segment in figure.boundary}
    ambiguous = {name for figure in state.figures if figure.unordered_sides for name, _ in figure.boundary}
    changed = {}
    for name, source in names.items():
        name = "".join(sorted(name))
        if name in ambiguous:
            raise LeftError("unnamed side measurements do not identify a labelled edge")
        if name in context:
            changed[source] = context[name]
    return statement.xreplace(changed)


def retain_anonymous_sides(figure: Figure, values: list[Any], selected: tuple[Any, ...], state: State) -> State | None:
    """Unordered measurements can support symmetric answers about the figure.

    Bindings to individual labels need equal side lengths or observations
    that name the sides. Treat a statement about one unnamed side as
    unordered as well.
    """
    if not figure.boundary or len(figure.named("side")) == 1:
        return state
    if len(selected) == len(figure.boundary) and len(set(values)) == 1:
        return state
    labels = {symbol for _, symbol in figure.boundary}
    definitions = {row for other in state.figures for row in other.relations}
    if any(row.free_symbols & labels for row in state.relations if row not in definitions):
        return None
    shapes = tuple(replace(held, unordered_sides=True) if held.boundary == figure.boundary else held
                   for held in state.figures)
    return replace(state, figures=shapes)
