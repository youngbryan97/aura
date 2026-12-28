"""Ground names of sides in the cyclic boundary of an explicitly labelled polygon."""
from __future__ import annotations

import contextlib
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
    if kind == "right triangle":
        # Which side is the longest is known once the right angle is, so its sides have their letters and no more.
        return replace(figure, called=ring, boundary=tuple((name, sp.Symbol(f"{PLACE}edge{name}", positive=True)) for name in ("".join(sorted((a, b))) for a, b in pairwise(ring + ring[0]))))
    if len(sides) not in (1, len(ring)):
        return replace(figure, called=ring)
    edge_names = tuple("".join(sorted((a, b))) for a, b in pairwise(ring + ring[0]))
    segments = tuple((name, sp.Symbol(f"{PLACE}edge{name}", positive=True)) for name in edge_names)
    relations = tuple(sp.Eq(segment, side, evaluate=False) for (_, segment), side in
                      zip(segments, sides * len(segments) if len(sides) == 1 else sides, strict=True))
    return replace(figure, called=ring, boundary=segments, relations=(*figure.relations, *relations))


def angle_at(vertex: str) -> Any:
    """The angle a labelled triangle has at one of its corners."""
    import sympy as sp

    return sp.Symbol(f"{PLACE}corner{vertex}", positive=True)


def _bound_angles(statement: Any, state: State) -> Any:
    """"The angle P" and "sin P", where a triangle PQR is spoken of: the angle it has there."""
    import sympy as sp

    from core.reasoning.tex_and_its_words import Named

    corners: dict[str, str] = {}
    for figure in state.figures:
        if len(figure.called) == 3 and figure.boundary:
            for corner in figure.called:
                corners[corner] = "" if corner in corners else figure.called
    if not corners:
        return statement
    if isinstance(statement, Named) and statement.kind == "angle":
        corner = statement.letters if len(statement.letters) == 1 else statement.letters[1:2]
        whole = corners.get(corner, "")
        return angle_at(corner) if whole and (len(statement.letters) == 1 or set(statement.letters) == set(whole)) else statement
    if isinstance(statement, tuple) and statement[:1] == ("is",) and len(statement) == 3:
        one, other = (_bound_angles(each, state) for each in statement[1:])
        return statement if isinstance(one, Named) or isinstance(other, Named) else sp.Eq(one, other, evaluate=False)
    if isinstance(statement, sp.Basic):
        changed = {}
        for applied in statement.atoms(sp.Function):
            if isinstance(applied, sp.functions.elementary.trigonometric.TrigonometricFunction):
                changed |= {one: angle_at(one.name) for one in applied.args[0].free_symbols if corners.get(one.name)}
        return statement.xreplace(changed) if changed else statement
    return statement


def bound_segments(statement: Any, state: State) -> Any:
    """Transport an explicit side label into the same expressions as its polygon."""
    import sympy as sp

    statement = _bound_angles(statement, state)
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


def named_corner(tex: str, state: State) -> list[Any]:
    """"\\angle R" by itself, where a triangle with that corner is spoken of."""
    from core.reasoning.mathematics_in_tex import read_tex
    from core.reasoning.tex_and_its_words import Named, NotReadError

    if not tex.strip().startswith("\\angle"):
        return []
    try:
        found = read_tex(tex.strip(" .,?")).statements
    except NotReadError:
        return []
    came = [_bound_angles(one, state) for one in found]
    return came if len(came) == 1 and not isinstance(came[0], (Named, tuple)) else []


def solved_triangles(state: State) -> tuple[Any, ...]:
    """What follows of every labelled triangle's sides and angles from those a text gives, as equations."""
    import sympy as sp

    from core.reasoning.numbers_that_fit import NoOneValueError
    from core.reasoning.triangle_by_its_parts import the_whole_triangle

    rows: list[Any] = []
    for figure in state.figures:
        if len(figure.called) != 3 or not figure.boundary:
            continue
        across = {name: next(at for at in range(3) if figure.called[at] not in name) for name, _ in figure.boundary}
        edges = {segment: str(across[name]) for name, segment in figure.boundary}
        # A corner two triangles share has an angle in each, and one letter does not say which is meant.
        corners = {angle_at(corner): str(at) for at, corner in enumerate(figure.called)
                   if sum(corner in other.called for other in state.figures if other.boundary) == 1}
        sides, angles, alike = {}, {}, set()
        for row in state.relations:
            if isinstance(row, sp.Eq) and any({row.lhs, row.rhs} <= set(held) for held in (edges, corners)) and row.lhs != row.rhs:
                alike.add(tuple(sorted({**edges, **corners}[one] for one in (row.lhs, row.rhs))))
            if not isinstance(row, sp.Eq) or len(row.free_symbols) != 1 or not (letter := next(iter(row.free_symbols))) in {**edges, **corners}:
                continue
            gap = row.lhs - row.rhs
            if gap.is_polynomial(letter) and sp.degree(gap, letter) == 1:
                (sides if letter in edges else angles)[edges.get(letter) or corners[letter]] = sp.solve(gap, letter)[0]
            elif letter in corners and row.lhs == sp.cos(letter) and row.rhs.is_number and abs(float(row.rhs)) < 1:
                angles[corners[letter]] = sp.acos(row.rhs)
            elif letter in corners and row.lhs == sp.tan(letter) and row.rhs.is_number and row.rhs != 0:
                angles[corners[letter]] = sp.atan(row.rhs) if row.rhs > 0 else sp.pi + sp.atan(row.rhs)
        if figure.kind == "right triangle" and sp.pi / 2 not in angles.values():
            # Where the right angle is was not said. It is at the one corner, if there is one, where it agrees with the rest.
            fits = []
            for at in "012":
                with contextlib.suppress(NoOneValueError):
                    if at not in angles:
                        fits.append(the_whole_triangle(sides, {**angles, at: sp.pi / 2}, alike))
            if len(fits) != 1:
                continue
            a, t = fits[0]
        else:
            a, t = the_whole_triangle(sides, angles, alike)
        rows += [sp.Eq(segment, a[at], evaluate=False) for segment, at in edges.items() if at in a]
        rows += [sp.Eq(corner, t[at], evaluate=False) for corner, at in corners.items() if at in t]
        right = next((at for at, size in t.items() if size == sp.pi / 2), None)
        if right is not None and (longest := figure.named("hypotenuse")) and right in a:
            rows.append(sp.Eq(longest[0], a[right], evaluate=False))
            if len(a) == 3:
                rows += [sp.Eq(leg, a[at], evaluate=False) for leg, at in zip(figure.named("leg"), sorted(set(a) - {right}), strict=True)]
    return tuple(rows)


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
