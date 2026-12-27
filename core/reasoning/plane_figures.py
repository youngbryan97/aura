"""What plane figure a drawing of lines and arcs is, by its corners, its sides, its angles and its centres.

The pieces are joined where they meet, in whatever order they were drawn. A corner that goes straight on is no corner. Two sides are equal, or
an angle is right, when the numbers allow it within what they were rounded to, and nothing is said of a figure so small that this
rounding could turn it by more than a degree or two.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from core.language.drawings_in_text import Arc, Drawing, Line, Point

__all__ = ["Figure", "NARROWER", "figure_drawn", "figure_of_corners"]

#: Each kind of figure and the kinds it is one of, the nearest first, as geometry defines them.
NARROWER: dict[str, tuple[str, ...]] = {
    "square": ("rectangle", "rhombus"), "rectangle": ("parallelogram",), "rhombus": ("parallelogram", "kite"), "parallelogram": ("trapezoid",),
    "trapezoid": ("quadrilateral",), "kite": ("quadrilateral",), "circle": ("ellipse",), "equilateral triangle": ("isosceles triangle",),
    "isosceles triangle": ("triangle",), "right triangle": ("triangle",), "scalene triangle": ("triangle",), "semicircle": ("sector", "segment"),
}
_STEEPEST = math.sin(math.radians(2.0))


@dataclass(frozen=True, slots=True)
class Figure:
    """Every name that is true of the figure, how many corners it has, and what makes it that. ``corners`` is 0 for what is round."""

    names: frozenset[str]
    corners: int
    why: str

    def nearest(self, among: frozenset[str] | None = None) -> str | None:
        """The one name no other true name is narrower than, of those ``among`` where they are given."""
        held = self.names if among is None else self.names & among
        wider = {above for name in held for above in _all_above(name)}
        left = held - wider
        return next(iter(left)) if len(left) == 1 else None


def _all_above(name: str) -> set[str]:
    return {far for above in NARROWER.get(name, ()) for far in (above, *_all_above(above))}


def figure_drawn(drawing: Drawing) -> Figure | None:
    """The figure ``drawing`` is, or None where it is not one closed figure or one line, or its numbers are too rough to tell."""
    pieces = _in_turn(_corners_in_order(drawing) if drawing.corners_only else drawing.pieces)
    if pieces is None:
        return None
    lines = [one for one in pieces if isinstance(one, Line)]
    arcs = [one for one in pieces if isinstance(one, Arc)]
    closed = pieces[0].start == pieces[-1].end
    if arcs:
        return _round_figure(pieces, lines, arcs, closed, drawing.off)
    corners = _true_corners([one.start for one in lines] + ([] if closed else [lines[-1].end]), closed)
    if not closed:
        return Figure(frozenset({"line"}), 0, "It is one straight line.") if len(corners) == 2 else None
    return figure_of_corners(corners, drawing.off) if len(corners) > 2 else None


# ── joining the pieces ─────────────────────────────────────────────────


def _in_turn(pieces: Sequence[Line | Arc]) -> list[Line | Arc] | None:
    """The pieces end to end; None where they do not make one line that never branches."""
    met: dict[Point, list[int]] = defaultdict(list)
    for at, one in enumerate(pieces):
        met[one.start].append(at)
        met[one.end].append(at)
    ends = [point for point, held in met.items() if len(held) == 1]
    if not pieces or any(len(held) > 2 for held in met.values()) or len(ends) not in (0, 2):
        return None
    here = pieces[0].start if not ends or pieces[0].start in ends else ends[0]
    left, turn = set(range(len(pieces))), []
    while left:
        at = next((one for one in met[here] if one in left), None)
        if at is None:
            return None
        left.discard(at)
        turn.append(pieces[at] if pieces[at].start == here else _turned_round(pieces[at]))
        here = turn[-1].end
    return turn


def _turned_round(one: Line | Arc) -> Line | Arc:
    return Line(one.end, one.start) if isinstance(one, Line) else Arc(one.end, one.start, one.radii, one.turned, one.longer, not one.clockwise)


def _corners_in_order(drawing: Drawing) -> tuple[Line | Arc, ...]:
    """Corners given with nothing said of their order go round their middle, where that leaves none of them inside the others."""
    corners = list(dict.fromkeys(one.start for one in drawing.pieces))
    middle = (sum(x for x, _ in corners) / len(corners), sum(y for _, y in corners) / len(corners))
    round_it = sorted(corners, key=lambda one: math.atan2(one[1] - middle[1], one[0] - middle[0]))
    turns = [_cross(_way(round_it[at - 2], round_it[at - 1]), _way(round_it[at - 1], round_it[at])) for at in range(len(round_it))]
    if not (all(one >= 0 for one in turns) or all(one <= 0 for one in turns)):
        return drawing.pieces
    return tuple(Line(round_it[at - 1], round_it[at]) for at in range(len(round_it)))


def _true_corners(points: list[Point], closed: bool) -> list[Point]:
    kept = list(points)
    at = 0
    while len(kept) > 2 and at < len(kept):
        if (closed or 0 < at < len(kept) - 1) and _cross(_way(kept[at - 1], kept[at]), _way(kept[at], kept[(at + 1) % len(kept)])) == 0:
            del kept[at]
            at = max(at - 1, 0)
        else:
            at += 1
    return kept


# ── figures with corners ───────────────────────────────────────────────


def figure_of_corners(corners: list[Point], off: float) -> Figure | None:
    count = len(corners)
    sides = [_way(corners[at], corners[(at + 1) % count]) for at in range(count)]
    if count > 4:
        return Figure(frozenset(), count, f"It has {count} corners joined by straight lines.")
    if any(math.hypot(*one) * _STEEPEST < 4 * off for one in sides):
        return Figure(frozenset({"triangle" if count == 3 else "quadrilateral"}), count, f"It has {count} corners joined by straight lines.")
    lengths = [math.hypot(*one) for one in sides]
    right = [abs(_dot(sides[at], sides[(at + 1) % count])) <= _slack(sides[at], sides[(at + 1) % count], off) for at in range(count)]
    alike = [[abs(one - other) <= 4 * math.sqrt(2) * off + 1e-9 * one for other in lengths] for one in lengths]
    return _triangle(right, alike) if count == 3 else _four_sided(sides, right, alike, off)


def _triangle(right: list[bool], alike: list[list[bool]]) -> Figure:
    pairs = sum((alike[0][1], alike[1][2], alike[0][2]))
    kind = "equilateral triangle" if pairs == 3 else "isosceles triangle" if pairs else "scalene triangle"
    names = {"triangle", kind, *_all_above(kind), *(["right triangle"] if any(right) else [])}
    return Figure(frozenset(names), 3, "It has 3 corners joined by straight lines.")


def _four_sided(sides: list[Point], right: list[bool], alike: list[list[bool]], off: float) -> Figure:
    level = [abs(_cross(sides[at], sides[at + 2])) <= _slack(sides[at], sides[at + 2], off) for at in (0, 1)]
    names, why = {"quadrilateral"}, "no two of its sides level with each other"
    for name, holds, because in (
        ("trapezoid", any(level), "two of its sides level with each other"),
        ("parallelogram", all(level), "its opposite sides level with each other"),
        ("kite", alike[0][1] and alike[2][3] or alike[1][2] and alike[3][0], "two pairs of equal sides that meet"),
        ("rectangle", all(right), "four right angles"),
        ("rhombus", all(alike[0]), "four equal sides"),
        ("square", all(right) and all(alike[0]), "four right angles and four equal sides"),
    ):
        if holds:
            names |= {name, *_all_above(name)}
            why = because
    return Figure(frozenset(names), 4, f"It has 4 corners, with {why}.")


# ── round figures ──────────────────────────────────────────────────────


def _round_figure(pieces: list[Line | Arc], lines: list[Line], arcs: list[Arc], closed: bool, off: float) -> Figure | None:
    middles = [_middle(one, off) for one in arcs]
    if any(one is None for one in middles):
        return None
    first, near = middles[0], 8 * off + 1e-6 * max(arcs[0].radii)
    one_round = all(math.dist(one, first) <= near and _same(arc.radii, arcs[0].radii, off) for one, arc in zip(middles, arcs, strict=True))
    if not one_round:
        return None
    circular = abs(arcs[0].radii[0] - arcs[0].radii[1]) <= 2 * off
    swept = sum(_swept(one, middle) for one, middle in zip(arcs, middles, strict=True))
    if not lines and closed and abs(abs(swept) - 360) < 1:
        return Figure(frozenset({"circle", "ellipse"} if circular else {"ellipse"}), 0,
                      "Its arcs go all the way round one middle at one distance from it." if circular else "Its arcs go all the way round one middle, wider one way than the other.")
    if not lines and not closed:
        return Figure(frozenset({"arc"}), 0, "It is one curved line that does not close.")
    if not closed or not circular:
        return None
    if not _together(pieces):
        return None
    straight = [one for one in pieces if isinstance(one, Line)]
    corners = _true_corners([straight[0].start, *(one.end for one in straight)], False)
    if len(corners) == 3 and _is_the_middle_of(corners[1], arcs[0], first, off):
        return Figure(frozenset({"sector"}), 3, "It has two straight sides from the middle of a circle and the part of the circle between them.")
    if len(corners) == 2:
        half = abs(abs(swept) - 180) < 1
        return Figure(frozenset({"semicircle", "sector", "segment"} if half else {"segment"}), 2, "It is a part of a circle cut off by one straight line.")
    return None


def _is_the_middle_of(corner: Point, arc: Arc, middle: Point, off: float) -> bool:
    """Whether two straight sides meet in the middle of the arc they close. Near half a circle a hair's breadth in the numbers moves the worked-out
    middle a long way along the line across, so there the distance to both ends is what tells."""
    wide = max(arc.radii)
    from_ends = all(abs(math.dist(corner, end) - wide) <= 6 * off + 1e-6 * wide for end in (arc.start, arc.end))
    return from_ends and math.dist(corner, middle) <= 8 * off + 1e-6 * wide + math.sqrt(16 * wide * off)


def _together(pieces: list[Line | Arc]) -> bool:
    """Whether the straight pieces follow one another, so that the round ones do too; the list is turned until they stand first."""
    kinds = [isinstance(one, Line) for one in pieces]
    starts = [at for at, one in enumerate(kinds) if one and not kinds[at - 1]]
    if len(starts) != 1:
        return False
    pieces[:] = pieces[starts[0]:] + pieces[:starts[0]]
    return True


def _middle(arc: Arc, off: float) -> Point | None:
    """The centre of the ellipse an arc is part of, as the standard for vector drawings works it out."""
    wide, high = arc.radii
    if not wide or not high or arc.start == arc.end:
        return None
    turn = math.radians(arc.turned)
    half = ((arc.start[0] - arc.end[0]) / 2, (arc.start[1] - arc.end[1]) / 2)
    x, y = math.cos(turn) * half[0] + math.sin(turn) * half[1], math.cos(turn) * half[1] - math.sin(turn) * half[0]
    short = (x / wide) ** 2 + (y / high) ** 2
    if math.sqrt(short) > 1 + 4 * off / min(wide, high) + 1e-6:
        return None
    # Where the chord is the whole width, what the numbers were rounded by would otherwise throw the centre a long way off.
    across = 0.0 if abs(1 - math.sqrt(short)) <= 4 * off / min(wide, high) + 1e-9 else math.sqrt(max(0.0, 1 / short - 1)) * (-1 if arc.longer == arc.clockwise else 1)
    to_x, to_y = across * wide * y / high, -across * high * x / wide
    return (math.cos(turn) * to_x - math.sin(turn) * to_y + (arc.start[0] + arc.end[0]) / 2,
            math.sin(turn) * to_x + math.cos(turn) * to_y + (arc.start[1] + arc.end[1]) / 2)


def _swept(arc: Arc, middle: Point) -> float:
    """How far round an arc goes, in degrees, clockwise on the page above nothing."""
    turn = math.radians(arc.turned)

    def at(point: Point) -> float:
        x, y = point[0] - middle[0], point[1] - middle[1]
        return math.degrees(math.atan2((math.cos(turn) * y - math.sin(turn) * x) / arc.radii[1], (math.cos(turn) * x + math.sin(turn) * y) / arc.radii[0]))

    round_it = (at(arc.end) - at(arc.start)) % 360
    return round_it if arc.clockwise else round_it - 360


# ── sums ───────────────────────────────────────────────────────────────


def _way(one: Point, other: Point) -> Point:
    # Written numbers are exact to their last place, so what is left of a sum past the ninth place is the machine's.
    return round(other[0] - one[0], 9), round(other[1] - one[1], 9)


def _cross(one: Point, other: Point) -> float:
    return round(one[0] * other[1] - one[1] * other[0], 9)


def _dot(one: Point, other: Point) -> float:
    return one[0] * other[0] + one[1] * other[1]


def _slack(one: Point, other: Point, off: float) -> float:
    """How far the product of two sides can be from what it is, when each number is off by as much as it can be."""
    return 2 * off * (abs(one[0]) + abs(one[1]) + abs(other[0]) + abs(other[1])) + 8 * off * off + 1e-9 * math.hypot(*one) * math.hypot(*other)


def _same(one: tuple[float, float], other: tuple[float, float], off: float) -> bool:
    return all(abs(a - b) <= 2 * off for a, b in zip(one, other, strict=True))
