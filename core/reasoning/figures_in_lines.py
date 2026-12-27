"""Every figure with corners that can be seen in a drawing of straight lines, however many strokes each side was drawn with.

Strokes that run on in one direction make one line. Where two lines meet there can be a corner, and a figure is a way round from corner to
corner along drawn lines that comes back to its start without crossing itself. The same line can be a side of several figures, and a figure
may have others inside it.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import combinations

from core.language.drawings_in_text import Point

__all__ = ["Outline", "outlines_in"]

Stroke = tuple[Point, Point]


@dataclass(frozen=True, slots=True)
class Outline:
    """One way round, by its corners, whether a straight line is drawn across it from one corner to another, and whether it is ``made_up`` of
    smaller figures that share its sides."""

    corners: tuple[Point, ...]
    crossed: bool
    made_up: bool = False

    @property
    def turns(self) -> tuple[bool, ...]:
        """For each corner, whether the way round turns to the left there."""
        count = len(self.corners)
        return tuple(_cross(self.corners[at - 1], self.corners[at], self.corners[(at + 1) % count]) > 0 for at in range(count))

    @property
    def convex(self) -> bool:
        return len(set(self.turns)) == 1

    def regular(self, off: float) -> bool:
        """All sides alike and all corners as far from the middle."""
        count = len(self.corners)
        middle = (sum(one[0] for one in self.corners) / count, sum(one[1] for one in self.corners) / count)
        sides = [math.dist(self.corners[at - 1], self.corners[at]) for at in range(count)]
        reach = [math.dist(middle, one) for one in self.corners]
        return self.convex and max(sides) - min(sides) <= 4 * off and max(reach) - min(reach) <= 4 * off


def _cross(one: Point, corner: Point, other: Point) -> float:
    return (corner[0] - one[0]) * (other[1] - corner[1]) - (corner[1] - one[1]) * (other[0] - corner[0])


@dataclass(slots=True)
class _Line:
    """A straight line and the parts of it that are drawn, as distances from where its longest stroke starts."""

    start: Point
    end: Point
    drawn: list[tuple[float, float]] = field(default_factory=list)

    @property
    def long(self) -> float:
        return math.dist(self.start, self.end)

    def along(self, point: Point) -> float:
        way = (self.end[0] - self.start[0], self.end[1] - self.start[1])
        return ((point[0] - self.start[0]) * way[0] + (point[1] - self.start[1]) * way[1]) / self.long

    def away(self, point: Point) -> float:
        return abs(_cross(self.start, self.end, point)) / self.long

    def slack(self, point: Point, off: float) -> float:
        """How far off it a point of the line may be written: what the ends were rounded by grows with the way from them."""
        return 4 * off * (1 + 2 * abs(self.along(point) - self.long / 2) / self.long)

    def holds(self, point: Point, off: float) -> bool:
        return self.away(point) <= self.slack(point, off)

    def part(self, point: Point, off: float) -> int | None:
        at = self.along(point)
        return next((which for which, (low, high) in enumerate(self.drawn) if low - 8 * off <= at <= high + 8 * off), None)


def _lines(strokes: Sequence[Stroke], off: float) -> list[_Line]:
    """The strokes joined into the lines they are parts of, the longest taken first since it tells its direction best."""
    lines: list[_Line] = []
    parts: list[list[Stroke]] = []
    for start, end in sorted((one for one in strokes if math.dist(*one) > 4 * off), key=lambda one: -math.dist(*one)):
        for line, held in zip(lines, parts, strict=True):
            if line.holds(start, off) and line.holds(end, off):
                held.append((start, end))
                ends = max(combinations([line.start, line.end, start, end], 2), key=lambda pair: math.dist(*pair))
                line.start, line.end = ends
                break
        else:
            lines.append(_Line(start, end))
            parts.append([(start, end)])
    for line, held in zip(lines, parts, strict=True):
        runs: list[tuple[float, float]] = []
        for low, high in sorted(tuple(sorted((line.along(start), line.along(end)))) for start, end in held):
            if runs and low <= runs[-1][1] + 8 * off:
                runs[-1] = (runs[-1][0], max(runs[-1][1], high))
            else:
                runs.append((low, high))
        line.drawn = runs
    return lines


def _meeting(one: _Line, other: _Line, off: float) -> Point | None:
    way, over = (one.end[0] - one.start[0], one.end[1] - one.start[1]), (other.end[0] - other.start[0], other.end[1] - other.start[1])
    turn = way[0] * over[1] - way[1] * over[0]
    if abs(turn) <= 1e-9 + 8 * off * (one.long + other.long):
        return None
    far = ((other.start[0] - one.start[0]) * over[1] - (other.start[1] - one.start[1]) * over[0]) / turn
    point = (one.start[0] + far * way[0], one.start[1] + far * way[1])
    return point if one.part(point, off) is not None and other.part(point, off) is not None else None


class _Drawn:
    """The places where lines meet and which of them are joined by a drawn line."""

    def __init__(self, strokes: Sequence[Stroke], off: float) -> None:
        self.off = off
        self.lines = _lines(strokes, off)
        self.places: list[Point] = []
        on: list[set[int]] = []
        for (which, one), (another, other) in combinations(enumerate(self.lines), 2):
            if (point := _meeting(one, other, off)) is None:
                continue
            place = next((at for at, held in enumerate(self.places) if math.dist(held, point) <= 16 * off), None)
            if place is None:
                place = len(self.places)
                self.places.append(point)
                on.append(set())
            on[place] |= {which, another}
        self.joined: list[dict[int, int]] = [{} for _ in self.places]
        for one, other in combinations(range(len(self.places)), 2):
            for which in on[one] & on[other]:
                if self.lines[which].part(self.places[one], off) == self.lines[which].part(self.places[other], off):
                    self.joined[one][other] = self.joined[other][one] = which

    def rounds(self, most: int) -> Iterator[tuple[int, ...]]:
        """Each way round with a corner at every place in it, once: from its lowest place, towards the lower of the two beside that."""
        def on_from(way: list[int], first_line: int, last_line: int) -> Iterator[tuple[int, ...]]:
            for place, line in self.joined[way[-1]].items():
                if line == last_line or place < way[0]:
                    continue
                if place == way[0]:
                    if len(way) > 2 and line != first_line and way[1] < way[-1]:
                        yield tuple(way)
                elif place not in way and len(way) < most:
                    yield from on_from([*way, place], first_line, line)
        for start in range(len(self.places)):
            for place, line in self.joined[start].items():
                if place > start:
                    yield from on_from([start, place], line, line)

    def simple(self, way: Sequence[int]) -> bool:
        """Whether no side of the way round touches one that is not beside it."""
        points = [self.places[at] for at in way]
        count = len(points)
        for one in range(count):
            for other in range(one + 1, count):
                beside = other == one + 1 or (one == 0 and other == count - 1)
                if beside:
                    continue
                if _touch(points[one], points[(one + 1) % count], points[other], points[(other + 1) % count], self.off):
                    return False
        return True

    def crossed(self, way: Sequence[int]) -> bool:
        """Whether a line is drawn inside it from one corner to another that is not beside it. One that closes a notch lies outside."""
        count, points = len(way), [self.places[at] for at in way]
        return any(way[other] in self.joined[way[one]] and _inside(points, _halfway(points[one], points[other]))
                   for one in range(count) for other in range(one + 2, count) if not (one == 0 and other == count - 1))


def _halfway(one: Point, other: Point) -> Point:
    return (one[0] + other[0]) / 2, (one[1] + other[1]) / 2


def _inside(corners: Sequence[Point], point: Point) -> bool:
    within = False
    for at, one in enumerate(corners):
        before = corners[at - 1]
        if (one[1] > point[1]) != (before[1] > point[1]) and point[0] < (before[0] - one[0]) * (point[1] - one[1]) / (before[1] - one[1]) + one[0]:
            within = not within
    return within


def _on_the_edge(corners: Sequence[Point], point: Point, off: float) -> bool:
    return any(math.dist(corners[at - 1], point) + math.dist(point, one) <= math.dist(corners[at - 1], one) + 16 * off for at, one in enumerate(corners))


def _is_part_of(small: Sequence[Point], large: Sequence[Point], off: float) -> bool:
    """Whether one lies in the other and has a side along its edge."""
    sides = [_halfway(small[at - 1], one) for at, one in enumerate(small)]
    on = [_on_the_edge(large, one, off) for one in (*small, *sides)]
    return any(on[len(small):]) and not all(on) and all(edge or _inside(large, one) for one, edge in zip((*small, *sides), on, strict=True))


def _touch(one: Point, two: Point, three: Point, four: Point, off: float) -> bool:
    def side(start: Point, end: Point, point: Point) -> int:
        away = _cross(start, end, point) / math.dist(start, end)
        return 0 if abs(away) <= 16 * off else 1 if away > 0 else -1

    def between(start: Point, end: Point, point: Point) -> bool:
        return min(start[0], end[0]) - 16 * off <= point[0] <= max(start[0], end[0]) + 16 * off and min(start[1], end[1]) - 16 * off <= point[1] <= max(start[1], end[1]) + 16 * off

    a, b, c, d = side(one, two, three), side(one, two, four), side(three, four, one), side(three, four, two)
    if a * b < 0 and c * d < 0:
        return True
    return any(not which and between(*ends, point) for which, ends, point in ((a, (one, two), three), (b, (one, two), four), (c, (three, four), one), (d, (three, four), two)))


def outlines_in(strokes: Sequence[Stroke], off: float, most: int) -> list[Outline]:
    """Every figure of up to ``most`` corners to be seen in the strokes, whose numbers are each off by up to ``off``."""
    drawn = _Drawn(strokes, off)
    ways = [(way, [drawn.places[at] for at in way]) for way in drawn.rounds(most) if drawn.simple(way)]
    return [Outline(tuple(corners), drawn.crossed(way), any(other is not way and _is_part_of(small, corners, off) for other, small in ways)) for way, corners in ways]
