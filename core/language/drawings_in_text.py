"""A drawing given in a text as numbers: a path of lines and arcs as vector drawings write it, one drawn element, or the corners in brackets.

What is read is where each line and arc begins and ends, and how far the numbers can be trusted, which is half of the last place they are
written to. Curves of other kinds, and more than one drawn thing, are not read.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Arc", "Drawing", "Line", "Point", "drawing_in"]

Point = tuple[float, float]
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_ELEMENT = re.compile(r"<\s*(path|rect|circle|ellipse|line|polygon|polyline)\b([^<>]*?)/?\s*>(?:\s*</\s*\1\s*>)?", re.IGNORECASE)
_AROUND = re.compile(r"<\s*/?\s*(?:svg|g)\b[^<>]*>", re.IGNORECASE)
_HELD = re.compile(r"([\w-]+)\s*=\s*(\"[^\"]*\"|'[^']*')")
#: A path with nothing round it: it moves somewhere first and has at least one more command.
_BARE = re.compile(rf"(?<![\w<])[\"'`]?([Mm]\s*{_NUMBER}[\s,]+{_NUMBER}(?:[\s,]*(?:[MmLlHhVvAaZz](?![A-Za-z])|{_NUMBER}))+)[\"'`]?")
#: A corner, with the letter it goes by where it has one: "A(0, 0)", "B = (4, 0)".
_PAIR = rf"(?:\b[A-Z]'?\s*=?\s*)?\(\s*{_NUMBER}\s*,\s*{_NUMBER}\s*\)"
_CORNERS = re.compile(rf"{_PAIR}(?:(?:\s*(?:,|;|->|→|to|then|and)\s*)+{_PAIR}|\s+{_PAIR}){{2,}}")
#: How many numbers each command of a path takes.
_TAKES = {"M": 2, "L": 2, "H": 1, "V": 1, "A": 7, "Z": 0}


@dataclass(frozen=True, slots=True)
class Line:
    start: Point
    end: Point


@dataclass(frozen=True, slots=True)
class Arc:
    """Part of an ellipse, by its two radii and how far it is turned, the longer way round or not, and clockwise on the page or not."""

    start: Point
    end: Point
    radii: tuple[float, float]
    turned: float
    longer: bool
    clockwise: bool


@dataclass(frozen=True, slots=True)
class Drawing:
    """The pieces in the order they are drawn, where the drawing stands in the text, how far off a number can be, and whether the text gives
    corners alone, so that nothing says what is joined to what."""

    pieces: tuple[Line | Arc, ...]
    span: tuple[int, int]
    off: float
    corners_only: bool = False


def drawing_in(text: str) -> Drawing | None:
    """The one drawing ``text`` gives; None where it gives none, more than one, or one with something in it that is not read."""
    elements = list(_ELEMENT.finditer(text))
    if elements:
        if len(elements) != 1:
            return None
        one, = elements
        start, stop = one.span()
        for tag in _AROUND.finditer(text):
            start, stop = min(start, tag.start()), max(stop, tag.end())
        pieces = _of_element(one[1].lower(), {name.lower(): value[1:-1] for name, value in _HELD.findall(one[2])})
        return Drawing(tuple(pieces), (start, stop), _off(one[2])) if pieces else None
    bare = list(_BARE.finditer(text))
    if bare:
        pieces = _along(bare[0][1]) if len(bare) == 1 else None
        return Drawing(tuple(pieces), bare[0].span(), _off(bare[0][1])) if pieces else None
    corners = list(_CORNERS.finditer(text))
    if len(corners) != 1 or len(re.findall(_PAIR, text)) != len(re.findall(_PAIR, corners[0][0])):
        return None
    pieces = _joined(_points(corners[0][0]), closed=True)
    return Drawing(tuple(pieces), corners[0].span(), _off(corners[0][0]), corners_only=True)


def _off(written: str) -> float:
    """Half of the last place the numbers are written to; nothing where they are all whole."""
    places = [len(one) for one in re.findall(r"\d\.(\d+)", written)]
    return 0.5 * 10.0 ** -max(places) if places else 0.0


def _points(written: str) -> list[Point]:
    numbers = [float(one) for one in re.findall(_NUMBER, written)]
    return list(zip(numbers[::2], numbers[1::2], strict=False)) if len(numbers) % 2 == 0 else []


def _joined(points: list[Point], *, closed: bool) -> list[Line | Arc]:
    ends = [*points[1:], *(points[:1] if closed and points and points[0] != points[-1] else [])]
    return [Line(start, end) for start, end in zip(points, ends, strict=False) if start != end]


def _of_element(kind: str, held: dict[str, str]) -> list[Line | Arc] | None:
    if "transform" in held:
        return None
    if kind == "path":
        return _along(held.get("d", ""))
    if kind in ("polygon", "polyline"):
        return _joined(_points(held.get("points", "")), closed=kind == "polygon")
    try:
        at = {name: float(re.sub(r"px$", "", value)) for name, value in held.items() if name in ("x", "y", "width", "height", "cx", "cy", "r", "rx", "ry", "x1", "y1", "x2", "y2")}
    except ValueError:
        return None
    if kind == "line":
        return _joined([(at.get("x1", 0.0), at.get("y1", 0.0)), (at.get("x2", 0.0), at.get("y2", 0.0))], closed=False)
    if kind == "rect":
        x, y, wide, high = at.get("x", 0.0), at.get("y", 0.0), at.get("width", 0.0), at.get("height", 0.0)
        square_corners = not at.get("rx") and not at.get("ry") and wide > 0 and high > 0
        return _joined([(x, y), (x + wide, y), (x + wide, y + high), (x, y + high)], closed=True) if square_corners else None
    x, y = at.get("cx", 0.0), at.get("cy", 0.0)
    across, down = (at.get("r", 0.0),) * 2 if kind == "circle" else (at.get("rx", 0.0), at.get("ry", 0.0))
    left, right = (x - across, y), (x + across, y)
    return [Arc(left, right, (across, down), 0.0, False, True), Arc(right, left, (across, down), 0.0, False, True)] if across > 0 and down > 0 else None


def _along(path: str) -> list[Line | Arc] | None:
    """The lines and arcs of a path, from its commands; None where a command is not one of these or has the wrong number of numbers."""
    pieces: list[Line | Arc] = []
    here: Point = (0.0, 0.0)
    began = here
    commands = re.findall(r"([A-DF-Za-df-z])([^A-DF-Za-df-z]*)", path)
    if not commands or commands[0][0] not in "Mm":
        return None
    for command, written in commands:
        name, near = command.upper(), command.islower()
        takes = _TAKES.get(name)
        numbers = [float(one) for one in re.findall(_NUMBER, written)]
        if takes is None or (bool(numbers) if takes == 0 else not numbers or len(numbers) % takes):
            return None
        if name == "Z":
            pieces += _joined([here, began], closed=False)
            here = began
        for at in range(0, len(numbers), takes or 1):
            given = numbers[at:at + takes]
            there = _reached(name, given, here, near)
            if name == "A":
                pieces.append(Arc(here, there, (abs(given[0]), abs(given[1])), given[2], given[3] != 0, given[4] != 0))
            elif name == "M" and at == 0:
                began = there
            else:
                pieces += _joined([here, there], closed=False)
            here = there
    return pieces


def _reached(name: str, given: list[float], here: Point, near: bool) -> Point:
    """Where a command ends: a small letter counts from where the pen is, and "H" and "V" give one of the two numbers."""
    from_x, from_y = here if near else (0.0, 0.0)
    if name == "H":
        return from_x + given[0], here[1]
    if name == "V":
        return here[0], from_y + given[0]
    return from_x + given[-2], from_y + given[-1]
