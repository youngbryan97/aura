"""Which of several described shapes can be seen in a drawing of lines: "a right triangle", "a pentagon that is not regular", "a square with no
diagonals drawn".

Every figure in the drawing is found first (core/reasoning/figures_in_lines.py). A description is then read as a kind of figure with what is
said of it besides, and it holds where one of the figures is of that kind and all of the rest is true of it. The kinds, and which is one of
which, are geometry's own (core/reasoning/plane_figures.py); the names by number of sides are the dictionary's.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Callable
from dataclasses import dataclass

from core.language.drawings_in_text import Drawing, Line, drawing_in
from core.language.options_offered import Offered, options_offered
from core.reasoning.figures_in_lines import Outline, outlines_in
from core.reasoning.plane_figures import NARROWER, figure_of_corners

__all__ = ["ShapesThere", "asked_which_shapes"]

#: A corner is worked out from the ends of lines, each rounded, and is so many times as rough as they are.
_ROUGHER = 20
Test = Callable[[Outline, frozenset[str]], bool]


class _NotReadError(Exception):
    """A description with something in it that is not known of figures."""


@dataclass(frozen=True, slots=True)
class ShapesThere:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@functools.lru_cache(maxsize=1)
def _sides_of() -> dict[str, int]:
    """The number of sides of each figure that is named for it."""
    from core.language.what_a_word_names import polygons_by_sides
    from core.voice.duplex.spoken_form import two_digit_cardinal

    counted = ((int(said) if said.isdigit() else two_digit_cardinal(said), names) for said, names in polygons_by_sides())
    return {name: sides for sides, names in counted if sides is not None for name in names} | {"triangle": 3, "quadrilateral": 4}


@functools.lru_cache(maxsize=1)
def _kinds() -> frozenset[str]:
    return frozenset({*NARROWER, *(above for wider in NARROWER.values() for above in wider)}) - {"circle", "ellipse", "semicircle", "sector", "segment"}


def _is_a(kind: str) -> Test:
    if kind in _kinds():
        return lambda _, names: kind in names
    sides = _sides_of().get(kind)
    if sides is None:
        raise _NotReadError(kind)
    return lambda outline, _: len(outline.corners) == sides


def _described(said: str, off: float) -> tuple[Test, int]:
    """What a description asks of a figure, and how many corners one of its kind has."""
    rest = " ".join(said.casefold().strip(" .").split())
    tests: list[Test] = []

    def take(pattern: str, test: Callable[[re.Match[str]], Test]) -> None:
        nonlocal rest
        while (found := re.search(pattern, rest)) is not None:
            tests.append(test(found))
            rest = " ".join(f"{rest[:found.start()]} {rest[found.end():]}".split())

    def not_a(found: re.Match[str]) -> Test:
        one = _is_a(found[1])
        return lambda outline, names: not one(outline, names)

    names = "|".join(sorted((re.escape(one) for one in {*_kinds(), *_sides_of()}), key=len, reverse=True))
    take(rf"\b(?:that is|which is|but|and)? ?not (?:an? )?({names})\b", not_a)
    take(r"\b(?:and )?(?:with no|without(?: any)?) diagonals?(?: drawn)?\b", lambda _: lambda outline, __: not outline.crossed)
    take(r"\b(?:and )?with (?:exactly|only) one pair of parallel sides\b", lambda _: lambda __, names: "parallelogram" not in names)
    besides = r"((?:\b(?:that is|which is|but|and) )?\bnot )?\b"
    take(besides + r"(irregular|regular)\b", lambda found: lambda outline, _, wants=(found[2] == "regular") != bool(found[1]): outline.regular(off) == wants)
    take(besides + r"(convex|concave)\b", lambda found: lambda outline, _, wants=(found[2] == "convex") != bool(found[1]): outline.convex == wants)
    rest = re.sub(r"^(?:an?|the)\s+|\s+(?:and|but)$", "", rest)
    kind = rest if rest in _kinds() or rest in _sides_of() else rest.removesuffix("s")
    tests.append(_is_a(kind))
    corners = _sides_of().get(kind) or (3 if kind.endswith("triangle") else 4)
    return (lambda outline, names: all(test(outline, names) for test in tests)), corners


def _listed(text: str) -> tuple[list[tuple[str, str]], str]:
    """The descriptions a text gives a number each, "1. right triangle", and the text with nothing in their place."""
    found = list(re.finditer(r"^[ \t]*(\d+)[.)][ \t]+(.+?)[ \t]*$", text, re.MULTILINE))
    if len(found) < 2 or [int(one[1]) for one in found] != list(range(1, len(found) + 1)):
        return [], text
    start, end = found[0].start(), found[-1].end()
    return [(one[1], one[2]) for one in found], text[:start] + " " * (end - start) + text[end:]


def _numbers_of(said: str, every: frozenset[str]) -> frozenset[str] | None:
    """The numbers an option gives: "1, 4 and 7", "only 3", "none of the above", "all of them"."""
    plain = said.casefold().strip(" .")
    if re.fullmatch(r"none(?: of (?:the above|them|these))?", plain):
        return frozenset()
    if re.fullmatch(r"all(?: of (?:the above|them|these))?", plain):
        return every
    return frozenset(re.findall(r"\d+", plain)) if re.fullmatch(r"(?:only\s+)?\d+(?:(?:,\s*(?:and\s+)?|\s+and\s+)\d+)*", plain) else None


def _asks_which(said: str) -> bool:
    """Whether the words round the drawing and the lists ask which of them can be seen."""
    from core.language.what_a_word_names import an_act_of

    asked = re.search(r"\bwhich\b([^?]*)\?", said, re.IGNORECASE)
    if asked is None or re.search(r"\bnot\b|n't\b", asked[1], re.IGNORECASE):
        return False
    from core.language.english_grammar import parse

    return any(one.pos_ == "VERB" and (one.lemma_.lower() in ("view", "see", "find", "show") or an_act_of(one.lemma_.lower(), most=2, see=0, find=2, contain=0)) or one.lemma_ == "visible"
               for one in parse(f"Which{asked[1]}?") or ())


def _seen(drawing: Drawing, described: dict[str, Test], most: int) -> tuple[frozenset[str], frozenset[str]]:
    """The numbers of the descriptions that hold for some figure, and for some figure that is not made up of smaller ones."""
    off = drawing.off * _ROUGHER
    strokes = [(one.start, one.end) for one in drawing.pieces if isinstance(one, Line)]
    every: set[str] = set()
    whole: set[str] = set()
    for outline in outlines_in(strokes, drawing.off, most):
        figure = figure_of_corners(list(outline.corners), off)
        names = figure.names if figure is not None and (outline.convex or len(outline.corners) != 4) else frozenset({"quadrilateral"})
        holds = {number for number, test in described.items() if test(outline, names)}
        every |= holds
        whole |= set() if outline.made_up else holds
    return frozenset(every), frozenset(whole)


def asked_which_shapes(text: str) -> ShapesThere | None:
    """Which of the shapes ``text`` lists by number can be seen in the lines it gives, as the option that names them where there are options."""
    listed, rest = _listed(text)
    drawing = drawing_in(rest)
    if drawing is None or not all(isinstance(one, Line) for one in drawing.pieces):
        return None
    offered = options_offered(rest)
    if not listed or not _asks_which(rest[drawing.span[1]:]) or offered is None and re.search(r"^\s*\(?A\)", rest, re.MULTILINE):
        return None
    try:
        read = {number: _described(said, drawing.off * _ROUGHER) for number, said in listed}
    except _NotReadError:
        return None
    every, whole = _seen(drawing, {number: test for number, (test, _) in read.items()}, max(corners for _, corners in read.values()))
    chosen = _said(every, listed) if offered is None else _option(offered, every, whole, frozenset(read))
    if chosen is None:
        return None
    start = len(text) - len(text.lstrip())
    return ShapesThere((((start, len(text.rstrip())), chosen),), f"There {'is' if len(every) == 1 else 'are'} {len(every)} of the {len(listed)} kinds in the drawing.")


def _said(found: frozenset[str], listed: list[tuple[str, str]]) -> str:
    return ", ".join(number for number, _ in listed if number in found) or "None of them."


def _option(offered: Offered, every: frozenset[str], whole: frozenset[str], numbers: frozenset[str]) -> str | None:
    """The option that names just those that are there. Where none does, whoever wrote them may have left out what is made up of others."""
    names = {option.label: _numbers_of(option.says, numbers) for option in offered.options}
    for found in (every, whole):
        fits = [option for option in offered.options if names[option.label] == found]
        if len(fits) == 1:
            return f"({fits[0].label}) {fits[0].says.strip(' .')}."
    return None
