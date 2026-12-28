"""Figures as a text tells of them: "a circle with radius 5", "its area", "the legs of a right triangle are 5 and 12 inches long".

What geometry defines of each kind is in ``core.reasoning.figures_measured``. Here the words are tied to it: which figure is meant, which of its
measures, and what is told of them."""
from __future__ import annotations

import functools
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from core.cognition.figure_labels import bound_segments, boundary_key, labelled, retain_anonymous_sides
from core.cognition.words_of_numbers import (
    ORDINALS,
    PLACE,
    Condition,
    State,
    Way,
    Word,
    is_value,
    operation_named,
    which_end,
)
from core.reasoning.figures_measured import CORNERS, KINDS, Figure, figure_of
from core.reasoning.mathematics_in_tex import read_tex
from core.reasoning.tex_and_its_words import Named, NotReadError

__all__ = ["FiguresTold", "in_these_units", "is_a_unit", "measure_of_being"]

_FIGURES = {"rectangular prism": "box", "rectangular solid": "box", "rectangular box": "box", "right rectangular prism": "box", "right circular cylinder": "cylinder",
            "right circular cone": "cone", "ball": "sphere", "right cylinder": "cylinder", "right cone": "cone", "disk": "circle", "right-angled triangle": "right triangle"}
_MEASURES = {"altitude": "height", "edge": "side", "edge length": "side", "side length": "side", "surface": "surface area", "total surface area": "surface area", "lateral height": "slant height",
             "circumradius": "", "inradius": ""}
#: Said of a measure without changing which it is.
_PLAIN = frozenset({"interior", "equal", "congruent", "total", "given", "internal"})
_ONE_OF = frozenset({"a", "an", "the", "each", "one", "every", "its", "both", "all", "their"})
_LENGTH = frozenset({"length", "measure", "size", "degree"})


@functools.lru_cache(maxsize=512)
def is_a_unit(word: str) -> bool:
    from core.language.what_a_word_names import first_sense_is_a

    return word == "unit" or bool(_as_a_unit(word)) or bool(first_sense_is_a(word, "unit_of_measurement"))


@functools.lru_cache(maxsize=512)
def _as_a_unit(word: str) -> str:
    """The one name of the unit of length or of angle ``word`` is: "cm" and "centimeter" have the same. Empty where it is none."""
    from core.language.what_a_word_names import _nouns

    nouns = _nouns()
    if nouns is None:
        return ""
    kinds = {sense for kind in ("linear_unit", "metric_linear_unit", "angular_unit") for sense in nouns.senses(kind)}
    for sense in nouns.senses(word):
        above, seen = [sense], set()
        while above:
            one = above.pop()
            if one in kinds:
                return min(nouns.words_at(sense))
            above += [each for each in nouns.kinds_above(one) if each not in seen]
            seen.update(above)
    return ""


@functools.lru_cache(maxsize=64)
def measure_of_being(word: str) -> str:
    """What is measured where something is said to be so many feet ``word``: long, its length; wide, its width."""
    from core.language.what_a_question_asks import _measured_by

    found = {name.partition(".")[0] for name in _measured_by(word)} & _every_measure()
    return found.pop() if len(found) == 1 else ""


@functools.lru_cache(maxsize=512)
def _of_that_shape(shape: str, thing: str) -> str:
    """The figure a thing of that shape is: "square garden" a square, "circular pond" a circle. Empty for "square foot" and "square root"."""
    from core.language.what_a_word_names import _nouns, _of_degree, first_sense_is_a

    parts, nouns = _of_degree(), _nouns()
    if not parts or nouns is None or is_a_unit(thing) or operation_named(f"{shape}_{thing}") or not first_sense_is_a(thing, "physical_entity"):
        return ""
    if shape in KINDS:
        return shape
    adjectives = parts[0][0]
    named = {word.replace("_", " ") for sense in adjectives.senses(shape) for noun in adjectives.points_at(sense, b"+", b"n") for word in nouns.words_at(noun)}
    found = named & {*KINDS, *CORNERS}
    return found.pop() if len(found) == 1 else ""


def in_these_units(state: State, unit: str) -> State:
    """``state`` with one more unit its measures were told or asked in: "cm" and "centimeter" are one."""
    return state if unit == "unit" else replace(state, units=state.units | {_as_a_unit(unit) or unit})


@dataclass(frozen=True)
class _Meant:
    """A measure by its name, 1 or -1 where the greatest or the least of several is meant, and which of them are."""

    name: str
    end: int
    some: slice

    def of(self, figure: Figure) -> Any:
        import sympy as sp

        letters = figure.named(self.name)[self.some] or figure.named(self.name)
        if self.end:
            return (sp.Max if self.end > 0 else sp.Min)(*letters)
        return letters[0] if len(letters) == 1 else letters


class FiguresTold:
    """Reads what is said of figures and their measures. It is part of the reader, whose words it reads."""

    if TYPE_CHECKING:
        words: Sequence[Word]

        def word(self, at: int) -> Word: ...
        def said(self, at: int, *forms: str) -> bool: ...
        def math(self, at: int, state: State) -> list[Any]: ...
        def number(self, at: int) -> tuple[Any | None, int]: ...
        def one_number(self, at: int, state: State) -> Iterator[Way]: ...
        def satisfied(self, at: int, state: State) -> Iterator[Way]: ...

    # ---- which figure

    def the_figure(self, at: int, state: State, *,
                   declared_as: str = "") -> Iterator[tuple[Figure, int, State]]:
        """The figure a phrase names and what the phrase tells of it: "a square whose perimeter is 36"."""
        if self.word(at).tag == "MATH":
            written = self.word(at).tex.strip()
            if not written.startswith(("\\triangle", "\\odot")):
                if not declared_as and re.fullmatch(r"[A-Z]{1,8}", written):
                    named = [figure for figure in state.figures
                             if figure.called == (boundary_key(written) if figure.boundary else written)]
                    if len(named) == 1:
                        yield named[0], at + 1, state
                return
            try:
                notation = read_tex(written).statements
            except NotReadError:
                return
            if len(notation) == 1 and isinstance(figure := notation[0], Named):
                kind = {"triangle": "triangle", "odot": "circle"}.get(figure.kind)
                if kind and not declared_as:
                    yield from self._figure_in_scope(kind, "", figure.letters, at + 1, state, definite=True)
            return
        first = self.word(at).low
        begins = at + 1 if self.word(at).tag == "DT" or first == "one" else at
        for size in range(4, 0, -1):
            run = [self.word(begins + step) for step in range(size)]
            if run[-1].tag not in ("NN", "NNS", "NNP") or any(one.tag not in ("NN", "JJ", "VBG", "NNP", "NNS", "HYPH", "RB") for one in run):
                continue
            name = " ".join([*(one.low for one in run[:-1]), run[-1].lemma])
            kind, called = _FIGURES.get(name, name), ""
            if first in ("the", "this", "that") and size == 1 and any(one.called == name for one in state.figures):
                kind, called = next(one.kind for one in state.figures if one.called == name), name  # "the garden", which was a square one
            elif kind not in KINDS and size > 1 and (shaped := _of_that_shape(run[-2].low, run[-1].lemma)):
                kind, called = shaped, run[-1].lemma
            if kind not in KINDS and kind.removeprefix("regular ") not in CORNERS:
                continue
            then = begins + size
            vertices = ""
            if self.word(then).tag == "MATH" and re.fullmatch(r"(?:\\triangle\s*)?[A-Z]{1,8}", self.word(then).tex.strip(" .,")):
                vertices = re.sub(r"[^A-Z]", "", self.word(then).tex)
                then += 1
                if declared_as and declared_as != vertices:
                    return
            alias = declared_as if len(declared_as) == 1 and not vertices else ""
            yield from self._figure_in_scope(kind, alias or called, vertices or ("" if alias else declared_as), then, state,
                                             definite=first in ("the", "this", "that"))
            return

    def _figure_in_scope(
        self, kind: str, called: str, vertices: str, then: int, state: State, *, definite: bool,
    ) -> Iterator[tuple[Figure, int, State]]:
        figure = figure_of(kind, f"{PLACE}f{len(state.figures)}")
        if figure is None:
            return
        figure = labelled(figure, vertices) if vertices else replace(figure, called=called)
        held = next((one for one in reversed(state.figures)
                     if (one.called == figure.called or not figure.called)
                     and (one.kind == kind or one.kind.endswith(f" {kind}"))), None)
        if held is not None and (figure.called or definite):
            yield held, then, state
            return
        now = replace(state, figures=(*state.figures, figure))
        previous = tuple(bound_segments(row, now) for row in state.relations) if figure.boundary else state.relations
        now = replace(now, relations=(*previous, *figure.relations))
        yield figure, then, now
        step = then + int(self.said(then, ","))
        relative = self.word(step).low in ("that", "which") and self.word(step + 1).lemma == "have"
        if self.word(step).low in ("with", "having", "whose", "of") or relative:
            for end, last in self.properties(step + (2 if relative else 1), figure, now):
                yield figure, end, last

    # ---- which of its measures

    def _measure(self, at: int, of: Figure | None = None) -> Iterator[tuple[_Meant, int]]:
        """The measure that is named at ``at``, which of several by that name, and where it ends."""
        many, then = self.number(at)
        some, at = (slice(int(many)), then) if many is not None and many.is_Integer and 0 < many < 12 else (slice(None), at)
        while self.word(at).low in _ONE_OF or self.word(at).low in _PLAIN:
            at += 1
        if self.word(at).low in ORDINALS or self.word(at).low in ("other", "remaining"):  # "the third angle", "the other leg"
            place = ORDINALS.index(self.word(at).low) if self.word(at).low in ORDINALS else -1
            some, at = slice(place, place + 1 or None), at + 1
        end = which_end(self.word(at).low)
        at += bool(end)
        while self.word(at).low in _PLAIN:
            at += 1
        for size in (3, 2, 1):
            run = [self.word(at + step) for step in range(size)]
            if run[-1].tag not in ("NN", "NNS", "JJ") or size > 1 and any(one.tag not in ("NN", "JJ", "NNS") for one in run):
                continue
            name = " ".join([*(one.low for one in run[:-1]), run[-1].lemma])
            name = _MEASURES.get(name, name)
            if name in _every_measure() and (of is None or of.named(name)):
                yield _Meant(name, end, some), at + size
                break
        if self.word(at).lemma in _LENGTH and self.said(at + 1, "of"):
            yield from self._measure(at + 2 + int(self.word(at + 2).tag == "DT"), of)

    def measured(self, at: int, state: State) -> Iterator[Way]:
        """"The area of a circle with radius 5", "its diameter", "the hypotenuse": one measure, or all that go by the name."""
        word = self.word(at)
        if word.low in ("its", "their") and state.figures:
            for meant, then in self._measure(at + 1, state.figures[-1]):
                yield meant.of(state.figures[-1]), then, state
            return
        for meant, then in self._measure(at):
            found = False
            if self.said(then, "of", "it") and state.figures:
                found = bool(state.figures[-1].named(meant.name))
                if found:
                    yield meant.of(state.figures[-1]), then + 2, state
            elif self.word(then).low in ("of", "in"):
                for figure, after, now in self.the_figure(then + 1, state):
                    if figure.named(meant.name):
                        found = True
                        yield meant.of(figure), after, now
            if not found and (word.low in ("the", "this", "each", "one") or self.word(at - 1).low == "and"):
                held = next((one for one in reversed(state.figures) if one.named(meant.name)), None)
                if held is not None:
                    yield meant.of(held), then, state
        for figure, then, now in self.the_figure(at, state):
            if self.word(then).tag == "POS":
                for meant, after in self._measure(then + 1, figure):
                    yield meant.of(figure), after, now

    # ---- what is told of them

    def properties(self, at: int, figure: Figure, state: State) -> Iterator[tuple[int, State]]:
        """"Radius 5 and height 12", "a perimeter of 36", "legs of length 5 and 12"."""
        import sympy as sp

        if self.word(at).tag == "MATH" and figure.boundary and (found := self.math(at, state)) and all(isinstance(one, sp.Eq) for one in found):
            # "with \\angle R = 90^\\circ and PQ = 13"
            told_so, step = state.holding(Condition(tuple(found))), at + 1
            yield step, told_so
            more = step + int(self.said(step, ","))
            more += int(self.said(more, "and"))
            if more > step:
                yield from self.properties(more, figure, told_so)
            return
        for meant, then in self._measure(at, figure):
            letters = figure.named(meant.name)[meant.some]
            if meant.end or not letters:
                continue
            several = self.word(then - 1).tag == "NNS"
            letters = letters if several else letters[:1]
            if self.word(then).low in ("of", "with") and self.word(then + 1).lemma in _LENGTH:
                then += 2
            while self.word(then).low in ("of", "is", "are", "equal", "to", "equals", "measuring", "measure", "measures", ":"):
                then += 1
            values: list[Any] = []
            step, now = then, state
            while len(values) < len(letters):
                came = next(((value, stop, after) for value, stop, after in _longest(self.one_number(step, now)) if is_value(value)), None)
                if came is None:
                    break
                value, step, now = came
                values.append(value)
                more = step + (1 if self.said(step, ",") else 0)
                more += 1 if self.said(more, "and") else 0
                if more == step or len(values) == len(letters):
                    break
                step = more
            if len(values) not in (1, len(letters)) or not values:
                continue
            if meant.name == "side":
                bound = retain_anonymous_sides(figure, values, letters, now)
                if bound is None:
                    continue
                now = bound
            told = zip(letters, values * len(letters) if len(values) == 1 else values, strict=False)
            now = now.holding(Condition(tuple(sp.Eq(letter, value, evaluate=False) for letter, value in told)))
            step += 1 if self.word(step).low in ("long", "wide", "high", "tall") else 0
            yield step, now
            more = step + (1 if self.said(step, ",") else 0)
            more += 1 if self.said(more, "and") else 0
            if more > step:
                yield from self.properties(more, figure, now)

    def told_of_a_figure(self, at: int, state: State) -> Iterator[Way]:
        """A clause with a figure in it: "a cone has radius 3 and height 4", "the angles of a triangle are in the ratio 2:3:4"."""
        import sympy as sp

        for figure, then, now in self.the_figure(at, state):
            if self.word(then).lemma == "have":
                for end, last in self.properties(then + 1, figure, now):
                    yield Condition(), end, last
                if self.said(then + 1, "the", "same"):  # "a rectangle has the same width as the square"
                    for meant, after in self._measure(then + 3, figure):
                        if self.said(after, "as"):
                            for other, end, last in self.the_figure(after + 1, now):
                                pair = figure.named(meant.name), other.named(meant.name) or (other.named("side")[:1] if other.kind == "square" else ())
                                if len(pair[0]) == len(pair[1]) == 1 and other is not figure:
                                    yield Condition((sp.Eq(pair[0][0], pair[1][0], evaluate=False),)), end, last
                if figure.boundary:
                    yield from self.satisfied(then + 1, now)
            if self.word(then).lemma == "be":
                yield from self._so_much_each_way(then + 1, figure, now)
        for letters, then, now in self.measured(at, state):
            if not isinstance(letters, tuple) or self.word(then).lemma not in ("be", "have", "measure"):
                continue
            step = then + 1
            if self.word(step).low == "in" and self.word(step + 2).lemma == "ratio" or self.word(step + 1).lemma == "ratio":
                step += 3 if self.word(step).low == "in" else 2
                step += 1 if self.word(step).low == "of" else 0
                spoken = self.number(step), self.word(step + 1).low, self.number(step + 2)
                if len(letters) == 2 and spoken[1] == "to" and spoken[0][1] == step + 1 and spoken[2][1] == step + 3 and None not in (spoken[0][0], spoken[2][0]):
                    yield Condition((sp.Eq(letters[1] * spoken[0][0], letters[0] * spoken[2][0], evaluate=False),)), step + 3, now
                    continue
                parts = [int(one) for one in re.findall(r"\d+", self.word(step).tex)] if re.fullmatch(r"\s*\d+(?:\s*:\s*\d+)+\s*", self.word(step).tex or "") else []
                if len(parts) == len(letters):
                    yield Condition(tuple(sp.Eq(one, letters[0] * part / parts[0], evaluate=False) for one, part in zip(letters[1:], parts[1:], strict=True))), step + 1, now
                continue
            values: list[Any] = []
            while len(values) < len(letters):
                came = next(((value, stop) for value, stop, _ in _longest(self.one_number(step, now)) if is_value(value)), None)
                if came is None:
                    break
                values.append(came[0])
                step = came[1]
                step += 1 if self.said(step, ",") and len(values) < len(letters) else 0
                step += 1 if self.said(step, "and") and len(values) < len(letters) else 0
            if len(values) == len(letters):
                step += 1 if self.word(step).low in ("long", "wide", "high", "tall") else 0
                yield Condition(tuple(sp.Eq(one, value, evaluate=False) for one, value in zip(letters, values, strict=True))), step, now

    def _so_much_each_way(self, at: int, figure: Figure, state: State) -> Iterator[Way]:
        """"3 inches long, 4 inches wide and 5 inches high"."""
        import sympy as sp

        came = next(((value, then, now) for value, then, now in _longest(self.one_number(at, state)) if is_value(value)), None)
        name = measure_of_being(self.word(came[1]).lemma) if came is not None else ""
        if came is None or not name or len(figure.named(name)) != 1:
            return
        now, step = came[2].holding(Condition((sp.Eq(figure.named(name)[0], came[0], evaluate=False),))), came[1] + 1
        yield Condition(), step, now
        more = step + (1 if self.said(step, ",") else 0)
        more += 1 if self.said(more, "and") else 0
        if more > step:
            yield from self._so_much_each_way(more, figure, now)

    def unit_after(self, value: Any, at: int, state: State) -> Way | None:
        """``value`` with the unit that stands after it: "36 square inches". Degrees are turned into what angles are reckoned in."""
        import sympy as sp

        step = at + 1 if self.word(at).low in ("square", "cubic", "sq") else at
        word = self.word(step)
        if word.tag not in ("NN", "NNS") or not is_a_unit(word.lemma):
            return None
        if word.lemma == "degree":
            return value * sp.pi / 180, step + 1, state
        return value, step + 1, in_these_units(state, word.lemma)


@functools.lru_cache(maxsize=1)
def _every_measure() -> frozenset[str]:
    names = {name for names, _ in KINDS.values() for name in names}
    return frozenset({name.rpartition(" ")[0] if name[-1].isdigit() else name for name in names})


def _longest(ways: Iterator[Way]) -> list[Way]:
    return sorted(ways, key=lambda one: -one[1])
