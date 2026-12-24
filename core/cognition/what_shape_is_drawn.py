"""What shape a drawing in a request is, where the drawing is given as numbers and the shape is what is asked for.

The drawing is measured and not looked at: its corners are counted and its sides, angles and centres compared, so the answer is what the
numbers draw. Where a request offers names to choose from, the one that says most and is true is chosen. A request that
asks for anything beside the shape, or does something to it first, is left open.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

from core.language.drawings_in_text import drawing_in
from core.language.options_offered import Offered, options_offered
from core.reasoning.plane_figures import NARROWER, Figure, figure_drawn

__all__ = ["Shape", "asked_what_shape"]

#: What a drawing does to its shape and what is done to its corners: each verb, and which of its senses.
_DRAWS = {"draw": 2, "make": 11, "form": 1, "trace": 1, "outline": 2, "depict": 0, "represent": 8, "connect": 0, "create": 4, "produce": 1}
_ASKS = {"name": 0, "identify": 0, "tell": 0, "determine": 0, "classify": 0, "recognize": 0, "say": 0}
_ASKING = frozenset({"what", "which", "how", "why", "who", "whose", "where", "when"})
_KIND = frozenset({"kind", "type", "sort"})


@dataclass(frozen=True, slots=True)
class Shape:
    """``answers`` holds the one question's place and the shape."""

    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


def asked_what_shape(text: str) -> Shape | None:
    """The shape a request asks for, or None where it asks for none, for more than that, or of a drawing that is not read."""
    drawing = drawing_in(text)
    if drawing is None:
        return None
    offered = options_offered(text)
    if not _is_what_is_asked(text, drawing.span, offered):
        return None
    figure = figure_drawn(drawing)
    named = _named(figure, offered, any(word in _KIND for word in text.casefold().split())) if figure is not None else None
    if figure is None or named is None:
        return None
    start = len(text) - len(text.lstrip())
    return Shape((((start, len(text.rstrip())), named),), figure.why)


# ── what is asked ──────────────────────────────────────────────────────


def _is_what_is_asked(text: str, drawn: tuple[int, int], offered: Offered | None) -> bool:
    """Whether the words round the drawing ask what shape it is and nothing else: "What shape is this?", or "This path draws a" with names of
    shapes to choose from."""
    if offered is not None and drawn[1] > offered.span[0] and drawn[0] < offered.span[1]:
        return False
    return any(_asks_the_shape(said, offered) for said in (_without(text, drawn, offered, " this "), _without(text, drawn, offered, " ")))


def _without(text: str, drawn: tuple[int, int], offered: Offered | None, instead: str) -> str:
    """The words of a request with ``instead`` where its drawing stood and nothing where the options stood."""
    said, at = "", 0
    for start, stop, put in sorted([(*drawn, instead), *([(*offered.span, " ")] if offered is not None else [])]):
        said, at = said + text[at:start] + put, stop
    return " ".join((said + text[at:]).split()).rstrip(" :")


def _asks_the_shape(said: str, offered: Offered | None) -> bool:
    from core.language.english_grammar import parse

    if not said or said.count("?") > 1 or any(letter.isdigit() or letter in "<>=" for letter in said):
        return False
    read = parse(said)
    if read is None or any(one.dep_ == "neg" for one in read) or not all(_is_drawing_or_asking(one) for one in read if one.pos_ == "VERB"):
        return False
    asking = sum(one.lower_ in _ASKING for one in read)
    if offered is not None and all(_is_a_figure(option.says) for option in offered.options) and read[-1].lower_ in ("a", "an", "the"):
        return not asking
    return asking <= 1 and any(one.pos_ in ("NOUN", "PROPN") and _is_the_shape(one) for one in read)


def _is_drawing_or_asking(verb: Any) -> bool:
    from core.language.what_a_word_names import an_act_of

    lemma = verb.lemma_.lower()
    return any(an_act_of(lemma, most=0, **{name: at}) for name, at in (_DRAWS | _ASKS).items()) or lemma in ("give", "follow", "have", "be", "get", "join", "describe")


def _is_the_shape(noun: Any) -> bool:
    """Whether ``noun`` is the shape that is asked for: "what shape", "which figure", "the name of the shape", "identify the polygon"."""
    lemma = noun.lemma_.lower()
    # A perimeter is a line round something, and is asked for as a length.
    if lemma not in ("shape", "figure") and (lemma in ("line", "arc") or not _is_a_figure(lemma)):
        return False
    if noun.dep_ == "pobj" and noun.head.head.lemma_.lower() in _KIND | {"name"}:
        # "What kind of quadrilateral", "the name of the shape".
        noun = noun.head.head
    return noun.head.lemma_.lower() in _ASKS or any(one.lower_ in ("what", "which") for one in (*noun.children, *(noun.head.children if noun.dep_ in ("nsubj", "attr") else ())))


def _is_a_figure(said: str) -> bool:
    from core.language.what_a_word_names import names_a_kind_of

    words = said.casefold().strip(" .").split()
    return bool(words) and (words[-1] in _known() or names_a_kind_of(words[-1], "plane_figure"))


# ── what it is called ──────────────────────────────────────────────────


@functools.lru_cache(maxsize=1)
def _by_sides() -> dict[int, tuple[str, ...]]:
    from core.language.what_a_word_names import polygons_by_sides
    from core.voice.duplex.spoken_form import two_digit_cardinal

    counted = ((int(said) if said.isdigit() else two_digit_cardinal(said), names) for said, names in polygons_by_sides())
    return {sides: names for sides, names in counted if sides is not None}


@functools.lru_cache(maxsize=1)
def _known() -> frozenset[str]:
    """Every name of a figure she can tell from the others."""
    ours = {*NARROWER, *(name for above in NARROWER.values() for name in above), "line", "arc", "sector", "segment"}
    return frozenset(ours | {name for names in _by_sides().values() for name in names})


def _which_triangle(figure: Figure) -> str:
    """A triangle by its angles and its sides: "right isosceles triangle"."""
    return " ".join(one for one in ("right", "equilateral", "isosceles", "scalene") if f"{one} triangle" in figure.names
                    and not (one == "isosceles" and "equilateral triangle" in figure.names)) + " triangle"


def _named(figure: Figure, offered: Offered | None, of_a_kind: bool) -> str | None:
    many = _by_sides().get(figure.corners, ()) if figure.corners > 4 else ()
    if offered is None:
        # What anybody would call it: a triangle is asked after by its angles only where it is said so.
        plain = figure.nearest() if "triangle" not in figure.names else _which_triangle(figure) if of_a_kind else "triangle"
        said = many[0] if many else plain
        return f"{_a(said)}." if said else f"A figure with {figure.corners} sides." if figure.corners > 4 else None
    says = {option.says.casefold().strip(" ."): option for option in offered.options}
    plain_says = {_without_article(one): option for one, option in says.items()}
    if any(one not in _known() for one in plain_says):
        return None
    true = frozenset(plain_says) & frozenset(many) if many else frozenset(plain_says)
    chosen = next(iter(true)) if many and len(true) == 1 else None if many else figure.nearest(true)
    option = plain_says.get(chosen) if chosen else None
    return f"({option.label}) {option.says.strip(' .')}." if option is not None else None


def _without_article(said: str) -> str:
    first, _, rest = said.partition(" ")
    return rest if first in ("a", "an", "the") and rest else said


def _a(noun: str) -> str:
    return f"{'An' if noun[0] in 'aeiou' else 'A'} {noun}"
