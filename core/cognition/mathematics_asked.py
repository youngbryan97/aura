"""A question of mathematics asked in words, taken by her exact engines where every word of it was read.

Her own process reads the words, which takes her grammar and a few thousandths of a second. What they come to is worked out in a process of
its own (worked_apart.py), because some of it takes long and nobody can say beforehand which.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.language.complete_readings import Revision, changes_in, complete_reading, revised_text

__all__ = ["MathematicsAsked", "closed_quantity", "read_mathematics", "work_out_mathematics"]

LONGEST = 4096


def closed_quantity(answer: str) -> bool:
    """Can this answer cross a separate output boundary as one exact value?

    The result has to read back as a rational scalar or a rectangular array
    of them. An ordered list, a set of solutions and an expression needing
    further reduction have different contracts. Never infer one from a comma
    or hand back the first number in a longer expression.
    """
    import sympy as sp

    from core.reasoning.mathematics_in_tex import NotReadError, read_tex

    if not answer.strip() or len(answer) > LONGEST:
        return False
    try:
        parsed = read_tex(answer)
    except (NotReadError, ValueError, ArithmeticError):
        return False
    if (len(parsed.statements) != 1 or parsed.listed or parsed.units
            or parsed.in_degrees or parsed.function_calls or parsed.denominators):
        return False
    value, = parsed.statements
    if isinstance(value, sp.MatrixBase):
        return bool(value.rows and value.cols) and all(isinstance(cell, sp.Rational) for cell in value)
    return isinstance(value, sp.Rational)


class WordAsRead(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text: str = Field(max_length=LONGEST)
    lemma: str = Field(max_length=LONGEST)
    tag: str = Field(max_length=16)
    tex: str = Field(default="", max_length=LONGEST)
    begins: bool = False
    can_name: bool = False


class SourceEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    start: int = Field(ge=0, lt=LONGEST)
    stop: int = Field(gt=0, le=LONGEST)
    replacement: str = Field(max_length=25)


class MathematicsAsked(BaseModel):
    """The question as it was asked and its words as her grammar reads them."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text: str = Field(min_length=1, max_length=LONGEST)
    sentences: list[list[WordAsRead]] = Field(min_length=1, max_length=64)
    edits: list[SourceEdit] = Field(default_factory=list, max_length=6)
    #: How many each noun for a group has by its definition, which takes a grammar to read.
    sizes: dict[str, int] = Field(default_factory=dict, max_length=256)


def read_mathematics(text: str) -> dict[str, Any] | None:
    """Keep one complete parse, carrying its source and any revisions separately."""
    from core.cognition.what_a_phrase_comes_to import asked_in_numbers, words_of
    from core.cognition.words_of_numbers import _MATH

    if not text.strip() or len(text) > LONGEST:
        return None

    def parse(candidate: str) -> Any | None:
        sentences = words_of(candidate)
        reading = asked_in_numbers(sentences, candidate)
        if reading is None:
            return None
        if any(state.units and not state.figures for state in reading.ways):
            from core.cognition.measured_equations import has_measurement_projection

            if has_measurement_projection(sentences, candidate):
                return None
        return sentences

    try:
        result = complete_reading(text, parse, protected=tuple(match.span() for match in _MATH.finditer(text)))
    except (ValueError, OverflowError):
        return None
    if result is None:
        return None
    from core.cognition.coordinate_groups import sizes_said_in

    sentences, edits = result
    return {
        "text": text,
        "sizes": sizes_said_in(sentences),
        "sentences": [[{"text": one.text, "lemma": one.lemma, "tag": one.tag, "tex": one.tex, "begins": one.begins,
                        "can_name": one.can_name}
                       for one in words] for words in sentences],
        "edits": [{"start": edit.start, "stop": edit.stop, "replacement": edit.replacement} for edit in edits],
    }


def work_out_mathematics(given: Mapping[str, Any]) -> tuple[str, str, str]:
    """What the question comes to, by every way its words can be read."""
    from core.cognition.coordinate_groups import with_the_sizes
    from core.cognition.what_a_phrase_comes_to import Word, asked_in_numbers, come_to

    asked = MathematicsAsked.model_validate({key: value for key, value in given.items() if key != "within_s"})
    edits = [Revision(e.start, e.stop, e.replacement) for e in asked.edits]
    revised = revised_text(asked.text, edits)
    rows = [[Word(one.text, one.lemma, one.tag, one.tex, one.begins, can_name=one.can_name) for one in words]
            for words in asked.sentences]
    with with_the_sizes(asked.sizes):
        read = asked_in_numbers(rows, revised)
        came = come_to(read) if read is not None else None
    if came is None:
        raise ValueError("the ways it can be read come to no one answer")
    if edits:
        return asked.text, came[0], changes_in(asked.text, edits)
    return asked.text, *came


def binds_to_its_words(given: Mapping[str, Any]) -> bool:
    """Check the worker's transported parse against the question it names."""
    try:
        sent = MathematicsAsked.model_validate(given)
        recomputed = read_mathematics(sent.text)
        return recomputed is not None and MathematicsAsked.model_validate(recomputed) == sent
    except (ValueError, TypeError, OverflowError, RecursionError):
        return False
