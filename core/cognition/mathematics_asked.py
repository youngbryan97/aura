"""A question of mathematics asked in words, taken by her exact engines where every word of it was read.

Her own process reads the words, which takes her grammar and a few thousandths of a second. What they come to is worked out in a process of
its own (worked_apart.py), because some of it takes long and nobody can say beforehand which.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["MathematicsAsked", "read_mathematics", "work_out_mathematics"]

LONGEST = 4096


class WordAsRead(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text: str = Field(max_length=LONGEST)
    lemma: str = Field(max_length=LONGEST)
    tag: str = Field(max_length=16)
    tex: str = Field(default="", max_length=LONGEST)
    begins: bool = False


class MathematicsAsked(BaseModel):
    """The question as it was asked and its words as her grammar reads them."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text: str = Field(min_length=1, max_length=LONGEST)
    sentences: list[list[WordAsRead]] = Field(min_length=1, max_length=64)


def read_mathematics(text: str) -> dict[str, Any] | None:
    """The input of the engine, where ``text`` asks for something of numbers and every word of it was read."""
    from core.cognition.what_a_phrase_comes_to import asked_in_numbers, words_of

    if not text.strip() or len(text) > LONGEST:
        return None
    try:
        sentences = words_of(text)
        if asked_in_numbers(sentences, text) is None:
            return None
    except (ValueError, OverflowError):
        return None
    return {"text": text, "sentences": [[{"text": one.text, "lemma": one.lemma, "tag": one.tag, "tex": one.tex, "begins": one.begins} for one in words] for words in sentences]}


def work_out_mathematics(given: Mapping[str, Any]) -> tuple[str, str, str]:
    """What the question comes to, by every way its words can be read."""
    from core.cognition.what_a_phrase_comes_to import Word, asked_in_numbers, come_to

    asked = MathematicsAsked.model_validate({key: value for key, value in given.items() if key != "within_s"})
    read = asked_in_numbers([[Word(one.text, one.lemma, one.tag, one.tex, one.begins) for one in words] for words in asked.sentences], asked.text)
    came = come_to(read) if read is not None else None
    if came is None:
        raise ValueError("the ways it can be read come to no one answer")
    return asked.text, *came


def binds_to_its_words(given: Mapping[str, Any]) -> bool:
    """Check the worker's transported parse against the question it names."""
    from core.cognition.what_a_phrase_comes_to import words_of

    try:
        sent = MathematicsAsked.model_validate(given)
        actual = [
            [WordAsRead(text=w.text, lemma=w.lemma, tag=w.tag, tex=w.tex, begins=w.begins) for w in row]
            for row in words_of(sent.text)
        ]
        return sent.sentences == actual
    except (ValueError, TypeError, OverflowError, RecursionError):
        return False
