"""Whether what a reply says of the time or the sky is said of here and now.

Her clock settles what time it is where she is, and she has no eyes on the weather. A reply says such things of other places
and times too. LIVE 23 December 2026, read over published answers: "The sky is blue because air scatters blue light" was taken
out whole as weather she had not seen, "So after forty minutes it is 3:55" was given the hour of the day, and night in Tokyo
became morning. What a sentence says is of here and now unless its own words put it elsewhere, or the person raised it and was
not asking how it is at this moment.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from core.language import english_grammar
from core.language.word_forms import matching_word_forms

__all__ = ["WhatWasRaised", "is_of_a_kind", "is_put_elsewhere", "is_supposed"]

#: A time of day somebody tells: "3:15", "9 am", "seven o'clock", "half past two".
_A_TIME_TOLD = re.compile(
    r"\b(?:\d{1,2}[:.]\d{2}\b|\d{1,2}\s*[ap]\.?m\b|\w+\s+o['’]clock\b|(?:\w+\s+)?(?:quarter|half|minutes?)\s+(?:past|to|before|after)\s+\w+)",
    re.IGNORECASE)


def _claim_at(text: str, start: int, end: int) -> tuple[Any, list[Any]] | None:
    """The head of the clause the claim is made in, and the words of the claim."""
    before = max((match.end() for match in re.finditer(r"(?<=[.!?])\s+|\n", text[:start])), default=0)
    after = re.search(r"[.!?](?=\s|$)|\n", text[end:])
    document = english_grammar.parse(text[before:end + after.start() if after else len(text)])
    if document is None:
        return None
    inside = [word for word in document if start <= before + word.idx < end and not word.is_punct and not word.is_space]
    said = next((word for word in inside if word.pos_ in ("AUX", "VERB")), None)
    if said is None:
        return None
    clause = said
    while clause.dep_ in ("aux", "cop", "auxpass", "conj") and clause.head != clause:
        clause = clause.head
    return clause, inside


def _opens_on_a_supposition(clause: Any) -> bool:
    """"if", "unless", "when", "where": what follows is not told as so. "Because it's raining" tells that it is."""
    return any(child.i < clause.i and (child.tag_ == "WRB" or child.dep_ == "mark" and child.lower_ in ("if", "unless", "until", "whether"))
               for child in clause.children)


def is_supposed(text: str, start: int, end: int) -> bool:
    """Whether the claim is only supposed, or told of every such time: "if it's raining", "the sky looks grey when it snows"."""
    found = _claim_at(text, start, end)
    if found is None:
        return False
    clause, _inside = found
    return clause.dep_ in ("advcl", "ccomp", "relcl") and _opens_on_a_supposition(clause) or any(
        child.dep_ == "advcl" and _opens_on_a_supposition(child) for child in clause.children)


def is_put_elsewhere(text: str, start: int, end: int) -> bool:
    """Whether a time is told of another place or another moment: "it is morning in Tokyo", "after forty minutes it is 3:55"."""
    if is_supposed(text, start, end):
        return True
    found = _claim_at(text, start, end)
    if found is None:
        return False
    clause, inside = found
    return any(
        child.dep_ == "prep" and any(
            one.dep_ == "pobj" and (one.pos_ == "PROPN" or any(part.dep_ == "nummod" for part in one.children)) for one in child.children)
        for word in (clause, *inside) for child in word.children)


def _asks_the_state_of(word: Any) -> bool:
    """Whether the sentence asks how the thing is: "is it raining?", "what does the sky look like?". Why the sky is blue, and how a
    sensor works, are asked of what is taken as given, and "it's raining" is told."""
    sentence = word.sent
    if not sentence.text.rstrip().endswith("?"):
        return False
    root = sentence.root
    if any(child.lower_ == "why" or child.lower_ == "how" and root.pos_ == "VERB" for child in (root, *root.children)):
        return False
    return word == root or any(one.head == root and one.dep_ in ("nsubj", "nsubjpass", "acomp", "attr") for one in (word, *word.ancestors))


class WhatWasRaised:
    """What the person's message raised, and what she was given to read. No message raises nothing."""

    def __init__(self, request: str, given: Callable[[], str]) -> None:
        self._request, self._given = str(request or ""), given

    def told_a_time(self) -> bool:
        """Whether the message tells a time of day, so that one in the reply may be reckoned from it."""
        return bool(_A_TIME_TOLD.search(self._request))

    def named(self, thing: str) -> bool:
        """Whether the message named ``thing`` and did not ask how it is now."""
        from core.conversation.asks_about_the_world_now import asks_about_the_world_now

        document = english_grammar.parse(self._request) if self._request.strip() else None
        at = [word for word in document or () if _is(word.lower_, thing)]
        return bool(at) and (not any(map(_asks_the_state_of, at)) or asks_about_the_world_now(self._request) is False)

    def was_given(self, thing: str) -> bool:
        """Whether something she was given to read on this turn tells of ``thing``."""
        return any(_is(word, thing) for word in re.findall(r"[a-z]{3,}", self._given().lower()))


def _is(word: str, thing: str) -> bool:
    return word == thing.lower() or bool(matching_word_forms({thing.lower()}, {word}))


def is_of_a_kind(text: str, at: int) -> bool:
    """"A light sensor turns the lamp on": what is said of any of them reads none."""
    before = re.search(r"\b(\w+)\s+$", text[:at])
    return before is not None and before[1].lower() in ("a", "an", "any", "every", "each", "most", "some")
