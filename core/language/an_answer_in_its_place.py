"""Puts an answer her own solvers found into the place a request leaves for it.

Of 30 practice puzzles about shapes she had 28 right on 27 December 2026 and wrote "(E) only 1." for each, where the request had asked for
"The answer is:" and the letter alone. What reads the place itself is in `the_place_for_the_answer`, which needs no grammar.
"""
from __future__ import annotations

import re

from core.language.options_offered import option_written_out, options_offered
from core.language.the_place_for_the_answer import place_for_the_answer, the_value, words_before_the_answer

__all__ = ["answer_alone", "in_its_place"]


def answer_alone(request: str, found: str) -> str:
    """What ``found`` gives as the answer, bare: the letter of the option it names, or itself where it is no sentence."""
    from core.language.english_grammar import parse

    said = found.strip().removesuffix(".").strip()
    if (label := re.match(r"\(\w{1,2}\)(?=\s)", said)) is not None:
        return "" if option_written_out(request, said) is None else label[0]
    if len(named := set(re.findall(r"\((\w{1,2})\)", said))) == 1 and (offered := options_offered(request)) is not None and any(
            option.label in named for option in offered.options):
        return f"({named.pop()})"  # "Ann has the kite, which is option (B)."
    if (value := the_value(found)) is not None:
        return value
    if (listed := [part.strip() for part in said.split(",")])[1:] and all(part and len(part.split()) < 4 and part in request for part in listed):
        return said
    grammar = None if not said or "\n" in said else parse(said)
    tells = grammar is None or any("Fin" in word.morph.get("VerbForm") for word in grammar)
    return "" if tells else said


def in_its_place(request: str, found: str, *, short: str = "") -> str | None:
    """The value ``found`` tells of, in the place ``request`` leaves for it. "" where nothing has to be added: no place is left, or
    ``found`` has it filled. None where it leaves one, or quotes the words that go before the answer, and ``found`` holds nothing to put
    there: a sentence is not what was asked for, nor is nothing. ``short`` is the answer alone, where whoever found it says so."""
    place = place_for_the_answer(request)
    if not place and (words := words_before_the_answer(request)) and words not in found:
        given = short or answer_alone(request, found)
        return f"{words} {given}" if given else None
    if not place or place[:-1] in found.replace(place, ""):
        return ""
    value = short or the_value(found)
    return None if value is None else f"{place[:-1]}{value}}}"
