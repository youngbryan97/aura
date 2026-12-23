"""Bounded alternative spellings with original offsets for pure readers.

The downstream grammar supplies its own terminals. Numbers, operators,
short words and unrecognized tokens do not disappear. A syntactic
candidate grants no authority to invoke a tool.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product
from math import prod

from core.language.measured_speech import measured_speech

_WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|[+-]?[0-9]{1,12}|[(),.?!:;]|\s+")


def one_edit(left: str, right: str) -> bool:
    """One adjacent transposition, substitution, insertion or deletion."""
    if left == right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) > len(right):
        left, right = right, left
    i = next((i for i, x in enumerate(left) if right[i] != x), len(left))
    if len(left) != len(right):
        return left[i:] == right[i + 1:]
    return left[i + 1:] == right[i + 1:] or (
        left[i:i + 2] == right[i:i + 2][::-1] and left[i + 2:] == right[i + 2:]
    )


@dataclass(frozen=True, slots=True)
class Wording:
    words: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]
    corrections: tuple[tuple[int, int, str], ...]

    def span(self, start: int, stop: int) -> tuple[int, int]:
        return self.spans[start][0], self.spans[stop - 1][1]


def wordings(text: str, terminals: frozenset[str], *, editable: frozenset[str]) -> tuple[Wording, ...]:
    """Retain all possibilities inside the budget, never a truncated ranking."""
    if not editable <= terminals:
        raise ValueError("Correction targets must be grammatical terminals.")
    speech = measured_speech(text)
    alternatives = []
    spans = []
    originals = []
    cursor = 0
    changed = 0
    while cursor < len(text):
        match = _WORD.match(speech.text, cursor)
        if match is None:
            raise ValueError("Unconsumed character in question.")
        cursor = match.end()
        if match[0].isspace():
            continue
        word = match[0].lower()
        if len(spans) >= 100 or len(word) > 40:
            raise ValueError("The request exceeds the word budget.")
        originals.append(word)
        spans.append(match.span())
        choices = (word,)
        if word not in terminals and word.isalpha() and len(word) >= 3:
            edits = tuple(sorted(item for item in editable if one_edit(word, item)))
            if edits:
                changed += 1
                choices = edits
        alternatives.append(choices)
    if changed > 3 or prod(map(len, alternatives)) > 8:
        raise ValueError("Too many potential corrections.")
    return tuple(
        Wording(words, tuple(spans), tuple(
            (*spans[i], word) for i, word in enumerate(words) if originals[i] != word
        ))
        for words in product(*alternatives)
    )
