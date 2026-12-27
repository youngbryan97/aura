"""An alphabet a text makes up, by listing its letters or by saying how it differs from the usual one: "with q first", "b and k trade places".

The sentence that tells it is read by its grammar. Every letter in it has to be moved somewhere, and what else the sentence says may only
speak of alphabets, letters and their order. What is then asked is put to the reader of words in order (what_is_asked_of_words.py).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

__all__ = ["alphabet_told", "what_is_asked_of_it"]

_USUAL = "abcdefghijklmnopqrstuvwxyz"
_LISTED = re.compile(r"(?<![A-Za-z])[A-Za-z](?:\s*(?:,|<|→|\s)\s*[A-Za-z](?![A-Za-z])){6,}")
_MARKS = {"comma": ", ", "space": " ", "semicolon": "; ", "line": "\n", "newline": "\n", "hyphen": "-", "dash": "-"}


def _letters_in(read: Any) -> list[Any]:
    """The letters a sentence names as letters: "a and h", and no article."""
    named = [one for one in read if len(one.text) == 1 and one.text.isalpha() and one.lower_ != "i"]
    # An article stands before what it goes with, and a letter before "and", a verb or a stop.
    named = [one for one in named if one.lower_ != "a" or one.i + 1 >= len(read) or not (one.pos_ == "DET" and read[one.i + 1].pos_ in ("NOUN", "ADJ", "ADV", "PROPN", "VERB")
             and read[one.i + 1].dep_ not in ("ROOT", "relcl", "ccomp", "advcl", "acl", "aux", "auxpass"))]
    return sorted([*named, *(one for one in read if one.text in ("i", "I") and one.dep_ not in ("nsubj", "nsubjpass") or one.text == "i")], key=lambda one: one.i)


def _which_end(words: Sequence[Any]) -> int | None:
    """0 where ``words`` speak of the front of something, -1 of its end, None where they speak of neither or of both."""
    from core.language.what_a_word_names import names_a_kind_of, opposites

    lemmas = {one.lemma_.lower() for one in words}
    front = bool(lemmas & {"first", *(opposites("last") or ())}) or any(names_a_kind_of(one, "beginning") for one in lemmas)
    back = bool(lemmas & {"last", *(opposites("first") or ())}) or any(names_a_kind_of(one, "end") and one != "letter" for one in lemmas)
    return None if front == back else 0 if front else -1


def _trade_places(words: Sequence[Any]) -> bool:
    from core.language.what_a_word_names import an_act_of

    return any(one.pos_ in ("VERB", "NOUN", "ADJ") and an_act_of(one.lemma_.lower(), most=0, swap=0, exchange=0, exchange_=0, interchange=0, trade=0, switch=0)
               or one.pos_ in ("VERB", "ADJ") and an_act_of(one.lemma_.lower(), most=1, change_by_reversal=0, exchange=1) for one in words)


def _clauses(read: Any, letters: Sequence[Any]) -> list[tuple[list[Any], list[Any]]]:
    """The letters that are spoken of together, each run with the words up to the next."""
    runs: list[list[Any]] = []
    for one in letters:
        between = read[runs[-1][-1].i + 1:one.i] if runs else []
        if runs and all(word.lower_ in (",", "and", "&", "then", "with") for word in between):
            runs[-1].append(one)
        else:
            runs.append([one])
    stops = [run[0].i for run in runs[1:]] + [len(read)]
    return [(run, list(read[run[-1].i + 1:stop])) for run, stop in zip(runs, stops, strict=True)]


def alphabet_told(sentence: str) -> str | None:
    """The letters of the alphabet ``sentence`` tells of, in their order; None where it tells of none or was not read."""
    from core.language.english_grammar import parse

    if not re.search(r"\balphabet", sentence, re.IGNORECASE):
        return None
    if listed := _LISTED.search(sentence):
        letters = "".join(re.findall(r"[a-z]", listed[0].lower()))
        return letters if len(set(letters)) == len(letters) else None
    if (read := parse(" ".join(sentence.split()))) is None or not (letters := _letters_in(read)):
        return None
    order = _USUAL
    for run, after in _clauses(read, letters):
        named = [one.lower_ for one in run]
        if len(set(named)) != len(named) or not after:
            return None
        end = _which_end(after)
        if _trade_places(after) and len(named) == 2 and end is None:
            order = order.translate(str.maketrans({named[0]: named[1], named[1]: named[0]}))
        elif end is not None and not _trade_places(after):
            left = "".join(one for one in order if one not in named)
            order = "".join(named) + left if end == 0 else left + "".join(named)
        else:
            return None
    return order


def what_is_asked_of_it(question: str) -> tuple[str, str | None] | None:
    """``question`` with the alphabet that was told spoken of as the usual one is, and what is to stand between the words of the answer,
    where it says. None where it was not read."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import an_act_of

    head, colon, given = question.partition(":")
    if (read := parse(head)) is None:
        return None
    apart, out = None, set()
    for one in read:
        if one.pos_ == "VERB" and one.i and an_act_of(one.lemma_.lower(), most=1, separate=0, divide=0, separate_=0, delimit=0):
            marks = [word for word in one.subtree if word.lemma_.lower() in _MARKS]
            if len(marks) != 1:
                return None
            apart = _MARKS[marks[0].lemma_.lower()]
            out |= {word.i for word in one.subtree if word.i >= one.i} | ({one.i - 1} if read[one.i - 1].lower_ in ("and", ",") else set())
    alphabet = [one for one in read if one.lemma_.lower() == "alphabet" and one.i not in out]
    if len(alphabet) != 1:
        return None
    phrase = alphabet[0]
    while phrase.head.i != phrase.i and (phrase.head.pos_ in ("ADP", "SCONJ") or phrase.head.lower_ in ("using", "according", "order", "ordering", "following")):
        phrase = phrase.head
    span = {word.i for word in phrase.subtree if min(phrase.i, alphabet[0].i) <= word.i <= alphabet[0].i or word.i < alphabet[0].i and word.i >= phrase.left_edge.i}
    words = [("in alphabetical order" if one.i == min(span) else "") if one.i in span else one.text for one in read if one.i not in out]
    return " ".join(word for word in words if word) + colon + given, apart
