"""Whether a reply is going round in a loop, and the reply with the extra rounds taken out.

A text that has parts says some things more than once: "Why it matters now:" stands under each month of a guide, a chorus
comes back after each verse, a proof says "This is a contradiction." for each case, and "1." opens each of its lists. A
reply that is stuck says the same again with nothing between, or says little else.

LIVE 23 December 2026: any sentence that stood three times anywhere in a reply was taken for a loop, its later copies were
deleted, and what was left was joined into one line. A finished answer of 7,437 characters was sent as 5,172 with no line
break in it. Of 625 published solutions to MATH problems 13 would have lost lines in the same way, and of 541 published
replies to instructions 32.
"""
from __future__ import annotations

import re
from collections import Counter

__all__ = ["asked_for_so_many_times", "goes_round_in_a_loop", "without_the_extra_rounds"]

_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
#: Said, said again, and said once more: twice can be emphasis.
_ROUNDS = 3


def _said(text: str) -> list[tuple[str, int, int]]:
    """Each sentence or line with where it stands, as it is compared: its words without case or marks. One with no letter in
    it, such as a list number or a line of a sum, says nothing that could be said again."""
    found, at = [], 0
    for end, following in [(match.start(), match.end()) for match in _BOUNDARY.finditer(text)] + [(len(text), len(text))]:
        words = " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text[at:end].lower()))
        if re.search(r"[^\W\d_]", words):
            found.append((words, at, end))
        at = following
    return found


def _rounds_with_nothing_between(said: list[str]) -> set[int]:
    """The places of every round after the first, where one sentence or several in a row are said three times running."""
    extra: set[int] = set()
    for long in range(1, len(said) // _ROUNDS + 1):
        at = 0
        while at + long * _ROUNDS <= len(said):
            block, rounds = said[at:at + long], 1
            while said[at + long * rounds:at + long * (rounds + 1)] == block:
                rounds += 1
            # One word three times ("Ha! Ha! Ha!") is a way of saying it, unless the reply says little else.
            if rounds >= _ROUNDS and (long > 1 or " " in block[0]):
                extra.update(range(at + long, at + long * rounds))
                at += long * rounds
            else:
                at += 1
    return extra


def _little_else(said: list[str]) -> set[int]:
    """The later copies of a sentence said three times or more, where its copies are most of the words in the reply."""
    size = {one: len(one.split()) for one in said}
    whole = sum(size[one] for one in said)
    stuck = {one for one, times in Counter(said).items() if times >= _ROUNDS and 2 * times * size[one] > whole}
    seen: set[str] = set()
    extra: set[int] = set()
    for at, one in enumerate(said):
        if one in stuck and one in seen:
            extra.add(at)
        seen.add(one)
    return extra


def _extra_rounds(text: str) -> list[tuple[int, int]]:
    said = _said(text)
    words = [one for one, _start, _end in said]
    return [said[at][1:] for at in sorted(_rounds_with_nothing_between(words) | _little_else(words))]


def goes_round_in_a_loop(text: str) -> bool:
    return bool(_extra_rounds(str(text or "")))


def without_the_extra_rounds(text: str) -> str:
    """The reply with each extra round cut out where it stands. Every other character is as she wrote it."""
    body = str(text or "")
    for start, end in reversed(_extra_rounds(body)):
        after = re.compile(r"\s*").match(body, end).end()
        before = len(body[:start].rstrip())
        # The gap that is kept is the wider one, so a paragraph that ended here still ends.
        gap = max(body[before:start], body[end:after], key=lambda one: (one.count("\n"), len(one)))
        body = body[:before] + (gap if before and after < len(body) else "") + body[after:]
    return body.strip()


def asked_for_so_many_times(request: str) -> bool:
    """"Write the line ten times", "say it again and again": what comes back in the reply is what was asked for. "Three times
    the number" is a product."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import requested_predicates

    document = parse(str(request or ""))
    if document is None:
        return False
    asked = requested_predicates(document)
    return any(document[at].lemma_.lower() == "repeat" for at in asked) or any(
        word.lemma_.lower() == "time" and word.dep_ == "npadvmod" and any(child.dep_ == "nummod" for child in word.children)
        and any(above.i in asked for above in word.ancestors)
        for word in document)
