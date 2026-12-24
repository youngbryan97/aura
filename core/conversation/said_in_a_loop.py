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
from collections.abc import Callable

__all__ = ["asked_for_so_many_times", "goes_round_in_a_loop", "without_starting_over", "without_the_extra_rounds"]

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


_BETWEEN_PARAGRAPHS = re.compile(r"\n\s*\n")
#: A paragraph headed by a name: "**Homemade Hoverbike** was", "### Homemade Hoverbike".
_HEADED = re.compile(r"\s*(?:#+\s+\S|(\*\*|__)(?=\S).+?\1)")
#: How many opening words two paragraphs share where the second is the first begun again.
_BEGUN_ALIKE = 5


def _paragraphs(text: str) -> list[tuple[int, int, str]]:
    """Where each paragraph starts and ends, and its words, where a formula or a block of code is one word: the same word wherever the
    same one stands."""
    from core.conversation.escaped_controls import maths_blocks

    whole = list(maths_blocks(text))
    whole += [one.span() for one in re.finditer(r"```.*?(?:```|\Z)", text, re.DOTALL)
              if not any(start < one.end() and one.start() < end for start, end in whole)]
    breaks = [one.span() for one in _BETWEEN_PARAGRAPHS.finditer(text)
              if not any(start < one.end() and one.start() < end for start, end in whole)]
    names: dict[str, str] = {}
    found = []
    for at, end in zip([0, *(after for _, after in breaks)], [*(before for before, _ in breaks), len(text)], strict=True):
        words = text[at:end]
        for start, stop in sorted((one for one in whole if at <= one[0] and one[1] <= end), reverse=True):
            inside = "".join(text[start:stop].split()).strip("$\\[]().,")
            words = f"{words[:start - at]} {names.setdefault(inside, f'formula{len(names)}')} {words[stop - at:]}"
        found.append((at, end, words))
    return found


def without_starting_over(text: str, is_a_text: Callable[[], bool | None] = lambda: False) -> str:
    """A reply without what it says over again from its beginning, and without a paragraph it has just begun and begins again.

    LIVE 8 November 2026: her answer to "So what did you think of all three?" went through the three and then began again in the
    words of its own first paragraph; and "**Homemade Hoverbike** was the opposite energy" stood straight before "**Homemade
    Hoverbike** was the opposite register".

    LIVE 24 December 2026: a line of working is most of the line above it by its nature, so a finished solution of 986 characters
    was cut at "Therefore," and sent to be repaired. 419 of 7,500 published solutions lost lines so, and 48 of 541 published
    replies to instructions lost a verse, a case or an ending. What follows a real restart is nearly all old. A formula is one
    word, and a text that somebody asked for (``is_a_text``) may come back to its first verse.
    """
    from core.brain.llm.mlx_worker_surface_quality import (
        A_REPEAT_SHARES,
        A_REPLY_HAS_RUNS,
        _runs_of_words,
    )

    def mostly(some: set[tuple[str, ...]], old: set[tuple[str, ...]]) -> bool:
        return len(some) >= A_REPLY_HAS_RUNS and len(some & old) >= A_REPEAT_SHARES * len(some)

    body = str(text or "")
    paragraphs = _paragraphs(body)
    runs = [_runs_of_words(words) for _, _, words in paragraphs]
    first = next((at for at, one in enumerate(runs) if len(one) >= A_REPLY_HAS_RUNS), len(runs))
    for at in range(first + 1, len(runs)):
        if mostly(runs[at], runs[first]) and mostly(set().union(*runs[at:]), set().union(*runs[:at])) and not is_a_text():
            body, paragraphs = body[:paragraphs[at][0]].rstrip(), paragraphs[:at]
            break
    opening = [re.findall(r"[a-z0-9']+", words.lower())[:_BEGUN_ALIKE] for _, _, words in paragraphs]
    for at in range(len(paragraphs) - 1, 0, -1):
        if opening[at] == opening[at - 1] and len(opening[at]) == _BEGUN_ALIKE and _HEADED.match(paragraphs[at][2]):
            after = paragraphs[at + 1][0] if at + 1 < len(paragraphs) else len(body)
            body = body[:paragraphs[at][0]] + body[after:]
    return body.rstrip() if body != str(text or "") else body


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
