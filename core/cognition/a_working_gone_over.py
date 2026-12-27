"""Going over somebody's working step by step: the first step that does not follow, or that there is none.

Each step is done again from the task, and what the step says is held against what comes of it. The steps before a wrong one were right, so
what a step should say never rests on a mistake. A step that says something nobody here can work out leaves the whole of it open: that a
working has no mistake takes knowing it of every step.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

__all__ = ["GoneOver", "asked_for_the_mistake"]

_STEP = re.compile(r"^[ \t]*([A-Z][a-z]+)[ \t]+(\d+)[ \t]*:[ \t]*(.*)$", re.MULTILINE)
_PAIRS = {"(": ")", "[": "]", "{": "}", "<": ">"}
_BRACKETS = "".join((*_PAIRS, *_PAIRS.values()))


class _NotReadError(Exception):
    """A step, or what is asked of the steps, that was not understood."""


@dataclass(frozen=True, slots=True)
class GoneOver:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


# ── brackets closed ────────────────────────────────────────────────────


def _brackets(said: str) -> list[str]:
    return re.findall(r"[()\[\]{}<>]", said)


@dataclass(slots=True)
class _Closing:
    """Brackets gone through one at a time, with those still open kept in a row."""

    given: list[str]
    at: int = 0
    held: list[str] = field(default_factory=list)

    def follows(self, step: str) -> bool:
        if not _brackets(step) and not re.search(r"\bstack\b|\bneed\b|\banswer\b|\bpop\b", step):
            return True
        if (kept := re.fullmatch(r"\s*(?:([()\[\]{}<>])\s*;\s*)?stack\s*:\s*(.*?)\s*", step)) is not None:
            if kept[1] is not None:
                if self.at >= len(self.given) or kept[1] != self.given[self.at]:
                    return False
                self._take(self.given[self.at])
            return self._is_held(kept[2])
        if self.at < len(self.given):
            # What is said on the way of what is to be done says nothing that could be wrong. That the end is reached could be.
            return not re.search(r"\bfinal|\banswer\b|\bpop\b", step)
        return all(self._says_rightly(part) for part in re.split(r"(?<=[.\w\"\])}>])\s+(?=So\b|The\b)", step) if part.strip())

    def _take(self, one: str) -> None:
        self.at += 1
        if one in _PAIRS:
            self.held.append(one)
        elif self.held and _PAIRS[self.held[-1]] == one:
            self.held.pop()
        else:
            raise _NotReadError(one)

    def _is_held(self, said: str) -> bool:
        found = _brackets(said)
        if not found and not re.search(r"\b(?:empty|nothing|none)\b", said):
            raise _NotReadError(said)
        return found == self.held

    def _says_rightly(self, part: str) -> bool:
        closing = [_PAIRS[one] for one in reversed(self.held)]
        found = _brackets(part)
        if re.search(r"\bneed(?!\s+to\b)|\banswer\b", part):
            return found == closing
        if re.search(r"\bpop\b", part):
            return found == self.held[::-1] or not found and (not self.held or "nothing" not in part)
        return self._is_held(part) if "stack" in part else not found


# ── words put in order ──────────────────────────────────────────────────


def _quoted(said: str) -> list[str]:
    return re.findall(r'"([^"]*)"', said)


def _nth_letter(word: str, at: int) -> str:
    """The letter that stands ``at`` places after the first, "" where the word has no more: only letters are letters in "o'clock"."""
    return "".join(one for one in word if one.isalpha())[at:at + 1]


def _place(word: str, at: int) -> int:
    return ord(letter) - 96 if (letter := _nth_letter(word, at)) else 0


@dataclass(slots=True)
class _Sorting:
    """Words put in order a letter at a time. ``kept`` is the order so far, with those that are still to be told apart together."""

    words: list[str]
    kept: list[list[str]] = field(default_factory=list)
    deep: dict[tuple[str, ...], int] = field(default_factory=dict)
    looked_at: tuple[list[str], int] = field(default_factory=lambda: ([], 0))

    def follows(self, step: str) -> bool:
        if re.search(r"\bletters?\b", step) and re.search(r'"\s*:', step):
            return self._letters(step)
        if "<" in step or re.search(r"\bhave\b.*\"", step):
            return self._order(step)
        if (last := re.search(r"\banswer is\b\s*:?\s*(.*?)\s*\.?$", step)) is not None:
            return re.findall(r"[^\s,\"]+", last[1]) == sorted(self.words, key=lambda word: [one for one in word if one.isalpha()])
        raise _NotReadError(step)

    def _letters(self, step: str) -> bool:
        from core.cognition.what_is_asked_of_words import _ORDINALS

        named = [_ORDINALS[one] for one in re.findall(r"[a-z]+", step.partition(":")[0].lower()) if one in _ORDINALS]
        told = re.findall(r'"([^"]+)"\s*:\s*(?:"([^"]*)"|[a-z ]*?)\s*\((\d+)\)', step)
        if not named or not told or len(set(named)) != 1:
            raise _NotReadError(step)
        at = named[0]
        group = _quoted(step[step.index("["):step.index("]")]) if "[" in step.partition(":")[0] and "]" in step else None
        waiting = next((one for one in self.kept if len(one) > 1), None) if self.kept else self.words
        # The first that still waits is the one to take: to go on to the next is to leave words that nobody has told apart.
        if waiting is None or group is not None and Counter(group) != Counter(waiting) or at != self.deep.get(tuple(sorted(waiting)), 0):
            return False
        self.looked_at = (waiting, at)
        if Counter(one for one, _, _ in told) != Counter(waiting):
            return False
        return all((letter, int(place)) == (_nth_letter(word, at), _place(word, at)) for word, letter, place in told)

    def _order(self, step: str) -> bool:
        waiting, at = self.looked_at
        if not waiting:
            raise _NotReadError(step)
        groups: dict[str, list[str]] = {}
        for word in waiting:
            groups.setdefault(_nth_letter(word, at), []).append(word)
        parted = [groups[letter] for letter in sorted(groups)]
        place = next((where for where, one in enumerate(self.kept) if one is waiting), None)
        whole = parted if place is None else [*self.kept[:place], *parted, *self.kept[place + 1:]]
        first, _, hence = re.sub(r"^[^:]*:", "", step, count=1).partition("Hence") if place is not None else (step.partition(":")[2], "", "")
        first = first.partition(" for the ")[0]
        if not self._says(first, parted, at) or hence and not self._says(hence, whole, None):
            return False
        for one in parted:
            self.deep[tuple(sorted(one))] = at + 1
        self.kept, self.looked_at = whole, ([], 0)
        return True

    @staticmethod
    def _says(said: str, groups: Sequence[Sequence[str]], at: int | None) -> bool:
        parts = said.split("<")
        if len(parts) != len(groups):
            return False
        for part, group in zip(parts, groups, strict=True):
            if Counter(_quoted(part)) != Counter(group):
                return False
            if at is not None and (number := re.search(r"\((\d+)\)", part)) and int(number[1]) != _place(group[0], at):
                return False
        return True


# ── what is asked ──────────────────────────────────────────────────────


def _the_task(before: str) -> Iterator[Callable[[str], bool]]:
    """What goes over the steps of the task that is told before them: each that can take it."""
    if (given := re.search(r":[ \t]*((?:[()\[\]{}<>][ \t]*){2,})\s*$", before)) is not None:
        yield _Closing(_brackets(given[1])).follows
    if (listed := re.search(r"\b[Ss]ort\b[^:\n]*:(?:\s*[Ll]ist\s*:)?[ \t]*([a-z][a-z' \t,-]*?)\s*$", before)) is not None:
        yield _Sorting(re.findall(r"[a-z][a-z'-]*", listed[1])).follows


def _asks_for_the_first(question: str) -> str | None:
    """What to say where there is no mistake, for a question that asks for the number of a step that is one; None where it asks something else."""
    from core.language.what_a_word_names import names_a_kind_of

    nouns = {one.lower() for one in re.findall(r"[A-Za-z]+", question)}
    if not any(names_a_kind_of(one, "mistake") for one in nouns) or not nouns & {"number", "which", "first"}:
        return None
    none = re.search(r'"([^"]+)"\s+if\s+there\s+(?:is|are)\s+no', question)
    return none[1] if none else "No"


def asked_for_the_mistake(text: str) -> GoneOver | None:
    """The first step of a working that does not follow, where that is what ``text`` asks for."""
    steps = [(hit, int(hit[2])) for hit in _STEP.finditer(text)]
    if len(steps) < 2 or [number for _, number in steps] != list(range(steps[0][1], steps[0][1] + len(steps))) or len({hit[1] for hit, _ in steps}) != 1:
        return None
    question = text[steps[-1][0].end():].strip()
    if (none := _asks_for_the_first(question)) is None:
        return None
    for follows in _the_task(text[:steps[0][0].start()]):
        try:
            wrong = next((number for hit, number in steps if not follows(hit[3])), None)
        except _NotReadError:
            continue
        start = text.index(question, steps[-1][0].end())
        how = "Every step follows from those before it." if wrong is None else f"{steps[0][0][1]} {wrong} is the first that does not follow from those before it."
        return GoneOver((((start, start + len(question)), none if wrong is None else str(wrong)),), how)
    return None
