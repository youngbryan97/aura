"""Whether a problem is one a procedure was proven on, read from how it is worded.

A procedure is kept when it agreed with every known answer of its kind
(core/learning/procedures_from_solved_examples.py). That proves it for the
kind, and a request near the kind can still ask something else: one rule
changed, one left out, a "not" put in. From 14 December 2026 every kept answer
therefore had to be reached again by a checker that works on the request
itself. Few kinds have one, so a plan she worked out rightly in 0.1 seconds
was thrown away and her model spent four minutes on the same problem.

What the known problems cover can be read off them. Nothing in a request is new
to the proof when

* every two words that stand together in it stand together in some known problem;
* so does every run of three, once the words that vary from problem to problem
  are written as one sign;
* every line that all the known problems have is there, in their order.

Measured on 22 December 2026 over 45 of the 47 kinds she keeps, on problems no
procedure had been checked on (the other two kinds have none left): 7,334 of
8,118 were covered. Of those, 1,085 were put to her procedures and graded, and
all 1,085 answers were right. Of 31,335 with one thing changed, 8 were taken
for covered: four had a word changed inside a worked example, three had
another colour of block, and one said "and" where the kind says "times".
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import Any

__all__ = ["Wording"]

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:'[^\W\d_]+)?|\n|[^\w\s]|_")
_BREAK = re.compile(r"\s*\n\s*")
#: What stands before the first word, after the last, for any number, and for a word that varies.
_OPENS, _CLOSES, _NUMBER, _VARIES = "<open>", "<close>", "<number>", "<varies>"


@lru_cache(maxsize=8)  # one request is held up to every kind she keeps
def _words(text: str) -> tuple[str, ...]:
    said = (_NUMBER if token[0].isdigit() else token.lower() for token in _TOKEN.findall(_BREAK.sub("\n", text.strip())))
    return (_OPENS, *said, _CLOSES)


def _lines(text: str) -> list[str]:
    return [" ".join(_words(line)[1:-1]) for line in _BREAK.sub("\n", text.strip()).split("\n")]


def _follows(within: Sequence[str], lines: Sequence[str]) -> bool:
    """Whether ``lines`` are all in ``within``, in this order, as many times as they are given."""
    left = iter(within)
    return all(any(one == line for one in left) for line in lines)


def _shared(first: Sequence[str], second: Sequence[str]) -> list[str]:
    """The longest run of lines, gaps allowed, that both have in the same order."""
    rows, columns = len(first), len(second)
    longest = [[0] * (columns + 1) for _ in range(rows + 1)]
    for i in range(rows - 1, -1, -1):
        for j in range(columns - 1, -1, -1):
            longest[i][j] = (longest[i + 1][j + 1] + 1 if first[i] == second[j]
                             else max(longest[i + 1][j], longest[i][j + 1]))
    both, i, j = [], 0, 0
    while i < rows and j < columns:
        if first[i] == second[j]:
            both.append(first[i])
            i, j = i + 1, j + 1
        elif longest[i + 1][j] >= longest[i][j + 1]:
            i += 1
        else:
            j += 1
    return both


@dataclass(frozen=True)
class Wording:
    """How the known problems of one kind are worded."""

    #: The words every one of them has. The rest vary from problem to problem.
    always: frozenset[str] = frozenset()
    pairs: frozenset[tuple[str, ...]] = frozenset()
    runs: frozenset[tuple[str, ...]] = frozenset()
    #: The lines every one of them has, in order.
    lines: tuple[str, ...] = ()
    known: int = field(default=0, compare=False)

    @classmethod
    def of(cls, problems: Sequence[str]) -> Wording:
        if not problems:
            return cls()
        said = [_words(problem) for problem in problems]
        always = frozenset(set.intersection(*(set(words) for words in said)))
        shared = _lines(problems[0])
        for problem in problems[1:]:
            lines = _lines(problem)
            if shared and not _follows(lines, shared):
                shared = _shared(shared, lines)
        wording = cls(always=always, pairs=frozenset(pair for words in said for pair in zip(words, words[1:], strict=False)),
                      lines=tuple(shared), known=len(problems))
        return cls(always=always, pairs=wording.pairs, lines=wording.lines, known=wording.known,
                   runs=frozenset(run for words in said for run in wording._runs(words)))

    @cached_property
    def _vary(self) -> frozenset[str]:
        return frozenset(word for pair in self.pairs for word in pair) - self.always

    def _runs(self, words: Sequence[str]) -> list[tuple[str, ...]]:
        written = [_VARIES if word in self._vary else word for word in words]
        return list(zip(written, written[1:], written[2:], strict=False))

    def new_in(self, request: str) -> str:
        """The first thing in ``request`` the known problems do not have, in words; empty when they cover all of it."""
        if not self.known:
            return "no known problem says how this kind is worded"
        words = _words(request)
        for pair in zip(words, words[1:], strict=False):
            if pair not in self.pairs:
                return f"no known problem has {' '.join(pair)!r}"
        for run, as_said in zip(self._runs(words), zip(words, words[1:], words[2:], strict=False), strict=True):
            if run not in self.runs:
                return f"no known problem has {' '.join(as_said)!r}"
        lines = _lines(request)
        if not _follows(lines, self.lines):
            missing = next((line for line in self.lines if line not in lines), "a line of theirs in its place")
            return f"every known problem has {missing!r}"
        return ""

    def to_json(self) -> dict[str, Any]:
        return {"always": sorted(self.always), "pairs": sorted(" ".join(pair) for pair in self.pairs),
                "runs": sorted(" ".join(run) for run in self.runs), "lines": list(self.lines), "known": self.known}

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> Wording:
        return cls(always=frozenset(value["always"]), pairs=frozenset(tuple(pair.split(" ")) for pair in value["pairs"]),
                   runs=frozenset(tuple(run.split(" ")) for run in value["runs"]), lines=tuple(value["lines"]),
                   known=int(value["known"]))
