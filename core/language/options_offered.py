"""The answers a text offers to choose from, one to a line and each under its own letter or number: "(A) the red one"."""
from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Offered", "Option", "options_offered"]

_ONE = re.compile(r"^[ \t]*(?:\(([A-Za-z]|\d{1,2})\)|([A-Za-z]|\d{1,2})[.):])[ \t]+(\S.*?)[ \t]*$")


@dataclass(frozen=True, slots=True)
class Option:
    label: str
    says: str


@dataclass(frozen=True, slots=True)
class Offered:
    """The options, and where the lines they stand on begin and end, a heading such as "Options:" with them."""

    options: tuple[Option, ...]
    span: tuple[int, int]

    def that_says(self, answer: str) -> Option | None:
        """The one option that says ``answer``, whatever article and capitals it is written with."""
        found = [option for option in self.options if _plain(option.says) == _plain(answer)]
        return found[0] if len(found) == 1 else None


def _plain(words: str) -> str:
    return re.sub(r"^(?:the|an?)\s+", "", " ".join(words.casefold().split()).rstrip(" ."))


def options_offered(text: str) -> Offered | None:
    """The one list of options in ``text``, labelled in order from the first letter or from 1; None where there is none."""
    runs: list[list[tuple[Option, int, int]]] = []
    at = 0
    heading: tuple[int, int] | None = None
    for line in text.splitlines(keepends=True):
        hit = _ONE.match(line.rstrip("\r\n"))
        label = (hit[1] or hit[2]) if hit else ""
        run = runs[-1] if runs else []
        follows = bool(run) and run[-1][2] == at and label == _next(run[-1][0].label)
        if hit and (follows or label in ("A", "a", "1")):
            if not follows:
                runs.append([])
            runs[-1].append((Option(label, hit[3]), heading[0] if not follows and heading and heading[1] == at else at, at + len(line)))
        heading = (at, at + len(line)) if re.fullmatch(r"\s*[A-Za-z ]{3,30}:\s*", line) else None
        at += len(line)
    lists = [run for run in runs if len(run) > 1]
    if len(lists) != 1:
        return None
    run, = lists
    return Offered(tuple(option for option, _, _ in run), (run[0][1], run[-1][2]))


def _next(label: str) -> str:
    return str(int(label) + 1) if label.isdigit() else chr(ord(label) + 1)
