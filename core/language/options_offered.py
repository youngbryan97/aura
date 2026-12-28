"""The answers a text offers to choose from, one to a line and each under its own letter or number: "(A) the red one"."""
from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Offered", "Option", "names_an_option", "option_written_out", "options_offered"]

_ON_ITS_OWN_LINE = re.compile(r"^[ \t]*[-*\u2022][ \t]+(\S.*?)[ \t]*$")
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

    def labelled(self, given: str) -> Option | None:
        """The option ``given`` names by its label, however the label is set: "(B)", "b", "**B**", "B)"."""
        label = given.strip(" \t*_`()[].:").casefold()
        return next((option for option in self.options if option.label.casefold() == label), None)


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


def option_written_out(text: str, given: str) -> Option | None:
    """The option ``given`` is, label and words, as a line of ``text`` has it: "(E) only 1". It is found beside other lists as well, where
    a text numbers what its options speak of."""
    wanted = _ONE.match(given.strip())
    if wanted is None:
        return None
    for hit in filter(None, map(_ONE.match, text.splitlines())):
        if (hit[1] or hit[2]) == (wanted[1] or wanted[2]) and _plain(hit[3]) == _plain(wanted[3]):
            return Option(hit[1] or hit[2], hit[3])
    return None


def names_an_option(text: str, given: str) -> bool:
    """Whether ``given`` is one of the answers ``text`` offers: by its label, or word for word where they stand one under another
    with a dash before each ("- Yes", "- No")."""
    offered = options_offered(text)
    if offered is not None and offered.labelled(given) is not None:
        return True
    lines = [hit and _plain(hit[1]) for hit in map(_ON_ITS_OWN_LINE.match, text.splitlines())]
    said = _plain(given)
    return bool(said) and any(line == said and (at and lines[at - 1] or lines[at + 1:at + 2] and lines[at + 1])
                              for at, line in enumerate(lines))


def _next(label: str) -> str:
    return str(int(label) + 1) if label.isdigit() else chr(ord(label) + 1)
