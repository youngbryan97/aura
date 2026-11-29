"""How well a program is written, measured: what makes it harder to read and to change, counted in its own code.

Bryan, 29 November 2026: "How can a mend be better. More sophisticated. Deeper. More polished." A program that holds every check
can still be hard to change: one function that does everything, the same lines written three times, numbers whose meaning is
nowhere but in the writer's head, conditions inside conditions. Each of those is counted here, as the code-quality tools count
them (function length, duplicated lines, magic numbers, nesting depth), and nothing here says what good code is beyond that.
What is written better is kept only where every check that held still holds and none of these is worse
(core/making/maker.py, written_better).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

__all__ = ["Written", "how_well_written", "what_to_write_better"]

#: The numbers that say nothing by themselves of what they are: nothing, one, two, a half, and less one (as the no-magic-numbers
#: rules of ESLint and Pylint let pass).
_PLAIN = {0.0, 1.0, 2.0, 0.5, -1.0}
#: A line that only gives a name to something there already, as `const h = s.hedgehog;`: no work is done in it twice.
_A_NAME = re.compile(r"(?:const|let|var)\s+[\w$]+\s*=\s*[\w$.\[\]]+;?")
#: A number written in code: not part of a name, a colour or a string.
_NUMBER = re.compile(r"(?<![\w$.#'\"])-?\d+(?:\.\d+)?(?![\w$])")
_STRING = re.compile(r"(\"|'|`)(?:\\.|(?!\1).)*\1", re.S)
_COMMENT = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")


@dataclass(frozen=True)
class Written:
    """What makes a program harder to read and to change, each counted."""

    #: The lines of its longest function, and which it is.
    longest: int
    longest_is: str
    #: Lines written more than once, each counted for every time after the first.
    repeated: int
    #: Numbers with no name in how it goes (its state names those it begins with; where things are drawn is where they are).
    unnamed: int
    #: How many blocks deep its deepest line is.
    deepest: int

    def as_good_as(self, other: Written) -> bool:
        """Whether nothing of this is worse than of the other."""
        return self.longest <= other.longest and self.repeated <= other.repeated and self.unnamed <= other.unnamed and self.deepest <= other.deepest

    def better_than(self, other: Written) -> bool:
        """Whether nothing of this is worse than of the other, and something is better."""
        return self.as_good_as(other) and (self.longest, self.repeated, self.unnamed, self.deepest) != (
            other.longest, other.repeated, other.unnamed, other.deepest)

    def said(self) -> str:
        return (f"its longest function, {self.longest_is}, is {self.longest} lines; {self.repeated} lines are written again; "
                f"{self.unnamed} numbers have no name; its deepest line is {self.deepest} blocks in")


def _bare(code: str) -> str:
    return _STRING.sub('""', _COMMENT.sub("", code))


def _worked(row: str) -> bool:
    """Whether a line does work that would be done again were it written again: long enough to, and more than a brace or a name."""
    return len(row) >= 20 and not re.fullmatch(r"[{}()\[\];,\s]*", row) and not _A_NAME.fullmatch(row)


def _how_it_goes(functions: dict[str, str]) -> set[str]:
    """The functions how it goes is worked out in: what each event does, its score and its end, and all they call. A number in
    how it goes (a speed, a size things touch at, a time) means something; one in how it is drawn is most often where it is."""
    edge = [name for name in ("update", "score", "over", "derived") if name in functions]
    seen = set(edge)
    while edge:
        for called in re.findall(r"\b(?:this|PROGRAM|P)\s*\.\s*([A-Za-z_$][\w$]*)\s*\(", _bare(functions[edge.pop()])):
            if called in functions and called not in seen:
                seen.add(called)
                edge.append(called)
    return seen


def how_well_written(functions: dict[str, str]) -> Written:
    """What makes a program's functions harder to read and to change, each counted."""
    longest, longest_is, lines, unnamed, deepest = 0, "", Counter(), 0, 0
    goes = _how_it_goes(functions)
    for name, code in functions.items():
        bare = _bare(code)
        rows = [row.strip() for row in bare.splitlines() if row.strip()]
        if len(rows) > longest:
            longest, longest_is = len(rows), name
        lines.update(row for row in rows if _worked(row))
        if name in goes:
            unnamed += sum(1 for number in _NUMBER.findall(bare) if float(number) not in _PLAIN)
        depth = 0
        for c in bare:
            depth += c == "{"
            depth -= c == "}"
            deepest = max(deepest, depth)
    return Written(longest, longest_is, sum(n - 1 for n in lines.values() if n > 1), unnamed, deepest)


def what_to_write_better(functions: dict[str, str]) -> str:
    """What of it is written least well, said where it is: the longest function, the lines written again, and the numbers with
    no name, each with where it stands."""
    measured = how_well_written(functions)
    told = [f"Measured: {measured.said()}."]
    counts = Counter()
    where: dict[str, str] = {}
    for name, code in functions.items():
        for row in (r.strip() for r in _bare(code).splitlines()):
            if _worked(row):
                counts[row] += 1
                where.setdefault(row, name)
    again = [f"{row[:100]} (first in {where[row]}, {n} times)" for row, n in counts.most_common(4) if n > 1]
    if again:
        told.append("Written more than once: " + "; ".join(again) + ".")
    goes = _how_it_goes(functions)
    numbers = Counter((number, name) for name, code in functions.items() if name in goes for number in _NUMBER.findall(_bare(code)) if float(number) not in _PLAIN)
    if numbers:
        told.append("Numbers with no name in how it goes: " + ", ".join(f"{number} in {name}" for (number, name), _n in numbers.most_common(8)) + ".")
    return "\n".join(told)
