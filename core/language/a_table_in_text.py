"""The tables a text has in it: rows of cells between bars, tabs, commas or wide gaps, under a row that names the columns.

Nothing here knows what a table is about. A run of lines is a table where every line has the same number of cells and the first names what
the rest hold. A list written with commas is prose far more often than it is a table, so there every cell must be short, some column must
hold numbers, and three lines are needed. A table pasted without its line ends ("name, age Ana, 7 Ben, 5") is taken apart again where only
one way of doing it leaves each column of one sort.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

__all__ = ["Column", "Table", "number_in", "tables_in"]

_SPLITS = (("|", re.compile(r"\s*\|\s*")), ("\t", re.compile(r"\s*\t\s*")), (",", re.compile(r"\s*[,;]\s*")), ("  ", re.compile(r"\s{2,}")))
_RULE = re.compile(r"^[\s|:+=-]*-[\s|:+=-]*$")
_NUMBER = re.compile(r"([$€£¥]?)\s*(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)\s*([a-zA-Z°µ%][a-zA-Z°µ%/²³^0-9]{0,11})?")
_LONGEST_CELL = 60


@dataclass(frozen=True, slots=True)
class Column:
    """A column's name, and the unit its numbers are in: "height (cm)"."""

    name: str
    unit: str


@dataclass(frozen=True, slots=True)
class Table:
    columns: tuple[Column, ...]
    rows: tuple[tuple[str, ...], ...]
    span: tuple[int, int]
    #: How its cells stand apart: a row told later is written the same way.
    apart: str

    def cells(self, line: str) -> tuple[str, ...] | None:
        """``line`` as one more row, where it is written as one."""
        cells = _cells(line, self.apart)
        return cells if len(cells) == len(self.columns) and all(cells) else None


def number_in(cell: str) -> tuple[Fraction, str] | None:
    """The number a cell is, exactly, and the unit written with it."""
    hit = _NUMBER.fullmatch(cell.strip())
    return (Fraction(hit[2].replace(",", "")), hit[3] or hit[1] or "") if hit else None


def _cells(line: str, apart: str) -> tuple[str, ...]:
    text = line.strip()
    if apart == "|":
        text = text.strip("|").strip()
    return tuple(cell.strip(" *`") for cell in dict(_SPLITS)[apart].split(text))


def _column(cell: str) -> Column:
    hit = re.fullmatch(r"(.+?)\s*[(\[]([^()\[\]]{1,12})[)\]]", cell)
    return Column(hit[1].strip(), hit[2].strip()) if hit else Column(cell, "")


def _is_numbers(cells: list[str]) -> bool:
    return bool(cells) and all(number_in(cell) is not None for cell in cells)


def _made(rows: list[tuple[str, ...]], span: tuple[int, int], apart: str) -> Table | None:
    head, *rest = rows
    if len(head) < 2 or not rest or not all(head) or len({name.casefold() for name in head}) != len(head) or any(number_in(cell) for cell in head):
        return None
    numbers = [_is_numbers([row[at] for row in rest]) for at in range(len(head))]
    # Bars and tabs are drawn for a table. Commas and gaps are not, and only numbers under a name show one.
    if apart in (",", "  ") and (not any(numbers) or any(len(cell) > _LONGEST_CELL or not cell for row in rows for cell in row)):
        return None
    return Table(tuple(_column(cell) for cell in head), tuple(rest), span, apart)


def tables_in(text: str) -> list[Table]:
    """Every table of ``text``, in the order they stand."""
    lines, at = [], 0
    for line in text.splitlines(keepends=True):
        lines.append((line.rstrip("\r\n"), at))
        at += len(line)
    found: list[Table] = []
    first = 0
    while first < len(lines):
        best: tuple[int, Table] | None = None
        for apart, _ in _SPLITS:
            if apart not in lines[first][0]:
                continue
            wide, rows, last = len(_cells(lines[first][0], apart)), [], first
            while last < len(lines) and apart in lines[last][0].strip(" "):
                if not (_RULE.match(lines[last][0]) and len(rows) == 1):
                    if len(cells := _cells(lines[last][0], apart)) != wide:
                        break
                    rows.append(cells)
                last += 1
            least = 3 if apart in (",", "  ") and wide == 2 else 2
            made = _made(rows, (lines[first][1], lines[last - 1][1] + len(lines[last - 1][0])), apart) if len(rows) >= least and wide > 1 else None
            if made is not None:
                best = (last, made)
                break
        if best is None and (run := _run_together(*lines[first])) is not None:
            best = (first + 1, run)
        if best is not None:
            found.append(best[1])
        first = best[0] if best else first + 1
    return found


def _run_together(line: str, at: int) -> Table | None:
    """A table whose line ends were lost: the last cell of one row and the first of the next stand between the same two commas."""
    ways = []
    for hit in re.finditer(r"(?:^|(?<=[:.])\s+)(?=[A-Za-z])", line):
        body = line[hit.end():]
        for stop in {len(body), *(end.start() for end in re.finditer(r"(?<=\d)\s{1,3}(?=[A-Z][a-z]+ [a-z]+)", body))}:
            pieces = re.split(r"\s*,\s*", body[:stop].strip())
            for wide in range(2, 13):
                if len(pieces) < 2 * (wide - 1) + 1 or (len(pieces) - 1) % (wide - 1) or re.search(r"[:.?]\s", pieces[0]):
                    continue
                rows = _taken_apart(pieces, wide)
                if rows is not None and all(len({number_in(row[at]) is None for row in rows[1:]}) == 1 for at in range(wide)) and (made := _made(rows, (at + hit.end(), at + hit.end() + len(body[:stop].rstrip())), ",")) is not None:
                    ways.append(made)
    longest = max((one.span[1] - one.span[0] for one in ways), default=0)
    ways = [one for one in ways if one.span[1] - one.span[0] == longest]
    return ways[0] if len(ways) == 1 and len(ways[0].rows) > 1 else None


def _taken_apart(pieces: list[str], wide: int) -> list[tuple[str, ...]] | None:
    rows: list[tuple[str, ...]] = []
    start, held = pieces[0], 1
    while held < len(pieces):
        middle, joint = pieces[held:held + wide - 2], pieces[held + wide - 2]
        held += wide - 1
        if held >= len(pieces):
            rows.append((start, *middle, joint))
            break
        if rows:
            hit = re.fullmatch(r"([$€£]?-?\d[\d.]*(?: ?[a-z%]{1,4})?)\s+(\S.*)", joint)
        else:
            hit = re.fullmatch(r"(\S.*?(?:\([^()]*\))?)\s+([A-Z]\S*(?: [A-Z]\S*)*)", joint)
        if hit is None:
            return None
        rows.append((start, *middle, hit[1]))
        start = hit[2]
    return rows
