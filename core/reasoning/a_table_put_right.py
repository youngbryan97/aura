"""Undo what went wrong when a table was written down.

A table is a list of rows, its header first. Lines are its rows or its columns, and everything here works on either: a table seen by its
columns is the same table turned on its side. Each repair takes what was written and gives back the table that was meant, or raises where the
written thing cannot have come from one in the way that is told.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

__all__ = ["cut_in_lines", "put_back", "rolled_back", "taken_apart", "turned", "with_gaps"]

Table = list[list[str]]


def turned(table: Sequence[Sequence[str]]) -> Table:
    """Rows for columns."""
    if len({len(row) for row in table}) != 1:
        raise ValueError("the lines are not of one length")
    return [list(line) for line in zip(*table, strict=True)]


def cut_in_lines(values: Sequence[str], many: int, long: int, extra: Sequence[int] | None = None) -> Table:
    """One list of values cut into ``many`` lines of ``long``, each followed by so many ``extra`` ones that were never in the table."""
    extra = extra or [0] * many
    if len(values) != many * long + sum(extra):
        raise ValueError("there are more or fewer values than the table can hold")
    lines, at = [], 0
    for more in extra:
        lines.append(list(values[at:at + long]))
        at += long + more
    return lines


def with_gaps(values: Sequence[str], many: int, long: int, gaps: Mapping[tuple[int, int], str]) -> Table:
    """One list of values cut into lines, where the places in ``gaps`` were left out of the writing."""
    if len(values) + len(gaps) != many * long:
        raise ValueError("there are more or fewer values than the table can hold")
    rest = iter(values)
    return [[gaps[line, place] if (line, place) in gaps else next(rest) for place in range(long)] for line in range(many)]


def rolled_back(lines: Sequence[Sequence[str]], by: Sequence[int]) -> Table:
    """Lines whose values were each moved on by so many places, those at the end coming round to the start."""
    return [[*line[far % len(line):], *line[:far % len(line)]] for line, far in zip(lines, by, strict=True)]


def taken_apart(lines: Sequence[Sequence[str]], between: str, together: int, many: int, filler: str) -> Table:
    """Lines written ``together`` in one, cell by cell with ``between`` in the middle; ``many`` there were, and what is over is ``filler``."""
    out: Table = []
    for line in lines:
        cells = [[one.strip() for one in cell.split(between.strip())] for cell in line]
        if any(len(cell) != together for cell in cells):
            raise ValueError("a cell does not hold as many as were put together")
        out.extend([cell[which] for cell in cells] for which in range(together))
    if len(out) < many or any(value != filler for line in out[many:] for value in line):
        raise ValueError("there are not as many lines as the table had")
    return out[:many]


def put_back(lines: Sequence[Sequence[str]], mark: str, values: Sequence[str]) -> Table:
    """The ``values`` that ``mark`` stands for, put in its places line by line."""
    rest = iter(values)
    if sum(line.count(mark) for line in map(list, lines)) != len(values):
        raise ValueError("there are not as many places as values")
    return [[next(rest) if value == mark else value for value in line] for line in lines]
