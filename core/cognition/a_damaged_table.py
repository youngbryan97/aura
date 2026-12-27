"""A table that was written down wrongly, put right from what is told of the mistake, and what is asked of it then.

"The values in the i-th column were moved down i times" says which lines were touched, what was done to them and how often. The sentence is
read for those three; then the undoing is arithmetic (core/reasoning/a_table_put_right.py). The question names its columns in ordinary
words, "the number of calls", and the columns are found by the words in their names.
"""
from __future__ import annotations

import datetime as dt
import functools
import re
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from fractions import Fraction

from core.language.days_in_text import WEEKDAYS
from core.reasoning.a_table_put_right import (
    Table,
    cut_in_lines,
    put_back,
    rolled_back,
    taken_apart,
    turned,
    with_gaps,
)

__all__ = ["DamagedTable", "asked_of_a_damaged_table"]


class _NotReadError(Exception):
    """Something told of the table or asked of it that nothing here followed."""


@dataclass(frozen=True, slots=True)
class DamagedTable:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@dataclass(frozen=True, slots=True)
class _Written:
    """The table as it stands in the text: rows of cells, or one list of values and whether it goes row by row."""

    rows: Table
    values: list[str]
    by_row: bool
    span: tuple[int, int]
    many_rows: int
    many_columns: int


# ── the table as it is written ───────────────────────────────────────────


def _cells(line: str) -> list[str]:
    return [one.strip() for one in line.strip().strip(".").strip().strip("|").split("|")]


def _written(text: str) -> _Written:
    size = re.search(r"(\d+)\s+rows?\s*(\((?:including|counting) the header\))?\s*(?:,|and)\s*(\d+)\s+columns?", text, re.IGNORECASE)
    if size is None:
        raise _NotReadError("size")
    rows, columns = int(size[1]) + (not size[2]), int(size[3])
    if lines := list(re.finditer(r"^[ \t]*\|.*\|[ \t.]*$", text, re.MULTILINE)):
        table = [_cells(line[0]) for line in lines if not re.fullmatch(r"[\s|:.-]+", line[0])]
        return _Written(table, [], True, (lines[0].start(), lines[-1].end()), rows, columns)
    listed = max(re.finditer(r"\[([^\[\]]*)\]", text), key=lambda one: len(one[0]), default=None)
    order = re.search(r"\b(row|column)[- ](?:major|by[- ](?:row|column)|wise)\b", text, re.IGNORECASE)
    if listed is None or order is None:
        raise _NotReadError("table")
    return _Written([], [one.strip() for one in listed[1].split(",")], order[1].lower() == "row", listed.span(), rows, columns)


# ── what went wrong with it ──────────────────────────────────────────────


@functools.lru_cache(maxsize=256)
def _an_act(verb: str, *kinds: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return verb in kinds or an_act_of(verb, most=1, **dict.fromkeys(kinds, 0))


def _acts(said: str) -> list[str]:
    from core.language.english_grammar import parse

    return [one.lemma_.lower() for one in parse(" ".join(said.split())) or () if one.pos_ == "VERB"]


def _which_time(said: str, many: int) -> list[int]:
    """How often a thing was done to each line, where the i-th had it i times."""
    from_none = bool(re.search(r"\b0-indexed\b|\bstarting (?:from|at) (?:0|zero)\b", said, re.IGNORECASE))
    return [line + (not from_none) for line in range(many)]


def _put_right(told: str, table: _Written) -> Table:
    """The table that was meant: its rows, the header first."""
    listed = [one[1] for one in re.finditer(r"\[((?:[^\[\]])*)\]", told)]
    said = re.sub(r"\[[^\[\]]*\]", " ", told)
    said = re.sub(r"\((?:e\.g\.|for example|i\.e\.)[^()]*(?:\([^()]*\)[^()]*)*\)", " ", said)
    acts = _acts(said)
    line = re.search(r"\b(?:the )?i(?:-?th)?(?:'th)? (row|column)\b", said, re.IGNORECASE)
    did = lambda *kinds: any(_an_act(verb, *kinds) for verb in acts)  # noqa: E731
    if places := re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", " ".join(listed)):
        if table.rows or not re.search(r"\bnull\b", said) or not re.search(r"\b0-indexed\b", said) or not did("fail", "omit", "lose", "skip", "drop"):
            raise _NotReadError(told[:200])
        at = [(int(row), int(column)) for row, column in places]
        many, long = (table.many_rows, table.many_columns) if table.by_row else (table.many_columns, table.many_rows)
        lines = with_gaps(table.values, many, long, dict.fromkeys(at if table.by_row else [(column, row) for row, column in at], "null"))
        return lines if table.by_row else turned(lines)
    if listed and (mark := re.search(r"\bwith\s+\"([^\"]+)\"", said)) and did("replace", "overwrite") and table.rows:
        order = re.search(r"\b(row|column)[- ](?:order|major|wise)\b", said, re.IGNORECASE)
        if order is None or len(listed) != 1:
            raise _NotReadError(told[:200])
        values = [one.strip() for one in listed[0].split(",")]
        return put_back(table.rows, mark[1], values) if order[1].lower() == "row" else turned(put_back(turned(table.rows), mark[1], values))
    if listed:
        raise _NotReadError(told[:200])
    if line and did("append", "add") and re.search(r"\bi (?:random |extra |more )*values\b", said, re.IGNORECASE) and re.search(r"\bend of\b", said) and not table.rows:
        by_row = line[1].lower() == "row"
        if by_row != table.by_row:
            raise _NotReadError(told[:200])
        many, long = (table.many_rows, table.many_columns) if by_row else (table.many_columns, table.many_rows)
        lines = cut_in_lines(table.values, many, long, _which_time(said, many))
        return lines if by_row else turned(lines)
    if line and did("rotate", "shift", "move") and table.rows and re.search(r"\bi (?:times|places|positions|steps|cells)\b", said, re.IGNORECASE):
        way = re.search(r"\b(right|left|down|up)(?:wards?)?\b", said, re.IGNORECASE)
        by_row = line[1].lower() == "row"
        if way is None or (way[1].lower() in ("right", "left")) != by_row or not re.search(r"\bexcept (?:for )?the header\b|\bnot including the header\b", said):
            raise _NotReadError(told[:200])
        body = table.rows[1:] if by_row else turned(table.rows[1:])
        times = [far if way[1].lower() in ("right", "down") else -far for far in _which_time(said, len(body))]
        lines = rolled_back(body, times)
        return [table.rows[0], *(lines if by_row else turned(lines))]
    if did("merge", "join", "combine") and table.rows and (mark := re.search(r"\bseparated by \"([^\"]+)\"", said)) and (many := re.search(r"\bevery (two|three|four|\d+) rows\b", said, re.IGNORECASE)):
        together = {"two": 2, "three": 3, "four": 4}.get(many[1].lower()) or int(many[1])
        filler = re.search(r"\bfull of \"([^\"]+)\"", said)
        return [table.rows[0], *taken_apart(table.rows[1:], mark[1], together, table.many_rows - 1, filler[1] if filler else "null")]
    raise _NotReadError(told[:200])


# ── what is asked of it ──────────────────────────────────────────────────


def _column(said: str, header: Sequence[str]) -> int:
    """The column a phrase names: the one all of whose words are in it, "num" being short for a number."""
    words = set(re.findall(r"[a-z]+", said.lower().replace("_", " ")))
    found = [place for place, name in enumerate(header) if said.strip().lower() == name.lower()]
    if not found:
        stems = {word.rstrip("s") for word in words}
        found = [place for place, name in enumerate(header)
                 if (parts := [one for one in name.lower().split("_") if one not in ("num", "ml")]) and all(one.rstrip("s") in stems for one in parts)
                 and len(stems - {one.rstrip("s") for one in parts} - {"the", "number", "of", "amount", "total", "day", "time", "minute"}) == 0]
        most = max((len(header[place].split("_")) for place in found), default=0)
        found = [place for place in found if len(header[place].split("_")) == most]
    if len(found) != 1:
        raise _NotReadError(said)
    return found[0]


def _value(said: str) -> float | None:
    if clock := re.fullmatch(r"(\d{1,2}):(\d\d)", said):
        return int(clock[1]) * 60 + int(clock[2])
    return float(said) if re.fullmatch(r"-?\d+(?:\.\d+)?", said) else None


def _filled(table: Table) -> Table:
    """A weekday that is not written follows from the date beside it."""
    header = [one.lower() for one in table[0]]
    if "date" not in header or "weekday" not in header:
        return table
    day, weekday = header.index("date"), header.index("weekday")
    out = [list(table[0])]
    for row in table[1:]:
        row = list(row)
        if row[weekday] == "null" and re.fullmatch(r"\d{4}-\d\d-\d\d", row[day]):
            row[weekday] = WEEKDAYS[dt.date.fromisoformat(row[day]).weekday()][:3].capitalize()
        out.append(row)
    return out


Test = Callable[[Sequence[str]], bool]


def _condition(said: str, header: Sequence[str]) -> Test:
    said = " ".join(said.split()).strip(" .")
    found = re.fullmatch(r"(?:the\s+)?(.+?)\s+(?:was|were|is|are)\s+(.+)", said, re.IGNORECASE)
    if found is None:
        raise _NotReadError(said)
    column, rest = _column(found[1], header), re.sub(r"\s+(?:ml|minutes|steps|calories)$", "", found[2])
    number = r"(-?\d+(?::\d\d|\.\d+)?)"
    if both := re.fullmatch(rf"between {number} and {number}\s*(\(?inclusive\)?)?", rest, re.IGNORECASE):
        low, high = _value(both[1]), _value(both[2])
        if low is None or high is None:
            raise _NotReadError(said)
        return lambda row: (at := _value(row[column])) is not None and low <= at <= high
    if one := re.fullmatch(rf"(not )?(greater|more|higher|larger|later|less|fewer|lower|smaller|earlier|at least|at most|equal|exactly)(?: than| to)?\s*(or equal to )?{number}", rest, re.IGNORECASE):
        bound, word = _value(one[4]), one[2].lower()
        if bound is None or one[1]:
            raise _NotReadError(said)
        more = word in ("greater", "more", "higher", "larger", "later", "at least")
        same = bool(one[3]) or word in ("at least", "at most", "equal", "exactly")
        if word in ("equal", "exactly"):
            return lambda row: _value(row[column]) == bound
        return lambda row: (at := _value(row[column])) is not None and (at > bound if more else at < bound) or same and _value(row[column]) == bound
    if rest.lower() in WEEKDAYS:
        return lambda row: row[column].lower() == rest.lower()[:len(row[column])] and len(row[column]) > 2 and row[column] != "null"
    raise _NotReadError(said)


def _spread(values: Sequence[Fraction]) -> Fraction | float:
    return statistics.stdev(values) if len(values) > 1 else Fraction(0)


_MEASURES: dict[str, Callable[[Sequence[Fraction]], Fraction | float]] = {
    "sum": sum, "total": sum, "mean": statistics.mean, "average": statistics.mean, "median": statistics.median,
    "stdev": _spread, "standard deviation": _spread, "maximum": max, "minimum": min}


def _worked(asking: str, table: Table) -> tuple[str, str]:
    header = [one.strip() for one in table[0]]
    found = re.search(r"\b(?:compute|find|calculate|what is)\s+the\s+(absolute\s+)?difference\s+between\s+the\s+([a-z ]+?)\s+of\s+(?:the\s+)?(?:column\s+)?([\w ]+?)\s+and\s+(?:the\s+)?(?:([a-z ]+?)\s+of\s+(?:the\s+)?)?(?:column\s+)?(\w+)\s*(?:,\s*only\s+(?:looking\s+at|for|counting|using)\s+(?:the\s+)?(?:days|rows|entries)\s+(?:where|when|in which|on which)\s+(.*?))?\.(?=\s|$)",
                      asking, re.IGNORECASE | re.DOTALL)
    if found is None or found[2].lower() not in _MEASURES or (found[4] and found[4].lower() not in _MEASURES) or not found[1]:
        raise _NotReadError(asking[:200])
    one, other = _column(found[3], header), _column(found[5], header)
    tests = [_condition(part, header) for part in re.split(r"\s+and\s+(?=the\s)", found[6])] if found[6] else []
    rows = [row for row in table[1:] if all(test(row) for test in tests)]
    first, second = ([Fraction(row[column]) for row in rows if row[column] != "null"] for column in (one, other))
    otherwise = re.search(r"\bif any of the [^.]*? cannot be computed[^.]*?\bmust be \"([^\"]*)\"", asking, re.IGNORECASE)
    if not first or not second:
        if otherwise is None:
            raise _NotReadError("no values")
        return otherwise[1], f"No value is left in one of the columns; {len(rows)} rows pass."
    apart = abs(Fraction(_MEASURES[found[2].lower()](first)) - Fraction(_MEASURES[(found[4] or found[2]).lower()](second)))
    places = re.search(r"\bround (?:the result|it|the answer|your answer) to (\d+) decimal", asking, re.IGNORECASE)
    if places is None and apart.denominator != 1:
        raise _NotReadError("how it is rounded")
    shown = (Decimal(apart.numerator) / Decimal(apart.denominator)).quantize(Decimal(1).scaleb(-int(places[1]) if places else 0), rounding=ROUND_HALF_EVEN)
    said = f"{shown.normalize():f}"
    return said if "." in said or not places else f"{said}.0", f"{len(rows)} of the {len(table) - 1} rows pass."


def asked_of_a_damaged_table(text: str) -> DamagedTable | None:
    """What ``text`` asks of a table that it says was written down wrongly."""
    if not re.search(r"\btable\b", text, re.IGNORECASE) or not re.search(r"\b(?:buggy|bug|mistake\w*|wrong\w*|error|faulty)\b", text, re.IGNORECASE):
        return None
    try:
        table = _written(text)
        after = text[table.span[1]:]
        asks = re.search(r"\b(?:compute|find|calculate|what is)\s+the\b", after, re.IGNORECASE)
        if asks is None:
            return None
        rows = _put_right(after[:asks.start()], table)
        if len(rows) != table.many_rows or any(len(row) != table.many_columns for row in rows):
            return None
        said, how = _worked(after[asks.start():], _filled(rows))
    except (_NotReadError, ValueError, StopIteration):
        return None
    start = table.span[1] + asks.start()
    return DamagedTable((((start, len(text)), said),), f"The table was put right first. {how}")
