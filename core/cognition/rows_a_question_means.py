"""Which rows of a table a question means: "the cheapest", "those that weigh more than 12 kg", "the second oldest cat", "the cities in
Norway".

Each part of the description is matched with the table's own columns: by a column's name, by its unit, or by what an adjective measures
("oldest" is of the age, "cheapest" of the price), which is WordNet's to say. So no subject and no column is written here. A word that is
not read, a column that could be two, a tie where one is asked for: each leaves the question open.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from core.language.a_table_in_text import Column, Table, number_in
from core.language.words_of_a_sentence import Word

__all__ = ["CELL", "ROW", "LeftOpenError", "Measure", "Question", "Row", "Rows", "Sheet", "column_of_the_verb", "measured", "most_of", "named_column", "plain",
           "without_the_table"]

_ORDINALS = {word: at for at, word in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())}
ROW, CELL = "a row", "a cell"
_ANY_ROW = frozenset({"row", "entry", "record", "item", "one", "line"})
#: What a first column is called when it says nothing of what the rows are.
_JUST_A_NAME = frozenset({"name", "title", "id", "label", "item"})
_PLACED = frozenset({"in", "from", "at", "by", "on", "for", "to", "to be"})
_MORE = {"more": 1, "greater": 1, "higher": 1, "over": 1, "above": 1, "less": -1, "fewer": -1, "lower": -1, "under": -1, "below": -1}


class LeftOpenError(Exception):
    """The question is not read, or the table does not settle it."""


@dataclass(frozen=True, slots=True)
class Row:
    kind: str
    table: int
    cells: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.cells[0]


@dataclass(slots=True)
class Sheet:
    """The tables of one text, as its words leave them, and what its questions come to."""

    tables: list[Table] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)
    answers: list[tuple[tuple[int, int], str]] = field(default_factory=list)
    how: str = "The rows the question means were picked out of the table, and what it asks was worked out from their cells."


Rows = list[Row]
#: The column something is measured in, in the table a row stands in.
Measure = Callable[[Table], int]


# ── columns ────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=1024)
def plain(name: str) -> str:
    from core.language.what_a_word_names import one_of_them

    words = name.casefold().replace("_", " ").split()
    return " ".join([*words[:-1], one_of_them(words[-1]) or words[-1]]) if words else ""


def _only(found: Sequence[int]) -> int:
    if len(set(found)) != 1:
        raise LeftOpenError(found)
    return found[0]


def _numeric(table: Table) -> list[int]:
    return [at for at in range(len(table.columns)) if all(number_in(row[at]) is not None for row in table.rows)]


def _numeric_one(table: Table) -> int:
    return _only(_numeric(table))


def named_column(said: str) -> Measure:
    return lambda table: _only([at for at, one in enumerate(table.columns) if plain(one.name) == plain(said)] or [at for at in _numeric(table) if counts(plain(table.columns[at].name), plain(said))])


@functools.lru_cache(maxsize=1024)
def counts(column: str, things: str) -> bool:
    """Whether a column of that name says how many of the things there are, by what the word for it means: the population is of people."""
    from core.language.what_a_word_names import _nouns

    nouns = _nouns()
    if nouns is None or not things or " " in things or column == things:
        return column == things != ""
    return any(things in re.findall(r"[a-z]+", nouns.definition_at(sense).lower()) for sense in nouns.senses(column)[:2])


def measured(adjective: str) -> tuple[Measure, int]:
    """The column ``adjective`` is a measure of, and which end of it."""
    from core.language.what_a_word_measures import measured_by, measures

    if not measures(adjective):
        raise LeftOpenError(adjective)

    def column(table: Table) -> int:
        return _only([at for at in _numeric(table) if measured_by(adjective, frozenset(plain(table.columns[at].name).split()))])
    ends = {end for _, end in measures(adjective)}
    return column, ends.pop() if len(ends) == 1 else measures(adjective)[0][1]


def _in_unit(unit: str) -> Measure:
    """The one column whose numbers are in ``unit``, or in another unit of the same sort."""
    return lambda table: _only([at for at, one in enumerate(table.columns) if one.unit and _times(unit, one.unit) is not None])


@functools.lru_cache(maxsize=256)
def _times(unit: str, other: str) -> Fraction | None:
    """How many of ``other`` one ``unit`` is; None where they measure different things."""
    from core.engineering.units import rational_unit_scale

    if unit.casefold() == other.casefold():
        return Fraction(1)
    try:
        (one, of), (two, of_two) = rational_unit_scale(unit), rational_unit_scale(other)
    # not a failure: a word that is no unit is not one.
    except (ValueError, KeyError):
        return None
    return one / two if of == of_two else None


def column_of_the_verb(verb: str) -> Measure:
    """The column a verb is about: "weighs" is of the weight, "costs" of the cost or the price."""
    from core.language.what_a_word_names import told_by_the_verb

    return lambda table: _only([at for at in _numeric(table) if any(told_by_the_verb(verb, noun) for noun in plain(table.columns[at].name).split())])


# ── one question ───────────────────────────────────────────────────────


def _either(one: Callable[[Row], bool], other: Callable[[Row], bool], row: Row) -> bool:
    return one(row) or other(row)


def _both(one: Callable[[Row], bool], other: Callable[[Row], bool], row: Row) -> bool:
    return one(row) and other(row)


@dataclass(slots=True)
class Question:
    sheet: Sheet

    def value(self, row: Row, of: Measure) -> tuple[Fraction, Column]:
        table = self.sheet.tables[row.table]
        at = of(table)
        read = number_in(row.cells[at])
        if read is None:
            raise LeftOpenError(row)
        return read[0], table.columns[at]

    # which rows

    def of_kind(self, head: Word) -> Rows:
        from core.language.what_a_word_names import names_a_kind_of

        rows, word = self.sheet.rows, head.root
        if word in _ANY_ROW:
            return list(rows)
        told = {at for at, kind in enumerate(self.sheet.kinds) if kind and (kind == word or names_a_kind_of(kind, word) is True)}
        named = {at for at, table in enumerate(self.sheet.tables) if plain(table.columns[0].name) == word}
        if found := told | named:
            return [row for row in rows if row.table in found]
        table, = self.sheet.tables if len(self.sheet.tables) == 1 else (None,)
        if table is None or self.sheet.kinds[0] or plain(table.columns[0].name) not in _JUST_A_NAME or word in {plain(one.name) for one in table.columns} or head.pos not in ("NOUN", "PROPN"):
            raise LeftOpenError(head)
        return list(rows)

    def those(self, words: Sequence[Word]) -> Rows:
        """The rows ``words`` describe, in the order they are asked for."""
        words = without_the_table(words)
        while words and words[0].low in ("the", "a", "an", "all", "of", "these", "those", "any", "every", "each"):
            words = words[1:]
        if not words:
            raise LeftOpenError("nobody")
        words, key = self.sorted_by(words)
        lows = [one.low for one in words]
        if words[-1].tag == ROW:
            if len(words) == 1:
                return [row for row in self.sheet.rows if row.name.casefold() == words[0].low]
            if lows[-2] in ("named", "called") or words[-2].pos == "NOUN":
                named = self.those(words[-1:])
                return [row for row in self.those(words[:-1 - (lows[-2] in ("named", "called"))]) if row in named]
        if all(word.tag == ROW or word.low in ("and", ",", "or") for word in words):
            return [row for word in words if word.tag == ROW for row in self.those([word])]
        for at, low in enumerate(lows):
            if at and low in ("that", "which", "who", "with", "whose", "weighing", "costing"):
                kept = [row for row in self.those(words[:at])]
                so = self.so(words[at + (low in ("that", "which", "who")):])
                return [row for row in kept if so(row)]
        if words[-1].tag == CELL and (at := max((at for at, low in enumerate(lows[:-1]) if low in _PLACED), default=0)):
            so = self.so(words[at:])
            return [row for row in self.those(words[:at]) if so(row)]
        return self.picked(words, key)

    def sorted_by(self, words: Sequence[Word]) -> tuple[Sequence[Word], Callable[[Row], object] | None]:
        lows = [one.low for one in words]
        at = next((at for at, low in enumerate(lows) if at and low in ("sorted", "ordered", "ranked", "alphabetically")), None)
        if at is None:
            at = next((at for at, low in enumerate(lows) if at and low == "in" and lows[-1] == "order"), None)
        if at is None:
            return words, None
        rest = [low for low in lows[at:] if low not in ("sorted", "ordered", "ranked", "by", "in", "order", "the", "of", "ascending", "increasing")]
        if rest in (["alphabetic"], ["alphabetical"], ["alphabetically"], ["name"]):
            return words[:at], lambda row: row.name.casefold()
        if len(rest) == 1:
            of = named_column(rest[0])
            return words[:at], lambda row: self.value(row, of)[0]
        raise LeftOpenError(rest)

    def picked(self, words: Sequence[Word], key: Callable[[Row], object] | None) -> Rows:
        """"The second youngest cat", "the last cat", "the 60 cm tall cat", "the cats"."""
        *before, head = words
        lows = [one.low for one in before]
        if head.pos not in ("NOUN", "PROPN", "PRON", "NUM") and head.low not in _ANY_ROW:
            # "Who is the oldest?"
            before, head, lows = list(words), Word("one", "one", "NOUN", "NN", "one", words[-1].start), [one.low for one in words]
        rows = self.of_kind(head)
        if not before:
            return sorted(rows, key=key) if key else rows
        back = lows[-1] == "last"
        nth = 0
        if lows[-3:] == ["next", "to", "last"]:
            nth, lows = 1, []
        elif lows[-3:-1] and lows[-2:] == ["to", "last"] and lows[-3] in _ORDINALS:
            nth, lows = _ORDINALS[lows[-3]], []
        elif back:
            nth, lows = _ORDINALS.get(lows[-2], -1) if len(lows) > 1 else 0, []
        elif lows[-1] in _ORDINALS:
            nth, lows = _ORDINALS[lows[-1]], lows[:-1]
        if back or (len(lows) < len(before) and not lows):
            ordered = sorted(rows, key=key) if key else rows
            if not 0 <= nth < len(ordered) or key and len({key(row) for row in ordered}) != len(ordered):
                raise LeftOpenError(words)
            return [ordered[-1 - nth if back else nth]]
        if key is not None:
            raise LeftOpenError(words)
        nth = _ORDINALS[lows[0]] if lows and lows[0] in _ORDINALS else 0
        rest = before[bool(nth or lows and lows[0] in _ORDINALS):]
        if (most := most_of(rest)) is not None:
            of, end = measured(most[0])
            return self.at_the_end(rows, of, end * most[1], nth)
        so = self.so(rest)
        return [row for row in rows if so(row)]

    def at_the_end(self, rows: Rows, of: Measure, end: int, nth: int = 0) -> Rows:
        values = [self.value(row, of)[0] for row in rows]
        ranked = sorted(set(values), reverse=end > 0)
        if nth >= len(ranked) or nth and any(values.count(one) > 1 for one in ranked[:nth + 1]):
            raise LeftOpenError("a tie")
        return [row for row in rows if self.value(row, of)[0] == ranked[nth]]

    # what is so of a row

    def so(self, words: Sequence[Word]) -> Callable[[Row], bool]:
        words = [one for one in without_the_table(words) if one.low not in ("also", ",", "both")]
        lows = [one.low for one in words]
        for at, low in enumerate(lows):
            if 0 < at < len(lows) - 1 and low in ("and", "or", "but") and "between" not in lows[:at]:
                first = words[:at]
                if "than" in lows[at:] and "than" not in lows[:at] and (first[-1].tag in ("JJR", "RBR") or "more" in lows[:at]):
                    # "Younger but taller than Ana" is younger than Ana too.
                    first = [*first, *words[lows.index("than", at):]]
                one, other = self.so(first), self.so(words[at + 1:])
                return functools.partial(_either if low == "or" else _both, one, other)
        verb = ""
        while words and (words[0].pos in ("AUX", "VERB") or words[0].low in ("with", "whose", "that", "who", "which") or words[0].root in ("weigh", "weight", "cost") and len(words) > 2):
            if words[0].root not in ("be", "do", "have", "with", "whose", "that", "who", "which"):
                verb = words[0].root
            words = words[1:]
        if words and words[0].low in ("not", "n't"):
            so = self.so([Word(verb, verb, "VERB", "VB", verb, 0), *words[1:]] if verb else words[1:])
            return lambda row: not so(row)
        return self.so_measured(words, {"weight": "weigh"}.get(verb, verb))

    def so_measured(self, words: Sequence[Word], verb: str) -> Callable[[Row], bool]:
        words = [one for one in words if one.low not in ("a", "an", "the", "of", "is", "are")]
        lows = [one.low for one in words]
        if not words:
            raise LeftOpenError(words)
        of = column_of_the_verb(verb) if verb else None
        if lows[0] in ("most", "least", "fewest") and (of is not None) == (len(words) == 1) and len(words) < 3:
            column = of or named_column(words[1].root)
            return lambda row: row in self.at_the_end([one for one in self.sheet.rows if one.table == row.table], column, 1 if lows[0] == "most" else -1)
        if (cell := next((one for one in words if one.tag == CELL), None)) is not None and of is None:
            return self.so_told(cell, [one for one in words if one is not cell and one.low not in _PLACED])
        # "a height above 60", "the highest price"
        if (most := most_of(words[:-1])) is not None and words[-1].pos == "NOUN":
            column = named_column(words[-1].root)
            end = measured(most[0])[1] * most[1]
            return lambda row: row in self.at_the_end([one for one in self.sheet.rows if one.table == row.table], column, end)
        if words[0].pos == "NOUN" and len(words) > 1 and of is None and not lows[0].isdigit():
            of, words, lows = named_column(words[0].root), words[1:], lows[1:]
        sign, least, by = 0, False, None
        if "than" in lows[2:] and lows[0] not in _MORE and lows[0] not in ("at", "most", "least"):
            # "two years younger than Ana"
            than = lows.index("than")
            cut = than - (2 if lows[than - 2] in ("more", "less") else 1)
            by, words, lows = words[:cut], words[cut:], lows[cut:]
        if lows[:2] in (["at", "least"], ["at", "most"]):
            sign, least, words = 1 if lows[1] == "least" else -1, True, words[2:]
        elif lows[0] in ("exactly", "equal"):
            words = words[1 + (lows[1:2] == ["to"]):]
        elif lows[0] in _MORE and (lows[1:2] == ["than"] or lows[0] in ("over", "above", "under", "below")):
            sign, words = _MORE[lows[0]], words[1 + (lows[1:2] == ["than"]):]
        elif "than" in lows[1:3]:
            than = lows.index("than")
            adjective, end = (lows[1], _MORE.get(lows[0], 0)) if than == 2 else (_base(lows[0]), 1)
            measure, towards = measured(adjective)
            of, sign, words = measure if of is None else of, end * towards, words[than + 1:]
            if not sign:
                raise LeftOpenError(lows)
        if words and words[0].low in ("other", "others") and all(one.root in ("other", "one") for one in words) and by is None and of is not None and sign:
            return lambda row: self.at_the_end([one for one in self.sheet.rows if one.table == row.table], of, sign) == [row]
        if by is not None and not (len(words) == 1 and words[0].tag == ROW):
            raise LeftOpenError(lows)
        if len(words) == 1 and words[0].tag == ROW:
            if of is None or not sign:
                raise LeftOpenError(lows)
            other, = self.those(words) if len(self.those(words)) == 1 else (None,)
            if other is None:
                raise LeftOpenError(lows)
            limit, column = self.value(other, of)
            if by is not None:
                far = _so_many(by, column)
                return lambda row: (self.value(row, of)[0] - limit) * sign == far
            return lambda row: (self.value(row, of)[0] - limit) * sign > 0 or least and self.value(row, of)[0] == limit
        return self.beside_a_number(words, of, sign, least)

    def so_told(self, cell: Word, beside: Sequence[Word]) -> Callable[[Row], bool]:
        """"In Norway", "from Norway", "the country Norway"."""
        def so(row: Row) -> bool:
            columns = self.sheet.tables[row.table].columns
            told = [at for at in range(1, len(columns)) if any(one.table == row.table and one.cells[at].casefold() == cell.low for one in self.sheet.rows)]
            if beside:
                told = [at for at in told if plain(columns[at].name) == plain(" ".join(one.root for one in beside))]
            return row.cells[_only(told)].casefold() == cell.low
        return so

    def beside_a_number(self, words: Sequence[Word], of: Measure | None, sign: int, least: bool) -> Callable[[Row], bool]:
        """"5 years old", "12 kg", "60 cm tall", "$ 5"."""
        from core.voice.duplex.spoken_form import two_digit_cardinal

        lows = [one.low for one in words]
        unit = ""
        if lows and lows[0] in ("$", "€", "£", "¥"):
            unit, words, lows = lows[0], words[1:], lows[1:]
        read = number_in(words[0].text) if words else None
        number = read[0] if read else two_digit_cardinal(lows[0]) if lows else None
        if number is None:
            raise LeftOpenError(lows)
        rest = [one for one in words[1:] if one.low != "-"]
        unit = unit or (read[1] if read else "")
        if rest and of is None and any(plain(one.name) == " ".join(each.low for each in rest) for table in self.sheet.tables for one in table.columns):
            of, rest = named_column(" ".join(one.low for one in rest)), []
        if not rest and of is None and not unit and len(self.sheet.tables) == 1 and len(_numeric(self.sheet.tables[0])) == 1:
            of = _numeric_one  # "More than 20", where only one thing is told in numbers.
        if rest and rest[-1].pos == "ADJ" or rest and rest[-1].low == "old":
            measure, _ = measured(rest[-1].low)
            of, rest = of or measure, rest[:-1]
        elif len(rest) > 1 and rest[-2].low in ("in", "of"):
            of, rest = of or named_column(rest[-1].root), rest[:-2]
        if len(rest) > 1:
            raise LeftOpenError(lows)
        if rest:
            unit = rest[0].text
        if of is None:
            if not unit:
                raise LeftOpenError(lows)
            of = _in_unit(unit)

        def so(row: Row) -> bool:
            value, column = self.value(row, of)
            times = Fraction(1) if not unit else _times(unit, column.unit) if column.unit else Fraction(1) if _is_time(unit) or not _is_unit(unit) and plain(unit) == plain(column.name) else None
            if times is None:
                raise LeftOpenError(unit)
            apart = value - number * times
            return apart * sign > 0 or (least or not sign) and apart == 0
        return so


def _so_many(words: Sequence[Word], column: Column) -> Fraction:
    """How many of what ``column`` counts in ``words`` are: "two years", "0.5 kg"."""
    from core.voice.duplex.spoken_form import two_digit_cardinal

    read = number_in(words[0].text)
    number = read[0] if read else two_digit_cardinal(words[0].low)
    unit = words[1].text if len(words) == 2 else ""
    times = Fraction(1) if not unit or not column.unit and _is_time(unit) else _times(unit, column.unit) if column.unit else None
    if number is None or len(words) > 2 or times is None:
        raise LeftOpenError(words)
    return number * times


def _is_unit(word: str) -> bool:
    return _times(word, word + " ") is not None or _times(word, "m") is not None


def _is_time(unit: str) -> bool:
    return unit.casefold() in ("year", "years")


def _base(word: str) -> str:
    """The adjective a degree is of: "taller" of "tall"."""
    from core.language.what_a_word_measures import measures
    from core.language.what_a_word_names import degree_of

    found = [one for one in degree_of(word) or () if measures(one)]
    if len(found) != 1:
        raise LeftOpenError(word)
    return found[0]


def most_of(words: Sequence[Word]) -> tuple[str, int] | None:
    """The adjective ``words`` are the last degree of, and 1, or -1 for the least of it. None where they are none."""
    lows = [one.low for one in words]
    if len(lows) == 2 and lows[0] in ("most", "least"):
        return lows[1], 1 if lows[0] == "most" else -1
    return (_base(lows[0]), 1) if len(lows) == 1 and lows[0].endswith("est") else None


def without_the_table(words: Sequence[Word]) -> list[Word]:
    """``words`` without where the rows stand: "in the table", "listed", "there"."""
    kept = [one for one in words if one.low not in ("there", "listed", "shown", "given", "?", ".")]
    for at in range(len(kept) - 1, -1, -1):
        if at < len(kept) and kept[at].root in ("table", "list") and kept[at].pos == "NOUN":
            opens = at
            while opens and kept[opens - 1].low in ("the", "in", "on", "from", "of", "this", "these", "above", "below", "both"):
                opens -= 1
            if opens < at:
                del kept[opens:at + 1]
    return kept
