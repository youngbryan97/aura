"""A question held word by word against a table: which rows it means, which column, and what is to be done with them.

Whatever is asked of a table is put together from few parts. Some rows are meant, by a name, by a value or by a limit. One column is, or what
lies between two. Then the cells are looked up, added, held against each other, or the end of them is found. So each word of the question is
given to one of these parts. The question is answered only where no word that could matter is left over."""
from __future__ import annotations

import functools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from core.cognition.rows_a_question_means import LeftOpenError, counts, measured, plain
from core.language.a_table_in_text import Table, number_in

__all__ = ["asked_of_rows"]

Row = tuple[str, ...]
_TOGETHER = frozenset({"total", "sum", "together", "altogether", "combined", "overall", "all"})
_MEAN = frozenset({"average", "mean"})
_APART = frozenset({"difference", "gap", "spread", "range"})
_THAN = {"more": 1, "greater": 1, "higher": 1, "over": 1, "above": 1, "less": -1, "fewer": -1, "lower": -1, "under": -1, "below": -1}
_ENDS = {"most": 1, "least": -1, "fewest": -1, "maximum": 1, "minimum": -1, "highest": 1, "lowest": -1, "top": 1, "best": 1}
_FIRST = {"first": -1, "last": 1}
_ASKS = frozenset({"why", "who", "whom", "which", "what", "how", "when", "where", "much", "many"})
#: What a table's rows are called where nothing says what they are.
_ANY = frozenset({"item", "row", "entry", "one", "people", "person", "thing", "name"})


@dataclass(slots=True)
class _Asked:
    """The words of a question by what they were found to stand for."""

    rows: list[tuple[int, Row, Fraction]] = field(default_factory=list)
    columns: list[int] = field(default_factory=list)
    limits: list[Callable[[Row], bool]] = field(default_factory=list)
    end: int = 0
    marks: set[str] = field(default_factory=set)
    turned: bool = False


# ── words and the table ────────────────────────────────────────────────


@functools.lru_cache(maxsize=1024)
def _same(word: str, cell: str) -> bool:
    """Whether a word means a cell: itself, one of several, or its shorter name, as "Wed" is Wednesday."""
    from core.language.what_a_word_names import names_a_kind_of

    if plain(word) == plain(cell):
        return True
    short, whole = cell.casefold().rstrip("."), word.casefold()
    return len(short) >= 3 and whole.startswith(short) and (names_a_kind_of(whole, "day_of_the_week") or names_a_kind_of(whole, "calendar_month"))


@functools.lru_cache(maxsize=1024)
def _about(word: str, column: str) -> bool:
    """Whether a verb or a noun speaks of what a column holds: "visited" of the visitors, "cost" of the price, "people" of the population."""
    from core.language.what_a_word_names import _nouns, _verbs, names_a_kind_of, told_by_the_verb

    name = plain(column)
    if plain(word) == name or counts(name, plain(word)) or told_by_the_verb(word, name):
        return True
    verbs, nouns = _verbs(), _nouns()
    if verbs is None or nouns is None:
        return False
    if names_a_kind_of(name, plain(word)):
        return True
    made = {said for sense in verbs.senses(word) for noun in verbs.points_at(sense, b"+", b"n") for said in nouns.words_at(noun)}
    # A goal is "a successful attempt at scoring": what the verb does is said where the noun is explained.
    told = {one for sense in nouns.senses(name) for one in re.findall(r"[a-z]+", nouns.definition_at(sense).lower())}
    return name.replace(" ", "_") in made or bool(verbs.senses(word)) and any(one.startswith(word) and len(one) - len(word) <= 3 for one in told if len(word) > 3) or f"{word.rstrip('e')}ing" in told


def _value(cell: str) -> Fraction:
    if (found := number_in(cell)) is None:
        raise LeftOpenError(cell)
    return found[0]


def _numeric(table: Table) -> list[int]:
    return [at for at in range(len(table.columns)) if all(number_in(row[at]) is not None for row in table.rows)]


def _number(word: Any) -> Fraction | None:
    from core.utils.english_cardinals import read_spoken_integer

    said = word.text.replace(",", "")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", said):
        return Fraction(said)
    if word.lower_ in ("a", "an"):
        return Fraction(1)
    many = read_spoken_integer(word.lower_) if word.pos_ == "NUM" else None
    return None if many is None else Fraction(many)


# ── giving each word its part ──────────────────────────────────────────


class _Reading:
    """One question, its words, and the table they are held against."""

    def __init__(self, table: Table, words: Sequence[Any]) -> None:
        self.table = table
        self.words = [one for one in words if one.text not in "?.,:;\"'"]
        self.lows = [one.lower_ for one in self.words]
        self.asked = _Asked()
        self.used: set[int] = set()
        self.numeric = _numeric(table)
        self.column_at: dict[int, int] = {}

    def read(self) -> _Asked:
        self._names()
        self._same_as()
        self._of_a_kind()
        self._limits()
        self._parts()
        self._rest()
        return self.asked

    def _names(self) -> None:
        """Rows by their name or by a value, and columns by theirs, the longest first."""
        for size in range(min(5, len(self.words)), 0, -1):
            for at in range(len(self.words) - size + 1):
                taken = range(at, at + size)
                if self.used & set(taken) or self.lows[at] in ("a", "an", "the"):
                    continue
                said = " ".join(one.text for one in self.words[at:at + size])
                column = next((place for place, one in enumerate(self.table.columns) if plain(one.name) in (plain(said), plain(" ".join(one.lemma_ for one in self.words[at:at + size])))), None)
                found = [(place, row) for row in self.table.rows for place, cell in enumerate(row) if place not in self.numeric and _same(said, cell)]
                if column is not None and not found:
                    self.asked.columns.append(column)
                    self.column_at |= dict.fromkeys(taken, column)
                    self.used |= set(taken)
                elif found:
                    many = _number(self.words[at - 1]) if at and at - 1 not in self.used else None
                    if many is not None:
                        self.used.add(at - 1)
                    self.asked.rows += [(place, row, many or Fraction(1)) for place, row in found]
                    self.used |= set(taken)

    def _same_as(self) -> None:
        """"On the same team as Ola": the rows with what hers has, and not hers."""
        if "same" not in self.lows or "as" not in self.lows[self.lows.index("same"):]:
            return
        if len(self.asked.rows) != 1 or len(self.asked.columns) != 1:
            raise LeftOpenError("the same as which")
        (_, like, _), column = self.asked.rows.pop(), self.asked.columns.pop()
        self.used |= {self.lows.index("same"), self.lows.index("as", self.lows.index("same"))} | {at for at, low in enumerate(self.lows) if low == "else"}
        self.asked.limits.append(lambda row: row is not like and row[column] == like[column])
        self.asked.marks.add("rows")

    def _of_a_kind(self) -> None:
        """A value under another column than the first says which rows are meant: "the people in Sales" are those with Sales beside them."""
        kinds: dict[int, set[str]] = {}
        for place, row, _ in self.asked.rows:
            if place:
                kinds.setdefault(place, set()).add(row[place])
        self.asked.rows = [one for one in self.asked.rows if not one[0]]
        for place, values in kinds.items():
            self.asked.limits.append(lambda row, place=place, values=values: row[place] in values)
            self.asked.marks.add("rows")

    def _limits(self) -> None:
        """"More than 100", "at least 5", "under $10"."""
        for at, low in enumerate(self.lows):
            if at in self.used or low not in _THAN and low not in ("at", "exactly"):
                continue
            step = at + 1
            if low == "at":
                if self.lows[step:step + 1] not in (["least"], ["most"]):
                    continue
                way, meets, step = (1 if self.lows[step] == "least" else -1), True, step + 1
            else:
                way, meets = _THAN.get(low, 0), False
            step += self.lows[step:step + 1] == ["than"]
            money = self.lows[step:step + 1] == ["$"]
            step += money
            if step >= len(self.words) or (many := _number(self.words[step])) is None or self.lows[step] in ("a", "an"):
                continue
            column = self.column_at.get(step + 1, -1)
            if column in self.numeric:
                self.asked.columns.remove(column)  # "with more than 4 staff": that is what the four are, and not what is asked for
            else:
                column = self._column(range(at, step + 2))
            self.used |= set(range(at, step + 1))
            self.asked.marks.add("rows")
            self.asked.limits.append(lambda row, column=column, way=way, many=many, meets=meets:
                                     (gap := (_value(row[column]) - many) * (way or 1)) > 0 and way != 0 or (meets or not way) and gap == 0)

    def _column(self, near: Sequence[int]) -> int:
        """The column a limit or an end is of: the one named beside it, or the only one that holds numbers."""
        named = [at for at in self.asked.columns if at in self.numeric]
        if len(set(named)) == 1:
            return named[0]
        told = [column for column in self.numeric for one in self.words if one.pos_ in ("VERB", "NOUN") and _about(one.lemma_.lower(), self.table.columns[column].name)]
        if len(set(told)) == 1:
            return told[0]
        if len(self.numeric) == 1:
            return self.numeric[0]
        raise LeftOpenError(f"which column at {near}")

    def _parts(self) -> None:
        """What is to be done: an end, a mean, a sum, or how far apart."""
        for at, one in enumerate(self.words):
            low = self.lows[at]
            if at in self.used:
                continue
            if low in _MEAN:
                self.asked.marks.add("mean")
            elif low in _TOGETHER:
                self.asked.marks.add("sum")
            elif low in _APART:
                self.asked.marks.add("apart")
            elif low in _THAN and self.lows[max(0, at - 2):at] in (["how", "many"], ["how", "much"]) and "than" in self.lows[at:]:
                self.asked.marks.add("more" if _THAN[low] > 0 else "less")
                self.used.add(self.lows.index("than", at))
            elif low in _ENDS or one.tag_ in ("JJS", "RBS"):
                self._an_end(one, low)
            elif one.tag_ in ("JJR", "RBR") and low not in _THAN and "how" in self.lows[max(0, at - 2):at] and "than" in self.lows[at:]:
                # "How much heavier" is how much more it weighs.
                self.asked.marks.add("more")
                column, end = measured(one.lemma_.lower())
                self.asked.columns.append(column(self.table))
                self.asked.turned = end < 0
                self.used.add(self.lows.index("than", at))
            elif one.tag_ in ("JJR", "RBR") and "than" not in self.lows[at:]:
                self._an_end(one, low)
                self.asked.marks.add("of two")
                self.used |= {place for place, other in enumerate(self.lows) if other == "or" and len(self.asked.rows) == 2}
            elif low in _FIRST and any(column in self.numeric for column in self.asked.columns) and not self.asked.end:
                self.asked.end = _FIRST[low]
            else:
                continue
            self.used.add(at)

    def _an_end(self, one: Any, low: str) -> None:
        if self.asked.end:
            raise LeftOpenError("two ends")
        self.asked.end = _ENDS.get(low, 0) or _THAN.get(low, 0)
        if not self.asked.end:
            column, end = measured(one.lemma_.lower() if one.lemma_.lower() != low else re.sub(r"i?est$", "", low))
            self.asked.end = end
            if not self.asked.columns:
                try:
                    self.asked.columns.append(column(self.table))
                except LeftOpenError:
                    if len(self.numeric) != 1 and "apart" not in {"apart" for other in self.lows if other in _APART}:
                        raise

    def _rest(self) -> None:
        """No word may be left that could turn the question."""
        for at, one in enumerate(self.words):
            if at in self.used or one.lower_ in _ASKS or one.lower_ in ("a", "an", "its", "it", "did", "do", "does", "there", "$", "in"):
                continue
            if one.dep_ == "neg" or one.lower_ in ("no", "not", "never", "except", "without", "other", "only", "or", "if", "per"):
                raise LeftOpenError(one)
            root = one.lemma_.lower()
            if one.pos_ in ("DET", "ADP", "AUX", "CCONJ", "PART", "SCONJ", "PRON") or root in ("have", "be"):
                continue
            if any(plain(low) == plain(column.unit) for column in self.table.columns if column.unit for low in (one.lower_, root)):
                continue
            if one.pos_ == "VERB" and any(child.dep_ == "dobj" and child in self.words and self.words.index(child) in self.column_at for child in one.children):
                continue  # "pays the most rent" asks for the rent
            if root == "number" and self.lows[at + 1:at + 2] == ["of"] and {at + 2, at + 3} & set(self.column_at):
                continue
            if one.pos_ == "NOUN" and any(child.dep_ == "compound" and self.words.index(child) in self.used for child in one.children if child in self.words):
                continue  # "the math score" is what stands under "Math"
            told = [column for column in range(len(self.table.columns)) if _about(root, self.table.columns[column].name)]
            if len(told) == 1 and one.pos_ in ("NOUN", "PROPN", "VERB", "ADJ"):
                self.asked.columns += told if told[0] not in self.asked.columns else []
            elif not (one.pos_ == "VERB" and len(self.numeric) == 1 or root in _ANY):
                raise LeftOpenError(one)


# ── what it comes to ───────────────────────────────────────────────────


def _put(value: Fraction, table: Table, column: int) -> str:
    cell = number_in(table.rows[0][column])
    unit = table.columns[column].unit or (cell[1] if cell else "")
    said = str(value) if value.denominator == 1 else f"{float(value):.2f}".rstrip("0").rstrip(".") if value.denominator < 10**6 else str(value)
    return f"{unit}{said}" if unit in ("$", "€", "£") else f"{said} {unit}".strip()


def _names(rows: Sequence[Row], column: int) -> str:
    said = [row[column] for row in rows]
    return said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}"


def _come_to(table: Table, asked: _Asked, lows: Sequence[str]) -> str:  # noqa: PLR0912
    numeric = _numeric(table)
    columns = list(dict.fromkeys(asked.columns))
    of = [at for at in columns if at in numeric]
    labels = [at for at in columns if at not in numeric and (at or not asked.rows)]
    rows = [row for row in table.rows if all(limit(row) for limit in asked.limits)]
    named = list(dict.fromkeys((row, many) for _, row, many in asked.rows))
    one_of = {place for place, _, _ in asked.rows}
    counts_rows = lows[:2] == ["how", "many"] and (not of or bool(asked.limits))
    column = of[0] if len(of) == 1 else numeric[0] if not of and len(numeric) == 1 else -1
    if asked.end:
        among = [row for row, _ in named] or rows
        if not among or "of two" in asked.marks and len(among) != 2:
            raise LeftOpenError("not two")
        if "apart" in asked.marks and len(of) == 2:
            worth = lambda row: abs(_value(row[of[0]]) - _value(row[of[1]]))  # noqa: E731
        elif column >= 0:
            worth = lambda row: _value(row[column])  # noqa: E731
        else:
            raise LeftOpenError("the end of what")
        best = max(worth(row) * asked.end for row in among)
        at_it = [row for row in among if worth(row) * asked.end == best]
        if len(at_it) != 1:
            raise LeftOpenError("two at the end")
        if lows[0] in ("what", "how") and not labels and of and lows[1:2] in (["is"], ["was"], ["'s"], ["many"], ["much"]):
            return _put(best * asked.end, table, column) if column >= 0 else str(best)
        return _names(at_it, labels[0] if labels else 0)
    if {"more", "less"} & asked.marks or "apart" in asked.marks:
        if len(named) != 2 or column < 0:
            raise LeftOpenError("two to hold against each other")
        gap = _value(named[0][0][column]) - _value(named[1][0][column])
        gap = abs(gap) if "apart" in asked.marks else gap if ("more" in asked.marks) is not asked.turned else -gap
        if gap < 0:
            raise LeftOpenError("it is the other way round")
        return _put(gap, table, column)
    if "mean" in asked.marks and column >= 0 and (rows or named):
        among = [row for row, _ in named] or rows
        return _put(sum(_value(row[column]) for row in among) / len(among), table, column)
    if "sum" in asked.marks and column >= 0 and not named and rows:
        return _put(sum(_value(row[column]) for row in rows), table, column)
    if "rows" in asked.marks:
        if not rows or named:
            raise LeftOpenError("none")
        return str(len(rows)) if counts_rows else _names(rows, labels[0] if labels else 0)
    if named and lows[0] == "how" and column >= 0 and one_of == {0}:
        if len(named) > 1 and not ({"sum"} & asked.marks or "and" in lows):
            raise LeftOpenError("each of them")
        return _put(sum(many * _value(row[column]) for row, many in named), table, column)
    columns = [at for at in columns if at]
    if len(named) == 1 and len(columns) == 1 and lows[0] in ("what", "which", "who", "where", "when"):
        return named[0][0][columns[0]]
    raise LeftOpenError("nothing known is asked")


def asked_of_rows(table: Table, tokens: Sequence[Any]) -> str:
    """What the question in ``tokens`` comes to by ``table``. LeftOpenError where a word of it has no part in that."""
    reading = _Reading(table, [one for one in tokens if not one.is_space])
    asks = [at for at, low in enumerate(reading.lows) if low in _ASKS and not (low in ("much", "many") and reading.lows[at - 1:at] == ["how"])]
    if len(asks) != 1:
        raise LeftOpenError("two things are asked")
    return _come_to(table, reading.read(), reading.lows)
