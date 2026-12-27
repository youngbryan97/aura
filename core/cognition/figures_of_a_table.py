"""What a question about a table comes to: a value, a count, a name, or what a row and a column hold where they cross."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import Any

from core.cognition.rows_a_question_means import (
    ROW,
    LeftOpenError,
    Measure,
    Question,
    Rows,
    Sheet,
    column_of_the_verb,
    counts,
    measured,
    most_of,
    named_column,
    plain,
    without_the_table,
)
from core.language.a_table_in_text import number_in
from core.language.days_in_text import MONTHS, WEEKDAYS
from core.language.options_offered import Offered
from core.language.words_of_a_sentence import Word, can_be_done

_STATISTICS: dict[str, Callable[[list[Fraction]], Fraction]] = {
    **dict.fromkeys(("total", "sum", "cumulated", "cumulative", "combined", "overall", "aggregate"), lambda all_: sum(all_, Fraction())),
    **dict.fromkeys(("average", "mean"), lambda all_: sum(all_, Fraction()) / len(all_)),
    "maximum": max,
    "minimum": min,
}
#: How "all three" says how many rows there are.
_HOW_MANY_ROWS = {2: ("two", "2", "both"), 3: ("three", "3"), 4: ("four", "4"), 5: ("five", "5"), 6: ("six", "6"), 7: ("seven", "7"), 8: ("eight", "8"), 9: ("nine", "9"), 10: ("ten", "10")}


def _answered(words: Sequence[Word], sheet: Sheet) -> tuple[str | int | Fraction | bool, str]:
    """What a question comes to, and the unit it is in."""
    ask = Question(sheet)
    words = [one for one in words if one.low not in ("?", ".")]
    lows = [one.low for one in words]
    if lows[:2] == ["how", "many"] and len(words) > 4 and words[-1].root == "have" and words[-2].tag == ROW:
        # "How many boxes does Monday have?" asks for what stands in its cell.
        return _one_value(ask, ask.those(words[-2:-1]), named_column(" ".join(one.root for one in words[2:-2] if one.root != "do")))
    if lows[:2] in (["how", "many"], ["how", "much"]) and (came := _of_named_rows(ask, words[2:]) or _where_they_cross(ask, words[2:])) is not None:
        return came
    if lows[:2] == ["how", "many"] and len(words) > 2:
        return _how_many(ask, words[2:]), ""
    if lows[:1] == ["what"] and lows[1:2] == ["do"] and "all" in lows and set(lows) & {"together", "altogether", "total"} or lows[:3] == ["how", "much", "do"] and "all" in lows and set(lows) & {"together", "altogether", "total"}:
        # "What do all three cost together?"
        verb = next((one for one in words[2:] if one.root != "do" and (one.pos == "VERB" or can_be_done(one.root)) and one.low not in ("together", "altogether", "total")), None)
        over = [one for one in words[1:] if one is not verb and one.low not in ("do", "all", "of", "them", "these", "the", "in", "much", "together", "altogether", "total", *_HOW_MANY_ROWS.get(len(sheet.rows), ()))]
        if verb is None or over or len(sheet.tables) != 1:
            raise LeftOpenError(lows)
        values = [ask.value(row, column_of_the_verb(verb.root)) for row in sheet.rows]
        return sum((value for value, _ in values), Fraction()), values[0][1].unit
    if lows[:1] == ["how"] and len(words) > 3 and words[2].root == "be":
        return _one_value(ask, ask.those(words[3:]), measured(lows[1])[0])
    if lows[:2] == ["how", "much"] and words[2:3] and words[2].root == "do" and (words[-1].pos == "VERB" or can_be_done(words[-1].root)):
        return _one_value(ask, ask.those(words[3:-1]), column_of_the_verb(words[-1].root))
    if lows[:1] in (["what"], ["which"], ["who"]) and len(words) > 2:
        if words[1].root == "be" and (lows[0] != "who" or lows[2] in ("the", "a", "an") or words[2].tag == ROW):
            return _what_is(ask, words[2:])
        verb = next((at for at, one in enumerate(words) if at > 1 and (one.pos in ("AUX", "VERB") or one.root in ("be", "have", "cost", "weigh"))), None)
        head = words[1:verb] if lows[0] != "who" else [Word("one", "one", "NOUN", "NN", "one", words[0].start)]
        if lows[0] == "who":
            verb = 1
        if verb is None:
            raise LeftOpenError(lows)
        rows = ask.those(head)
        after = without_the_table(words[verb:])
        if after[0].root == "be" and len(after) > 1 and after[1].low == "the":
            of_them = ask.those(after[1:])
            return _names([row for row in rows if row in of_them]), ""
        so = ask.so(after)
        return _names([row for row in rows if so(row)]), ""
    if words and words[0].root in ("be", "do") and len(words) > 3 and words[1].tag == ROW:
        row, = ask.those(words[1:2])
        return ask.so(words[2:])(row), ""
    raise LeftOpenError(lows)


def _held_against(words: Sequence[Word], span: Any, sheet: Sheet, offered: Offered | None) -> str:
    """The question's answer by the first of her two readings that takes every word of it."""
    from core.cognition.asked_of_rows import asked_of_rows

    try:
        return _put(*_answered(words, sheet), offered)
    except LeftOpenError:
        if offered is not None or len(sheet.tables) != 1 or not sheet.rows:
            raise
        return asked_of_rows(replace(sheet.tables[0], rows=tuple(row.cells for row in sheet.rows)), list(span))


def _of_named_rows(ask: Question, words: Sequence[Word]) -> tuple[Fraction, str] | None:
    """How many points one team scored, and how many more of them than another: what stands in the cells of the rows that are named."""
    from core.language.what_a_word_names import an_act_of

    named = [at for at, one in enumerate(words) if one.tag == ROW]
    lows = [one.low for one in words]
    together = len(named) > 1 and bool(set(lows) & {"together", "altogether", "total", "combined", "all"}) and lows[0] not in ("more", "fewer", "less") and not set(lows) & {"or", "than"}
    if len(ask.sheet.tables) != 1 or not named or len(named) > 2 and not together:
        return None
    more = lows[0] if lows and lows[0] in ("more", "fewer", "less") else ""
    if (len(named) == 2) != bool(more) and not together or more and "than" not in lows[named[0]:named[1]]:
        return None
    stop = next((at for at, one in enumerate(words) if at >= bool(more) and one.pos not in ("NOUN", "ADJ")), 0)
    said = " ".join(one.root for one in words[bool(more):stop])
    column = named_column(said)
    if not said or not any(plain(said) == plain(one.name) or counts(plain(one.name), plain(said)) for one in ask.sheet.tables[0].columns):
        return None
    rest = [one for one in words[stop:] if one.tag != ROW and one.low not in ("together", "altogether", "total", "combined", "all") and one.root != "do" and one.pos not in ("AUX", "DET", "ADP", "ADV", "SCONJ", "CCONJ", "PUNCT")]
    # What was lost, or taken away, is not what stands there.
    if len(rest) > 1 or rest and (rest[0].pos != "VERB" and not can_be_done(rest[0].root) or an_act_of(rest[0].root, most=1, lose=0, remove=0, need=0, lack=0, waste=0)):
        return None
    values = [ask.value(next(row for row in ask.sheet.rows if row.name.casefold() == words[at].low), column) for at in named]
    came = sum((value for value, _ in values), Fraction()) if together else values[0][0] if not more else (values[0][0] - values[1][0]) * (1 if more == "more" else -1)
    return (came, values[0][1].unit) if came >= 0 or not more else None


def _where_they_cross(ask: Question, words: Sequence[Word]) -> tuple[Fraction, str] | None:
    """What a team scored on Wednesday, where the rows are teams and the columns are days: the cell of the two, and one held against another."""
    in_full = {one[:3]: one for one in (*WEEKDAYS, *MONTHS)}
    if len(ask.sheet.tables) != 1 or not words:
        return None
    columns = [one.name for one in ask.sheet.tables[0].columns[1:]]
    when = {in_full.get(name.casefold(), name.casefold()): name for name in columns}
    # Only a table whose every column is a time holds one kind of number, which the question names and the table need not.
    if not all(name in in_full.values() or re.fullmatch(r"(?:19|20)\d\d", name) for name in when) or len(when) < 2:
        return None
    rows, times = [one for one in words if one.tag == ROW], [when[one.low] for one in words if one.low in when]
    lows = [one.low for one in words]
    more = lows[0] if lows[0] in ("more", "fewer", "less") else ""
    if sorted((len(rows), len(times))) != ([1, 2] if more else [1, 1]) or more and "than" not in lows:
        return None
    left = [one for one in words[bool(more):] if one.tag != ROW and one.low not in when and one.root != "do" and one.pos not in ("AUX", "DET", "ADP", "SCONJ", "PUNCT")]
    if not left or left[0].pos != "NOUN" or len(left) > 2 or left[1:] and not (left[1].pos == "VERB" or can_be_done(left[1].root)):
        return None
    values = [ask.value(next(row for row in ask.sheet.rows if row.name.casefold() == one.low), named_column(time))[0] for one in rows for time in times]
    came = values[0] if not more else (values[0] - values[1]) * (1 if more == "more" else -1)
    return (came, "") if came >= 0 else None


def _how_many(ask: Question, words: Sequence[Word]) -> int:
    words = without_the_table(words)
    if not words:
        raise LeftOpenError(words)
    if words[0].root == "column" and all(one.root in ("column", "be", "do", "have") for one in words) and len(ask.sheet.tables) == 1:
        return len(ask.sheet.tables[0].columns)
    if words[0].low in ("species", "kinds", "sorts", "types") and all(ask.sheet.kinds):
        words = [one for one in words[1:] if one.root != "be"]
        if not words or words[0].low == "of" and set(ask.of_kind(words[-1])) == set(ask.sheet.rows):
            return len({row.kind for row in ask.sheet.rows})
        raise LeftOpenError(words)
    verb = next((at for at, one in enumerate(words) if at and (one.pos in ("AUX", "VERB") or one.root in ("be", "have", "weigh", "cost") or one.low == "weight" and at + 2 < len(words))), len(words))
    rows = ask.those(words[:verb])
    after = words[verb:]
    if len(after) > 1 or after and after[0].root != "be":
        so = ask.so(after)
        rows = [row for row in rows if so(row)]
    return len(rows)


def _what_is(ask: Question, words: Sequence[Word]) -> tuple[str | int | Fraction, str]:
    lows = [one.low for one in words]
    while lows and lows[0] in ("the", "a"):
        words, lows = words[1:], lows[1:]
    if not words:
        raise LeftOpenError(words)
    if lows[0] in ("name", "names") and lows[1:2] == ["of"]:
        return _names(ask.those(words[2:])), ""
    if len(words) > 2 and words[0].tag == ROW and lows[1] in ("'s", "’s"):
        return _one_value(ask, ask.those(words[:1]), named_column(" ".join(one.root for one in words[2:])))
    of = next((at for at, low in enumerate(lows) if at and low in ("of", "for")), None)
    works = _STATISTICS.get(lows[0])
    if works is None and len(words) > 1 and (most := most_of(words[:1])) is not None and lows[1] in {plain(one.name) for table in ask.sheet.tables for one in table.columns}:
        # "the shortest height"
        works = max if measured(most[0])[1] * most[1] > 0 else min
    if works is not None:
        if of == 1:
            # "the average of the prices"
            words = [words[0], *(one for one in words[2:] if one.low not in ("all", "the"))]
            of = next((at for at, one in enumerate(words) if one.low == "of"), None)
        column = named_column(" ".join(one.root for one in words[1:of]))
        rows = ask.those(_each(words[of + 1:])) if of is not None else list(ask.sheet.rows)
        values = [ask.value(row, column) for row in rows]
        if not values or len({unit for _, (_, unit) in ((value, (one.name, one.unit)) for value, one in values)}) != 1:
            raise LeftOpenError(lows)
        return works([value for value, _ in values]), values[0][1].unit
    if of is not None:
        said = " ".join(one.root for one in words[:of])
        if all(plain(said) in {plain(one.name) for one in table.columns} for table in ask.sheet.tables):
            return _one_value(ask, ask.those(words[of + 1:]), named_column(said))
    return _names(ask.those(words)), ""


def _each(words: Sequence[Word]) -> Sequence[Word]:
    """"The penguins and giraffes" are all of both."""
    kinds = [one for one in words if one.pos in ("NOUN", "PROPN") and one.tag != ROW]
    if len(kinds) == 2 and [one.low for one in words if one not in kinds and one.low not in ("the", "all")] == ["and"]:
        return [Word("rows", "row", "NOUN", "NNS", "rows", words[0].start)] if words else words
    return words


def _one_value(ask: Question, rows: Rows, of: Measure) -> tuple[str | Fraction, str]:
    if len(rows) != 1:
        raise LeftOpenError(rows)
    row, = rows
    table = ask.sheet.tables[row.table]
    at = of(table)
    read = number_in(row.cells[at])
    return (read[0], table.columns[at].unit or read[1]) if read else (row.cells[at], "")


def _names(rows: Rows) -> str:
    names = [row.name for row in rows]
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names) or "None of them"


def _put(came: str | int | Fraction | bool, unit: str, offered: Offered | None) -> str:
    """The answer in words, by the option that says it where there are options. "" where none does."""
    from core.voice.duplex.spoken_form import two_digit_cardinal

    if isinstance(came, (int, Fraction)) and not isinstance(came, bool):
        if offered is not None:
            found = [one for one in offered.options if (said := number_in(one.says.strip(" ."))) and said[0] == came or two_digit_cardinal(one.says.strip(" .")) == came]
            return f"({found[0].label}) {found[0].says.rstrip(' .')}." if len(found) == 1 else ""
        value = Fraction(came)
        exact = value.denominator == 1 or not _left_over(value.denominator)
        said_so = f"{value.numerator:,}" if value.denominator == 1 else f"{float(value):,.10g}" if exact else f"about {float(value):,.2f}"
        return f"{unit}{said_so}." if unit in ("$", "€", "£", "¥") else f"{said_so}{'' if unit == '%' else ' ' * bool(unit)}{unit}."
    said = {True: "Yes", False: "No"}[came] if isinstance(came, bool) else str(came)
    if offered is None:
        return f"{said}."
    option = offered.that_says(said)
    return "" if option is None else f"({option.label}) {option.says.rstrip(' .')}."


def _left_over(denominator: int) -> int:
    """What is left of ``denominator`` without its twos and fives: with nothing left, the number ends."""
    for prime in (2, 5):
        while denominator % prime == 0:
            denominator //= prime
    return denominator - 1
