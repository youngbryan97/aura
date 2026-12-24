"""What is asked of a table that stands in the request, worked out from its own cells: "Which of these is the cheapest?", "How many of them
weigh more than 12 kg?", "What is the average age?".

A question is taken apart into which rows it means (core/cognition/rows_a_question_means.py) and what it wants of them: how many there
are, what they are called, what stands in one of their cells or what a column of them comes to. A row added or taken away in the words
between is added or taken away first. A sentence that is not read to its last word leaves the whole of it open.
"""
from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from fractions import Fraction

from core.cognition.rows_a_question_means import (
    CELL,
    ROW,
    LeftOpenError,
    Measure,
    Question,
    Row,
    Rows,
    Sheet,
    column_of_the_verb,
    measured,
    most_of,
    named_column,
    plain,
    without_the_table,
)
from core.language.a_table_in_text import number_in, tables_in
from core.language.options_offered import Offered, options_offered
from core.language.words_of_a_sentence import DENIES, Word, can_be_done, names_in, words_of

__all__ = ["asked_of_a_table"]

#: The parts a table has, and what is said of it when it is only being shown.
_ABOUT_A_TABLE = frozenset({"table", "row", "line", "header", "heading", "column", "list", "entry", "data", "here", "there", "below", "above", "following", "similar",
                            "another", "second", "first", "each", "every", "subsequent", "other", "next", "where", "but", "and", "this", "these", "is", "are", "a", "an",
                            "the", "of", "in", "for", "with", "show", "give", "contain", "have", "be", "some", "all", "their", "its", ":", ",", "consider", "look",
                            "at", "on", "about", "information", "name", "that", "it", "we", "i", "you", "represent", "describe", "see", "from", "my", "our", "your", "which"})
_STATISTICS: dict[str, Callable[[list[Fraction]], Fraction]] = {
    **dict.fromkeys(("total", "sum", "cumulated", "cumulative", "combined", "overall", "aggregate"), lambda all_: sum(all_, Fraction())),
    **dict.fromkeys(("average", "mean"), lambda all_: sum(all_, Fraction()) / len(all_)),
    "maximum": max,
    "minimum": min,
}


# ── what is asked of them ──────────────────────────────────────────────


def _answered(words: Sequence[Word], sheet: Sheet) -> tuple[str | int | Fraction | bool, str]:
    """What a question comes to, and the unit it is in."""
    ask = Question(sheet)
    words = [one for one in words if one.low not in ("?", ".")]
    lows = [one.low for one in words]
    if lows[:2] == ["how", "many"] and len(words) > 2:
        return _how_many(ask, words[2:]), ""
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


# ── the words round the table ──────────────────────────────────────────


def _told(words: Sequence[Word], text: str, sheet: Sheet, added: list[tuple[int, tuple[str, ...]]]) -> bool:
    """Take what a sentence says of the tables into ``sheet``. False where it says something that is not read."""
    from core.cognition.what_is_there import takes_away
    from core.language.what_a_word_names import an_act_of

    verb = next((one for one in words if one.pos == "VERB"), None)
    if verb is None and words[0].tag not in (ROW, CELL) and can_be_done(words[0].low):
        # "Add Ana, 22, ...": with its capital the grammar takes the verb for a name.
        verb = words[0]
    kinds = {kind for kind in sheet.kinds if kind}
    rest = [one for one in words if one.root not in _ABOUT_A_TABLE and one.low not in _ABOUT_A_TABLE and one.low not in (".", "now", "then", "named", "called", "to") and one.root not in kinds]
    if verb is not None and takes_away(verb.root):
        gone = [one.low for one in words if one.tag == ROW]
        if not gone or any(one is not verb and one.tag != ROW for one in rest):
            return False
        sheet.rows = [row for row in sheet.rows if row.name.casefold() not in gone]
        return True
    if verb is not None and an_act_of(verb.root, add=0, most=3):
        if not added and (cells := _row_in_words(words, verb, text, sheet)) is not None:
            sheet.rows.append(Row(sheet.kinds[0], 0, cells))
            return True
        if not added or any(one is not verb for one in rest):
            return False
        at, cells = min(added)
        if at < verb.start:
            return False
        added.remove((at, cells))
        table = next(at for at, one in enumerate(sheet.tables) if len(one.columns) == len(cells) and (len(sheet.tables) == 1 or sheet.kinds[at] in {one.root for one in words}))
        # It is the last of its own table, whatever tables follow.
        sheet.rows.insert(sum(row.table <= table for row in sheet.rows), Row(sheet.kinds[table], table, cells))
        return True
    if any(one.tag == ROW for one in words):
        return _examples(words, sheet)
    return not rest or _only_shows(words)


def _only_shows(words: Sequence[Word]) -> bool:
    """"Here are the mugs we sell:": what a table is of, and nothing that changes it."""
    lows = [one.low for one in words]
    return lows[-1] in (":", ".") and ":" in lows[-3:] and (lows[0] in ("here", "this", "these", "below") or "table" in lows[:3]) and not any(
        one.pos == "NUM" or one.low in DENIES or one.low in ("except", "without", "excluding", "unless", "if", "ignore", "but") for one in words)


def _row_in_words(words: Sequence[Word], verb: Word, text: str, sheet: Sheet) -> tuple[str, ...] | None:
    """The row of "Add Ana, 22, 40000 to the table", where there is one table and it has that many columns."""
    at = next((one.start for one in reversed(words) if one.low == "to"), None)
    if at is None or len(sheet.tables) != 1 or at < verb.stop or any(one.root not in _ABOUT_A_TABLE and one.low not in ("to", ".") for one in words if one.start >= at):
        return None
    cells = tuple(cell.strip() for cell in text[verb.stop:at].split(", "))
    like = sheet.tables[0].rows[0]
    return cells if len(cells) == len(like) and all(cells) and all((number_in(cell) is None) == (number_in(one) is None) for cell, one in zip(cells, like, strict=True)) else None


def _examples(words: Sequence[Word], sheet: Sheet) -> bool:
    """"For example: the age of Ana is 7, the weight of Ben is 15 kg": true of the table, or not to be passed over."""
    ask, parts = Question(sheet), [[]]
    for one in words:
        if one.low in (",", ":", ";", "and", "."):
            parts.append([])
        else:
            parts[-1].append(one)
    for part in parts:
        lows = [one.low for one in part]
        if not part or lows in (["for", "example"], ["e.g."], ["so"], ["for", "instance"]):
            continue
        at = next((at for at, one in enumerate(part) if one.root == "be"), 0)
        try:
            value, unit = _what_is(ask, part[:at]) if at else ("", "")
        except LeftOpenError:
            return False
        said = number_in(" ".join(one.text for one in part[at + 1:]))
        if said is None or said[0] != value or said[1] and unit and said[1].casefold() != unit.casefold():
            return False
    return True


def _kinds(words: Sequence[Word], columns: set[str]) -> list[str]:
    """The things a sentence says the rows are: "each line is a penguin", "a table of cities"."""
    return [one.root for one in words if one.pos == "NOUN" and one.root not in _ABOUT_A_TABLE and one.root not in columns]


def _whole_names(words: Sequence[Word], text: str, sheet: Sheet) -> tuple[Word, ...]:
    """``words`` with each name of a row, and each cell that is words, as one word, however many it is written in."""
    names = {cell.casefold(): CELL for row in sheet.rows for cell in row.cells[1:] if number_in(cell) is None}
    names |= dict.fromkeys((row.name.casefold() for row in sheet.rows), ROW)
    longest = max((len(name.split()) for name in names), default=1) + 2
    kept: list[Word] = []
    at = 0
    while at < len(words):
        for stop in range(min(len(words), at + longest), at, -1):
            if (said := text[words[at].start:words[stop - 1].stop].casefold()) in names:
                kept.append(Word(said, said, "PROPN", names[said], said, words[at].start))
                at = stop
                break
        else:
            kept.append(words[at])
            at += 1
    return tuple(kept)


@functools.lru_cache(maxsize=8)
def asked_of_a_table(text: str) -> Sheet | None:
    """What the questions of ``text`` come to, worked out from the tables in it, where every sentence was read. What comes back is kept for
    the next that asks, and is not to be changed."""
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    if "?" not in text or not (tables := tables_in(text)):
        return None
    offered, sheet = options_offered(text), Sheet(tables=tables)
    words_only = text
    spans = [one.span for one in tables] + ([offered.span] if offered else [])
    added: list[tuple[int, tuple[str, ...]]] = []
    at = 0
    for line in text.splitlines(keepends=True):
        if not any(start < at + len(line) and at < stop for start, stop in spans):
            for table in tables:
                if (cells := table.cells(line)) is not None and all((number_in(cell) is None) == (number_in(like) is None) for cell, like in zip(cells, table.rows[0], strict=True)):
                    added.append((at, cells))
                    spans.append((at, at + len(line.rstrip())))
                    break
        at += len(line)
    for start, stop in spans:
        # What stands before a table is said before it: a sentence does not run on through it.
        words_only = words_only[:start] + " ." + " " * (stop - start - 2) + words_only[stop:]
    document = parse(words_only)
    if document is None:
        return None
    names, roots = names_in(document), {one.lower_: one.lemma_.lower() for one in document if one.pos_ in ("NOUN", "PROPN")}
    columns = {plain(one.name) for table in tables for one in table.columns}
    sentences = [(span, words_of([one for one in span if not one.is_space], roots, names)) for span in sentences_by_their_marks(document)]
    sentences = [(span, words) for span, words in sentences if any(one.low[:1].isalpha() for one in words)]
    for table in tables:
        before = [words for span, words in sentences if span.start_char < table.span[0]]
        said = _kinds(before[-1], columns) if before and before[-1][-1].low != "?" else []
        sheet.kinds.append(said[-1] if said else "")
    sheet.rows = [Row(sheet.kinds[at], at, row) for at, table in enumerate(tables) for row in table.rows]
    try:
        for _, words in sentences:
            words = _whole_names(words, text, sheet)
            if words[-1].low == "?":
                put = _put(*_answered(words, sheet), offered)
                if not put:
                    return None
                sheet.answers.append(((words[0].start, words[-1].stop), put))
            elif not _told(words, text, sheet, added):
                return None
    # not a failure: what is not read to its last word is left to whoever can.
    except LeftOpenError:
        return None
    if added or not sheet.answers:
        return None
    return sheet
