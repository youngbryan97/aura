"""What is asked of a table that stands in the request, worked out from its own cells: "Which of these is the cheapest?", "How many of them
weigh more than 12 kg?", "What is the average age?".

A question is taken apart into which rows it means (core/cognition/rows_a_question_means.py) and what it wants of them: how many there
are, what they are called, what stands in one of their cells or what a column of them comes to. A row added or taken away in the words
between is added or taken away first. A sentence that is not read to its last word leaves the whole of it open.
"""
from __future__ import annotations

import functools
from collections.abc import Sequence

from core.cognition.figures_of_a_table import _held_against, _what_is
from core.cognition.rows_a_question_means import (
    CELL,
    ROW,
    LeftOpenError,
    Question,
    Row,
    Sheet,
    plain,
)
from core.language.a_table_in_text import number_in, tables_in
from core.language.days_in_text import MONTHS, WEEKDAYS
from core.language.options_offered import options_offered
from core.language.words_of_a_sentence import DENIES, Word, can_be_done, names_in, words_of

__all__ = ["asked_of_a_table"]


#: The parts a table has, and what is said of it when it is only being shown.
_ABOUT_A_TABLE = frozenset({"table", "row", "line", "header", "heading", "column", "list", "entry", "data", "here", "there", "below", "above", "following", "similar",
                            "another", "second", "first", "each", "every", "subsequent", "other", "next", "where", "but", "and", "this", "these", "is", "are", "a", "an",
                            "the", "of", "in", "for", "with", "show", "give", "contain", "have", "be", "some", "all", "their", "its", ":", ",", "consider", "look",
                            "at", "on", "about", "information", "name", "that", "it", "we", "i", "you", "represent", "describe", "see", "from", "my", "our", "your", "which"})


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
    # "Wed" in a table is Wednesday in the question.
    in_full = {name[:3]: name for name in (*WEEKDAYS, *MONTHS)}
    cut = {in_full[row.name.casefold()]: row.name.casefold() for row in sheet.rows if row.name.casefold() in in_full}
    names |= dict.fromkeys(cut, ROW)
    longest = max((len(name.split()) for name in names), default=1) + 2
    kept: list[Word] = []
    at = 0
    while at < len(words):
        for stop in range(min(len(words), at + longest), at, -1):
            if (said := text[words[at].start:words[stop - 1].stop].casefold()) in names:
                said, tag = cut.get(said, said), names[said]
                kept.append(Word(said, said, "PROPN", tag, said, words[at].start))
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
        for span, words in sentences:
            words = _whole_names(words, text, sheet)
            if words[-1].low == "?":
                put = _held_against(words, span, sheet, offered)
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
