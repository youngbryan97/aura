"""A text put right where it breaks what was asked of the writing and no word of it has to be written anew.

Capitals, commas and dashes, the words it is to end on and the request it is to say back first can be changed exactly. What
needs other words is left as it is, and ``not_kept`` goes on saying so.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from core.language.asked_of_a_whole_text import (
    CAPITAL,
    ENDS_ON,
    IN_CASE,
    MARKS,
    OPENS_ON,
    SMALL,
    Demand,
    as_plain_text,
)
from core.language.english_grammar import parse
from core.language.what_the_writing_keeps_to import demands_on_the_writing, not_kept, said_back_to

__all__ = ["put_right"]


def put_right(request: str, text: str) -> str:
    """``text`` with what can be settled exactly put right, and no word of it written anew: the words it is to end on, what is to be
    said back before it, marks that are to be left out, words in capitals, and all of it in one case. What needs other words is left."""
    broken = not_kept(request, text)
    if back := next((one for one in broken if one.kind == OPENS_ON), None):
        text = _opening_on(text, back.what)
    own = said_back_to(demands_on_the_writing(request) or (), text)
    said_back, text = text[:own], text[own:]
    for one in sorted(broken, key=_last_is_the_case):
        if one.kind == ENDS_ON:
            text = _ending_on(text, one.what)
        elif one.kind == IN_CASE and one.what == CAPITAL:
            text = _more_in_capitals(request, text, one) if one.counts(text)[0] < one.fewest else _fewer_in_capitals(text, one)
        elif one.kind == MARKS and one.most == 0 and one.what in (CAPITAL, SMALL):
            text = text.lower() if one.what == CAPITAL else text.upper()
        elif one.kind == MARKS and one.most == 0:
            text = _without_marks(text, one.what, frozenset(mark for each in broken if each.kind == MARKS and each.most == 0 for mark in each.what))
    return said_back + text


def _last_is_the_case(one: Demand) -> int:
    """Whatever is added has to be in the case that was asked for as well."""
    return 2 if one.kind == MARKS and one.what in (CAPITAL, SMALL) else int(one.kind == IN_CASE)


def _ending_on(text: str, words: str) -> str:
    """``text`` cut off after ``words`` where they stand in its last line, and with them added where they do not."""
    at = text.lower().rfind(words.lower())
    if at >= 0 and "\n" not in text[at + len(words):].strip():
        return text[:at + len(words)]
    return f"{text.rstrip()}\n\n{words}"


def _opening_on(text: str, asked: str) -> str:
    """``text`` with what it was to say back put before it, or in place of a telling of it that is not word for word."""
    import difflib

    many = len(asked.split())
    told = re.match(rf"\s*(?:\S+\s*){{{many}}}", text)
    if told and difflib.SequenceMatcher(None, as_plain_text(told.group()), as_plain_text(asked)).ratio() > 0.8:
        text = text[told.end():]
    return f"{asked}\n\n{text.lstrip()}"


def _more_in_capitals(request: str, text: str, wanted: Demand) -> str:
    """``text`` with some of its words in capitals: those it stresses already, then those that name what was asked about, then its other
    nouns. The first time each is met."""
    document = parse(text)
    if document is None:
        return text
    stressed = [(at.start(1), at.end(1)) for at in re.finditer(r"\*\*([^*\n]+)\*\*|^#+ (.+)$", text, re.MULTILINE) if at.group(1)]
    asked = {word.lemma_.lower() for word in parse(request) or () if word.pos_ in ("NOUN", "PROPN")}
    nouns = [word for word in document if word.pos_ in ("NOUN", "PROPN") and word.is_alpha and len(word.text) > 2 and not word.text.isupper()]
    order = sorted(nouns, key=lambda word: (not any(start <= word.idx < end for start, end in stressed), word.lemma_.lower() not in asked, word.i))
    first: dict[str, Any] = {}
    for word in order:
        first.setdefault(word.lemma_.lower(), word)
    for word in list(first.values())[:max(0, wanted.fewest - wanted.counts(text)[-1])]:
        text = text[:word.idx] + word.text.upper() + text[word.idx + len(word.text):]
    return text


def _fewer_in_capitals(text: str, wanted: Demand) -> str:
    """``text`` with the words in capitals that are past the most allowed written small, the last ones first and names last of all."""
    document = parse(text)
    written = [word for word in document or () if word.is_alpha and len(word.text) > 1 and word.text.isupper()]
    past = int(max(0, wanted.counts(text)[-1] - wanted.most))
    for word in sorted(written, key=lambda one: (one.pos_ == "PROPN", -one.i))[:past]:
        small = word.text.capitalize() if word.is_sent_start or word.pos_ == "PROPN" else word.text.lower()
        text = text[:word.idx] + small + text[word.idx + len(word.text):]
    return text


#: Where these go, the rest still reads as it did. A question mark or a digit left out says something else.
_ONLY_SETS_APART = {"Pi", "Pf", "Ps", "Pe", "Pd"}


def _without_marks(text: str, marks: str, ruled_out: frozenset[str]) -> str:
    """``text`` without ``marks``, where they can go with no word changed. A comma between two things of a list becomes "and", one inside a
    number closes up, and any other goes. An exclamation ends in a full stop. In a program or a record a mark is part of what is meant."""
    if "```" in text or text.lstrip()[:1] in ("{", "["):
        return text
    if "," in marks:
        text = _without_commas(text)
    for mark in marks:
        if mark not in text or mark.isalnum():
            continue
        kind = unicodedata.category(mark)
        if mark == "!":
            text = re.sub(r"!+", ".", text)
        elif mark == ";":
            text = re.sub(r"\s*;\s*", ", " if "," not in ruled_out else " and ", text)
        elif kind == "Pd" and mark != "-":
            text = re.sub(rf"\s*{re.escape(mark)}\s*", ", " if "," not in ruled_out else " ", text)
        elif kind in _ONLY_SETS_APART or mark == '"':
            text = text.replace(mark, " " if kind == "Pd" else "")
    return text


def _without_commas(text: str) -> str:
    """"Red, green, and blue" is "red and green and blue". "However, it rained" is "However it rained"."""
    joins = set()
    for word in parse(text) or ():
        if word.text != "," or word.i + 1 >= len(word.doc):
            continue
        after = word.doc[word.i + 1]
        if after.pos_ != "CCONJ" and after.lower_ not in ("then", "which", "who") and any(
                one.dep_ in ("conj", "appos") and one.left_edge.i == word.i + 1 and one.dep_ == "conj" for one in (after, *after.ancestors)):
            joins.add(word.idx)
    out = []
    for at, one in enumerate(text):
        if one != ",":
            out.append(one)
        elif at in joins:
            out.append(" and")
        elif text[at + 1:at + 2].strip() and not (text[at - 1:at].isdigit() and text[at + 1].isdigit()):
            out.append(" ")
    return "".join(out)
