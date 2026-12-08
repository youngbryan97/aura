"""What a thing is, as independent sources say it, read from the grammar of their sentences and never by her model.

An inquiry of hers about a thing names it and asks nothing more: "Subtraction", "Sync (Unix)", "Chess engine". Until
24 November 2026 her model turned such a name into questions and judged what the pages answered. Since then the name
itself has been the question, and her checker reads only a statement found word for word in two sources, so it
credited none of them: on 8 December her record held 24 inquiries and not one question answered.

A person who looks a thing up reads first what it is. A page says so in a sentence in the present tense whose subject
is the thing and whose verb is "be" with a noun after it: "Subtraction is an operation that represents removal of
objects from a collection." The noun is the class the page puts the thing in, its genus in Aristotle's sense of a
definition. Where the noun only counts ("Blue is one of the three primary colours"), the class is what it is one of.
Two sources agree on what a thing is when they put it in the same class: the same word as spaCy's English vocabulary
spells it, so "colour" and "color" are one word. Whether they are two sources at all is her rule for every fact she
verifies (what_she_has_verified._assess): two publishers, different material, one of them of reference standing.

A name with a qualifier in brackets is that sense of the name. A page that never uses the qualifier's words is about
another sense and is not read for it: sync.com is not "Sync (Unix)".

Measured beside her checker on pages she read and pages kept for names she wants: ``MEASURED`` below. It answers
seldom and has not answered wrongly.
"""
from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unicodedata import normalize

if TYPE_CHECKING:
    from core.epistemics.checked_answer import AnswerEvidence
    from core.epistemics.what_she_has_verified import SourceReading

__all__ = ["MEASURED", "definitions_in", "thing_named", "what_it_is"]

#: What the reader did on 8 December 2026, beside her checker, which answers no bare name. What a person would accept
#: for each name was written down before its pages were read (~/.aura/claude-workbench/answer-keys).
#:   the pages she had read for 14 of her own inquiries, which it was built on: 1 answered (Resonance, "a phenomenon",
#:   Wikipedia and Georgia Tech), right; before the page was read a line at a time, 0
#:   25 topics she wants and had not looked into, the first four results of a search for each: 2 answered and right
#:   (Memory, Pain) before a subject's own words were read and then 1; this set was seen, so it is not the number
#:   13 more, drawn after the reader was settled and run once: 0 answered
#: Nothing it answered was wrong. Where it is silent the pages say what the thing is and no two counted publishers put
#: it in one class: one publisher twice (Wikipedia at two addresses, a forum copying it), an unranked site beside one
#: of reference standing, or two that word the class apart ("Construction is the field of ..." beside "... the
#: process ...") or speak about the thing rather than say what it is ("Person is a concept that has been addressed
#: ..."). Its answering more waits on more independent sources being read, not on reading these differently.
MEASURED = "dev 1/14, held out 2/25 then 1/25 (seen), fresh 0/13; 0 wrong; her checker 0 of all"

#: The most of a page read, as her checker reads it.
_READ = 9_000
#: A qualifier in brackets after a name: "Sync (Unix)".
_QUALIFIED = re.compile(r"(.+?)\s*\(([^()]+)\)")


def _keys(token: Any) -> frozenset[str]:
    """The ways a word may be matched: its lemma, and the lemma and the word as the vocabulary spells them."""
    lemma = token.lemma_.lower()
    return frozenset({lemma, token.vocab[lemma].norm_, token.norm_})


def _content(tokens: Any) -> list[Any]:
    return [t for t in tokens if t.pos_ in {"NOUN", "PROPN", "ADJ", "NUM"} and not t.is_punct]


def thing_named(question: str) -> tuple[Any, list[Any], list[Any]] | None:
    """The thing a bare name asks about: its head word, its words and the qualifier's words, each parsed; None for
    anything that says or asks something (a finite verb, a question mark)."""
    from core.language.english_grammar import parse

    words = " ".join(normalize("NFC", str(question or "")).split())
    if not words or len(words) > 120 or any(char in words for char in '?!"“”'):
        return None
    qualifier = ""
    if (bracketed := _QUALIFIED.fullmatch(words)) is not None:
        words, qualifier = bracketed.group(1), bracketed.group(2)
    named = parse(words)
    if named is None or len(list(named.sents)) != 1:
        return None
    if any("Fin" in token.morph.get("VerbForm") for token in named):
        return None
    head = next(iter(named.sents)).root
    words_of = _content(named)
    qualified = parse(qualifier) if qualifier else None
    return head, words_of or [head], _content(qualified) if qualified is not None else []


#: What a noun's own words are: those that narrow it before it ("sky blue", "a software engine"), and a number or a noun
#: joined to it on either side ("Multiplication 4 in a Row"). What follows it in an apposition, a clause or a phrase says
#: more of the same thing, as in "Spanish (español), also known as Castilian".
_OWN = {"compound", "amod", "nmod", "poss", "nummod", "det", "case", "punct"}
_EITHER_SIDE = {"compound", "nummod"}


def _own_words(noun: Any) -> list[Any]:
    out = [noun]
    for child in noun.children:
        if (child.i < noun.i and child.dep_ in _OWN) or child.dep_ in _EITHER_SIDE:
            out.extend(_own_words(child))
    return out


def _is_the_thing(subject: Any, head: Any, words: Sequence[Any], qualifier: Sequence[Any]) -> bool:
    """Whether a sentence's subject is the thing: its head word is the thing's, every word of the name is among its own
    words, and it has no word of its own the name and its qualifier do not have. "Sky blue" is not blue."""
    if not _keys(subject) & _keys(head):
        return False
    own = [_keys(t) for t in _content(_own_words(subject))]
    named = [_keys(word) for word in (*words, *qualifier)]
    return (all(any(_keys(word) & one for one in own) for word in words)
            and all(any(one & name for name in named) for one in own))


def _class_of(predicate: Any) -> Any | None:
    """The class a noun after "be" puts the subject in: the noun itself, or what a number or pronoun counts."""
    if predicate.pos_ in {"NOUN", "PROPN"}:
        return predicate
    if predicate.pos_ in {"NUM", "PRON", "DET"}:
        for prep in (c for c in predicate.children if c.dep_ == "prep"):
            for object_ in (c for c in prep.children if c.dep_ == "pobj" and c.pos_ in {"NOUN", "PROPN"}):
                return object_
    return None


def definitions_in(text: str, head: Any, words: Sequence[Any], qualifier: Sequence[Any] = ()) -> list[tuple[str, str]]:
    """Each sentence of a page that says what the thing is, with the class it puts it in: (class, sentence), in the
    page's order."""
    from core.language.english_grammar import parse

    # A page is read a line at a time, as her page reader keeps it: a title or a table's cell has no full stop, and
    # read on into the next line it became the subject of the first sentence ("Medical condition Pain Pain is ...").
    lines = (" ".join(line.split()) for line in normalize("NFC", str(text or "")[:_READ]).splitlines())
    found = []
    for sentence in (s for line in lines if line for page in [parse(line)] if page is not None for s in page.sents):
        root = sentence.root
        if root.lemma_ != "be" or sentence.text.rstrip().endswith("?") or "Pres" not in root.morph.get("Tense"):
            continue
        if any(c.dep_ == "neg" or c.tag_ == "MD" for c in root.children):
            continue
        subjects = [c for c in root.children if c.dep_ == "nsubj"]
        if len(subjects) != 1 or subjects[0].i > root.i or not _is_the_thing(subjects[0], head, words, qualifier):
            continue
        for predicate in (c for c in root.children if c.dep_ == "attr"):
            class_ = _class_of(predicate)
            if class_ is not None and not _keys(class_) & _keys(head):
                found.append((class_.vocab[class_.lemma_.lower()].norm_, sentence.text.strip()))
                break
    return found


def _says_the_qualifier(text: str, qualifier: Sequence[Any]) -> bool:
    if not qualifier:
        return True
    from core.language.english_grammar import parse

    page = parse(" ".join(str(text or "")[:_READ].split()))
    if page is None:
        return False
    said = set().union(*(_keys(t) for t in page)) if len(page) else set()
    return all(_keys(word) & said for word in qualifier)


def _reading_day(raw: str, today: str) -> bool:
    from datetime import date

    try:
        return date.fromisoformat(raw).isoformat() == raw <= today
    except (TypeError, ValueError):
        return False


def what_it_is(question: str, readings: Sequence[SourceReading]) -> AnswerEvidence | None:
    """What the thing a bare name asks about is, where two independent sources put it in the same class; None where
    the question is not a bare name, or no two do."""
    from core.epistemics.checked_answer import AnswerEvidence, Reading
    from core.epistemics.what_she_has_verified import (
        INCONCLUSIVE,
        SUPPORTED,
        VERIFIED,
        Attestation,
        _assess,
        _web_identity,
    )

    thing = thing_named(question)
    if thing is None or len(readings) < 2:
        return None
    head, words, qualifier = thing
    today = time.strftime("%Y-%m-%d")
    said: list[tuple[SourceReading, list[tuple[str, str]]]] = []
    for reading in readings:
        if (reading.scope not in ("read_day", "timeless") or not _reading_day(reading.read_at, today)
                or not isinstance(reading.material_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", reading.material_digest)
                or not isinstance(reading.url, str) or not _web_identity(reading.url)):
            continue
        if not (reading.scope == "timeless" or reading.read_at == today) or not _says_the_qualifier(reading.excerpt, qualifier):
            continue
        said.append((reading, definitions_in(reading.excerpt, head, words, qualifier)))
    classes: dict[str, int] = {}
    for _reading, found in said:
        for position, (class_, _sentence) in enumerate(found):
            classes.setdefault(class_, position)
    # The class the most sources give first, and of those the one given earliest.
    ranked = sorted(classes, key=lambda c: (-sum(any(k == c for k, _ in found) for _, found in said), classes[c]))
    for class_ in ranked:
        observed, timeless = [], []
        for reading, found in said:
            quote = next((sentence for k, sentence in found if k == class_), "")
            row = Attestation(reading.url, SUPPORTED if quote else INCONCLUSIVE, quote, reading.read_at,
                              reading.material_digest, canonical_url=reading.canonical_url, related_urls=reading.related_urls)
            observed.append(row)
            timeless.append(row if reading.scope == "timeless" else replace(row, verdict=INCONCLUSIVE))
        assessment = _assess(observed)
        if assessment.status != VERIFIED:
            continue
        lasting = _assess(timeless)
        valid_on = "" if lasting.status == VERIFIED else today
        basis = lasting.basis if lasting.status == VERIFIED else assessment.basis
        evidence = tuple(Reading(row.url, row.source_digest, row.quote, row.read_at) for row in basis)
        return AnswerEvidence(question, evidence[0].excerpt, evidence, valid_on, candidate=class_)
    return None
