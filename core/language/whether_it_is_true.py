"""Whether a sentence asks if something is true, and what.

"Is it true that the Titanic sank in 1912?", "verify that Canberra is the capital", "find out whether Machu Picchu is in Peru"
and "is that right?" are one request put four ways. It was read by patterns of the words they open with, which on 21 December
2026 heard 52 of 70 ways of asking: "Hey Aura, is it true ..." and "can you check that ..." went by as if nothing were asked.

Her grammar gives the sentence's parts, and WordNet says what the words in them are:
- a question whether "it", "that" or "the claim that ..." is true. A word for true is one that shares a sense with "true" or
  "correct" or is near it ("accurate"), or a noun that names a kind of fact ("the case");
- something she is asked to do with a verb of checking ("verify", "confirm", "double-check") and a clause that says what, or
  "that" for what was said before;
- something she is asked to find out ("see", "find out", "look up") and a clause with "whether" or "if".
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Any

__all__ = ["AskedIfTrue", "asked_if_true", "what_was_said"]

_POINTS = frozenset({"it", "that", "this"})
_CLAUSES = ("ccomp", "csubj", "acl")
#: What stands in a sentence and is not one of its words: a formula ("17 * 23 = 391"), an address or a path, and what is put
#: before a verb with a hyphen.
_IN_A_FORMULA = r"[\d\s.,()+\-*/×÷^%]*"
_NO_WORDS = re.compile(rf"(?P<formula>[(\d]{_IN_A_FORMULA}(?:[<>]=?|[=≤≥≠]){_IN_A_FORMULA}[\d)])"
                       r"|(?P<path>(?<!\S)[^\s,;?!]*[/\\@_][^\s,;?!]*[^\s,;?!.])"
                       r"|(?<![\w-])(?P<prefix>[A-Za-z]+-)(?P<verb>[A-Za-z]+)")


@dataclass(frozen=True, slots=True)
class AskedIfTrue:
    """What a sentence asks the truth of: the claim in its own words, or "" where it points at what was said before."""

    claim: str
    #: Nothing else is asked beside it in the sentence.
    alone: bool


def asked_if_true(sentence: str) -> AskedIfTrue | None:
    """What ``sentence`` asks the truth of; None where it asks no such thing, or cannot be read now."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import directed_predicates

    words, places = _as_parsed(sentence)
    read = parse(words)
    if read is None:
        return None
    asked = directed_predicates(read)
    for word in read:
        found = _a_question_of_truth(word) if word.lemma_ == "be" else (_an_act_of_checking(word) if word.i in asked else None)
        if found is None:
            continue
        clause, apart = found
        alone = not any(one.dep_ == "conj" for one in word.children) and word.sent.root in (word, *word.ancestors)
        if clause is None:
            return AskedIfTrue("", alone)
        inside = _its_own_words(clause, apart)
        if not inside:
            return None
        start, end = places[inside[0].idx], places[inside[-1].idx + len(inside[-1].text) - 1] + 1
        return AskedIfTrue(sentence[start:end], alone and not any(one.tag_ in ("WP", "WRB", "WP$") for one in inside))
    return None


def _its_own_words(clause: Any, apart: list[Any]) -> list[Any]:
    """The words of a clause, without the "that" or "whether" before it, the marks round it, or a second thing asked for after
    it ("... and tell me")."""
    other = {under.i for one in clause.children if one.dep_ == "conj" and one.tag_ == "VB" and clause.tag_ != "VB"
             and not _has_a_subject(one) and not any(aux.dep_ in ("aux", "auxpass") for aux in clause.children)
             for under in one.subtree}
    first_other = min(other, default=len(clause.doc))
    inside = [one for one in clause.subtree if one not in apart and one.dep_ != "intj" and one.i < first_other]
    while inside and (inside[0].dep_ == "mark" or _parts(inside[0]) or _joins_as_that(inside[0])):
        inside.pop(0)
    while inside and (_parts(inside[-1]) or inside[-1].dep_ == "cc"):
        inside.pop()
    return inside


def _parts(word: Any) -> bool:
    """Whether a mark only parts sentences or clauses; one that opens or closes a quotation or an aside belongs to what it holds."""
    return word.is_punct and not (word.is_quote or word.is_bracket)


def _joins_as_that(word: Any) -> bool:
    """Whether "that" was hung on a noun it cannot point at: "that discrete moments are ..." has one moment too many."""
    return word.lower_ == "that" and word.dep_ == "det" and word.head.tag_ in ("NNS", "NNPS")


def what_was_said(statement: str) -> str:
    """What a statement says, without who said it: "I read that X" says X."""
    from core.language.english_grammar import parse

    words, places = _as_parsed(statement)
    read = parse(words)
    if read is None or len(list(read.sents)) != 1:
        return statement
    root = read[0].sent.root
    clause = next((one for one in root.children if one.dep_ == "ccomp" and _has_a_subject(one)), None)
    if clause is None or any(one.dep_ == "neg" for one in root.children):
        return statement
    inside = [one for one in clause.subtree if one.dep_ != "mark" and not one.is_punct]
    return statement[places[inside[0].idx]:places[inside[-1].idx + len(inside[-1].text) - 1] + 1]


def _as_parsed(sentence: str) -> tuple[str, list[int]]:
    """A sentence as her grammar reads it best, and where each character of that stood in it: begun with a capital, "double-check"
    as "check", and a formula or a path, which are no words, with words in their place."""
    words: list[str] = []
    places: list[int] = []

    def put(text: str, start: int, end: int) -> None:
        words.extend(text)
        places.extend([start] * (len(text) - 1) + [end - 1])

    at = 0
    for found in _NO_WORDS.finditer(sentence):
        prefix, start = found.group("prefix"), found.start()
        if prefix is not None and not _checks(found.group("verb").lower()):
            continue
        words.extend(sentence[at:start])
        places.extend(range(at, start))
        at = found.end("prefix") if prefix is not None else found.end()
        if prefix is None:
            put("it holds" if found.group("formula") else "Alpha", start, at)
    words.extend(sentence[at:])
    places.extend(range(at, len(sentence)))
    read = "".join(words)
    return read[:1].upper() + read[1:], places


def _has_a_subject(clause: Any) -> bool:
    return any(one.dep_ in ("nsubj", "nsubjpass") for one in clause.children)


def _is_finite(clause: Any) -> bool:
    return any(one.tag_ in ("VBZ", "VBD", "VBP", "MD") for one in (clause, *(aux for aux in clause.children if aux.dep_ in ("aux", "auxpass"))))


def _clause_below(*words: Any) -> Any | None:
    """The first whole clause that hangs on one of the words, straight or under "to say"."""
    for word in words:
        for one in word.children:
            if one.dep_ in _CLAUSES and _has_a_subject(one) and not any(who.tag_ in ("WDT", "WP") for who in one.children):
                return one
            if one.dep_ == "xcomp" and (under := _clause_below(one)) is not None:
                return under
    return None


def _a_question_of_truth(be: Any) -> tuple[Any | None, list[Any]] | None:
    """For "is it true that X?": the clause X and the words in it that are not its own; the clause is None for "is that true?"."""
    of = next((one for one in be.children if one.dep_ in ("nsubj", "csubj")), None)
    sentence = be.sent
    if of is None or not (be.i < of.i or sentence.text.rstrip().endswith("?")):
        return None
    points = of.lower_ in _POINTS and of.pos_ in ("PRON", "DET")
    if not points and not _is_a_statement(of):
        return None
    true = [one for one in sentence if one.i != of.i and _means_true(one)]
    called = next((one for one in true if one.head.i == be.i and one.dep_ in ("acomp", "attr", "advmod")), None)
    if points:
        # "Is it true whales are mammals": her grammar hangs "true" on the whales.
        after = next((one for one in sentence[of.i - sentence.start + 1:] if one.pos_ != "ADV"), None)
        near = called if called is not None else next((one for one in true if after is not None and one.i == after.i), None)
        if near is None:
            return None
        clause = _clause_below(be, near)
        if clause is not None:
            return clause, [near]
        to_do = any(one.dep_ == "xcomp" for word in (be, near) for one in word.children)
        return (None, []) if called is not None and not to_do and be.i < sentence.end and _says_no_more(be, called) else None
    clause = _clause_below(of)
    last = next((one for one in reversed(sentence) if not one.is_punct), None)
    near = called if called is not None else next((one for one in true if last is not None and one.i == last.i), None)
    if near is None:
        return None
    if clause is not None:
        return clause, [near]
    return (None, []) if _points_at(of) else None


def _says_no_more(be: Any, called: Any) -> bool:
    """Whether a question about "that" has nothing of its own beside the word for true: "is it true love?" has."""
    return not any(one.dep_ in ("prep", "relcl", "ccomp") for word in (be, called) for one in word.children)


def _an_act_of_checking(act: Any) -> tuple[Any | None, list[Any]] | None:
    """For "check that X" or "find out whether X": the clause; None for "check that"."""
    verb = "_".join([act.lemma_.lower(), *(one.lower_ for one in act.children if one.dep_ == "prt")])
    checks = _checks(verb)
    clause = next((one for one in act.children if one.dep_ in ("ccomp", "advcl") and one.i > act.i and _has_a_subject(one)), None)
    if clause is not None:
        if any(one.tag_ in ("WP", "WRB", "WP$", "WDT") for one in clause.subtree if one.i < clause.i) or not _is_finite(clause):
            return None
        mark = next((one.lower_ for one in clause.children if one.dep_ == "mark"), "")
        if mark in ("whether", "if") and (checks or _finds_out(verb)) or checks and clause.dep_ == "ccomp" and mark in ("that", ""):
            return clause, []
        return None
    what = next((one for one in act.children if one.dep_ == "dobj"), None)
    if not checks or what is None or not (what.lower_ in _POINTS or _is_a_statement(what) and _points_at(what)):
        return None
    if act.dep_ != "ROOT" or any(one.dep_ in ("xcomp", "advcl") for one in act.children):
        # "Imagine the workflow, then verify it" points at the workflow, and "confirm it to retry" is of what is to be done.
        return None
    # "Check that on my screen" is of something else.
    for how in act.children:
        if how.dep_ == "prep" and not all(one.pos_ == "PRON" for one in how.children):
            return None
    return None, []


def _points_at(noun: Any) -> bool:
    return any(one.dep_ == "det" and one.lower_ in ("this", "that") for one in noun.children)


@functools.lru_cache(maxsize=1024)
def _words_round(verb: str, *, first: bool) -> frozenset[str]:
    """The verbs WordNet gives a verb's senses, or its first one, with those each is a kind of."""
    from core.language.what_a_word_names import _verbs

    verbs = _verbs()
    if verbs is None:
        return frozenset()
    senses = verbs.senses(verb)[:1 if first else None]
    return frozenset(word for sense in senses for one in (sense, *verbs.kinds_above(sense)) for word in verbs.words_at(one))


def _checks(verb: str) -> bool:
    return bool(_words_round(verb, first=True) & {"check", "confirm"})


def _finds_out(verb: str) -> bool:
    return "ascertain" in _words_round(verb, first=False) or bool(_words_round(verb, first=True) & {"research", "investigate"})


def _is_a_statement(noun: Any) -> bool:
    from core.language.what_a_word_names import noun_senses_of_kind

    sorts = noun_senses_of_kind(noun.lemma_, "statement") if noun.pos_ == "NOUN" else None
    return bool(sorts and sorts[0])


def _means_true(word: Any) -> bool:
    if word.lower_ == "so":
        return word.dep_ in ("acomp", "attr", "advmod") and word.head.lemma_ == "be" and word.i == word.sent.end - 1 - word.sent[-1].is_punct
    if word.pos_ == "NOUN":
        from core.language.what_a_word_names import noun_senses_of_kind

        sorts = noun_senses_of_kind(word.lemma_, "fact")
        return bool(sorts and sorts[0])
    return word.pos_ in ("ADJ", "ADV") and _near_true(word.lemma_.lower())


@functools.lru_cache(maxsize=1024)
def _near_true(adjective: str) -> bool:
    from core.language.what_a_word_names import _adjectives

    if (read := _adjectives()) is None:
        return False
    senses, rows = read
    true = {sense for word in ("true", "correct") for sense, _ in senses.get(word, ())}
    mine = {sense for sense, _ in senses.get(adjective, ())}
    return bool(mine & true or any(near in true for sense in mine for near in rows[sense][0]))
