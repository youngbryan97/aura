"""What a request says of how its answer is to be given, apart from what it asks: "your answer should be a list of three words".

A program of hers that reads a problem whole stops at a sentence it cannot place, and a sentence like that one is no part of the problem.
On 27 December 2026 she settled 32 of 32 practice puzzles of four kinds as they stood, and 1 of the 32 with a closing line on how to give
the answer. The rest went to her language model, which was to say again what she had already worked out or could have.

A sentence is taken for one of these only where each thing it asks for is about the answer, and where what it wants the answer to be is
something a short answer can be: a letter, a number, a word, a name, or a list of them. "Write your answer as a poem" is none, and neither is
"if you saw nothing there, the answer must be 'unknown'", which has to be read by whoever works the answer out.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from core.language.how_a_reply_is_to_be_written import PARTS_OF_WRITING
from core.language.typography import quotation_spans
from core.language.what_a_word_names import an_act_of, name_one_thing, names_a_kind_of

__all__ = ["HowGiven", "fits_what_is_wanted", "how_it_is_to_be_given", "problem_span", "without_how_it_is_given"]

#: A name in place of words that are quoted, so that her grammar reads the sentence round them.
_QUOTED = "Q"
_SHOWN = re.compile(r"<[^<>\n]{1,80}>|\\[A-Za-z]+\s*\{[^{}\n]*\}")
_ASIDE = re.compile(r"\s*\([^()\n]*\)")
#: A sentence ends with its mark, or where the text leaves a line empty.
_SENTENCE = re.compile(r"\S(?:(?!(?<=[.!?])\s|\n[ \t]*\n).)*(?<!\s)", re.DOTALL)
#: No instruction on how to give an answer is longer, and reading one takes her grammar's time.
_LONGEST = 400
_OBJECT = frozenset({"dobj", "obj"})
_SUBJECT = frozenset({"nsubj", "nsubjpass"})
#: What an answer in a few words can be, as WordNet's nouns for it.
_KINDS = ("number", "letter", "list", "word", "name")
_NUMBER = re.compile(r"[-+−]?\s?(?:\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?%?|\\[dt]?frac\{\d+\}\{\d+\})")
#: Kinds of number that are told by how they are written.
_WRITTEN_AS = {"fraction": re.compile(r"[-−]?\s?(?:\d+/\d+|\\[dt]?frac\{\d+\}\{\d+\}|\d+)"), "decimal": re.compile(r"[-−]?\d+\.\d+"),
               "integer": re.compile(r"[-−]?\s?\d+")}


@dataclass(frozen=True, slots=True)
class HowGiven:
    """One such sentence: where it stands, what kinds of thing the answer is to be, the words it is to be one of, and those it begins with."""

    span: tuple[int, int]
    kinds: tuple[str, ...] = ()
    one_of: tuple[str, ...] = ()
    first: str = ""


class _NotOfTheAnswerError(Exception):
    """Something in the sentence is asked, told or wanted beyond a short answer and where it goes."""


def _masked(sentence: str) -> str:
    spans = [*quotation_spans(sentence), *(hit.span() for hit in _SHOWN.finditer(sentence))]
    said, at = [], 0
    for start, end in sorted(spans):
        if start >= at:
            said.append(sentence[at:start] + _QUOTED)
            at = end
    return _ASIDE.sub("", "".join(said) + sentence[at:]).strip()


def _is_the_answer(noun: Any) -> bool:
    return noun.pos_ == "NOUN" and names_a_kind_of(noun.lemma_.lower(), "reply")


def _is_an_option(noun: Any) -> bool:
    return noun.pos_ == "NOUN" and names_a_kind_of(noun.lemma_.lower(), "option")


def _is_quoted(noun: Any) -> bool:
    """The quoted words, or what they are called with them behind it: "the prefix 'Total:'"."""
    return _stands_for_quoted(noun) or any(map(_stands_for_quoted, noun.children))


def _stands_for_quoted(word: Any) -> bool:
    return word.text.rstrip(".") == _QUOTED


def _kinds_of(noun: Any) -> Iterator[str]:
    """What sort of short answer ``noun`` is, and what a list of them is made of. "In number form" is said of the number."""
    if any(child.dep_ == "det" and child.lemma_.lower() == "no" for child in noun.children) or noun.dep_ == "conj" and noun.head.pos_ == "NOUN" and (
            any(child.dep_ == "det" and child.lemma_.lower() == "no" for child in (*noun.head.children, *noun.head.head.children))):
        return
    if _is_quoted(noun) or _is_the_answer(noun):
        return
    if any(child.like_num and child.i > noun.i for child in noun.children):
        raise _NotOfTheAnswerError(noun.text)  # "Base eight": a base is a number to WordNet.
    called = [child for child in noun.children if child.dep_ in ("compound", "amod") and child.pos_ == "NOUN"]
    lemma = noun.lemma_.lower()
    # Being a subtype does not license the reverse inference. A prime or
    # a radix is a number, but an arbitrary number cannot fill that role.
    def same_kind(word: str) -> str:
        return next((kind for kind in _KINDS if word == kind or name_one_thing(word, kind)), "")

    own = lemma if lemma in _WRITTEN_AS else same_kind(lemma)
    if lemma == "form" or lemma == "format":
        own = next((kind for child in called if (kind := same_kind(child.lemma_.lower()))), "")
    if not own:
        raise _NotOfTheAnswerError(noun.text)
    yield own
    for child in noun.children:
        if child.dep_ == "prep" and child.lemma_ == "of":
            for of_what in child.children:
                if of_what.dep_ == "pobj" and not _is_an_option(of_what):
                    list(_kinds_of(of_what))
        elif child.dep_ == "relcl":
            raise _NotOfTheAnswerError(child.text)
        elif child.dep_ == "conj":
            yield from _kinds_of(child)


def _is_to_think(act: Any) -> bool:
    """"Think step by step": how she is to come to it, with nothing named that she is to think of."""
    return bool(an_act_of(act.lemma_.lower(), most=0, think=0, reason=0)) and all(
        word.lemma_.lower() == "step" for child in act.children if child.dep_ in _OBJECT or child.dep_ == "prep" for word in child.subtree
        if word.pos_ in ("NOUN", "PROPN", "PRON", "VERB"))


def _is_to_answer_it(act: Any) -> bool:
    """"Using the clues below, answer the question at the end": it points at a question and asks nothing itself."""
    objects = [child for child in act.children if child.dep_ in _OBJECT]
    placed = [below for word in (act, *objects) for child in word.children if child.dep_ == "prep" for below in child.children if below.dep_ == "pobj"]
    return bool(objects) and bool(an_act_of(act.lemma_.lower(), most=0, answer=0)) and all(
        names_a_kind_of(thing.lemma_.lower(), "question") for thing in objects) and all(place.lemma_.lower() in PARTS_OF_WRITING for place in placed) and all(
        child.tag_ == "VBG" for child in act.children if child.dep_ == "advcl") and not any(child.dep_ in ("neg", "conj") for child in act.children)


def _is_step_by_step(root: Any) -> bool:
    """"Please reason step by step", which her grammar takes for a kind of step."""
    return root.lemma_.lower() == "step" and any(
        child.dep_ == "compound" and an_act_of(child.lemma_.lower(), most=0, think=0, reason=0) for child in root.children)


def _wanted_by(act: Any, follows: bool) -> tuple[list[str], list[str]]:
    """The kinds of thing ``act`` wants the answer to be, and the words it is to be one of."""
    if any(child.dep_ == "neg" for child in act.children) or any(child.dep_ in ("ccomp", "xcomp") for child in act.children):
        raise _NotOfTheAnswerError(act.text)
    for clause in (child for child in act.children if child.dep_ == "advcl"):
        about = next((child for child in clause.children if child.dep_ in _SUBJECT), None)
        if about is None or not names_a_kind_of(about.lemma_.lower(), "question"):
            _wanted_by(clause, follows)
        elif not any(child.dep_ == "mark" for child in clause.children):
            raise _NotOfTheAnswerError(clause.text)
    if _is_to_think(act):
        return [], []
    subject = next((child for child in act.children if child.dep_ in _SUBJECT and child.morph.get("Person") != ["2"]), None)
    objects = [child for child in act.children if child.dep_ in _OBJECT]
    # "Give the answer as a fraction": her grammar hangs "as" from either word.
    under = [below for word in (act, *(one for one in objects if _is_the_answer(one))) for child in word.children
             if child.dep_ in ("prep", "agent") and child.lemma_ != "without" for below in child.children if below.dep_ == "pobj"]
    if subject is not None:
        if not (_is_the_answer(subject) or follows and subject.pos_ == "PRON"):
            raise _NotOfTheAnswerError(subject.text)
        gives = act.lemma_ == "be" or subject.dep_ == "nsubjpass" and _gives(act)
        things = [child for child in act.children if child.dep_ == "attr"] + under + objects
        words = [word.text.lower() for child in act.children if child.dep_ == "intj" for word in child.subtree if word.pos_ not in ("PUNCT", "CCONJ")]
        if not gives or not (things or words):
            raise _NotOfTheAnswerError(act.text)
        return [kind for thing in things for kind in _kinds_of(thing)], words
    if objects:
        named = [thing for thing in objects if not (_is_the_answer(thing) or _is_quoted(thing) or follows and thing.lemma_.lower() in ("it", "they"))]
        if not _gives(act) or any(not _only(thing, act) or any(child.dep_ in ("acl", "relcl") or child.dep_ == "prep" and not _of_an_option(child)
                                                               for child in thing.children) for thing in named):
            raise _NotOfTheAnswerError(act.text)
        return [kind for thing in (*named, *under) for kind in _kinds_of(thing)], []
    if under and an_act_of(act.lemma_.lower(), most=0, answer=0, reply=0):
        return [kind for thing in under for kind in _kinds_of(thing)], []
    raise _NotOfTheAnswerError(act.text)


def _is_to_begin_with_the_quoted(act: Any, follows: bool) -> bool:
    """"Your reply should start with 'PLAN:'", "begin your answer with the word 'Total'"."""
    if not an_act_of(act.lemma_.lower(), most=0, begin=0, start=0) or any(child.dep_ in ("neg", "ccomp", "xcomp", "advcl") for child in act.children):
        return False
    whole = [child for child in act.children if child.dep_ in _SUBJECT | _OBJECT and child.morph.get("Person") != ["2"]]
    behind = [below for word in (act, *whole) for child in word.children if child.dep_ == "prep" and child.lemma_ == "with"
              for below in child.children if below.dep_ == "pobj"]
    return len(behind) == 1 and _is_quoted(behind[0]) and (bool(whole) or follows) and all(
        _is_the_answer(one) or follows and one.pos_ == "PRON" for one in whole)


def _of_an_option(word: Any) -> bool:
    """"Only the letter of the option", "of your answer": it is still the letter that is wanted."""
    return word.lemma_ == "of" and all(_is_an_option(child) or _is_the_answer(child) for child in word.children if child.dep_ == "pobj")


def _gives(act: Any) -> bool:
    return bool(an_act_of(act.lemma_.lower(), most=0, give=0, provide=0, put=0, use=0, write=0, say=0, state=0, report=0, present=0,
                          express=0, enter=0))


def _only(thing: Any, act: Any) -> bool:
    return any(child.dep_ == "advmod" and child.lemma_.lower() in ("only", "just") for child in (*thing.children, *act.children))


def _read(sentence: str, follows: bool) -> tuple[tuple[str, ...], tuple[str, ...], str] | None:
    """What ``sentence`` wants the answer to be and to begin with, or None where it is about anything else. ``follows``: the one before
    it was of the answer."""
    from core.language.english_grammar import parse

    said = _masked(sentence)
    # "In base 2", "to 3 places": the answer has to be worked on again to be given so, and nothing here does that.
    if sentence.rstrip().endswith("?") or re.search(r"[\d$]", said) or (document := parse(said)) is None:
        return None
    roots = [part.root for part in document.sents]
    if not any(word.pos_ in ("VERB", "AUX") for word in document) and follows and all(map(_stands_for_quoted, roots)):
        return (), (), ""
    kinds, words, first = [], [], ""
    try:
        for act in (act for root in roots for act in (root, *root.conjuncts)):
            if _is_step_by_step(act) or _is_to_answer_it(act):
                continue
            if _is_to_begin_with_the_quoted(act, follows):
                if first or len(shown := quotation_spans(sentence)) != 1:
                    return None  # which of the quoted words go first is not told
                first, follows = sentence[slice(*shown[0])].strip("\"'“”‘’«» "), True
                continue
            if act.pos_ not in ("VERB", "AUX"):
                return None
            more, one_of = _wanted_by(act, follows)
            kinds += more
            words += one_of
            follows = True
    except _NotOfTheAnswerError:
        return None
    asks_which = any(child.dep_ == "advcl" for root in roots for child in root.children) and not words
    return (() if asks_which else tuple(dict.fromkeys(kinds))), tuple(words), first


@functools.lru_cache(maxsize=64)
def how_it_is_to_be_given(request: str) -> tuple[HowGiven, ...]:
    """The sentences of ``request`` that say only how its answer is to be given."""
    found: list[HowGiven] = []
    follows = False
    for hit in _SENTENCE.finditer(request):
        wanted = _read(hit[0], follows) if len(hit[0]) <= _LONGEST else None
        follows = wanted is not None
        if wanted is not None:
            found.append(HowGiven(hit.span(), *wanted))
    return tuple(found)


def without_how_it_is_given(request: str) -> str:
    """``request`` with blanks where it says how the answer is to be given. Every other word stays where it was."""
    for one in how_it_is_to_be_given(request):
        start, end = one.span
        request = request[:start] + re.sub(r"[^\n]", " ", request[start:end]) + request[end:]
    return request


def problem_span(request: str) -> tuple[int, int] | None:
    """The contiguous problem inside directions about how to present it.

    Leave substantive answer types with the solver. A change of base or
    precision can change the value it must compute. Never splice sentences
    across a direction, or discard data hidden by the presentation grammar.
    """
    ways = how_it_is_to_be_given(request)
    if not ways:
        return None
    left, right = len(request) - len(request.lstrip()), len(request.rstrip())
    original = left, right

    def separate(way: HowGiven) -> bool:
        phrase = request[slice(*way.span)]
        return (not way.kinds and not way.one_of and not _ASIDE.search(phrase)
                and not quotation_spans(phrase, include_unclosed=True)
                and all(hit[0].endswith("{}") for hit in _SHOWN.finditer(phrase)))

    for way in ways:
        if way.span[0] != left or not separate(way):
            break
        left = len(request) - len(request[way.span[1]:].lstrip())
    for way in reversed(ways):
        if way.span[1] != right or not separate(way):
            break
        right = len(request[:way.span[0]].rstrip())
    return (left, right) if left < right and (left, right) != original else None


def fits_what_is_wanted(request: str, short: str) -> bool:
    """Whether ``short`` is what ``request`` wants its answer to be: a number, a letter, a list of words, one of those it names."""
    parts = [part.strip(" []<>") for part in short.split(",")]

    def is_a(kind: str) -> bool:
        if kind in _WRITTEN_AS:
            return all(_WRITTEN_AS[kind].fullmatch(part) for part in parts)
        if kind == "number":
            return bool(parts[0]) and all(_NUMBER.fullmatch(part) for part in parts)
        if kind == "letter":
            return all(re.fullmatch(r"\(?[^\W\d_]\)?", part) for part in parts)
        return kind == "list" and (len(parts) > 1 or short[:1] in "[<") or kind != "list" and re.search(r"[^\W\d_]", short) is not None

    return all(all(map(is_a, one.kinds)) and all(part.casefold() in one.one_of for part in parts if one.one_of) for one in how_it_is_to_be_given(request))
