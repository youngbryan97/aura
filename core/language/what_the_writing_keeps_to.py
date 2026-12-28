"""What a request asks of the writing itself, read from its grammar, and whether a text keeps to it.

"Do not use any commas", "in all lowercase letters", "without the word rain", "the letter q at least four times", "end with
the words "See you there."" and "repeat the question first" can each be settled by looking at the text. Until 28 December
2026 nothing of hers looked in every reply. In 540 published replies to the public IFEval prompts, 22 have a comma they were
to leave out and 7 a word they were to leave out, and her checks noticed 3 of the 22 and none of the 7.

A mark is known by its name. Her dictionary has the names one mark goes by ("exclamation point", "full stop"), and every
character has a standard name of its own ("EXCLAMATION MARK"), so no mark is listed here. Whether it is to be there or not
is read from the act over it, where "avoid", "leave out" and "forbid" turn it round as "not" does.

``demands_on_the_writing`` reads the request and ``not_kept`` says which demands a text breaks. What can be put right with no
word written anew is in ``writing_put_right.py``.
"""
from __future__ import annotations

import functools
import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from core.language.asked_of_a_whole_text import (
    CAPITAL,
    ENDS_ON,
    HAS_IN_IT,
    IN_CASE,
    MARKS,
    OBJECT,
    OPENS_ON,
    SAYS_BACK,
    SMALL,
    TURNS_ROUND,
    WORDS,
    Demand,
    how_it_ends,
    is_a_form,
    is_an_act,
    is_asked_of_the_text,
    is_wanting,
    way_over,
    what_is_said_back,
)
from core.language.english_grammar import parse
from core.language.typography import quotation_spans
from core.language.what_a_word_names import (
    an_act_of,
    first_sense_is_a,
    names_a_kind_of,
    told_by_the_verb,
    words_that_share_a_sense,
)

__all__ = ["Demand", "demands_on_the_writing", "not_kept", "said_back_to"]


#: What her dictionary has no noun for: "all caps".
_ALSO_CALLED = {"caps": "capital"}
#: Past this many words, what is quoted is a passage to work on.
_MOST_WORDS = 8
_KINDS_OF_MARK = ("punctuation", "character", "digit")
#: A count of times this close behind a name is of it, however the grammar takes the two apart: "the letter k, at least once".
_NEAR = 4


@functools.lru_cache(maxsize=1)
def _by_name() -> tuple[tuple[str, str], ...]:
    """Every mark a text is likely to hold with its standard name: the first Latin blocks and general punctuation. One whose name has two
    halves goes by either: HYPHEN-MINUS."""
    marks = [chr(at) for at in (*range(0x21, 0x180), *range(0x2010, 0x2060)) if unicodedata.name(chr(at), "") and not chr(at).isalpha()]
    return tuple((name, one) for one in marks for full in (unicodedata.name(one),) for name in {full, full.replace("-", " "), *full.split("-")})


def _is_the_name(said: str, name: str, one: str) -> bool:
    """Whether a mark whose standard name is ``name`` goes by ``said``, a name or the last words of one: LEFT PARENTHESIS is a parenthesis.
    NUMBER SIGN is no number. A digit has the name of its kind first."""
    if one.isdigit():  # "Four aces" are no four ones
        return name.startswith(f"{said} ")
    return name == said or name.endswith(f" {said}")


@functools.lru_cache(maxsize=1024)
def _marks_called(name: str, shown: str = "") -> str:
    """The characters ``name`` is a name of: "comma", "exclamation point", "em dash". "" where it names none, and where a mark is not what
    is met first in it ("three stars", "two periods") unless the mark is ``shown`` beside it."""
    called = "_".join(name.lower().split())
    if called in ("punctuation", "punctuation_mark"):
        return "".join(sorted({one for _name, one in _by_name() if unicodedata.category(one).startswith("P")}))
    is_a_mark = any(names_a_kind_of(called, kind) for kind in _KINDS_OF_MARK)
    names = {called, *(words_that_share_a_sense(called, *_KINDS_OF_MARK) if is_a_mark else ())}
    found = {one for said in names for full, one in _by_name() if _is_the_name(said.replace("_", " ").upper(), full, one)}
    if not (is_a_mark and first_sense_is_a(called, *_KINDS_OF_MARK) or "_" in called and any(full == called.replace("_", " ").upper() for full, _one in _by_name())
            or shown and shown in found):
        return ""
    # A closing quotation mark is what an apostrophe is written with.
    return "".join(sorted(found - ({"\u2019"} if "apostrophe" not in names else set())))


@functools.lru_cache(maxsize=256)
def _case_called(name: str) -> str:
    """Whether ``name`` is a name for capital or for small letters: "uppercase", "capital", "lowercase"."""
    called = _ALSO_CALLED.get(name.lower(), "_".join(name.lower().split()))
    same = words_that_share_a_sense(called, "character")
    return CAPITAL if "capital_letter" in same else SMALL if "small_letter" in same else ""


@functools.lru_cache(maxsize=256)
def _case_it_is_put_in(verb: str) -> str:
    """The case a verb puts letters in: her dictionary tells "capitalize" by "write in capital letters"."""
    if told_by_the_verb(verb.lower(), "capital") and told_by_the_verb(verb.lower(), "letters"):
        return CAPITAL
    return _case_called(verb)


@dataclass(frozen=True, slots=True)
class _Named:
    """A mark, a case or a word the request names, and the token its grammar hangs from."""

    head: Any
    kind: str
    what: str
    called: str


def _is_of(noun: Any, kind: str) -> bool:
    return noun.pos_ in ("NOUN", "PROPN") and names_a_kind_of(noun.lemma_.lower(), kind)


def _the_one_after(noun: Any) -> Any | None:
    """The single character that stands after "the letter" or "the symbol", in quotation marks or not."""
    after = noun.doc[noun.i + 1:noun.i + 4]
    alone = [one for one in after if one.text not in "\"'“”‘’`*"]
    said = alone[0].text.rstrip(".") if alone else ""
    if len(said) != 1 or said.isspace() or alone[0].i - noun.i > 2:
        return None
    quoted = alone[0].i > noun.i + 1 or said == "i" and any(child.lower_ == "the" for child in noun.children)
    # "Write a letter a child can read" names no letter: these two are words of one letter.
    return alone[0] if quoted or said.isalpha() and said.lower() not in ("a", "i") else None


def _what_is_named(document: Any, outside: Sequence[Any]) -> list[_Named]:
    """The marks and the cases named in ``outside``, the words that are not in a quotation."""
    found = []
    for word in outside:
        if word.pos_ not in ("NOUN", "PROPN") and word.i > 0 and (marks := _marks_called(f"{document[word.i - 1].lower_} {word.lemma_.lower()}")):
            # "No em dashes" is tagged as somebody dashing.
            found.append(_Named(word, MARKS, marks, f"{document[word.i - 1].lower_} {word.lemma_.lower()}"))
            continue
        if word.pos_ == "VERB" and (case := _case_it_is_put_in(word.lemma_)):
            found.append(_Named(word, IN_CASE, case, "capital letters" if case == CAPITAL else "small letters"))
        if word.pos_ not in ("NOUN", "PROPN", "ADJ", "ADV"):
            continue
        before = [child for child in word.children if child.dep_ in ("compound", "amod", "nmod") and child.i < word.i]
        names = [*(one.lemma_ if one.lower_ not in _ALSO_CALLED else one.lower_ for one in (word, *before)), *(f"{one.lower_} {word.lemma_}" for one in before)]
        if case := next((said for name in names if (said := _case_called(name))), ""):
            # "Capital letters" is met twice, at the letters and at what kind they are. The letters are what it hangs from.
            if word.dep_ in ("amod", "compound", "nmod") and word.i < word.head.i and (_is_of(word.head, "character") or word.head.lemma_.lower() == "word"):
                continue
            found.append(_Named(word, IN_CASE, case, "capital letters" if case == CAPITAL else "small letters"))
        elif word.pos_ in ("NOUN", "PROPN"):
            if _is_of(word, "character") and (one := _the_one_after(word)) is not None:
                said = one.text.rstrip(".")
                found.append(_Named(one if one.dep_ in ("nsubj", "nsubjpass") else word, MARKS, "".join(sorted({said.lower(), said.upper()})), f'the {word.lemma_.lower()} "{said}"'))
                continue
            name = " ".join([*(child.lower_ for child in before if child.dep_ == "compound" or child.i == word.i - 1), word.lemma_.lower()])
            shown = next((one.text[0] for one in document[word.i + 1:word.i + 4] if not one.is_alpha and one.text not in ("(", '"', "'", ",", ":", ".", "?", "!")), "")
            if marks := _marks_called(name):
                found.append(_Named(word, MARKS, marks, name))
            elif not any(child.dep_ == "compound" for child in before) and (marks := _marks_called(word.lemma_, shown)):
                found.append(_Named(word, MARKS, marks, word.lemma_.lower()))
    return found


def _the_words_named(document: Any, text: str, quoted: Sequence[tuple[int, int]]) -> list[_Named]:
    """The words a request names as words: quoted, called one ("the word rain"), or listed after "these words:"."""
    from core.language.words_a_reply_is_to_hold import names_words, only_shows, words_called_so

    found = []
    for start, end in quoted:
        inside = [word for word in document if start < word.idx < end - 1 and not word.is_punct]
        said = len(text[start + 1:end - 1].split())
        top = next((word for word in inside if word.head not in inside), inside[0] if inside else None)
        if top is not None and said <= _MOST_WORDS and not only_shows(top) and not is_a_form(document, text, start + 1, end - 1):
            found.append(_Named(top, WORDS, text[start + 1:end - 1].strip(" .,:;!?"), text[start:end]))
    for run in words_called_so(document):
        if not any(start < run.start_char < end for start, end in quoted):
            found.append(_Named(run[0].doc[run.start - 1], WORDS, run.text, f'"{run.text}"'))
    for noun in document:
        if noun.tag_ != "NNS" or not names_words(noun):
            continue
        run = noun.i + 1
        while run < len(document) and (document[run].pos_ in ("NOUN", "PROPN", "ADJ", "VERB") or run > noun.i + 1 and (document[run].pos_ == "CCONJ" or document[run].text == ",")):
            run += 1
        if any(one.pos_ == "CCONJ" for one in document[noun.i + 1:run]) and document[run - 1].pos_ != "CCONJ":  # "the words kelp and eel"
            found.extend(_Named(noun, WORDS, one.text, f'"{one.text}"') for one in document[noun.i + 1:run] if one.pos_ not in ("CCONJ", "PUNCT"))
            continue
        # "These words: kelp, eel", and "the following words must not be used: kelp, eel".
        colon = next((one.i for one in document[noun.i + 1:noun.sent.end] if one.pos_ not in ("VERB", "AUX", "PART", "ADV")), len(document))
        if colon >= len(document) or document[colon].text != ":":
            continue
        last = next((at for at in range(colon + 1, len(document)) if document[at].text in (".", "!", "?") or "\n" in document[at].text), len(document))
        for one in re.split(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", document[colon + 1:last].text):
            said = one.strip(" .\"'“”‘’[]")
            if said and len(said.split()) <= 3:
                found.append(_Named(noun, WORDS, said, f'"{said}"'))
    return found


def _limits(document: Any) -> list[tuple[int, int, Any]]:
    from core.cognition.how_much_is_allowed import how_many_times

    return how_many_times(document)


def _count_of(named: _Named, all_named: Sequence[_Named], document: Any) -> tuple[int, float] | None:
    """The fewest and the most of it the request sets: a number beside it ("three question marks"), or the count of times that
    follows it with nothing else named between."""
    from core.cognition.how_much_is_allowed import count_beside

    counted = named.head
    if named.kind == IN_CASE and (words := _words_written_so(named.head)) is not None:
        counted = words
    if (beside := count_beside(document, counted)) is not None:
        return beside
    act = _act_over(named.head)
    for first, last, limit in _limits(document):
        if document[first].sent != named.head.sent or named.head.i != max(
                (one.head.i for one in all_named if one.head.i < first and (one.kind != WORDS or len(one.what) > 1)), default=None):
            continue
        # "Use small letters and mention a dog twice": the dog is what is to be there twice.
        if act == _act_over(document[last]) or first - named.head.i <= _NEAR:
            return limit.fewest, limit.most
    return None


def _act_over(word: Any) -> Any | None:
    return next((one for one in word.ancestors if is_an_act(one)), None)


def _words_written_so(case: Any) -> Any | None:
    """The words said to be in capitals: "words in all capital letters", "all-caps words", "capitalized words"."""
    if case.lemma_.lower() == "word":
        return case
    if case.head.lemma_.lower() == "word" and case.dep_ in ("amod", "compound", "nmod"):
        return case.head
    above = case
    for _ in range(3):
        above = above.head
        if above.lemma_.lower() == "word":
            return above
        if above.lemma_.lower() == "be":  # "at least five words should be in capitals"
            return next((child for child in above.children if child.dep_ == "nsubj" and child.lemma_.lower() == "word"), None)
        if above.pos_ not in ("ADP", "NOUN") or above.dep_ == "conj":
            return None
    return None


def _is_the_way_all_is_written(case: Any) -> bool:
    """"In lowercase", "in all capital letters", "using only small letters": how the whole text is to be written. "Use capital
    letters for the names" asks for some."""
    if case.pos_ == "VERB":
        return _are_all_the_letters(case)
    whole = any(child.lower_ in ("all", "only", "entirely", "just") for one in (case, case.head) for child in (*one.children, one))
    if case.head.pos_ == "ADP" and case.head.lower_ in ("in", "with"):
        # "At least 300 words and in lowercase": both are said of what the words are.
        holder = case.head.head.head if case.head.dep_ == "conj" and case.head.head.pos_ != "ADP" else case.head.head
        while holder.pos_ == "ADP" and holder.head != holder:
            holder = holder.head
        return _is_the_text_or_under_it(holder)
    return whole and (case.dep_ in OBJECT or case.pos_ in ("ADJ", "ADV") or case.dep_ in ("attr", "acomp", "conj", "pobj"))


def _are_all_the_letters(verb: Any) -> bool:
    """"All letters should be capitalized", "with every letter lowercased". "Capitalize every word" is as often a capital at the start
    of each, and is left alone."""
    of = [child for child in verb.children if child.dep_ in (*OBJECT, "nsubj", "nsubjpass")] + ([verb.head] if verb.dep_ == "acl" else [])
    return any(one.lemma_.lower() == "letter" and any(child.lower_ in ("all", "every", "each", "no", "single") for child in one.children) for one in of)


def _is_the_text_or_under_it(holder: Any) -> bool:
    """Whether what "in capital letters" was hung from is the text or only the last noun before it: "write a note to a neighbor in all
    lowercase letters". What the text is to hold is neither: "include the title in capitals", "a poem with its names in capitals"."""
    from core.cognition.how_much_is_allowed import is_a_part_of_the_text
    from core.language.a_text_asked_for import brings_about, can_be_the_text

    while not is_an_act(holder):
        if holder.dep_ in OBJECT and holder.head.lemma_.lower() in SAYS_BACK:
            return False
        if holder.lemma_.lower() in ("word", "letter", "name") or holder.head == holder:
            return can_be_the_text(holder)
        if can_be_the_text(holder):
            return True
        if holder.dep_ == "pobj" and holder.head.lower_ in ("with", "for", "like", "including"):
            return False
        if holder.dep_ in OBJECT:
            return brings_about(holder.head) or an_act_of(holder.head.lemma_.lower(), most=2, write=0) is True
        holder = holder.head
    held = [child for child in holder.children if child.dep_ in (*OBJECT, "nsubj", "nsubjpass")]
    if holder.lemma_.lower() in SAYS_BACK:
        return False
    if holder.lemma_.lower() == "be" and any(names_a_kind_of(one.lemma_.lower(), "communication") and not is_a_part_of_the_text(one) for one in held):
        return True
    if any(is_a_part_of_the_text(one) for one in held):
        return False
    return holder.dep_ not in ("relcl", "acl") and (not held or brings_about(holder) or any(can_be_the_text(one) or one.pos_ == "PRON" for one in held)
                                                    or an_act_of(holder.lemma_.lower(), most=2, write=0) is True)


def _of_the_marks(document: Any, marks: Sequence[_Named], named: Sequence[_Named]) -> list[Demand]:
    found = []
    for one in marks:
        if not is_asked_of_the_text(one.head):
            continue
        way = way_over(one.head)
        limit = _count_of(one, named, document)
        if one.kind == IN_CASE:
            words = _words_written_so(one.head)
            if words is not None:
                found.extend(_kept_out_or_counted(_Named(words, IN_CASE, one.what, f"words in {one.called}"), way, limit))
            elif way < 0 or limit is not None:
                found.extend(_kept_out_or_counted(_Named(one.head, MARKS, one.what, one.called), way, limit))
            elif _is_the_way_all_is_written(one.head):
                other = SMALL if one.what == CAPITAL else CAPITAL
                found.append(Demand(MARKS, other, "small letters" if other == SMALL else "capital letters", most=0))
        else:
            found.extend(_kept_out_or_counted(one, way, limit))
    return found


def _kept_out_or_counted(one: _Named, way: int, limit: tuple[int, float] | None) -> list[Demand]:
    """None of it where the act over it keeps it out, and as many as are allowed where a number is set. "Not more than three" is at
    most three. "Not too many" sets no number."""
    if not _is_put_in(one.head) or limit == (0, math.inf):
        return []
    if limit is None:
        loose = one.kind != WORDS and any(child.dep_ == "amod" and child.lower_ not in one.called and child.lower_ != "single" for child in one.head.children)
        return [Demand(one.kind, one.what, one.called, most=0)] if way < 0 and not loose else []
    if way > 0 or limit[1] != math.inf:
        return [Demand(one.kind, one.what, one.called, *limit)]
    return [Demand(one.kind, one.what, one.called, most=limit[0] - 1)] if limit[0] > 0 else []


def _of_the_words(document: Any, named: Sequence[_Named]) -> list[Demand]:
    found = []
    for one in named:
        if not one.what or not is_asked_of_the_text(one.head):
            continue
        limit = _count_of(one, named, document)
        # How often it has to be said at the least is settled in words_a_reply_is_to_hold. One letter is counted inside words.
        if len(one.what) > 1 and (limit is None or limit[1] != math.inf or way_over(one.head) < 0):
            found.extend(_kept_out_or_counted(one, way_over(one.head), limit))
    return found


def _is_put_in(word: Any) -> bool:
    """Whether the act over a word or a mark is one of having it in a text: use, say, include; "cannot be in the response"; "without"."""
    from core.language.words_a_reply_is_to_hold import names_words

    below = word
    if word.dep_ == "ROOT" or below.pos_ == "VERB" and _case_it_is_put_in(word.lemma_):
        return True
    for above in word.ancestors:
        if above.lower_ == "without" or above.lower_ == "with" and any(child.lower_ == "no" for child in word.children):
            return True
        if is_an_act(above):
            verb = " ".join([above.lemma_.lower(), *(child.lower_ for child in above.children if child.dep_ == "prt")])
            if below.dep_ in ("nsubj", "nsubjpass") or any(child.dep_ == "expl" for child in above.children):
                return verb == "be" or an_act_of(verb, most=1, **HAS_IN_IT, appear=0, occur=0, allow=0, permit=0) is True
            return verb != "be" and (an_act_of(verb, most=1, **HAS_IN_IT, **TURNS_ROUND) is True or verb == "leave out" or is_wanting(above))
        if below.dep_ in ("compound", "nmod", "poss", "amod") and above.lemma_.lower() != "time" and not names_words(above) and not names_words(below):
            return False  # "do not write 'Hamlet' fan fiction"
        below = above
    return below.dep_ == "ROOT"


def _lines_ended(text: str) -> tuple[str, list[int]]:
    """``text`` with a full stop where a line ends without one and another begins, and where each was added. "Leave out these words:
    kelp, eel" and "Mention rain twice" on the next line were read as one sentence, and rain was to be left out."""
    ended, added = [], []
    for at, one in enumerate(text):
        before = text[:at].rstrip(" ").rstrip("\"'”’*_`)")[-1:]
        if one == "\n" and before and before not in ".!?:;,-\n" and re.match(r"\s*(?:[^\w\s]*\s*)?(?:[A-Z]|\d+[.)])", text[at:]):
            added.append(len(ended))
            ended.append(".")
        ended.append(one)
    return "".join(ended), added


def _quotations_closed(text: str) -> str:
    """``text`` with each quotation made one word of the same length, so that what is quoted cannot change how the rest is read.
    "End with the phrase 'Yes, I am Sue.'" was read as somebody being Sue."""
    closed = list(text)
    for start, end in quotation_spans(text):
        inside = text[start + 1:end - 1]
        if len(inside) < 2:
            continue
        ends_there = inside.rstrip()[-1:] in ".!?" and (text[end:].lstrip()[:1].isupper() or not text[end:].split("\n", 1)[0].strip())
        for at in range(start + 1, end - 1 - ends_there):
            if not closed[at].isalpha():
                closed[at] = "x"
    return "".join(closed)


@functools.lru_cache(maxsize=64)
def demands_on_the_writing(request: str) -> tuple[Demand, ...] | None:
    """What ``request`` asks of the writing that can be settled by looking at it; None where her grammar cannot be asked.

    Two demands that cannot both hold are of two different things, and neither is given."""
    text, added = _lines_ended(str(request or ""))
    document = parse(_quotations_closed(text)) if text.strip() else None
    if document is None:
        return None if text.strip() else ()
    quoted = quotation_spans(text)
    outside = [word for word in document if not any(start < word.idx < end - 1 for start, end in quoted)]
    marks, words = _what_is_named(document, outside), _the_words_named(document, text, quoted)
    found = [*_of_the_marks(document, marks, [*marks, *words]), *_of_the_words(document, words),
             *how_it_ends(document, text, quoted), *what_is_said_back(document, text, added)]
    kept: dict[tuple[str, str], Demand] = {}
    at_odds = set()
    for one in found:
        key = (one.kind, one.what.lower())
        if (other := kept.get(key)) is not None:
            one = Demand(one.kind, one.what, one.called, max(one.fewest, other.fewest), min(one.most, other.most))
            if one.fewest > one.most:
                at_odds.add(key)
        kept[key] = one
    if (MARKS, CAPITAL.lower()) in kept and (MARKS, SMALL.lower()) in kept:
        at_odds |= {(MARKS, CAPITAL.lower()), (MARKS, SMALL.lower())}
    return tuple(one for key, one in kept.items() if key not in at_odds)


def not_kept(request: str, text: str) -> tuple[Demand, ...]:
    """The demands of ``request`` that ``text`` breaks. What is said back is said word for word, so the rest is held to them."""
    asked = demands_on_the_writing(request) or ()
    own = text[said_back_to(asked, text):]
    return tuple(one for one in asked if not one.is_kept_by(text if one.kind in (OPENS_ON, ENDS_ON) else own))


def said_back_to(asked: Sequence[Demand], text: str) -> int:
    """Where the request ends in ``text``, where it was to be said back and is."""
    for one in asked:
        if one.kind == OPENS_ON and (back := re.match(r"\W*" + r"\s+".join(re.escape(word) for word in one.what.split()) + r"[\"”’']*\s*", text, re.IGNORECASE)):
            return back.end()
    return 0
