"""What one sentence says, taken apart: each act with whom and what it joins, each thing it says something is, and the
particulars it gives of when, where and how much.

Only what a sentence says in its own voice is given (core/language/who_did_what.py). What is reported, supposed, asked or said
to be nearly so is left out, and so is an act a sentence names only to deny it.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from os.path import commonprefix
from typing import Any, Literal

__all__ = [
    "IN_A_PLACE",
    "NARROWS",
    "Said",
    "acts_in",
    "by_whom_in",
    "child_of",
    "counted",
    "dated",
    "how_many",
    "hung_on",
    "is_a_kind",
    "is_of_a_kind_in_general",
    "is_past",
    "measured",
    "named_acts_in",
    "named_in_full",
    "names_the_one",
    "narrowing",
    "on_a_condition",
    "particulars",
    "stem_of",
    "the_first_to",
    "ways_written",
    "what_is_claimed",
    "what_it_is",
    "with_its_particle",
    "year_of",
]

#: Those that say a thing was inside a place.
IN_A_PLACE = frozenset({"in", "on", "at"})
_SUBJECT = ("nsubj", "nsubjpass")
#: What narrows or names a noun.
NARROWS = frozenset({"compound", "amod", "nummod", "nmod", "poss"})


def ways_written(word: Any) -> frozenset[str]:
    """The ways a word may be matched: as written, its lemma, and both as the vocabulary spells them."""
    lemma = word.lemma_.lower()
    return frozenset({word.lower_, lemma, word.vocab[lemma].norm_, word.norm_})


def stem_of(word: Any) -> str:
    """What every form of a word begins with: "bird" of "birds"; the word itself where its forms share too little to look for."""
    shared = commonprefix([word.lower_, word.lemma_.lower()])
    return shared if len(shared) > 2 else word.text


def child_of(word: Any, *deps: str) -> Any | None:
    return next((one for one in word.children if one.dep_ in deps), None)


_DECIMAL_MEASUREMENT = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?")
_MEASUREMENT_SCALES = {"thousand": 3, "million": 6, "billion": 9, "trillion": 12}


@dataclass(frozen=True, slots=True)
class Said:
    """One thing a sentence says: the act or class, whom it is said of, what it is done to, and where its particulars hang."""

    act: Any
    of: Any
    to: Any = None
    #: The words whose prepositions give the particulars.
    held_by: tuple[Any, ...] = ()
    denied: bool = False
    #: A role or class it is put in, or a measure of it.
    kind: Literal["does", "is", "is at", "measures"] = "does"


def narrowing(noun: Any) -> list[Any]:
    return [one for one in noun.children if one.dep_ in NARROWS and not one.is_punct]


def named_in_full(noun: Any) -> list[Any]:
    """A noun with every word that narrows or names it, in order: "the Golden Gate Bridge" is three."""
    found = [noun]
    for one in narrowing(noun):
        found.extend(named_in_full(one))
    return sorted(found, key=lambda word: word.i)


def how_many(noun: Any) -> str:
    """What the word before a noun says of how many: "none" for "no" and "neither", nothing for "the", "a" or "all", and else the
    word itself ("some")."""
    said = next((one.lower_ for one in noun.children if one.dep_ in ("det", "predet", "preconj")
                 and one.lower_ not in ("the", "a", "an", "all", "every", "each", "both")), "")
    return "none" if said in ("no", "neither") else said


def hung_on(noun: Any) -> list[tuple[str, Any]]:
    """What a noun is "of", "in" and so on, and whose it is. "The capital and largest city of France" is one "the" over two
    nouns, and what the last is of the first is of."""
    found = [(one.lower_, thing) for one in noun.children if one.dep_ == "prep" and (thing := child_of(one, "pobj")) is not None]
    the, other = child_of(noun, "det"), child_of(noun, "conj")
    if (the is not None and the.lower_ == "the" and other is not None and other.pos_ == "NOUN" and child_of(other, "det", "poss") is None
            and not any(how == "of" for how, _thing in found)):
        found += [(how, thing) for how, thing in hung_on(other) if how == "of"]
    return found + [("of", one) for one in noun.children if one.dep_ == "poss"]


def dated(phrase: Any) -> frozenset[str]:
    """The parts of a date a phrase gives: "on May 15, 1889" and "in the early hours of 15 May 1889" both give 1889."""
    from core.language.what_a_word_names import noun_senses_of_kind

    def time_word(word: Any, kind: str) -> bool:
        counted = noun_senses_of_kind(word.lower_, kind)
        return counted is not None and counted[0] > 0

    found: set[str] = set()
    word = phrase
    while word is not None:
        numbers = [one for one in (word, *word.children) if one.pos_ == "NUM" and one.text.isdigit()]
        month = word.pos_ == "PROPN" and time_word(word, "calendar_month")
        if word.pos_ == "NUM":
            if not word.text.isdigit() or any(one.dep_ not in ("punct", "nummod", "nmod", "npadvmod", "appos") for one in word.children):
                return frozenset()
        elif not month and not time_word(word, "time_period"):
            return frozenset()
        if month:
            found.add(word.lower_)
        if month or word.pos_ == "NUM":
            return frozenset(found | {one.text for one in numbers})
        word = next((thing for how, thing in hung_on(word) if how == "of"), None)
    return frozenset()


def year_of(parts: frozenset[str]) -> str | None:
    """The year among a date's parts: the number no day can be."""
    years = [one for one in parts if one.isdigit() and int(one) > 31]
    return years[0] if len(years) == 1 else None


def particulars(said: Said) -> list[tuple[str, Any]]:
    """Each particular a statement gives, as the preposition and what stands after it."""
    found: list[tuple[str, Any]] = []
    for word in said.held_by:
        for one in word.children:
            # "Through Brazil and into the Atlantic Ocean": a second phrase hangs on the first.
            while one is not None and one.dep_ in ("prep", "conj") and one.pos_ == "ADP":
                if (thing := child_of(one, "pobj")) is not None:
                    found.append((one.lower_, thing))
                    # What was done at a place in a town was done in the town; what was done to a thing in a town need not be.
                    found.extend((how.lower_, after) for how in thing.children if how.dep_ == "prep" and how.lower_ in IN_A_PLACE
                                 and one.lower_ in IN_A_PLACE and (after := child_of(how, "pobj")) is not None)
                one = next((more for more in one.children if more.dep_ == "conj" and more.pos_ == "ADP"), None)
            if one is None:
                continue
            if one.dep_ == "npadvmod":
                found.append(("on", one))
    return found


def acts_in(sentence: Any) -> Iterator[Said]:
    """Each thing the sentence says was done or happened, by verb."""
    from core.language.who_did_what import Doing, said_by_itself

    for act in sentence:
        if act.pos_ != "VERB":
            continue
        first = act
        while first.dep_ == "conj" and child_of(first, *_SUBJECT) is None and first.head.pos_ in ("VERB", "AUX"):
            first = first.head
        of = child_of(first, *_SUBJECT)
        done_to_it = first == act and act.tag_ == "VBN" and of is None and child_of(act, "aux", "auxpass", "mark", "dobj") is None
        if of is None and first.dep_ == "relcl" or done_to_it and act.dep_ == "acl":
            of = _what_that_is(first.head)
        elif of is not None and first.dep_ == "relcl" and of.tag_ in ("WP", "WDT"):
            of = _what_that_is(first.head)
        elif done_to_it and act.dep_ == "advcl":
            of = _whom_it_is_put_before(act)
        else:
            done_to_it = False
        if of is None:
            continue
        to = child_of(act, "dobj")
        if (by := child_of(act, "agent")) is not None and (whom := child_of(by, "pobj")) is not None:
            of, to = whom, of
        elif done_to_it or child_of(act, "nsubjpass") is not None:
            of, to = None, of
        denied = any(one.dep_ == "neg" for one in act.children)
        plain = Doing(act, of if of is not None else to, to if to is not None else of, frozenset())
        # A denial is read where nothing else takes it back: "could never have flowed" denies only that it could.
        if any(one.tag_ == "MD" for one in act.sent) if denied else not said_by_itself(plain):
            continue
        # "Only", "nearly", "reportedly": what is said of how it was done may take it back, and nothing here can tell.
        if any(one.dep_ in ("advmod", "oprd", "acomp", "xcomp", "ccomp") for one in act.children):
            continue
        # A phrase before the subject holds for every act it does in the sentence.
        before = tuple(one for one in first.children if one.dep_ == "prep" and one.i < (of if of is not None else to).i)
        yield Said(act, of, to, (act, *((first,) if first != act and before else ())), denied)


def _told_by(noun: Any, *, one_thing: bool) -> tuple[Any, ...]:
    """A noun after "be" with what it puts its subject among. "A species of bird" and "one of the birds" are birds; many that are
    "a group of birds" are birds, where one thing that is a group of them is not; and "a replica of a tower" is no tower."""
    from core.epistemics.what_a_thing_is import _class_of
    from core.language.what_a_word_names import first_sense_is_a, noun_senses_of_kind

    found: list[Any] = []
    while noun is not None and noun not in found:
        found.append(noun)
        if (counted := _class_of(noun)) is not None and counted != noun:
            noun = counted
            continue
        sorts = noun_senses_of_kind(noun.lemma_, "kind")
        if not (sorts and sorts[0]) and (one_thing or first_sense_is_a(noun.lemma_, "group") is not True):
            break
        noun = next((thing for how, thing in hung_on(noun) if how == "of" and thing.dep_ == "pobj"), None)
    return tuple(found)


def on_a_condition(said: Said) -> bool:
    """Whether a clause says when it holds: "when the pressure is low, water boils at 80 degrees"."""
    return any(one.dep_ == "advcl" for word in (said.act, *said.held_by) for one in word.children)


def is_a_kind(noun: Any) -> bool:
    """Whether a claim speaks of every such thing ("water", "penguins", "a tomato"), and of no one of them."""
    the = child_of(noun, "det")
    return noun.pos_ == "NOUN" and child_of(noun, "poss") is None and (the is None or the.lower_ in ("a", "an", "all", "every", "each"))


def is_past(said: Said) -> bool | None:
    """Whether a statement is of what was; None where it has no verb ("Canberra, the capital of Australia")."""
    act = said.act if said.act.pos_ in ("VERB", "AUX") else next((one for one in said.held_by if one.pos_ in ("VERB", "AUX")), None)
    if act is None:
        return None
    if any(one.dep_ == "aux" and one.tag_ == "TO" for one in act.children):
        act = said.held_by[-1]
    helping = [one for one in act.children if one.dep_ in ("aux", "auxpass")]
    return (any(one.tag_ == "VBD" for one in (act, *helping)) or act.tag_ == "VBN" and (not helping or any(one.lemma_ == "have" for one in helping)))


def _what_that_is(noun: Any) -> Any:
    """What a clause on a noun is told of: "the disaster was an accident that occurred in 1986" tells of the disaster."""
    from core.language.who_did_what import Doing, said_by_itself

    be = noun.head
    of = child_of(be, "nsubj") if noun.dep_ == "attr" and be.lemma_ == "be" else None
    return of if of is not None and of.pos_ != "PRON" and said_by_itself(Doing(be, of, of, frozenset())) else noun


def _whom_it_is_put_before(act: Any) -> Any | None:
    """Whom a participle before a sentence is told of: "Opened in 1883, the bridge was the first" tells of the bridge."""
    from core.language.who_did_what import Doing, said_by_itself

    of = child_of(act.head, *_SUBJECT)
    return of if of is not None and act.i < of.i and said_by_itself(Doing(act.head, of, of, frozenset())) else None


def the_first_to(sentence: Any) -> Iterator[Said]:
    """What somebody was the first, or the only one, to do, they did: "Armstrong became the first person to walk on the Moon"."""
    from core.language.who_did_what import Doing, said_by_itself

    for act in sentence:
        if act.pos_ != "VERB" or act.dep_ != "relcl" or not any(one.dep_ == "aux" and one.tag_ == "TO" for one in act.children):
            continue
        noun = act.head
        if not any(one.dep_ == "amod" and one.lower_ in ("first", "last", "only") for one in noun.children):
            continue
        while noun.dep_ == "appos":
            noun = noun.head
        be = noun.head
        of = child_of(be, "nsubj") if noun.dep_ == "attr" and be.lemma_ in ("be", "become") else None
        if of is None or any(one.dep_ in ("neg", "advmod") for one in (*act.children, *be.children)):
            continue
        if said_by_itself(Doing(be, of, of, frozenset())):
            yield Said(act, of, child_of(act, "dobj"), (act, be))


def by_whom_in(sentence: Any, verb: str) -> Iterator[Said]:
    """What a noun says was made or done, by whom and to what: "Guernica is a painting by Picasso", "his discovery of penicillin"."""
    from core.language.who_did_what import doings_in, said_by_itself

    for doing in doings_in(sentence):
        if doing.act.pos_ not in ("NOUN", "PROPN") or not doing.is_doing(verb) or not said_by_itself(doing):
            continue
        if not _it_happened(doing.act):
            continue
        yield Said(doing.act, _whom_it_stands_for(doing.by), doing.to, (doing.act,))


def _it_happened(noun: Any) -> bool:
    """Whether a sentence that names an act by its noun takes it as done. One says of something that it is that ("Guernica is a
    painting by Picasso"), one has it bring something about ("the fall of the Wall marked a turn"), and one gives it as a cause or
    a time ("known for his discovery", "after the discovery"). "The discovery is a myth", "he denied his discovery" and "his
    alleged discovery" do not."""
    from core.language.what_a_word_names import leaves_it_the_kind_it_was

    if any(one.dep_ == "amod" and leaves_it_the_kind_it_was(one.lower_) is False for one in noun.children):
        return False
    if noun.dep_ in ("attr", "appos", "ROOT"):
        return True
    if noun.dep_ == "nsubj":
        return noun.head.pos_ == "VERB" and child_of(noun.head, "dobj") is not None
    return noun.dep_ == "pobj" and noun.head.lower_ in ("for", "after", "since", "during", "following")


def _whom_it_stands_for(word: Any) -> Any:
    """Whose "his" or "her" is: the subject's, where the sentence has named nobody else before it."""
    if word.tag_ != "PRP$":
        return word
    before = [one for one in word.sent if one.i < word.i and one.pos_ == "PROPN" and one.dep_ not in NARROWS]
    subject = child_of(word.sent.root, *_SUBJECT)
    return subject if subject is not None and [subject.i] == [one.i for one in before] else word


def with_its_particle(act: Any) -> str:
    return " ".join([act.lemma_.lower(), *(one.lower_ for one in act.children if one.dep_ == "prt")])


def named_acts_in(sentence: Any, verb: str) -> Iterator[Said]:
    """Each thing the sentence names as done, by a noun of the verb: "the fall of the Berlin Wall on November 9, 1989"."""
    from core.language.what_a_word_names import comes_of_doing

    for act in sentence:
        if act.pos_ != "NOUN" or child_of(act, "amod", "compound", "nummod") is not None or "itself" not in comes_of_doing(act.lemma_, verb):
            continue
        the = child_of(act, "det")
        if (the is None or the.lower_ != "the") and child_of(act, "poss") is None or not _it_happened(act):
            continue
        for how, thing in hung_on(act):
            if how == "of" and not any(one.tag_ == "MD" or one.dep_ == "neg" for one in act.sent):
                yield Said(act, thing, None, (act, thing))


def what_it_is(sentence: Any) -> Iterator[Said]:
    """Each thing the sentence says something is: "Canberra is the capital", "the capital is Canberra", "Canberra, the capital"."""
    from core.language.who_did_what import Doing, said_by_itself

    for word in sentence:
        if word.lemma_ == "be" and (of := child_of(word, "nsubj")) is not None:
            denied = any(one.dep_ == "neg" for one in word.children)
            if any(one.tag_ == "MD" for one in word.sent) if denied else not said_by_itself(Doing(word, of, of, frozenset())):
                continue
            if any(one.dep_ == "advmod" for one in word.children):
                continue
            named = child_of(word, "attr")
            # "Is in China", and "is a series of fortifications in China".
            yield Said(word, of, None, (word, *(_told_by(named, one_thing=False) if named is not None else ())), denied, "is at")
            if named is not None:
                for told in _told_by(named, one_thing=of.tag_ not in ("NNS", "NNPS")):
                    yield Said(told, of, None, (word,), denied, "is")
                if of.pos_ == "NOUN" and named.pos_ == "PROPN":
                    yield Said(of, named, None, (word,), denied, "is")
            elif (quality := child_of(word, "acomp")) is not None:
                yield Said(quality, of, None, (word, quality), denied, "measures")
        elif word.dep_ == "appos" and not any(one.dep_ == "neg" for one in word.children):
            if word.pos_ == "NOUN":
                yield Said(word, word.head, None, (), False, "is")
            elif word.pos_ == "PROPN" and word.head.pos_ == "NOUN":
                yield Said(word.head, word, None, (), False, "is")


def what_is_claimed(claim: str) -> Said | None:
    """The one thing a plain claim says, or None."""
    from core.language.english_grammar import parse

    # Her grammar was learned from sentences: "the Titanic sank in 1921" has a noun "sank" until it begins as one does.
    claim = claim.strip().rstrip(".") + "."
    read = parse(claim[:1].upper() + claim[1:])
    if read is None or len(list(read.sents)) != 1:
        return None
    root = next(iter(read.sents)).root
    found = [one for one in (*acts_in(read), *what_it_is(read))
             if not one.denied and (one.act == root or one.act.head == root and root.lemma_ == "be" and one.of.head == root)]
    # "Is in China" is a claim of where only where it says no more of what the thing is.
    found = [one for one in found if one.kind != "is at" or len(found) == 1 and particulars(one)]
    if not found or any(word.dep_ in ("conj", "relcl", "acl", "advcl", "ccomp", "xcomp", "neg") for word in read):
        return None
    # "You love me" on a page is of somebody else.
    if any(word.pos_ == "PRON" for word in read):
        return None
    return found[0]


def is_of_a_kind_in_general(claim: str) -> bool:
    """Whether a claim is of a kind of thing and not of one the speaker has in mind: "whales are mammals" and "a spider has eight
    legs" are, "the invoice arrived" and "my dog is asleep" are not. "The heart has four chambers" could be either, and is not
    taken for one."""
    from core.language.english_grammar import parse

    # Begun with a capital, "honey never spoils" is of someone called Honey. Said inside another sentence it needs none.
    text = claim.strip().rstrip(".")
    read = parse(f"It is true that {text[:1].lower()}{text[1:]}.")
    clause = child_of(read[0].sent.root, "ccomp") if read is not None and len(list(read.sents)) == 1 else None
    subject = child_of(clause, *_SUBJECT) if clause is not None else None
    if subject is None or subject.pos_ != "NOUN" or not _is_so_in_general(clause) or _points_at_one(subject):
        return False
    return not any(word.pos_ == "PRON" or word.tag_ == "PRP$" or word.pos_ == "NOUN" and not _is_the_only_one(word) and _points_at_one(word)
                   for word in clause.subtree)


def _is_so_in_general(verb: Any) -> bool:
    """Whether a verb says what is so at any time ("have", "are found", "can swim"), not what is going on or has come about."""
    helping = [one for one in verb.children if one.dep_ in ("aux", "auxpass")]
    if not helping:
        return verb.tag_ in ("VBZ", "VBP")
    return verb.tag_ != "VBG" and helping[0].tag_ in ("VBZ", "VBP", "MD") and helping[0].lemma_ != "have"


def _points_at_one(noun: Any) -> bool:
    """Whether a noun is said with "the", "this" or "that"."""
    return any("Def" in one.morph.get("Definite") or "Dem" in one.morph.get("PronType") for one in noun.children if one.dep_ == "det")


def _is_the_only_one(noun: Any) -> bool:
    """Whether "the" is said of a noun for what else is said of it: "the hardest mineral", "the capital of a country"."""
    return bool(hung_on(noun)) or any(one.tag_ in ("JJS", "RBS") for one in noun.children)


def measured(quality: Any) -> tuple[Fraction, int, Any] | None:
    """How much of a quality a thing is said to have: the figure, the places it is given to, and the unit."""
    unit = child_of(quality, "npadvmod")
    number = child_of(unit, "nummod") if unit is not None else None
    if number is None or any(one.dep_ in ("advmod", "quantmod") for one in number.children):
        return None
    scale = _MEASUREMENT_SCALES.get(number.lower_, 0)
    if scale:
        coefficients = [one for one in number.children if one.dep_ == "compound" and one.pos_ == "NUM"]
        if len(coefficients) != 1:
            return None
        number, = coefficients
        if any(one.dep_ in ("advmod", "quantmod", "compound") for one in number.children):
            return None
    written = re.sub(r"[,\u202f\u00a0]", "", number.text)
    if len(written) > 64 or not _DECIMAL_MEASUREMENT.fullmatch(written):
        return None
    return Fraction(written) * 10**scale, len(written.partition(".")[2]) - scale, unit


@lru_cache(maxsize=1)
def _number_words() -> dict[str, int]:
    from spacy.lang.en.lex_attrs import _num_words

    # Her vocabulary's number words begin with the numbers they stand for, in order: "zero", "one", ... "twenty".
    return {word: at for at, word in enumerate(_num_words[:21])}


def counted(noun: Any) -> int | None:
    """How many of a thing are said, in figures or a word: 3 of "three hearts". None of "over three hearts" and "hearts"."""
    number = child_of(noun, "nummod")
    if number is None or any(True for _one in number.children) or child_of(noun, "advmod", "predet") is not None:
        return None
    written = number.lower_.replace(",", "")
    return int(written) if written.isdecimal() else _number_words().get(written)


def names_the_one(role: Any) -> bool:
    """Whether a noun names a role one thing holds: "the capital of Australia", "Australia's capital"."""
    the = child_of(role, "det")
    return role.tag_ == "NN" and bool(hung_on(role)) and (child_of(role, "poss") is not None or the is not None and the.lower_ == "the")
