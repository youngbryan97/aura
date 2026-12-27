"""Where everything has got to after what a text tells: who has it, what it lies in or on, and where whoever has it has gone.

"John went to the kitchen. He picked up the milk. Then he walked to the garden. Where is the milk?" Each thing is in one place at a time,
or with one person, and goes along with whatever it is in. A verb does one of few things to that, and the dictionary says which: it takes
somebody somewhere, it puts a thing somewhere or gives it to somebody, it gets a thing, it lets go of one, or it has two change places.
So no verb, thing or place is written here. Every sentence that could move something has to be read to its last word, or nothing is said."""
from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from core.cognition.who_does_what_to_what import (
    _HE,
    _I,
    _INTO,
    _IT,
    _OUT,
    _THEY,
    _clauses,
    _does,
    _of_time,
    _One,
    _OpenError,
    _Pieces,
    _pieces,
    _Told,
)

__all__ = ["GotTo", "where_things_have_got_to"]


_HOLDS_BACK = frozenset({"if", "unless", "not", "n't", "never", "almost", "nearly", "without", "except", "instead", "but", "only", "every", "each", "no",
                         "or", "until", "while", "when", "before"})


@dataclass(frozen=True, slots=True)
class GotTo:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str = "Each thing was followed from one place, or one person, to the next in the order it is told."


def _is_a_place(noun: Any) -> bool:
    from core.language.what_a_word_names import first_sense_is_a

    return noun.ent_type_ in ("GPE", "LOC", "FAC") or bool(first_sense_is_a(noun.lemma_.lower(), "location", "structure"))


class _Story:
    """The sentences in their order, each taken into where things are."""

    def __init__(self) -> None:
        self.told = _Told()

    def take(self, tokens: Sequence[Any]) -> None:
        if any(one.lower_ in _HOLDS_BACK or one.tag_ == "MD" for one in tokens):
            raise _OpenError("it may not have happened")
        for who, verb, words in _clauses(tokens):
            self._one_clause(who, verb, words)

    def _one_clause(self, who: Sequence[Any], verb: Any, words: Sequence[Any]) -> None:
        name = verb.lemma_.lower()
        particle = next((one.lower_ for one in words if one.dep_ == "prt"), "")
        joined = f"{name}_{particle}" if particle else name
        if _does(name, "swaps"):
            self._swap(who, words)
            return
        if name == "be" and who and who[0].lower_ == "there" or any(one.dep_ == "expl" for one in verb.lefts):
            who = []
        subjects = [self.told.one(one) for one in who if one.lower_ != "there"]
        pieces = _pieces(words)
        if len(pieces.nouns) > 1 and pieces.nouns[-1][0] in ("in", "at", "on") and pieces.nouns[-2][0] and _of_time(pieces.nouns[-1][1]):
            pieces.nouns.pop()
        if name == "be" or not pieces.nouns or _does(name, "starts") and pieces.nouns[0][0] in _INTO:
            self._lies(subjects, name, joined, pieces)
        elif _does(name, "holds") and not any(lead for lead, _ in pieces.nouns):
            if len(subjects) != 1:
                raise _OpenError("who holds what")
            for _, noun in pieces.nouns:
                self._put(self.told.one(noun), subjects[0], "")
        else:
            self._moves(subjects, name, joined, pieces)

    def _lies(self, subjects: Sequence[_One], name: str, joined: str, pieces: _Pieces) -> None:
        """"The milk was on the top shelf and the juice on the bottom one", "Raj starts in defense"."""
        if not pieces.nouns:
            if name != "be" and subjects and "there" in pieces.beside and _does(name, "starts"):
                return
            raise _OpenError("nothing is said of it")
        lying = list(subjects)
        for lead, noun in pieces.nouns:
            if not lead:
                lying.append(self.told.one(noun))
                continue
            if lead not in _INTO or not lying:
                raise _OpenError("how it lies")
            place = self.told.one(noun)
            for one in lying:
                self._put(one, place, _INTO[lead])
            lying = []
        if lying:
            raise _OpenError("where the last lies")

    def _moves(self, subjects: Sequence[_One], name: str, joined: str, pieces: _Pieces) -> None:
        if not subjects:
            raise _OpenError("who does it")
        things: list[_One] = []
        if len(pieces.nouns) == 1 and not pieces.nouns[0][0] and _does(name, "leaves") and _is_a_place(pieces.nouns[0][1]):
            self.told.one(pieces.nouns[0][1])
            for subject in subjects:
                subject.at = None  # "the train left Paris"
            self.told.changes += 1
            return
        given = [self.told.one(noun) for lead, noun in pieces.nouns[:2] if not lead]
        if len(given) == 2 and len(pieces.nouns) == 2 and given[0].lives and not given[1].lives and _does(name, "gives"):
            self._put(given[1], given[0], "")  # "gave Max the book"
            return
        came_out = False
        for lead, noun in pieces.nouns:
            one = self.told.one(noun)
            if not lead:
                things.append(one)
            elif lead in _OUT:
                if not things or things[-1].at not in (None, one):
                    raise _OpenError("it was not there")
                came_out = True
            elif lead not in _INTO:
                raise _OpenError("a word left over", lead)
            elif things:
                if not (_does(name, "puts") or _does(name, "gives") or _does(name, "goes")):
                    raise _OpenError("what the verb does", name)
                for thing in things:
                    self._put(thing, one, _INTO[lead])
                if not one.lives and _does(name, "gets") and len(subjects) == 1 and lead == "to":
                    self._put(subjects[0], one, _INTO[lead])  # who takes a thing somewhere goes there
                things = []
            elif _does(name, "goes"):
                for subject in subjects:
                    self._put(subject, one, _INTO[lead])
            else:
                raise _OpenError("what the verb does", name)
        if not things:
            return
        if len(subjects) != 1:
            raise _OpenError("which of them")
        for thing in things:
            if "there" in pieces.beside or _does(joined, "lets") and not _does(joined, "gets"):
                if subjects[0].at is None or thing.at not in (None, subjects[0], subjects[0].at):
                    raise _OpenError("where that is")
                self._put(thing, subjects[0].at, subjects[0].how)
            elif _does(joined, "gets") or came_out and _does(name, "puts"):
                self._put(thing, subjects[0], "")
            else:
                raise _OpenError("what the verb does", name)

    def _put(self, one: _One, at: _One, how: str) -> None:
        inside: _One | None = at
        while inside is not None:
            if inside is one:
                raise _OpenError("inside itself")
            inside = inside.at
        one.at, one.how = at, how
        self.told.changes += 1

    # ── two that change places ─────────────────────────────────────────

    def _swap(self, who: Sequence[Any], words: Sequence[Any]) -> None:
        subjects = [self.told.one(one) for one in who]
        if any(one.lower_ in ("what", "contents") for one in words):
            nouns = [one for one in words if one.pos_ == "NOUN" and one.lower_ != "contents"]
            if len(nouns) != 1:
                raise _OpenError("of which")
            self._what_they_hold(self._both_called(nouns[0]), None)
            return
        pieces = _pieces([one for one in words if one.lower_ not in ("each", "other", "one", "another")])
        partner = next((noun for lead, noun in pieces.nouns if lead == "with"), None)
        what = [noun for lead, noun in pieces.nouns if not lead]
        if any(lead not in ("", "with") for lead, _ in pieces.nouns):
            raise _OpenError("a word left over")
        named = [noun for noun in what if noun.pos_ == "PRON" and noun.lower_ in _THEY]
        if named:
            two = [one for one in self.told.known if not one.lives and one.at is not None and not one.at.lives]
            self._places(two)
        elif len(what) == 2 or len(what) == 1 and partner is not None and len(subjects) == 1 and not self.told.one(partner).lives:
            self._places([self.told.one(noun, new=False) for noun in (*what, *([partner] if partner is not None else []))])
        else:
            if partner is not None:
                subjects.append(self.told.one(partner, new=False))
            if len(subjects) != 2:
                raise _OpenError("who with whom")
            kind = what[0] if what else None
            if kind is None or self._holds_such(subjects, kind.lemma_.lower()):
                self._what_they_hold(subjects, None if kind is None else kind.lemma_.lower())
            else:
                self._places(subjects)

    def _both_called(self, noun: Any) -> list[_One]:
        return [one for one in self.told.known if one.head == noun.lemma_.lower()]

    def _holds_such(self, two: Sequence[_One], kind: str) -> bool:
        return all(any(one.at is holder and _is_a(one, kind) for one in self.told.known) for holder in two)

    def _what_they_hold(self, two: Sequence[_One], kind: str | None) -> None:
        if len(two) != 2:
            raise _OpenError("not two")
        held = [[one for one in self.told.known if one.at is holder and (kind is None or _is_a(one, kind))] for holder in two]
        if not held[0] or not held[1] or kind is None and max(map(len, held)) > 1:
            raise _OpenError("what they hold")
        for things, to in zip(held, reversed(two), strict=True):
            for one in things:
                one.at = to
        self.told.changes += 1

    def _places(self, two: Sequence[_One]) -> None:
        if len(two) != 2 or two[0].at is None or two[1].at is None:
            raise _OpenError("not two with places")
        (two[0].at, two[0].how), (two[1].at, two[1].how) = (two[1].at, two[1].how), (two[0].at, two[0].how)
        self.told.changes += 1

    # ── what is asked ──────────────────────────────────────────────────

    def asked(self, tokens: Sequence[Any]) -> str:
        """Where one is, who has it, what is there, or what somebody has."""
        words = [one for one in tokens if one.text not in "?,"]
        if any(one.lower_ in _HOLDS_BACK or one.tag_ == "MD" or one.lemma_.lower() in ("was", "did") for one in words):
            raise _OpenError("not of how things stand now")
        if any(one.tag_ == "VBD" for one in words):
            raise _OpenError("of some time before")
        nouns = [one for one in words if one.pos_ in ("NOUN", "PROPN") or one.lower_ in _HE | _IT | _THEY | _I]
        nouns = [one for one in nouns if not any(one in other.lefts for other in nouns)]
        if len(nouns) > 1 and _of_time(nouns[-1]):
            nouns.pop()
        low, verbs = words[0].lower_, [one for one in words if one.pos_ in ("VERB", "AUX")]
        if not verbs or not nouns:
            raise _OpenError("nothing is asked of")
        holds = any(_does(one.lemma_.lower(), "holds") for one in verbs)
        if low == "where" and len(nouns) == 1 and all(one.lemma_.lower() in ("be", "do", "end") for one in verbs):
            return self._where(self.told.one(nouns[0], new=False))
        if low == "who" and holds and len(nouns) == 1:
            one = self.told.one(nouns[0], new=False)
            if one.at is None or not one.at.lives:
                raise _OpenError("nobody is told to have it")
            return f"{_capital(one.at.said)} has {_the(one)}."
        lead = any(one.lower_ in _INTO for one in words)
        if low in ("who", "what", "which") and lead and not holds and len(nouns) == 1:
            place = self.told.one(nouns[0], new=False)
            there = [one for one in self.told.known if one.at is place]
            there = [one for one in there if one.lives == (low == "who")] or (there if low == "what" else [])
            if not there:
                raise _OpenError("nothing told is there")
            return f"{_capital(_list(there))} {'is' if len(there) == 1 and not there[0].plural else 'are'} {there[0].how or _within(place)} {_the(place)}."
        if low in ("what", "which") and holds:
            holder = self.told.one(nouns[-1], new=False)
            kind = nouns[0].lemma_.lower() if len(nouns) == 2 and words[1] is nouns[0] or len(nouns) == 2 else None
            has = [one for one in self.told.known if one.at is holder and (kind is None or _is_a(one, kind))]
            if not has or len(nouns) > 2:
                raise _OpenError("nothing is told to be there")
            return f"{_capital(holder.said)} has {_list(has)}."
        raise _OpenError("it asks something else")

    def _where(self, one: _One) -> str:
        if one.at is None:
            raise _OpenError("nobody says where it is")
        said, now = [], one
        while now.at is not None:
            verb = "are" if now.plural else "is"
            said.append(f"{_the(now.at)} has {_the(now)}" if now.at.lives else f"{_the(now)} {verb} {now.how or _within(now.at)} {_the(now.at)}")
            now = now.at
        return f"{_capital(', and '.join(said))}."


def _within(place: _One) -> str:
    """How one is there who went to it, where nobody said: in a garden or a town, at a bus stop."""
    from core.language.what_a_word_names import first_sense_is_a

    return "in" if first_sense_is_a(place.head, "room", "building", "municipality", "country", "container", "tract") else "at"


def _is_a(one: _One, kind: str) -> bool:
    from core.language.what_a_word_names import names_a_kind_of

    return one.head == kind or names_a_kind_of(one.head, kind)


def _the(one: _One) -> str:
    first, _, rest = one.said.partition(" ")
    return f"the {rest}" if first.lower() in ("a", "an") and rest else f"{first.lower()} {rest}" if rest and first.lower() in ("the", "my", "his", "her", "its", "our", "your", "their") else one.said


def _list(ones: Sequence[_One]) -> str:
    said = [_the(one) for one in ones]
    return said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}"


def _capital(said: str) -> str:
    return said[:1].upper() + said[1:]


@functools.lru_cache(maxsize=8)
def where_things_have_got_to(request: str) -> GotTo | None:
    """What the questions of ``request`` come to once every sentence before them has been followed, or None where one was not."""
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    if "?" not in request or "\n" in request.strip() or (document := parse(request)) is None:
        return None
    story, answers = _Story(), []
    for sentence in sentences_by_their_marks(document):
        tokens = [one for one in sentence if not one.is_space]
        if not tokens:
            continue
        try:
            if tokens[-1].text == "?":
                if story.told.changes < 2:
                    return None
                answers.append(((tokens[0].idx, tokens[-1].idx + 1), story.asked(tokens)))
            elif answers:
                return None
            else:
                story.take([one for one in tokens if one.text not in ".!"])
        except _OpenError:
            if story.told.changes or tokens[-1].text == "?":
                return None  # not a failure: what was not followed to its end is left to whoever can
            story = _Story()  # what stands before the first thing told only says what it is about
    return GotTo(tuple(answers)) if answers else None
