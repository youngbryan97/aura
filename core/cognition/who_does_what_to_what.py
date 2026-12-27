"""Who and what a sentence of a story speaks of, and the clauses it is made of."""
from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

_INTO = {"into": "in", "in": "in", "inside": "in", "to": "", "onto": "on", "on": "on", "upon": "on", "at": "at", "under": "under", "beneath": "under",
         "behind": "behind", "beside": "beside", "near": "near", "within": "in", "toward": "", "towards": ""}
_OUT = frozenset({"from", "of", "off", "out"})
_BESIDE = frozenset({"then", "later", "next", "finally", "afterwards", "afterward", "now", "also", "there", "back", "again", "first", "soon", "already",
                     "eventually", "both", "over", "quickly", "suddenly", "after", "that", "this", "just", "once", "lastly", "still", "currently"})
_HE, _IT, _THEY, _I = frozenset({"he", "she", "him", "her"}), frozenset({"it"}), frozenset({"they", "them"}), frozenset({"i", "me", "we", "us"})


class _OpenError(Exception):
    """A sentence was not read to its end, or could mean two things."""


@dataclass(slots=True)
class _One:
    """Something that is told of: a person, a thing or a place."""

    said: str
    head: str
    marks: frozenset[str]
    lives: bool
    plural: bool = False
    #: What it is in or on, or who has it, and the word that says how it lies there.
    at: _One | None = None
    how: str = ""


@functools.lru_cache(maxsize=512)
def _does(verb: str, what: str) -> bool:
    """Whether by ``verb`` somebody goes somewhere, puts a thing somewhere, gets it, lets go of it, gives it, or has two change places."""
    from core.language.what_a_word_names import an_act_of

    return bool({"goes": lambda: an_act_of(verb, most=5, travel=0, hide=1),
                 "puts": lambda: an_act_of(verb, most=5, move=1, put=0, transfer=2),
                 "gives": lambda: an_act_of(verb, most=1, hand=0, give=2, lend=1),
                 "gets": lambda: an_act_of(verb, most=2, get=0, steal=0, take=3, pick_up=0),
                 "lets": lambda: an_act_of(verb, most=1, drop=0, leave=1, release=0, put_down=4),
                 "leaves": lambda: an_act_of(verb, most=0, leave=0),
                 "swaps": lambda: an_act_of(verb, most=0, swap=0, exchange=0),
                 "holds": lambda: an_act_of(verb, most=0, have=0, own=0, hold=1, carry=1),
                 "starts": lambda: an_act_of(verb, most=0, begin=0, stay=0, stand=0, sit=0, lie=0, live=0)}[what]())


@dataclass(slots=True)
class _Told:
    known: list[_One] = field(default_factory=list)
    #: Who and what the last sentences named, the latest last.
    lately: list[_One] = field(default_factory=list)
    changes: int = 0

    def one(self, noun: Any, new: bool = True) -> _One:
        """What a noun and the words before it name."""
        low = noun.lower_
        if noun.pos_ == "PRON":
            return self._meant(low)
        marks = frozenset(child.lower_ for child in noun.lefts if child.dep_ in ("amod", "compound", "nummod", "nmod") or child.dep_ == "poss" and child.pos_ == "PROPN")
        head, plural = noun.lemma_.lower(), noun.tag_ in ("NNS", "NNPS")
        like = [one for one in self.known if one.head == head and marks <= one.marks]
        if len(like) > 1 and len(same := [one for one in like if one.marks == marks]) == 1:
            like = same
        if len(like) > 1:
            raise _OpenError("which of them", low)
        if not like:
            if not new or any(one.head == head and one.marks <= marks for one in self.known):
                raise _OpenError("nothing told is that", low)
            first = min([noun, *(child for child in noun.lefts)], key=lambda one: one.i)
            like = [_One(noun.doc[first.i:noun.i + 1].text, head, marks, _lives(noun), plural)]
            self.known += like
        self._named(like[0])
        return like[0]

    def _named(self, one: _One) -> None:
        self.lately = [*(other for other in self.lately if other is not one), one]

    def _meant(self, low: str) -> _One:
        if low in _I:
            found = next((one for one in self.known if one.head == "i"), None)
            if found is None:
                found = _One("I", "i", frozenset(), True)
                self.known.append(found)
            return found
        of = [one for one in self.lately if (one.lives if low in _HE else not one.lives) and (low not in _THEY or one.plural)]
        # A person or a thing is "he" or "it" only where the last sentences leave one that could be.
        near = [one for one in of if one in self.lately[-4:]] if low in _HE else [one for one in of if one.at is not None or one is self.lately[-1]]
        moved = [one for one in near if low in _HE or not any(other.at is one for other in self.known)]
        if len(moved) != 1:
            raise _OpenError("who is meant", low)
        return moved[0]


def _lives(noun: Any) -> bool:
    """Whether it is somebody: a person or an animal, or a name that is not a place's."""
    from core.language.what_a_word_names import first_sense_is_a, things_called

    low = noun.lemma_.lower()
    if noun.text[:1].isupper() and not any(one.dep_ == "det" for one in noun.lefts) and (noun.pos_ == "PROPN" or not things_called(low)):
        return noun.ent_type_ not in ("GPE", "LOC", "FAC", "ORG") and not first_sense_is_a(low, "location")
    return bool(first_sense_is_a(low, "person", "animal"))


def _of_time(noun: Any) -> bool:
    from core.language.what_a_word_names import first_sense_is_a

    return bool(first_sense_is_a(noun.lemma_.lower(), "time_period", "event", "time", "beginning", "end")) or noun.lemma_.lower() in ("first", "last")


def _clauses(tokens: Sequence[Any]) -> list[tuple[list[Any], Any, list[Any]]]:
    """The sentence as who, the verb, and the words after it, for each verb in it. Who does it stands right before the verb, or did it before.

    That is read off the order of the words. Where three have something each, one after another, the grammar takes what the second has for
    a thing that does something with the third."""
    verbs = [at for at, one in enumerate(tokens) if one.pos_ in ("VERB", "AUX") and one.dep_ != "aux" and not (at and tokens[at - 1].lower_ == "what")] or _taken_for_a_noun(tokens)
    if not verbs:
        raise _OpenError("no verb")
    clauses: list[tuple[list[Any], Any, list[Any]]] = []
    who: list[Any] = []
    begins = 0
    for number, at in enumerate(verbs):
        starts, own = _who_before(tokens, begins, at, first=not number)
        if clauses:
            clauses[-1][2].extend(tokens[begins:starts])
        elif starts:
            clauses_before = _past_time(tokens[:starts])
            if clauses_before:
                raise _OpenError("what is said first")
        who = own or who
        clauses.append((list(who), tokens[at], []))
        begins = at + 1
    clauses[-1][2].extend(tokens[begins:])
    return clauses


def _taken_for_a_noun(tokens: Sequence[Any]) -> list[int]:
    """The verb of "Nora and Paul swap places", where the grammar saw only nouns: the first word after the names that has two change places."""
    return next(([at] for at, one in enumerate(tokens) if at and tokens[at - 1].pos_ in ("PROPN", "NOUN") and _does(one.lemma_.lower(), "swaps")), [])


def _who_before(tokens: Sequence[Any], begins: int, at: int, *, first: bool) -> tuple[int, list[Any]]:
    """Where whoever does what the verb at ``at`` tells begins to be named, and who that is."""
    stop = at
    while stop > begins and (tokens[stop - 1].pos_ == "ADV" or tokens[stop - 1].dep_ == "aux" or tokens[stop - 1].lower_ in _BESIDE):
        stop -= 1
    if stop == begins or tokens[stop - 1].pos_ not in ("NOUN", "PROPN", "PRON"):
        return stop, []
    who, starts = [], stop
    while starts > begins and tokens[starts - 1].pos_ in ("NOUN", "PROPN", "PRON"):
        noun, name = tokens[starts - 1], starts - 1
        while name > begins and (tokens[name - 1].pos_ in ("DET", "ADJ") or tokens[name - 1].tag_ == "PRP$" or tokens[name - 1].dep_ in ("compound", "amod", "poss", "case")
                                 and tokens[name - 1].pos_ != "ADP") and tokens[name - 1].lower_ not in _BESIDE | {",", "and"}:
            name -= 1
        if name > begins and tokens[name - 1].lower_ in _INTO | dict.fromkeys(_OUT) | {"with": ""}:
            break  # "went to the garden and": that is where, and not who
        if who and not first and not (_lives(noun) and _lives(who[0])):
            break  # "has the ball and Cat has": what was had before is not one of who has now
        who.insert(0, noun)
        starts = name
        if starts > begins and tokens[starts - 1].lower_ in ("and", ","):
            joined = starts
            while joined > begins and tokens[joined - 1].lower_ in ("and", ","):
                joined -= 1
            if joined > begins and tokens[joined - 1].pos_ in ("NOUN", "PROPN", "PRON"):
                starts = joined
                continue
        break
    if starts > begins and who and tokens[starts - 1].pos_ in ("NOUN", "PROPN", "PRON"):
        starts = next(place for place in range(starts, at) if tokens[place].pos_ not in ("PUNCT", "CCONJ"))
    return starts, who


def _past_time(tokens: Sequence[Any]) -> list[Any]:
    """What is said before the subject, without a phrase that only says when: "at half time", "after lunch"."""
    nouns = [one for one in tokens if one.pos_ in ("NOUN", "PROPN")]
    left = [one for one in tokens if one.lower_ not in _BESIDE and one.pos_ not in ("PUNCT", "CCONJ", "ADV")]
    return [] if not left or nouns and _of_time(nouns[-1]) or {one.lower_ for one in left} <= {"at", "first", "last", "in", "the", "end"} else list(tokens)


@dataclass(slots=True)
class _Pieces:
    """The words after a verb: the nouns in their order, each with the words that lead up to it."""

    nouns: list[tuple[str, Any]] = field(default_factory=list)
    beside: set[str] = field(default_factory=set)


def _pieces(words: Sequence[Any]) -> _Pieces:
    found, leads = _Pieces(), ""
    inside = {child.i for one in words if one.pos_ in ("NOUN", "PROPN", "PRON") for child in one.lefts if child.dep_ in ("amod", "compound", "nummod", "nmod", "det", "poss")}
    for one in words:
        low = one.lower_
        if one.i in inside or one.pos_ == "DET" or one.dep_ in ("case", "aux") or one.text in "'s’":
            continue
        if one.pos_ in ("NOUN", "PROPN") or one.pos_ == "PRON" and low in _HE | _IT | _THEY | _I:
            found.nouns.append((leads, one))
            leads = ""
        elif low in _INTO or low in _OUT or low == "with":
            leads = low
        elif low in _BESIDE or one.dep_ == "prt":
            found.beside.add(low)
        elif low in (",", "and", ".", "!", "together"):
            continue
        else:
            raise _OpenError("a word left over", low)
    return found
