"""What a story tells of when things happened: its events, their dates, and which of two came before the other."""
from __future__ import annotations

import calendar
import functools
import itertools
import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.cognition.words_of_numbers import ORDINALS

#: The words English has for setting one time against another. They are its grammar: there are no others of the kind to be learnt.
_BEFORE, _AFTER = frozenset({"before", "until", "till"}), frozenset({"after", "since", "once", "following"})
#: Said of what comes next in an account that is told in order.
_THEN = frozenset({"then", "next", "afterwards", "afterward", "later", "finally", "lastly", "last", "subsequently", "thereafter"})
_BEGINS = frozenset({"first", "initially", "originally", "firstly"})
_LONE = frozenset({"nsubj", "nsubjpass", "dobj", "attr", "pobj", "npadvmod", "conj", "appos", "poss", "ROOT", "dep"})
_MONTHS = {name.lower(): at for at, name in enumerate(calendar.month_name) if name}


class _NotReadError(Exception):
    """A sentence about events whose order was not read."""


@dataclass(slots=True)
class _Event:
    """Something that happened: what its nouns are, what its verb is where one is said, and the words for it."""

    nouns: frozenset[str]
    verb: str | None
    said: list[tuple[frozenset[str], str]]
    person: bool
    dated: tuple[int | None, int | None] | None = None
    #: Whether its beginning and its end were spoken of, and whether one of them was used where only the other would do.
    parts: set[str] = field(default_factory=set)
    loose: bool = False


@functools.lru_cache(maxsize=2048)
def _is_a_time(noun: str, *, spent: bool = False) -> bool:
    """Whether a noun only says when, or for how long. What is ``spent``, as a nap or a holiday is, can be a thing that happened."""
    from core.language.what_a_word_names import first_sense_is_a

    return bool(first_sense_is_a(noun, "time_unit", "time_of_day", *(() if spent else ("time_period",)))) or noun in ("time", "place")


@functools.lru_cache(maxsize=2048)
def _happens(noun: str) -> bool:
    """Whether the noun by itself names something that takes place, as "race" does and "bridge" does not."""
    from core.language.what_a_word_names import first_sense_is_a

    return bool(first_sense_is_a(noun, "event", "act", "phenomenon", "social_event", "meal", "meeting"))


@functools.lru_cache(maxsize=2048)
def _same_act(one: str, other: str) -> bool:
    """Whether two verbs can say the same thing done: "get" there and "arrive", "do" for any."""
    from core.language.what_a_word_names import _verbs, an_act_of

    if one == other or "do" in (one, other):
        return True
    verbs = _verbs()
    return verbs is not None and (bool(set(verbs.senses(one)) & set(verbs.senses(other))) or bool(an_act_of(one, usually=True, **{other: 0})) or bool(an_act_of(other, usually=True, **{one: 0})))


@functools.lru_cache(maxsize=1024)
def _part(verb: str | None) -> str:
    """Whether a verb tells of the beginning or of the end of something, and not of the whole of it."""
    from core.language.what_a_word_names import an_act_of

    if verb is None:
        return ""
    return "begin" if an_act_of(verb, usually=True, begin=0, start=0) else "end" if an_act_of(verb, usually=True, end=0, finish=0, stop=0) else ""


@functools.lru_cache(maxsize=2048)
def _only_that_it_was(verb: str) -> bool:
    """Whether the verb says no more than that something was so, came or went on: "be", "happen", "come", "take place", "begin"."""
    from core.language.what_a_word_names import an_act_of

    return verb in ("be", "do", "have", "go") or bool(an_act_of(verb, usually=True, be=0, happen=0, begin=0, end=0, finish=0, come=0))


@dataclass(slots=True)
class _Told:
    events: list[_Event] = field(default_factory=list)
    before: set[tuple[int, int]] = field(default_factory=set)
    #: The last thing told in an account that goes in order.
    last: int | None = None
    #: The part of each event its last mention was of.
    part: dict[int, str] = field(default_factory=dict)

    # ---- which event is spoken of

    def of(self, head: Any, without: Collection[int], *, like: _Event | None = None, apart: Collection[int] = ()) -> list[int]:
        """The events a clause or a noun speaks of, each by its place. ``without`` are the words that say when. ``like`` is what it is set
        against, whose verb it has where none is said; ``apart`` are events it cannot be."""
        nouns, verb = _spoken_of(head, without)
        if not nouns and verb is None:
            raise _NotReadError(head.text)
        found: list[int] = []
        together = [one for one in nouns if one.dep_ in ("nsubj", "nsubjpass", "pobj", "dobj") and any(each.dep_ == "conj" for each in one.children)]
        for lead in [together[0], *_joined(together[0])] if together and len(together) == 1 else [None]:
            mine = [one for one in nouns if lead is None or one == lead or one not in (together[0], *_joined(together[0]))]
            keys = [(self._lemmas(one, apart), _phrase(one)) for one in mine]
            key = frozenset().union(*(key for key, _ in keys)) if keys else frozenset()
            if verb is None and like is not None and not any(_happens(one) for one in key):
                its = like.verb
            else:
                its = verb
            found.append(self._known(key, its, keys or [(frozenset(), head.text)], person=any(one.tag_ in ("PRP", "NNP") or _is_somebody(one.lemma_.lower()) for one in mine), apart=apart))
            self.part[found[-1]] = _part(verb)
            self.events[found[-1]].parts |= {_part(verb)} - {""}
        return found

    def _lemmas(self, noun: Any, apart: Collection[int]) -> frozenset[str]:
        if noun.tag_ == "PRP" and noun.lower_ not in ("i", "me", "you"):
            known = [at for at, one in enumerate(self.events) if at not in apart and (noun.lower_ == "it") != one.person]
            if not known:
                raise _NotReadError(noun.text)
            return self.events[known[-1]].nouns
        if noun.lower_ in ("i", "me"):
            return frozenset({"i"})
        described = [one for one in noun.children if one.dep_ in ("compound", "amod", "nummod", "poss") and one.pos_ in ("ADJ", "NOUN", "PROPN", "NUM") and one.lemma_.lower() not in ("first", "last")]
        return frozenset({noun.lemma_.lower(), *(one.lemma_.lower() for one in described)})

    def _known(self, nouns: frozenset[str], verb: str | None, said: list[tuple[frozenset[str], str]], *, person: bool, apart: Collection[int]) -> int:
        verb = None if verb is None or nouns and _only_that_it_was(verb) or any(_happens(one) for one in nouns) else verb
        fits = [at for at, one in enumerate(self.events) if (nouns and one.nouns and (nouns <= one.nouns or one.nouns <= nouns) or not nouns and not one.nouns)
                and (verb is None or one.verb is None or _same_act(verb, one.verb))]
        exact = [at for at in fits if self.events[at].nouns == nouns]
        fits = exact or fits
        if len(fits) > 1:
            raise _NotReadError("one of several")
        if fits:
            one = self.events[fits[0]]
            if fits[0] in apart:
                raise _NotReadError("itself")
            one.verb = one.verb or verb
            one.nouns |= nouns
            one.said += said
            return fits[0]
        self.events.append(_Event(nouns, verb, list(said), person))
        return len(self.events) - 1

    def put(self, earlier: Iterable[int], later: Iterable[int]) -> None:
        for one, other in itertools.product(list(earlier), list(later)):
            if one == other:
                raise _NotReadError("before itself")
            self.before.add((one, other))
            # What was before the end of a thing need not have been before the thing.
            self.events[one].loose |= self.part.get(one) == "begin"
            self.events[other].loose |= self.part.get(other) == "end"

    def settled(self) -> set[tuple[int, int]]:
        """Every pair whose order is told, or follows."""
        if any(one.loose and len(one.parts) > 1 for one in self.events):
            raise _NotReadError("the beginning of one thing and its end")
        before = set(self.before)
        for one, other in itertools.permutations(range(len(self.events)), 2):
            mine, theirs = self.events[one].dated, self.events[other].dated
            if mine is None or theirs is None or (mine[0] is None) != (theirs[0] is None):
                continue
            if (mine[0] or 0) != (theirs[0] or 0):
                before |= {(one, other)} if (mine[0] or 0) < (theirs[0] or 0) else set()
            elif mine[1] is not None and theirs[1] is not None and mine[1] < theirs[1]:
                before.add((one, other))
        for middle in range(len(self.events)):
            before |= {(one, other) for one in range(len(self.events)) for other in range(len(self.events)) if (one, middle) in before and (middle, other) in before}
        if any(one == other for one, other in before):
            raise _NotReadError("a circle")
        return before


@functools.lru_cache(maxsize=2048)
def _is_somebody(noun: str) -> bool:
    from core.language.what_a_word_names import first_sense_is_a

    return bool(first_sense_is_a(noun, "person"))


def _joined(noun: Any) -> list[Any]:
    return [each for one in noun.children if one.dep_ == "conj" and one.pos_ in ("NOUN", "PROPN", "PRON") for each in (one, *_joined(one))]


def _phrase(noun: Any) -> str:
    if noun.lower_ in ("i", "me"):
        return "You"
    words = [one for one in noun.subtree if one.i <= noun.i and (one == noun or one.head == noun and one.dep_ in ("compound", "amod", "nummod", "poss") or one.head.dep_ == "poss" and one.head.head == noun)]
    text = "".join(one.text_with_ws for one in words).strip()
    if words and words[0].lower_ in ("my", "our"):
        return f"Your {text.split(' ', 1)[1]}"
    return text if noun.pos_ == "PROPN" and not any(one.dep_ == "det" for one in noun.children) or words[0].tag_ == "PRP$" else f"The {text}"


def _spoken_of(head: Any, without: Collection[int]) -> tuple[list[Any], str | None]:
    """The nouns that tell which happening a clause speaks of, and its verb. A noun stands for itself."""
    if head.pos_ not in ("VERB", "AUX"):
        return [head] if head.i not in without else [], None
    nouns: list[Any] = []
    waiting = [head]
    while waiting:
        one = waiting.pop(0)
        for child in one.children:
            if child.i in without or child.dep_ in ("punct", "cc", "advcl", "relcl", "aux", "auxpass", "mark", "neg") or child.dep_ == "conj" and one == head:
                continue
            if child.pos_ in ("NOUN", "PROPN", "PRON") and child.dep_ in _LONE and child.tag_ not in ("EX", "WP", "WDT"):
                if child.pos_ == "NOUN" and _is_a_time(child.lemma_.lower(), spent=child.dep_ in ("dobj", "nsubj", "nsubjpass", "attr")) or _a_date(child) is not None:
                    continue
                nouns.append(child)
                waiting += [each for each in child.children if each.dep_ == "prep"]
            elif child.dep_ in ("prep", "agent", "xcomp", "prt", "acomp", "advmod") or child.dep_ in ("ccomp",) and not nouns:
                waiting.append(child)
    if not any(one.dep_ in ("nsubj", "nsubjpass") for one in head.children) and head.dep_ == "conj" and head.head.pos_ == "VERB":
        nouns = [one for one in head.head.children if one.dep_ in ("nsubj", "nsubjpass") and one.i not in without] + nouns
    # "We visited the castle": who did it tells nothing where it is everybody.
    apart = [one for one in nouns if one.lower_ not in ("we", "they", "everyone", "everybody", "us", "them")]
    return apart, head.lemma_.lower()


def _a_date(word: Any) -> tuple[int | None, int | None] | None:
    """The year and the month a word names, whichever it is."""
    if re.fullmatch(r"1\d{3}|20\d\d", word.text):
        return int(word.text), None
    return (None, _MONTHS[word.lower_]) if word.lower_ in _MONTHS and (word.pos_ == "PROPN" or word.text.istitle()) and word.dep_ in ("pobj", "npadvmod", "compound", "nmod") else None


def _clause_of(word: Any) -> Any:
    """What a word that says when hangs on: the verb of its clause, or the noun it describes."""
    while word.head != word:
        above = word.head
        if above.pos_ in ("VERB", "AUX"):
            return above
        if above.pos_ in ("NOUN", "PROPN") and not _is_a_time(above.lemma_.lower()) and word.dep_ == "prep":
            return above
        word = above
    return word


@dataclass(frozen=True, slots=True)
class _Against:
    """One thing held against another in time: the word that does it, whether what it hangs on is the earlier, and what it is held against."""

    word: Any
    earlier: bool
    other: Any
    whole: Any


def _held_against(words: Sequence[Any]) -> Iterator[_Against]:
    from core.language.what_a_word_names import degree_of

    for one in words:
        low = one.lower_
        if low in _BEFORE | _AFTER and one.dep_ in ("prep", "mark", "advmod", "pcomp", "conj"):
            other = one.head if one.dep_ == "mark" or one.dep_ == "advmod" and one.head.dep_ == "advcl" else next((each for each in one.children if each.dep_ in ("pobj", "pcomp")), None)
            if other is not None:
                yield _Against(one, low in _BEFORE, other, other if one.head == other else one)
        elif low == "time" and one.head.lower_ == "by" and (clause := next((each for each in one.children if each.dep_ in ("relcl", "acl")), None)) is not None:
            yield _Against(one.head, True, clause, one.head)
        elif low == "time" and one.dep_ == "compound" and one.head.dep_ == "pobj" and one.head.head.lower_ == "by":
            # "By the time lunch was served", where the parser took "time lunch" for one noun.
            yield _Against(one.head.head, True, one.head, one.head.head)
        elif low in ("prior", "ahead") and (link := next((each for each in one.children if each.lower_ in ("to", "of")), None)) is not None:
            other = next((each for each in link.children if each.dep_ == "pobj"), None)
            if other is not None:
                yield _Against(one, True, other, one)
        elif any(each.lower_ == "than" for each in (*one.children, *one.head.children)) and (bases := degree_of(low)) and bases & {"early", "late", "soon"}:
            link = next((each for each in (*one.children, *one.head.children) if each.lower_ == "than" and each.i > one.i), None)
            other = next((each for each in link.children if each.dep_ == "pobj"), None) if link is not None else next((each for each in one.children if each.dep_ == "advcl"), None)
            if other is not None:
                yield _Against(one, "late" not in bases, other, one)


def _within(word: Any) -> set[int]:
    return {one.i for one in word.subtree}


def _take(words: Sequence[Any], told: _Told) -> None:
    """Take what a sentence says of the order of events."""
    if any(one.dep_ == "neg" or one.tag_ == "MD" and one.lower_ != "will" or one.lower_ in ("or", "not", "never", "if", "unless", "maybe", "perhaps", "probably") for one in words):
        raise _NotReadError("not told as so")
    against = list(_held_against(words))
    when = set().union(*(_within(one.whole) for one in against)) if against else set()
    if any((one.lower_ in _BEFORE | _AFTER | {"prior", "ahead"} or one.lower_ == "time" and one.head.lower_ == "by") and one.i not in when for one in words):
        raise _NotReadError("a word for when that was not read")
    if any(any(char.isdigit() for char in one.text) and _a_date(one) is None for one in words):
        raise _NotReadError("a number")
    if any(one.lower_ in ORDINALS[1:] and one.i not in when and one.dep_ != "amod" for one in words):
        raise _NotReadError("a place in an order")  # "Bo arrived second" leaves room for somebody nobody told of
    read = False
    for one in against:
        clause = _clause_of(one.other if one.whole == one.other else one.word)
        if clause.i in _within(one.whole):
            raise _NotReadError(clause.text)
        inner = set().union(*(_within(each.whole) for each in against if each.word != one.word and each.whole.i in _within(one.whole))) if len(against) > 1 else set()
        mine = told.of(clause, when - _within(clause) | when)
        if one.other.lower_ in ("both", "all", "them", "these", "those") and one.other.pos_ in ("PRON", "DET"):
            theirs = [at for at in range(len(told.events)) if at not in mine]
        else:
            theirs = told.of(one.other, inner | {one.word.i}, like=told.events[mine[0]], apart=mine)
        told.put(*((mine, theirs) if one.earlier else (theirs, mine)))
        read = True
    for one in words:
        if one.pos_ == "VERB" and one.lemma_.lower() in ("follow", "precede") and one.i not in when:
            read = _one_follows(one, told, when) or read
    read = _dates(words, told, when) or read
    _in_turn(words, told, when, read=read)


def _one_follows(verb: Any, told: _Told, when: set[int]) -> bool:
    """"Lunch followed the race", "the parade was followed by a concert"."""
    subject = next((one for one in verb.children if one.dep_ in ("nsubj", "nsubjpass")), None)
    by = next((one for one in verb.children if one.dep_ == "agent" or one.lower_ == "by"), None)
    other = next((one for one in (by.children if by is not None else verb.children) if one.dep_ in ("pobj", "dobj")), None)
    if subject is None and verb.dep_ == "conj":
        subject = next((one for one in verb.head.children if one.dep_ in ("nsubj", "nsubjpass")), None)
    if subject is None or other is None:
        raise _NotReadError(verb.text)
    one, two = told.of(subject, when), told.of(other, when)
    told.put(*((two, one) if (verb.lemma_.lower() == "follow") == (by is None) else (one, two)))
    return True


def _dates(words: Sequence[Any], told: _Told, when: set[int]) -> bool:
    """"The race took place in June 1990 and the lunch in 1992"."""
    found: dict[int, list[Any]] = {}
    for one in words:
        if one.i in when or _a_date(one) is None:
            continue
        link = one
        while link.dep_ not in ("prep", "npadvmod", "ROOT") and link.head != link:
            link = link.head
        above = link.head
        found.setdefault(above.i, []).append(one)
    for at, dates in found.items():
        head = next(one for one in words if one.i == at)
        named = [_a_date(one) for one in dates]
        years, months = {one[0] for one in named if one and one[0]}, {one[1] for one in named if one and one[1]}
        if len(years) > 1 or len(months) > 1:
            raise _NotReadError(head.text)
        for event in told.of(head, set().union(when, *(_within(one) for one in words if one.i in found and one != head and one.i in _within(head)))):
            told.events[event].dated = (next(iter(years), None), next(iter(months), None))
    return bool(found)


def _in_turn(words: Sequence[Any], told: _Told, when: set[int], *, read: bool) -> None:
    """"First a race, then lunch, and finally a speech": what is told as one thing after another."""
    low = {one.lower_ for one in words if one.i not in when and one.dep_ in ("advmod", "amod", "npadvmod", "ROOT", "dep", "nsubj", "conj", "appos") or one.is_sent_start}
    marked = [one for one in words if one.lower_ in _THEN and one.i not in when and one.dep_ in ("advmod", "amod", "npadvmod", "prep", "dep")]
    begins = bool(low & _BEGINS)
    if not marked and not begins:
        if not read:
            # What is only told of is known, and its place is not.
            root = next((one for one in words if one.head == one), None)
            if root is not None:
                told.last = told.of(root, when)[-1]
        return
    units: list[Any] = []
    for one in words:
        hung = any(each in marked for each in one.children)
        if one.i in when or one.dep_ in ("aux", "auxpass"):
            continue
        if one.pos_ in ("VERB", "AUX") and one.dep_ in ("ROOT", "conj", "ccomp", "parataxis") or one.pos_ in ("NOUN", "PROPN") and (hung or one.dep_ in ("conj", "ROOT", "appos") and units and units[-1].pos_ != "VERB" and not _is_a_time(one.lemma_.lower())):
            units.append(one)
    last = told.last
    for at, one in enumerate(units):
        inside = set().union(when, *(_within(other) for other in units if other != one and other.i in _within(one)), {each.i for each in marked})
        mine = told.of(one, inside)[-1]
        said = any(each in marked for each in one.children) or any(each in marked and each.i < one.i and (at == 0 or each.i > units[at - 1].i) for each in words)
        if at == 0 and not said:
            last = mine
            continue
        if last is None or not (said or begins):
            raise _NotReadError(one.text)
        if last != mine:
            told.put([last], [mine])
        last = mine
    told.last = last
