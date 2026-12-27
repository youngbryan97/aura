"""A collection somebody describes, what they then tell was done with it, and how many things of a description are in it at the end.

"I had a small red Greek vase with a smell of mint, ... My aunt threw away any Greek item. ... How many items are red or large?" The things
are described first, and from them the text's own properties and values are known. Each sentence after that is read for what it does to
those it speaks of: takes them away, brings a copy with something changed, changes them, or tells how many there then are. What is not told
stays open and every way it can have been is followed (core/reasoning/a_collection_changed.py). A sentence that is not read to its last
word leaves the whole of it open.
"""
from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from core.reasoning.a_collection_changed import SOME, Collections

__all__ = ["WhatBecame", "what_became_of_them"]

Test = Callable[[Mapping[str, str]], bool]
#: The name a thing itself goes by among its properties.
_WHAT = "\0what"
_UNPLACED = "\0unplaced"
#: Words that say nothing here beside a description that was read.
_SMALL = frozenset("a an the any all each every one item items in of my new current old collection with and or but it its them their same properties exact other another copy that this then who which i me for to from "
                   "properties property has have had is are was were".split())


class _NotReadError(Exception):
    """Words of a sentence that nothing here followed."""


@dataclass(frozen=True, slots=True)
class WhatBecame:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@dataclass(slots=True)
class _Known:
    """The properties the text speaks of and the values it gives each."""

    values: dict[str, list[str]] = field(default_factory=dict)

    def add(self, name: str, value: str) -> None:
        kept = self.values.setdefault(name, [])
        if value not in kept:
            kept.append(value)

    def of(self, value: str) -> str | None:
        found = [name for name, values in self.values.items() if value in values and name != _WHAT]
        return found[0] if len(found) == 1 else None

    @property
    def names(self) -> str:
        return "|".join(re.escape(name) for name in sorted((one for one in self.values if one != _WHAT), key=len, reverse=True))

    def any_of(self, name: str = "") -> str:
        """A pattern for every value of a property, or of all of them."""
        every = {value for one, values in self.values.items() for value in values if one != _WHAT and name in ("", one)}
        return "|".join(re.escape(value) for value in sorted(every, key=len, reverse=True)) or r"(?!)"


# ── the things as they are described ──────────────────────────────────────


@functools.lru_cache(maxsize=1024)
def _sort(word: str) -> str | None:
    from core.language.kinds_of_describing import THOUGHT_OF_IT, sort_of_describing

    found = sort_of_describing(word if "-" not in word else word.rsplit("-", 1)[1])
    return None if found == THOUGHT_OF_IT else found


def _described(said: str) -> dict[str, str] | None:
    """The thing "a small Greek vase made of glass with a smell of mint" describes, by the name of each property."""
    known: dict[str, str] = {}
    head = re.match(r"(?:and\s+)?(?:an?|one|the)\s+(.*)$", said.strip())
    if head is None:
        return None
    rest = head[1]
    for pattern, named in ((r"\s+with\s+an?\s+([a-z]+)\s+of\s+(.+)$", True), (r"\s+made\s+(?:out\s+)?of\s+(.+)$", False)):
        if (found := re.search(pattern, rest)) is not None:
            known[found[1] if named else "material"] = found[2 if named else 1].strip().lower()
            rest = rest[:found.start()]
    words = rest.split()
    while len(words) > 1:
        sort = _sort(words[0].lower())
        if sort is None and len(words) > 2 and _sort(words[1].lower()) is not None and _UNPLACED not in known:
            sort = _UNPLACED  # it stands before a describing word, so it is one
        if sort is None or sort in known:
            break
        known[sort] = words.pop(0).lower()
    if not known or not words or not all(re.fullmatch(r"[a-z][a-z'-]*", word) for word in words):
        return None
    return {**known, _WHAT: " ".join(words)}


def _the_first_ones(sentence: str) -> list[dict[str, str]] | None:
    found = re.search(r"\b(?:had|have|own|owned|has|was|were|is|are)\b:?\s+(?=an?\s|one\s)", sentence)
    if found is None:
        return None
    things = [_described(one) for one in re.split(r",\s+(?:and\s+)?(?=(?:an?|one)\s)|\s+and\s+(?=(?:an?|one)\s)", sentence[found.end():].strip(" ."))]
    if len(things) < 2 or None in things:
        return None
    kept = [one for one in things if one is not None]
    usual = {name for name, many in Counter(name for one in kept for name in one).items() if many * 2 > len(kept)}
    for one in kept:
        # "A medium Thai lamp" among large and small ones: the word nobody could place says what all the others say and this one does not.
        if (word := one.pop(_UNPLACED, None)) is not None:
            if len(missing := usual - {*one}) != 1:
                return None
            one[missing.pop()] = word
    return kept


def _in_their_order(sentence: str, things: list[dict[str, str]], known: _Known) -> bool:
    """ "The color of the items was, in this order: the first 2 were blue, the next 3 were red": one more property of each."""
    head = re.match(r"(?:the\s+)?([a-z]+)\s+of\s+the\s+items\b[^:]*:\s*(.*)$", sentence, re.IGNORECASE)
    if head is None:
        return False
    name, at = head[1].lower(), 0
    for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", head[2].strip(" .")):
        run = re.fullmatch(r"the\s+(first|next|last)\s+(\d+)\s+(?:was|were|is|are)\s+([a-z -]+)", part.strip(), re.IGNORECASE)
        if run is None or (run[1].lower() == "first") != (at == 0) or at + int(run[2]) > len(things):
            raise _NotReadError(part)
        for thing in things[at:at + int(run[2])]:
            thing[name] = run[3].lower()
        known.add(name, run[3].lower())
        at += int(run[2])
    if at != len(things):
        raise _NotReadError(sentence)
    return True


# ── a description of some of them ──────────────────────────────────────────


def _is(name: str, values: Sequence[str]) -> Test:
    return lambda thing: thing.get(name) in values


def _apart(said: str) -> list[str]:
    return [one.strip() for one in re.split(r",\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+", said) if one.strip()]


@dataclass(slots=True)
class _Read:
    """What a description says: values of properties, one of which each thing has to have, and what is left of its words."""

    said: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    tests: list[Test] = field(default_factory=list)
    left: str = ""


def _properties(said: str, known: _Known) -> _Read:
    """Take every property a piece of text gives a value: "a smell of mint or tar", "color red", "a red color", "made of tin", "Greek item"."""
    read = _Read()
    text = f" {said.strip()} "

    def take(name: str, values: Sequence[str]) -> str:
        read.said.append((name, tuple(value.lower() for value in values)))
        return " "

    names = known.names
    own = r"(?:her|his|their|my|its)\s+favou?rite"
    text = re.sub(rf"\smade\s+(?:out\s+)?of\s+{own}\s+({names})(?=[\s,.])", lambda one: take(one[1].lower(), (SOME,)), text, flags=re.IGNORECASE)
    text = re.sub(rf"\s(?:with\s+)?(?:{own}|(?:one|a|an)\s+(?:specific|certain|particular))\s+({names})(?=[\s,.])", lambda one: take(one[1].lower(), (SOME,)), text, flags=re.IGNORECASE)
    text = re.sub(rf"\smade\s+(?:out\s+)?of\s+((?:{known.any_of('material')})(?:(?:,\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+)(?:{known.any_of('material')}))*)(?=[\s,.])",
                  lambda one: take("material", _apart(one[1])), text, flags=re.IGNORECASE)
    for name in known.values:
        if name == _WHAT:
            continue
        # "A smell of mint, tar or rain in my collection": whatever is listed there is a value of it.
        text = re.sub(rf"\s(?:with\s+)?(?:an?\s+|the\s+)?{re.escape(name)}\s+of\s+([a-z][a-z ,-]*?)(?=\s+in\s|\s*$|\s*[.(]|\s+but\b)", lambda one, name=name: take(name, _apart(one[1])), text, flags=re.IGNORECASE)
        text = re.sub(rf"\swith\s+{re.escape(name)}\s+([a-z][a-z-]*)(?=\s*$|\s*[,.])", lambda one, name=name: take(name, (one[1],)), text, flags=re.IGNORECASE)
        one_of = known.any_of(name)
        several = rf"((?:{one_of})(?:(?:,\s*(?:or\s+)?|\s+or\s+)(?:{one_of}))*)"
        text = re.sub(rf"\s(?:of\s+|with\s+)?(?:an?\s+|the\s+)?{re.escape(name)}\s+(?:of\s+|is\s+)?{several}(?=[\s,.])", lambda one, name=name: take(name, _apart(one[1])), text, flags=re.IGNORECASE)
        # "A maroon color" gives a value by naming what it is one of, whether or not it was met before.
        text = re.sub(rf"\s(?:with\s+)?(?:an?\s+)?((?!an?\s|with\s|the\s|and\s|but\s|same\s|any\s)[A-Za-z][a-z-]*(?:\s(?!{names}|and\b|with\b)[a-z]+){{0,2}})\s+{re.escape(name)}(?=[\s,.])",
                      lambda one, name=name: take(name, (one[1],)), text, flags=re.IGNORECASE)
    text = re.sub(rf"\s({known.any_of()})(?=\s+items?\b)", lambda one: take(known.of(one[1].lower()) or _missing(one[1]), (one[1],)), text, flags=re.IGNORECASE)
    read.left = text
    return read


def _missing(word: str) -> str:
    raise _NotReadError(word)


def _by_letters(said: str, known: _Known) -> tuple[list[Test], str]:
    """ "Whose color starts with "b"", "whose name has 6 characters": tests of how a value is written."""
    tests: list[Test] = []

    def take(one: re.Match[str]) -> str:
        name = _WHAT if one[1].lower() == "name" else one[1].lower()
        if one["begins"]:
            begins = one["begins"].lower()
            tests.append(lambda thing: thing.get(name, "").startswith(begins))
        elif one["ends"]:
            ends = one["ends"].lower()
            tests.append(lambda thing: thing.get(name, "").endswith(ends))
        else:
            tests.append(lambda thing, name=name, long=int(one["long"]): len(thing.get(name, "")) == long)
        return " "

    left = re.sub(rf"\bwhose\s+(name|{known.names})\s+(?:start(?:ed|s)?\s+with\s+\"(?P<begins>[a-z]+)\"|end(?:ed|s)?\s+(?:with|in)\s+\"(?P<ends>[a-z]+)\"|ha[ds]\s+(?P<long>\d+)\s+(?:characters|letters))",
                  take, said, flags=re.IGNORECASE)
    return tests, left


def _which(said: str, known: _Known) -> Test:
    """The test a description of some of the things puts them to, where every word of it was read."""
    tests, said = _by_letters(said, known)
    read = _properties(said, known)
    for name, values in read.said:
        if SOME in values:
            raise _NotReadError(said)
        tests.append(_is(name, values))
    _nothing_left(read.left)
    if not tests:
        raise _NotReadError(said)
    either = bool(re.search(r"\bor\b", read.left))
    return (lambda thing: any(test(thing) for test in tests)) if either else (lambda thing: all(test(thing) for test in tests))


def _nothing_left(said: str) -> None:
    left = [word for word in re.findall(r"[A-Za-z0-9\"']+", said) if word.lower() not in _SMALL]
    if left:
        raise _NotReadError(" ".join(left))


# ── what is done with them ────────────────────────────────────────────────


@functools.lru_cache(maxsize=512)
def _does(verb: str) -> str:
    """What a verb does with a thing: "away", "here", "changed", "instead", "lost" or ""."""
    from core.language.what_a_word_names import an_act_of

    if an_act_of(verb, most=0, usually=True, change=0):
        return "changed"
    if verb in ("throw away", "throw out", "throw", "take", "take away", "discard", "remove", "sell", "steal", "destroy", "donate") or an_act_of(verb, most=1, discard=0, remove=0):
        return "away"
    if an_act_of(verb, most=0, lose=0, misplace=0):
        return "lost"
    if an_act_of(verb, most=1, replace=0):
        return "instead"
    if an_act_of(verb, most=1, give=0, add=0, bring=0, buy=0, gift=0):
        return "here"
    return "changed" if an_act_of(verb, most=1, change=0, turn=1, paint=0) else ""


_CLAUSE = re.compile(r"^(?:(?:my|her|his|the|our)\s+[a-z]+|i|we|he|she|they)?\s*(?:then\s+)?(?P<verb>[a-z]+)\s+(?P<rest>.*)$", re.IGNORECASE)


def _root(verb: str) -> str:
    from core.language.english_grammar import parse

    read = parse(f"They {verb} it.")
    return next((one.lemma_.lower() for one in read or () if one.text == verb), verb)


def _done(sentence: str, now: Collections, known: _Known) -> None:  # noqa: PLR0911, PLR0912
    """Do what a sentence tells was done."""
    said = re.sub(r"\([^()]*\)", " ", sentence) if not re.search(r"\([a-z]+,\s*[a-z]+(?:,\s*[a-z]+)*\)", sentence) else sentence
    different = _other_than(sentence, known)
    said = re.sub(r"^\s*(?:then|after this|afterwards|next|finally|later)\b[\s,]*", "", said.strip(" ."), flags=re.IGNORECASE)
    if told := re.match(r"(?:my\s+)?(?:new\s+|current\s+)?collection\s+(?:only\s+)?(?:had|has|contained)\s*:?\s*(.*)$", said, re.IGNORECASE):
        _so_many(told[1], now, known)
        return
    if pairs := re.search(r"\(([a-z]+(?:,\s*[a-z]+)+)\)\s+(?:pair|combination|triple)", said, re.IGNORECASE):
        names = [one.strip().lower() for one in pairs[1].split(",")]
        if not all(name in known.values for name in names) or not re.search(r"\bdifferent from\b.*\ball\b.*\b(?:initial|first|original)\b", said) or not re.search(r"\badded another (?:copy|one)\b", said):
            raise _NotReadError(said)
        now.double_the_new(names)
        return
    if number := re.match(r"if\s+i\s+had\s+an?\s+(even|odd)\s+number\s+of\s+(?:an?\s+|any\s+)?(?:item\s+)?(type|kind|[a-z]+)\b[^,]*,\s*(.*)$", said, re.IGNORECASE):
        name = _WHAT if number[2].lower() in ("type", "kind") else number[2].lower()
        clause = _CLAUSE.match(number[3])
        if name not in known.values or clause is None or _does(_root(clause["verb"])) != "away":
            raise _NotReadError(said)
        now.take_away_by_number(name, (lambda many: many % 2 == 0) if number[1].lower() == "even" else (lambda many: many % 2 == 1))
        return
    for_each = re.match(r"for\s+(?:any|each|every|all)\s+(items?\b.*?|[A-Za-z -]+?\s+items?\b.*?)\s+in\s+my\s+(?:new\s+|current\s+)?collection\s*,\s*(.*)$", said, re.IGNORECASE)
    those = _which(f"item {for_each[1]}", known) if for_each else None
    clause = _CLAUSE.match(for_each[2] if for_each else said)
    if clause is None:
        raise _NotReadError(said)
    act, rest = _does(_root(clause["verb"])), clause["rest"]
    if act == "lost":
        some = re.match(r"(one|a|an|two|three|\d+)\s+(?:of\s+)?(?:the\s+)?(.*)$", rest, re.IGNORECASE)
        if some is None or for_each:
            raise _NotReadError(rest)
        many = {"one": 1, "a": 1, "an": 1, "two": 2, "three": 3}.get(some[1].lower()) or int(some[1])
        now.lose(_which(some[2], known), many)
    elif act == "changed" and those is not None:
        change = {}
        for part in re.split(r"\s+and\s+(?:changed\s+)?", rest):
            into = re.fullmatch(rf"(?:their|its|the)\s+({known.names})\s+to\s+(.*)", part.strip(), re.IGNORECASE)
            if into is None:
                raise _NotReadError(part)
            change[into[1].lower()] = SOME if re.fullmatch(rf"(?:her|his|their|my)\s+favou?rite\s+{re.escape(into[1])}", into[2], re.IGNORECASE) else _value(into[2], into[1].lower(), known)
        now.put_in_place(those, [change], kept=False)
    elif act == "instead":
        both = re.fullmatch(r"(.*?)\s+with\s+((?:an?|one|two)\s+(?:exact\s+)?(?:copy|copies|item)\b.*)", rest, re.IGNORECASE)
        if both is None:
            raise _NotReadError(rest)
        now.put_in_place(_which(both[1], known), _copies(both[2], known), kept=False, not_among=different)
    elif act == "here" and those is not None:
        now.put_in_place(those, _copies(rest, known), kept=True, not_among=different)
    elif act == "away":
        _taken(rest, those, now, known, different)
    else:
        raise _NotReadError(said)


def _taken(rest: str, those: Test | None, now: Collections, known: _Known, different: Mapping[str, Sequence[str]]) -> None:
    """Things that go, with what comes for them where something does: "took any large item and threw it away", "threw away any Greek item,
    but gave me two of the same item, one Cuban and one Thai"."""
    rest = re.sub(r"^(?:away|out)\s+", "", rest.strip())
    rest = re.sub(r"\s+and\s+(?:then\s+)?(?:threw|threw away|sold|discarded|destroyed|donated)\s+(?:it|them)\b(?:\s+(?:away|out))?\s*$", "", rest)
    rest = re.sub(r"\s+(?:away|out)$", "", rest)
    back = re.fullmatch(r"(.*?),?\s+but\s+(?:then\s+)?(?P<verb>[a-z]+)\s+(?:me\s+)?(.*)", rest, re.IGNORECASE)
    if back is not None and _does(_root(back["verb"])) != "here":
        raise _NotReadError(rest)
    taken = back[1] if back else rest
    if those is None:
        some = _properties(taken, known)
        if [values for _, values in some.said] == [(SOME,)] and back is None:
            _nothing_left(some.left)
            now.take_away_all_of_some(some.said[0][0])
            return
        those = _which(taken, known)
    else:
        _nothing_left(taken)
    now.put_in_place(those, _copies(back[3], known) if back else (), kept=False, not_among=different)


def _value(said: str, name: str, known: _Known) -> str:
    value = re.sub(r"^(?:an?|the)\s+", "", said.strip(" .")).lower()
    if not re.fullmatch(r"[a-z][a-z -]*", value):
        raise _NotReadError(said)
    known.add(name, value)
    return value


def _copies(said: str, known: _Known) -> list[dict[str, str]]:
    """What comes: "another one of the same item, but with a red color and made of tin", "two of the same item, one Greek and one Thai", "an
    exact copy but with one specific size and another exact copy but with color red"."""
    said = re.sub(r"^me\s+", "", said.strip(" ."))
    if two := re.fullmatch(r"(two|three|\d+)\s+(?:of|copies of)\s+(?:the\s+|that\s+)?(?:same\s+)?(?:items?|it|ones?)\s*,\s*(.*)", said, re.IGNORECASE):
        each = re.split(r",?\s+and\s+(?=one\b)|,\s*(?=one\b)", two[2])
        found = [_change(re.sub(r"^one\b", "", one) + " item", known) for one in each]
        if len(found) != ({"two": 2, "three": 3}.get(two[1].lower()) or int(two[1])):
            raise _NotReadError(said)
        return found
    return [_change(one, known) for one in re.split(r",?\s+and\s+(?=(?:an?|another|one)\s+(?:exact\s+)?(?:copy|one|item)\b)", said)]


def _change(said: str, known: _Known) -> dict[str, str]:
    read = _properties(said, known)
    _nothing_left(read.left)
    if any(len(values) != 1 for _, values in read.said) or len({name for name, _ in read.said}) != len(read.said):
        raise _NotReadError(said)
    for name, (value,) in read.said:
        if value != SOME:
            known.add(name, value)
    return {name: value for name, (value,) in read.said}


def _other_than(sentence: str, known: _Known) -> dict[str, list[str]]:
    """What a value that is not told is said not to be: "(different from the three smells above)", "(different from large)"."""
    out: dict[str, list[str]] = {}
    for one in re.findall(r"\((?:which is )?(?:different|other) (?:from|than) ([^()]*)\)", sentence):
        for value in re.findall(rf"\b({known.any_of()})\b", one, re.IGNORECASE):
            if name := known.of(value.lower()):
                out.setdefault(name, []).append(value.lower())
        if above := re.search(rf"\b({known.names})s?\s+(?:above|mentioned|before)", one):
            out.setdefault(above[1], []).extend(value.lower() for value in re.findall(rf"\b({known.any_of(above[1])})\b", sentence, re.IGNORECASE))
    return out


def _so_many(said: str, now: Collections, known: _Known) -> None:
    told: dict[str, int] = {}
    names = set()
    for part in re.split(r",\s*(?:and\s+)?", said.strip(" .")):
        many = re.match(r"(\d+)\s+(.*)$", part.strip())
        if many is None:
            raise _NotReadError(part)
        read = _properties(re.sub(r"\bitem\b", "items", many[2]), known)
        if not read.said and (bare := re.fullmatch(r"([a-z][a-z-]*)\s+items?", many[2].strip(), re.IGNORECASE)):
            value = bare[1].lower()  # a value that was not met before is one of what all the others are values of
        else:
            _nothing_left(read.left)
            if len(read.said) != 1 or len(read.said[0][1]) != 1:
                raise _NotReadError(part)
            value = read.said[0][1][0]
            names.add(read.said[0][0])
        if value in told:
            raise _NotReadError(part)
        told[value] = int(many[1])
    if len(names) != 1:
        raise _NotReadError(said)
    name = names.pop()
    now.there_are(name, told)
    for value in told:
        known.add(name, value)


# ── what is asked ───────────────────────────────────────────────────────


def _asked_for(question: str, known: _Known) -> Test:
    """ "How many items have the following: either color is red, or size is not small?" """
    found = re.search(r"\bhow\s+many\s+(.*?)\s*\?", question, re.IGNORECASE | re.DOTALL)
    if found is None:
        raise _NotReadError(question)
    said = found[1]
    if ":" not in said:
        said = re.sub(r"\b(?:are|there|do|i|have|left|now)\b", " ", said)
        if re.fullmatch(r"\s*(?:items?|things?)\s+(?:in\s+)?(?:my\s+)?(?:(?:new|current)\s+)?(?:collection)?\s*", said, re.IGNORECASE):
            return lambda thing: True
        return _which(said, known)
    tests: list[Test] = []
    said = said.partition(":")[2].strip()
    either = bool(re.match(r"either\b", said)) or bool(re.search(r"\bor\b", said))
    for part in re.split(r",\s*(?:or\s+|and\s+)?|\s+(?:or|and)\s+(?=[a-z]+\s+is\b)", re.sub(r"^(?:either|both)\s+", "", said)):
        one = re.fullmatch(rf"(?:the\s+)?({known.names})\s+is\s+(not\s+)?([A-Za-z][A-Za-z -]*)", part.strip(), re.IGNORECASE)
        if one is None:
            raise _NotReadError(part)
        has = _is(one[1].lower(), (one[3].strip().lower(),))
        tests.append((lambda thing, has=has: not has(thing)) if one[2] else has)
    return (lambda thing: any(test(thing) for test in tests)) if either else (lambda thing: all(test(thing) for test in tests))


def what_became_of_them(text: str) -> WhatBecame | None:
    """How many things of a description are in a collection after all that a text tells was done with it."""
    from core.runtime.structured_input import literal_sentence_segments

    if not re.search(r"\bcollection\b", text, re.IGNORECASE) or not re.search(r"\bhow\s+many\b", text, re.IGNORECASE):
        return None
    text_read = re.sub(r"\((?:e\.g\.|i\.e\.|for example|such as)[^()]*\)", " ", text)
    sentences = [" ".join(one.replace("(s)", "s").split()) for one in literal_sentence_segments(text_read)]
    known, things, now = _Known(), None, None
    try:
        for at, sentence in enumerate(sentences):
            if things is None:
                if (things := _the_first_ones(sentence)) is None and at > 1:
                    return None
                for thing in things or ():
                    for name, value in thing.items():
                        known.add(name, value)
                continue
            if now is None and _in_their_order(sentence, things, known):
                continue
            if now is None:
                now = Collections.begin(things, known.values)
            if "?" in sentence:
                return _answer(text, sentence, sentences[at + 1:], now, known)
            _done(sentence, now, known)
    except (_NotReadError, ValueError):
        return None
    return None


def _answer(text: str, question: str, after: Sequence[str], now: Collections, known: _Known) -> WhatBecame | None:
    counts = now.how_many(_asked_for(question, known))
    otherwise = [found[1] for one in after if (found := re.search(r"\bif\b.*\b(?:cannot|can't|can not|unable)\b.*\"([^\"]+)\"", one, re.IGNORECASE))]
    if len(counts) != 1 and len(otherwise) != 1:
        return None
    start = text.lower().rindex("how many")
    said = str(counts.pop()) if len(counts) == 1 else otherwise[0]
    how = "Every collection there can have been was followed through each change."
    return WhatBecame((((start, text.index("?", start) + 1), said),), how)
