"""Whether a noun can name a thing: something with a body, that can be held, seen or moved. Read from WordNet, the one
dictionary of English her readers share.

Her grammar says what a sentence makes a noun do. It cannot say what the noun is: a sentence can make "ability" the
subject of a moving verb as it makes "king". Her board reader took "ability" for a kind of piece in Russian draughts,
and "positioning" in Dameo (sealed set B, 11 December 2026). WordNet places each sense of each English noun under a few
roots, and one of them, physical entity, holds everything with a body: people, animals, objects, places. Abilities,
acts and relations sit under abstraction.

A reader asks this only where its grammar has already found a noun and cannot tell which of the two it is. The answer
counts the noun's senses, and those of them that a chain of "is a kind of" links lead up to physical entity. A noun
with no such sense names no thing. One WordNet does not have gets None, and the reader goes on as if it had not asked.

WordNet's own files are read as they were made to be read: the noun index, one line a word in sorted order, and the
noun data, one line a sense at the byte offset the index gives. Both are kept as bytes, and nothing else is built from
them: reading them held 42 MB in her process. nltk's own WordNet reader, with nltk itself, held 214 MB, so the files are
found where nltk's downloader puts them and read without it.

Verbs are read from WordNet's verb files the same way, for one question: whether a verb can give a thing a name.
Naming's own sense is the one "name" is most often met in ("assign a specified proper name to", which "call" shares),
and a verb names where a sense of it leads up to that one: "term", "dub", "title" and "call" do; "know", "label" and
"consider" do not. A reader of the names a page gives its things asks this of the verb that gives one
(core/language/what_a_text_calls_things.py).

Adjectives and adverbs are read from their own files for two questions: whether two are opposites, and which word a
comparative or superlative is a degree of. WordNet links a word in one sense to its opposite in another ("old" to
"young", "fast" to "slow", "heavy" to "light"), word to word, so an order read in one of them can be read in the other
turned round (core/cognition/strict_comparisons.py). The word a degree is of comes from WordNet's own morphology: its
lists of the forms its rules do not make ("better", "bigger"), then its rules for the rest ("higher", "nicer"). A
parser's lemmatizer is not asked, because two of hers give one word different lemmas ("highest" and "high").

And for another: whether a verb can say that something goes on. "Keep", "go on", "carry on" and "proceed" each share a
sense with "continue"; "stop", "quit", "close", "finish" and "start" share none (core/language/
what_she_is_asked_to_do.py, asks_to_go_on_with).
"""
from __future__ import annotations

import functools
import logging
import os
import re
import sys
import zipfile
from collections.abc import Collection, Iterator
from fractions import Fraction
from pathlib import Path

from core.runtime.lockdep import checked_lock

__all__ = ["can_be_in_a_sum", "can_be_reckoning", "can_name_a_thing", "comes_of_doing", "dates_beside", "degree_of", "gives_a_name", "is_a", "is_eaten_as_its", "is_thinking_so", "leaves_it_the_kind_it_was", "name_one_thing", "nearest_among",
           "noun_senses_of_kind", "one_of_them", "only_of_the_mind", "opposites", "polygons_by_sides", "said_to_be",
           "says_it_goes_on", "says_it_is_ended", "senses_with_a_body", "straight_above", "takes_it_in", "things_called", "whole_names_ending_in", "last_word_in_one", "words_that_share_a_sense"]

logger = logging.getLogger("Language.WhatAWordNames")

_LOADING = checked_lock("language.what_a_word_names.loading")

#: The pointers that say a sense is a kind of another, or an instance of it, in WordNet's data files.
_ONE_OF = b"@i"
_IS_A = (b"@", _ONE_OF)
#: The pointer that says a word in one sense is the opposite of a word in another.
_OPPOSITE = b"!"
_CAUSES = b">"
#: The pointer that says two words are made from one another: "painting" and "paint", "author" and "write".
_MADE_FROM = b"+"
#: WordNet's rules for an adjective's degrees, as its morphy applies them: an ending taken off, or put back as an "e".
_DEGREE_ENDINGS = (("er", ""), ("est", ""), ("er", "e"), ("est", "e"))


class _Nouns:
    """WordNet's index and data of one part of speech (nouns, unless ``pos`` says verbs), as bytes."""

    def __init__(self, index: bytes, data: bytes, pos: bytes = b"n") -> None:
        self.index = index
        self.data = data
        self.pos = pos
        # The index's own header lines begin with two spaces and come before every word.
        self.first = 0
        while self.index.startswith(b"  ", self.first):
            self.first = self.index.index(b"\n", self.first) + 1

    def _line_at(self, at: int) -> tuple[int, bytes]:
        # Inside the first word's line no newline lies between the first word and ``at``: the line starts at the first
        # word, not at the top of the file. Read from the top, the search met the header, whose empty word sorts below
        # every key, and stepped back into it for good: LIVE 12 December 2026 '"_king' (a quote mark read as the word
        # before "king") held her board reader for 25 minutes.
        newline = self.index.rfind(b"\n", self.first, at) if at > self.first else -1
        start = newline + 1 if newline >= 0 else self.first
        end = self.index.find(b"\n", start)
        return start, self.index[start:end if end >= 0 else len(self.index)]

    def senses(self, lemma: str) -> list[int]:
        """The byte offsets of ``lemma``'s senses in the data, most often met first; [] where the index has no such word."""
        key = lemma.encode()
        low, high = self.first, len(self.index)
        while low < high:
            middle = (low + high) // 2
            start, line = self._line_at(middle)
            word = line.split(b" ", 1)[0]
            if word == key:
                fields = line.split()
                count = int(fields[2])
                return [int(offset) for offset in fields[-count:]]
            if word < key:
                end = self.index.find(b"\n", start)
                low = end + 1 if end >= 0 else high
            else:
                high = start
        return []

    def words_at(self, offset: int) -> list[str]:
        """The words of the sense at ``offset``, in its own order, each without the mark an adjective's place is given."""
        end = self.data.find(b"\n", offset)
        fields = self.data[offset:end].split(b" | ", 1)[0].split()
        return [fields[4 + 2 * k].split(b"(", 1)[0].decode().lower() for k in range(int(fields[3], 16))]

    def that_say(self, words: str) -> Iterator[int]:
        """The senses that have ``words``, in small or large letters, in what WordNet says of them."""
        lines = set()
        for written in {words, words.title(), words.capitalize(), words.upper()}:
            at = self.data.find(written.encode())
            while at >= 0:
                start = self.data.rfind(b"\n", 0, at) + 1
                if start not in lines and b" | " in self.data[start:at]:
                    lines.add(start)
                    yield start
                at = self.data.find(written.encode(), at + 1)

    def opposites_at(self, offset: int, word: str) -> set[str]:
        """The words said to be the opposite of ``word`` in the sense at ``offset``."""
        end = self.data.find(b"\n", offset)
        fields = self.data[offset:end].split(b" | ", 1)[0].split()
        words = self.words_at(offset)
        at = 4 + 2 * len(words)
        found: set[str] = set()
        for k in range(int(fields[at])):
            symbol, target, link = fields[at + 1 + 4 * k], fields[at + 2 + 4 * k], fields[at + 4 + 4 * k]
            source, aim = int(link[:2], 16), int(link[2:], 16)
            if symbol != _OPPOSITE or not source or words[source - 1] != word:
                continue
            theirs = self.words_at(int(target))
            if 0 < aim <= len(theirs):
                found.add(theirs[aim - 1])
        return found

    def kinds_above(self, offset: int) -> list[int]:
        """The senses this sense is said to be a kind or an instance of."""
        return self._pointed_to(offset, _IS_A, self.pos)

    def acts_at(self, offset: int) -> list[int]:
        """The verbs' senses a word of this sense is made from, or that are made from it."""
        return self._pointed_to(offset, (_MADE_FROM,), b"v")

    def brought_about_by(self, offset: int) -> list[int]:
        """The verbs' senses this sense of a verb is said to cause."""
        return self._pointed_to(offset, (_CAUSES,), b"v")

    def points_at(self, offset: int, how: bytes, pos_wanted: bytes) -> list[int]:
        """The senses of the part of speech ``pos_wanted`` that the sense at ``offset`` is tied to by the pointer ``how``."""
        return self._pointed_to(offset, (how,), pos_wanted)

    def definition_at(self, offset: int) -> str:
        """What the sense at ``offset`` is said to mean, without the examples of its use."""
        return self.data[offset:self.data.find(b"\n", offset)].split(b" | ", 1)[1].decode().split('; "', 1)[0].strip()

    def _pointed_to(self, offset: int, symbols: tuple[bytes, ...], pos_wanted: bytes) -> list[int]:
        end = self.data.find(b"\n", offset)
        fields = self.data[offset:end].split(b" | ", 1)[0].split()
        words = int(fields[3], 16)
        at = 4 + 2 * words
        pointers = int(fields[at])
        found = []
        for k in range(pointers):
            symbol, target, pos = fields[at + 1 + 4 * k], fields[at + 2 + 4 * k], fields[at + 3 + 4 * k]
            if symbol in symbols and pos == pos_wanted:
                found.append(int(target))
        return found


def _where_wordnet_is() -> list[Path]:
    """Where WordNet's data may be: the places nltk's downloader puts it, in nltk's own order."""
    places = [Path(p) for p in os.environ.get("NLTK_DATA", "").split(os.pathsep) if p]
    places += [Path.home() / "nltk_data", Path(sys.prefix) / "share" / "nltk_data", Path(sys.prefix) / "lib" / "nltk_data"]
    places += [Path(p) for p in ("/usr/share/nltk_data", "/usr/local/share/nltk_data", "/usr/lib/nltk_data", "/usr/local/lib/nltk_data")]
    return places


def _read(names: tuple[str, ...]) -> tuple[bytes, ...] | None:
    for place in _where_wordnet_is():
        folder = place / "corpora" / "wordnet"
        if all((folder / name).is_file() for name in names):
            return tuple((folder / name).read_bytes() for name in names)
        packed = place / "corpora" / "wordnet.zip"
        if packed.is_file():
            with zipfile.ZipFile(packed) as z:
                inside = set(z.namelist())
                if all(f"wordnet/{name}" in inside for name in names):
                    return tuple(z.read(f"wordnet/{name}") for name in names)
    return None


@functools.cache
def _nouns() -> _Nouns | None:
    """WordNet's nouns, read once. None where its data is not on this machine. A host gets it with ``python -m
    nltk.downloader wordnet``, or by putting nltk's ``wordnet.zip`` in ``~/nltk_data/corpora/``."""
    with _LOADING:
        try:
            read = _read(("index.noun", "data.noun"))
        except (OSError, zipfile.BadZipFile) as exc:
            logger.info("what_a_word_names: WordNet could not be read (%s); no noun is read as naming a thing or not", exc)
            return None
        if read is None:
            logger.info("what_a_word_names: WordNet is not here; no noun is read as naming a thing or not")
            return None
        return _Nouns(*read)


@functools.cache
def _adjectives() -> tuple[dict[str, list[tuple[int, bool]]], dict[int, tuple[list[int], list[int]]]] | None:
    """WordNet's adjectives, read once: each word's senses with whether it stands only before its noun there, and each sense's
    near senses and opposites. None where its data is not on this machine."""
    with _LOADING:
        try:
            read = _read(("data.adj",))
        except (OSError, zipfile.BadZipFile) as exc:
            logger.info("what_a_word_names: WordNet's adjectives could not be read (%s)", exc)
            return None
    if read is None:
        return None
    senses: dict[str, list[tuple[int, bool]]] = {}
    rows: dict[int, tuple[list[int], list[int]]] = {}
    for line in read[0].splitlines():
        if line.startswith(b"  "):
            continue
        fields = line.split(b" | ", 1)[0].split()
        sense, words = int(fields[0]), int(fields[3], 16)
        for k in range(words):
            word, _, mark = fields[4 + 2 * k].decode("latin-1").partition("(")
            senses.setdefault(word.lower(), []).append((sense, mark == "a)"))
        at = 4 + 2 * words
        links = [(fields[at + 1 + 4 * k], int(fields[at + 2 + 4 * k])) for k in range(int(fields[at]))]
        rows[sense] = [to for how, to in links if how == b"&"], [to for how, to in links if how == _OPPOSITE]
    return senses, rows


@functools.cache
def _verbs() -> _Nouns | None:
    """WordNet's verbs, read once, as its nouns are. None where its data is not on this machine."""
    with _LOADING:
        try:
            read = _read(("index.verb", "data.verb"))
        except (OSError, zipfile.BadZipFile) as exc:
            logger.info("what_a_word_names: WordNet's verbs could not be read (%s); no verb is read as naming or not", exc)
            return None
        if read is None:
            logger.info("what_a_word_names: WordNet's verbs are not here; no verb is read as naming or not")
            return None
        return _Nouns(*read, pos=b"v")


@functools.cache
def _of_degree() -> tuple[tuple[_Nouns, dict[str, frozenset[str]]], ...]:
    """WordNet's adjectives and adverbs, read once each, as its nouns are, each with its list of the forms its rules do
    not make; those not on this machine are left out."""
    with _LOADING:
        found = []
        for index, data, forms, pos in (("index.adj", "data.adj", "adj.exc", b"a"),
                                        ("index.adv", "data.adv", "adv.exc", b"r")):
            try:
                read = _read((index, data, forms))
            except (OSError, zipfile.BadZipFile) as exc:
                logger.info("what_a_word_names: WordNet's %s could not be read (%s)", index, exc)
                continue
            if read is None:
                continue
            irregular: dict[str, set[str]] = {}
            for line in read[2].decode().splitlines():
                form, *bases = line.split()
                irregular.setdefault(form, set()).update(bases)
            found.append((_Nouns(read[0], read[1], pos=pos), {k: frozenset(v) for k, v in irregular.items()}))
        return tuple(found)


@functools.lru_cache(maxsize=4096)
def degree_of(word: str) -> frozenset[str] | None:
    """The adjectives and adverbs ``word`` ("higher", "better") is a comparative or superlative of, by WordNet's
    morphology, as its morphy reads each part of speech: that part's own list where the word is on it ("better": good,
    well), else its rules, kept where that part has the word they make. "deeper" is on the adverbs' list, as deeply,
    and made by the rules as the adjective deep, so it is a degree of both. Empty where none gives one; None where
    WordNet's adjectives and adverbs are not here."""
    parts = _of_degree()
    form = word.lower()
    if not parts or not form:
        return None
    made = {form[:-len(ending)] + back for ending, back in _DEGREE_ENDINGS if form.endswith(ending)}
    found: set[str] = set()
    for words, irregular in parts:
        found |= irregular.get(form) or {base for base in made if base and words.senses(base)}
    return frozenset(found)

@functools.lru_cache(maxsize=4096)
def opposites(word: str) -> frozenset[str] | None:
    """The words WordNet gives as opposites of the adjective or adverb ``word`` (its lemma: "old", "fast") in any of its
    senses; None where WordNet has neither the word nor its files here."""
    parts = _of_degree()
    key = "_".join(word.lower().split())
    if not parts or not key:
        return None
    known = False
    found: set[str] = set()
    for part, _ in parts:
        senses = part.senses(key)
        known = known or bool(senses)
        for sense in senses:
            found |= part.opposites_at(sense, key)
    return frozenset(found) if known else None


@functools.cache
def _naming() -> frozenset[int]:
    """Naming's own sense: the one the verb "name" is most often met in."""
    verbs = _verbs()
    return frozenset(verbs.senses("name")[:1]) if verbs is not None else frozenset()


@functools.lru_cache(maxsize=4096)
def _leads_to_naming(offset: int) -> bool:
    verbs = _verbs()
    if verbs is None:
        return False
    seen: set[int] = set()
    todo = [offset]
    root = _naming()
    while todo:
        sense = todo.pop()
        if sense in root:
            return True
        if sense in seen:
            continue
        seen.add(sense)
        todo.extend(verbs.kinds_above(sense))
    return False


@functools.lru_cache(maxsize=4096)
def gives_a_name(verb: str) -> bool | None:
    """Whether ``verb`` (its lemma, "call") has a sense that is a kind of naming; None where WordNet does not have it or
    is not here."""
    verbs = _verbs()
    words = verb.lower().split()
    if verbs is None or not words:
        return None
    senses = verbs.senses("_".join(words))
    if not senses:
        return None
    return any(_leads_to_naming(s) for s in senses)


@functools.lru_cache(maxsize=4096)
def says_it_goes_on(verb: str) -> tuple[bool, bool] | None:
    """Whether ``verb`` (its lemma, with its particle where it has one: "keep", "carry on") shares a sense with
    "continue", and whether the sense it is most often met in is one of those; None where WordNet does not have it or
    is not here."""
    verbs = _verbs()
    words = verb.lower().split()
    if verbs is None or not words:
        return None
    senses = verbs.senses("_".join(words))
    if not senses:
        return None
    going_on = frozenset(verbs.senses("continue"))
    return any(sense in going_on for sense in senses), senses[0] in going_on


@functools.lru_cache(maxsize=4096)
def says_it_is_ended(verb: str) -> bool | None:
    """Whether ``verb`` (its lemma, with its particle where it has one: "stop", "give up") has a sense of putting an end
    to something, one it shares with "discontinue" or "terminate"; None where WordNet does not have it or is not here."""
    verbs = _verbs()
    words = verb.lower().split()
    if verbs is None or not words:
        return None
    senses = verbs.senses("_".join(words))
    if not senses:
        return None
    ending = frozenset(verbs.senses("discontinue")) | frozenset(verbs.senses("terminate"))
    return any(sense in ending for sense in senses)


@functools.cache
def _with_a_body() -> frozenset[int]:
    """Physical entity's own sense, found in the index by its name: the root every sense with a body leads up to."""
    nouns = _nouns()
    return frozenset(nouns.senses("physical_entity")) if nouns is not None else frozenset()


@functools.lru_cache(maxsize=65536)
def _has_a_body(offset: int) -> bool:
    nouns = _nouns()
    return nouns is not None and _has_ancestor(nouns, offset, _with_a_body())


def _has_ancestor(nouns: _Nouns, offset: int, roots: frozenset[int]) -> bool:
    seen: set[int] = set()
    todo = [offset]
    while todo:
        sense = todo.pop()
        if sense in roots:
            return True
        if sense in seen:
            continue
        seen.add(sense)
        todo.extend(nouns.kinds_above(sense))
    return False


@functools.lru_cache(maxsize=16384)
def names_a_kind_of(narrow: str, broad: str) -> bool:
    """Whether a sense of ``narrow`` is a sense of ``broad`` or a kind of one: an operation is a process. False where
    WordNet has not both."""
    nouns = _nouns()
    if nouns is None:
        return False
    roots = frozenset(nouns.senses("_".join(broad.lower().split())))
    return bool(roots) and any(_has_ancestor(nouns, at, roots) for at in nouns.senses("_".join(narrow.lower().split())))


@functools.lru_cache(maxsize=4096)
def noun_senses_of_kind(noun: str, kind: str) -> tuple[int, int] | None:
    """Count noun senses with a stated WordNet ancestor, when both terms exist."""
    nouns = _nouns()
    if nouns is None:
        return None
    senses = nouns.senses("_".join(noun.lower().split()))
    roots = frozenset(nouns.senses("_".join(kind.lower().split())))
    if not senses or not roots:
        return None
    return sum(_has_ancestor(nouns, sense, roots) for sense in senses), len(senses)


@functools.lru_cache(maxsize=4096)
def last_word_in_one(noun: str) -> str:
    """The noun a name written as one word ends in, where WordNet has not the whole: "word" for "keyword". The name itself where it has it,
    or where the two halves are not both nouns."""
    nouns, name = _nouns(), noun.lower()
    if nouns is None or nouns.senses(name):
        return noun
    return next((name[at:] for at in range(3, len(name) - 2) if nouns.senses(name[:at]) and nouns.senses(name[at:])), noun)


@functools.lru_cache(maxsize=4096)
def words_that_share_a_sense(noun: str, *kinds: str) -> frozenset[str]:
    """The nouns that name what ``noun`` names, in those of its senses that are of one of ``kinds``: "exclamation_point" for
    "exclamation_mark". Empty where it has no such sense."""
    nouns = _nouns()
    if nouns is None:
        return frozenset()
    roots = frozenset(at for kind in kinds for at in nouns.senses(kind))
    return frozenset(word for at in nouns.senses("_".join(noun.lower().split())) if _has_ancestor(nouns, at, roots) for word in nouns.words_at(at))


@functools.lru_cache(maxsize=16384)
def things_called(noun: str) -> tuple[int, ...]:
    """Those of ``noun``'s senses somebody could have eleven of, most often met first: something made, grown or picked to eat, an
    animal or a plant. A person, a substance, a dance and a place are none of these, nor is what there is one of: Crane and Chameleon are
    two constellations, and nobody with twenty cranes has either."""
    nouns = _nouns()
    if nouns is None:
        return ()
    # A plant is a factory first to WordNet, so living things are asked for by the name of them all.
    had = frozenset(at for one in ("artifact", "natural_object", "produce", "organism") for at in nouns.senses(one)[:1])
    people = frozenset(nouns.senses("person")[:1])
    return tuple(at for at in nouns.senses("_".join(noun.lower().split())) if _has_ancestor(nouns, at, had) and not _has_ancestor(nouns, at, people)
                 and not nouns.points_at(at, _ONE_OF, b"n"))


def is_a(sense: int, kind: str) -> bool:
    """Whether WordNet puts the sense at ``sense`` under any sense of ``kind``."""
    nouns = _nouns()
    return nouns is not None and _has_ancestor(nouns, sense, frozenset(nouns.senses("_".join(kind.lower().split()))))


@functools.lru_cache(maxsize=4096)
def is_eaten_as_its(plant: str, part: str) -> bool:
    """Whether what is eaten of ``plant`` is that ``part`` of it, by how WordNet puts the meaning ("stalks eaten raw or cooked", for
    celery) or by a name it has for a sort of it ("head lettuce"). An apple is not eaten as its core."""
    nouns, key = _nouns(), "_".join(plant.lower().split())
    if nouns is None or not part:
        return False
    food = frozenset(nouns.senses("produce"))
    said = b" ".join(nouns.data[at:nouns.data.find(b"\n", at)].split(b" | ", 1)[-1] for at in nouns.senses(key) if _has_ancestor(nouns, at, food))
    words = {one_of_them(word) or word for word in re.findall(r"[a-z]+", said.decode().split(";")[0].lower())}
    return bool(said) and (part in words or bool(nouns.senses(f"{part}_{key}")))


@functools.lru_cache(maxsize=4096)
def straight_above(noun: str, senses: tuple[int, ...] | None = None) -> frozenset[int]:
    """The senses WordNet puts straight above any sense of ``noun``, or those of ``senses`` where they are given: "device" for
    "keyboard". Empty where it does not have it."""
    nouns = _nouns()
    if nouns is None:
        return frozenset()
    return frozenset(above for at in (nouns.senses("_".join(noun.lower().split())) if senses is None else senses) for above in nouns.kinds_above(at))


def said_to_be(sense: int, kind: str) -> bool:
    """Whether the meaning WordNet writes for the sense at ``sense`` calls it by the word ``kind``, whatever it is put under: a plantain
    stands with the vegetables, and is written to be a "starchy banana-like fruit"."""
    nouns = _nouns()
    return nouns is not None and kind.lower() in re.findall(r"[a-z]+", nouns.definition_at(sense).split(";", 1)[0].lower())


@functools.lru_cache(maxsize=4096)
def _all_above(sense: int) -> frozenset[int]:
    """The sense itself and every sense it is a kind of, however far up."""
    nouns, seen, left = _nouns(), set(), [sense]
    while nouns is not None and left:
        if (at := left.pop()) not in seen:
            seen.add(at)
            left += nouns.kinds_above(at)
    return frozenset(seen)


def nearest_among(noun: str, beside: Collection[str]) -> int | None:
    """The sense of ``noun`` that shares the narrowest kind with one of the things it is named beside: with walruses and otters a seal
    is an animal, and with wax and ribbon it is not. How narrow is told by how much of what the sense is it shares, so the finer sorting
    of living things gives them no start over what is made. Of two as near, the one more often met. None where nothing is shared.

    One of the next kind up comes first: a bongo is a drum beside a tambourine, though there are goats as well. Beside a tambourine and an
    antelope nobody can tell which was meant, and it is None."""
    kin = {above for name in beside if name != noun for first in (things_called(name)[:1],) for above in (*first, *straight_above(name, first))}
    if len(closest := [sense for sense in things_called(noun) if straight_above(noun, (sense,)) & kin]) > 1:
        return None
    if closest:
        return closest[0]
    others = {other for name in beside if name != noun for other in things_called(name)[:1]}
    shared = {sense: Fraction(max((len(_all_above(one)) for other in others for one in _all_above(sense) & _all_above(other)), default=0), len(_all_above(sense)))
              for sense in things_called(noun)}
    return max(shared, key=shared.__getitem__) if any(shared.values()) else None


@functools.lru_cache(maxsize=1024)
def whole_names_ending_in(word: str) -> tuple[str, ...]:
    """The names of more than one word that WordNet has and that end in ``word``: "squeeze box" and "music box" for "box"."""
    nouns = _nouns()
    if nouns is None:
        return ()
    return tuple(found.decode().replace("_", " ") for found in re.findall(rb"^(\S+_" + re.escape(word.lower().encode()) + rb") ", nouns.index, re.MULTILINE))


@functools.cache
def _odd_plurals() -> dict[str, str]:
    """WordNet's own list of nouns whose plural is not made by a rule: "geese", "mice"."""
    with _LOADING:
        try:
            read = _read(("noun.exc",))
        except (OSError, zipfile.BadZipFile) as exc:
            logger.info("what_a_word_names: WordNet's odd plurals could not be read (%s)", exc)
            return {}
    lines = read[0].decode().splitlines() if read else []
    return {fields[0]: fields[1] for line in lines if len(fields := line.split()) > 1}


@functools.lru_cache(maxsize=16384)
def one_of_them(plural: str) -> str | None:
    """The noun as WordNet has it, one at a time: "goose" for "geese", "garter snake" for "garter snakes". None where it has no such
    noun. Only the last word is taken as a plural, and a misspelled one is read as it was meant ("strawberrys")."""
    nouns = _nouns()
    words = plural.lower().split()
    if nouns is None or not words:
        return None
    last = words[-1]
    tries = [_odd_plurals().get(last, "")] + [last[:len(last) - len(ending)] + put for ending, put in (
        ("ies", "y"), ("ves", "f"), ("ves", "fe"), ("s", ""), ("es", ""), ("", "")) if last.endswith(ending)]
    return next((name for one in tries if len(one) > 1 and nouns.senses("_".join((*words[:-1], one)))
                 and (name := " ".join((*words[:-1], one)))), None)


@functools.lru_cache(maxsize=4096)
def leaves_it_the_kind_it_was(adjective: str) -> bool | None:
    """Whether a thing so described is still one of its kind: a flightless bird is a bird, and a former capital need not be one.

    Two marks of WordNet tell. An adjective used only before its noun ("former", "alleged", "future") describes how the noun
    applies, never the thing. One whose opposite is "real", "genuine", "actual" or "true" ("fake", "potential", "imaginary") says
    it may not be the thing at all. None where WordNet does not have the word. Of 31 adjectives that can cancel their noun, 24
    are told so; "so-called", "unofficial", "prospective", "honorary", "temporary", "artificial" and "hypothetical" are not."""
    read = _adjectives()
    if read is None:
        return None
    senses, rows = read
    key = adjective.lower().replace(" ", "_")
    if key not in senses:
        return None
    being_it = {sense for word in ("real", "genuine", "actual", "true") for sense, _only_before in senses.get(word, ())}
    for sense, only_before in senses[key]:
        if only_before:
            return False
        for near in (sense, *rows[sense][0]):
            if any({other, *rows[other][0]} & being_it for other in rows[near][1]):
                return False
    return True


@functools.lru_cache(maxsize=4096)
def name_one_thing(noun: str, other: str) -> bool:
    """Whether two nouns share a sense: "m" and "metre", "ft" and "foot"."""
    nouns = _nouns()
    return nouns is not None and not set(nouns.senses(noun.lower())).isdisjoint(nouns.senses(other.lower()))


@functools.lru_cache(maxsize=16384)
def can_name_a_text(noun: str) -> bool | None:
    """Whether a sense of ``noun`` is something said or written, or a part of it: "sentence", "passage", "line". None where WordNet does not
    have it."""
    nouns = _nouns()
    senses = nouns.senses(noun) if nouns is not None else []
    return any(nouns.data[at:at + 16].split()[1] == _SAID_OR_WRITTEN for at in senses) if nouns is not None and senses else None


@functools.lru_cache(maxsize=4096)
def first_sense_is_a(noun: str, *kinds: str) -> bool | None:
    """Whether the sense ``noun`` is most often met in is, or is a kind of, a sense of any of ``kinds``; None where
    WordNet does not have it. A name it does not have whole is read by its head, the last word."""
    nouns = _nouns()
    words = noun.lower().split()
    if nouns is None or not words:
        return None
    senses = nouns.senses("_".join(words)) or nouns.senses(words[-1])
    if not senses:
        return None
    return _has_ancestor(nouns, senses[0], frozenset(at for kind in kinds for at in nouns.senses(kind)))


@functools.lru_cache(maxsize=4096)
def happens_when_done_to(verb: str) -> bool | None:
    """Whether a thing that somebody did ``verb`` to did it itself: what is opened opens and what is sunk sinks, where what is
    written does not write. WordNet marks the one sense as the cause of the other. None where it does not have the verb."""
    verbs = _verbs()
    words = verb.lower().split()
    if verbs is None or not words:
        return None
    senses = verbs.senses("_".join(words))
    if not senses:
        return None
    return any(brought in senses for sense in senses for brought in verbs.brought_about_by(sense))


@functools.lru_cache(maxsize=4096)
def an_act_of(verb: str, *, most: int = 1, usually: bool = False, **meant: int) -> bool | None:
    """Whether a sense of ``verb``, or where ``usually`` the one it is most often met in, is one of those ``meant``, or at
    most ``most`` steps below one. Each is given as the verb it is met in and which of that verb's senses it is, the most
    often met first: ``write=0``. None where WordNet does not have the verb."""
    verbs = _verbs()
    words = verb.lower().split()
    if verbs is None or not words:
        return None
    senses = verbs.senses("_".join(words))
    if not senses:
        return None
    roots = {held[at] for name, at in meant.items() if len(held := verbs.senses(name)) > at}
    reached = set(senses[:1] if usually else senses)
    for _ in range(most):
        reached |= {above for sense in reached for above in verbs.kinds_above(sense)}
    return bool(reached & roots)


#: WordNet's files for verbs of thought, speech, feeling and perception, by number.
_OF_THE_MIND = frozenset({b"31", b"32", b"37", b"39"})
#: Its file for nouns of what is said and written.
_SAID_OR_WRITTEN = b"10"


@functools.lru_cache(maxsize=1024)
def takes_it_in(verb: str) -> bool | None:
    """Whether ``verb`` can be done by taking something as so, and nothing more: to note, remember, know or suppose it. To check, confirm or
    say it is something to do. None where WordNet does not have it."""
    return an_act_of(verb, notice=1, remember=0, know=0, expect=0)


def told_by_the_verb(verb: str, noun: str) -> bool:
    """Whether what somebody does by ``verb`` is told by ``noun``: "weigh" by weight, "earn" by salary, "cost" by price. WordNet makes one
    from the other or from another word of the same sense, or says the verb by the noun ("have a certain weight")."""
    verbs, nouns = _verbs(), _nouns()
    if verbs is None or nouns is None:
        return False
    return verb == noun or any(noun in verbs.definition_at(sense).split() for sense in verbs.senses(verb)) or any(noun in nouns.words_at(of) for sense in verbs.senses(verb) for of in verbs.points_at(sense, _MADE_FROM, b"n")) or any(
        verb in verbs.words_at(of) for sense in nouns.senses(noun) for of in nouns.points_at(sense, _MADE_FROM, b"v"))


@functools.lru_cache(maxsize=4096)
def only_of_the_mind(verb: str) -> bool | None:
    """Whether every sense of ``verb`` is of thought, speech, feeling or perception, so that doing it moves nothing: "discuss"
    and "thank" are, "wave" and "throw" are not. None where WordNet does not have it."""
    verbs = _verbs()
    senses = verbs.senses("_".join(verb.lower().split())) if verbs is not None else []
    if verbs is None or not senses:
        return None
    return all(verbs.data[at:at + 16].split()[1] in _OF_THE_MIND for at in senses)


@functools.lru_cache(maxsize=1)
def polygons_by_sides() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The names of figures by how many straight sides they have, the number as WordNet writes it and the usual name first: "six" has
    "hexagon", from "a six-sided polygon", and "10" has "decagon", from "a polygon with 10 sides"."""
    nouns = _nouns()
    found = re.finditer(rb"\| an? (?:(\w+)[- ]sided polygon|polygon with (\w+) sides)\b", nouns.data) if nouns is not None else ()
    return tuple(((one[1] or one[2]).decode(), tuple(word.replace("_", " ") for word in nouns.words_at(nouns.data.rfind(b"\n", 0, one.start()) + 1)))
                 for one in found) if nouns is not None else ()


@functools.lru_cache(maxsize=1024)
def is_thinking_so(verb: str) -> bool:
    """Whether what is most often meant by ``verb`` is thought or feeling, so that what somebody does it about need not be so: "think",
    "believe" and "hope", where "see" and "say" are not. WordNet's files of verbs of thought and of feeling have the first ones. What is
    known is so."""
    verbs = _verbs()
    senses = verbs.senses("_".join(verb.lower().split())) if verbs is not None else []
    return verbs is not None and bool(senses) and verbs.data[senses[0]:senses[0] + 16].split()[1] in (b"31", b"37") and not an_act_of(verb, most=0, know=0)


#: Its files for verbs of change, thought and perception.
_OF_RECKONING = frozenset({b"30", b"31", b"39"})


@functools.lru_cache(maxsize=4096)
def can_be_reckoning(verb: str) -> bool | None:
    """Whether ``verb`` can be done with quantities alone: one of the three senses it is most often met in is of thought, perception or
    change, or it is "use" or a way of putting one thing for another. Not where its first sense passes something on or makes a plan: "subtract", "compare" and "expand" can;
    "email", "submit", "upload", "run" and "schedule" cannot. None where WordNet does not have it."""
    verbs = _verbs()
    senses = verbs.senses("_".join(verb.lower().split())) if verbs is not None else []
    if verbs is None or not senses:
        return None
    elsewhere = frozenset(verbs.senses("communicate")[:2] + verbs.senses("send")[:1] + verbs.senses("transfer")[:3] + verbs.senses("plan")[:2])
    if _has_ancestor(verbs, senses[0], elsewhere):
        return False
    thought = frozenset(verbs.senses("think")[:3])
    return bool(an_act_of(verb, most=0, use=0) or an_act_of(verb, most=1, exchange=0)) or any(
        verbs.data[at:at + 16].split()[1] in _OF_RECKONING or _has_ancestor(verbs, at, thought) for at in senses[:3])


#: What a calculation is made of, by the noun it is found under, the mathematical ones last; and what is measured and yet belongs to
#: somebody's days or money.
_IN_A_SUM = ("quantity", "measure", "magnitude", "sequence", "shape", "mathematical_statement", "mathematical_process", "mathematical_notation",
             "mathematical_relation", "pure_mathematics", "algorithm")
_OF_A_LIFE = ("possession", "time_period", "time_unit", "money")
#: What is said, written, kept or met with.
_APART_FROM_IT = ("message", "meeting", "social_group")
_KEPT_SOMEWHERE = ("written_communication", "record", "database")


@functools.lru_cache(maxsize=4096)
def can_be_in_a_sum(noun: str) -> bool | None:
    """Whether ``noun`` can name part of a calculation. "Term", "root" and "remainder" can; "report", "budget", "tomorrow" and "log" cannot.

    One of its senses has to be an amount, a shape, a sequence or something of mathematics, and not one of money or of the calendar.
    Unless it is first of all mathematical, it may not be most often met as a message or a group of people, nor ever be a document
    or a record. None where WordNet does not have it."""
    nouns = _nouns()
    senses = nouns.senses("_".join(noun.lower().split())) if nouns is not None else []
    if nouns is None or not senses:
        return None
    if any(is_a(senses[0], kind) for kind in _IN_A_SUM[5:]):
        return True
    counted = any(is_a(at, kind) for at in senses for kind in _IN_A_SUM if not any(is_a(at, other) for other in _OF_A_LIFE))
    kept = any(is_a(at, kind) for at in senses for kind in _KEPT_SOMEWHERE if not is_a(at, "mathematical_notation"))
    return counted and not kept and not any(is_a(senses[0], kind) for kind in _APART_FROM_IT)


@functools.lru_cache(maxsize=16384)
def senses_with_a_body(noun: str) -> tuple[int, int] | None:
    """(how many of ``noun``'s senses have a body, how many senses it has); None where WordNet does not have it. A name
    WordNet does not have whole ("silver general") is read by its head, the last word, which says what the whole is."""
    nouns = _nouns()
    words = noun.lower().split()
    if nouns is None or not words:
        return None
    senses = nouns.senses("_".join(words)) or nouns.senses(words[-1])
    if not senses:
        return None
    return sum(1 for s in senses if _has_a_body(s)), len(senses)


def can_name_a_thing(noun: str) -> bool | None:
    """Whether ``noun`` has any sense that names a physical thing; None where WordNet does not have it or is not here."""
    counted = senses_with_a_body(noun)
    return None if counted is None else counted[0] > 0


@functools.lru_cache(maxsize=512)
def dates_beside(name: str) -> tuple[tuple[str, ...], str]:
    """The names of days WordNet has for the same day as ``name``, and how it says which day that is: "christmas eve" is "dec 24"."""
    nouns = _nouns()
    if nouns is None:
        return (), ""
    plain = name.lower().replace("’", "'").replace(" ", "_")
    senses = [at for at in nouns.senses(plain) if is_a(at, "day") or is_a(at, "holiday") or is_a(at, "calendar_day")]
    return tuple(one.replace("_", " ") for at in senses for one in nouns.words_at(at)), " ".join(nouns.definition_at(at) for at in senses)


@functools.lru_cache(maxsize=16384)
def comes_of_doing(noun: str, verb: str) -> frozenset[str]:
    """How ``noun`` goes with the doing ``verb``: "who" where it names whoever does it ("author" and "write", "inventor" and
    "invent"), "what" where it names what comes of it or the doing itself ("painting" and "paint", "novel", which is a kind of
    writing, and "write"), and "itself" where that is so of the very word and not of a kind it belongs to. Empty where WordNet
    joins them in none of these ways, or is not here."""
    nouns, verbs = _nouns(), _verbs()
    if nouns is None or verbs is None:
        return frozenset()
    doing = frozenset(verbs.senses("_".join(verb.lower().split())))
    people = frozenset(nouns.senses("person")[:1])
    found: set[str] = set()
    for sense in nouns.senses("_".join(noun.lower().split())) if doing else ():
        who = "who" if _has_ancestor(nouns, sense, people) else "what"
        seen: set[int] = set()
        todo = [sense]
        while todo:
            kind = todo.pop()
            if kind in seen:
                continue
            seen.add(kind)
            # A kind is joined through any sense of its words: "writing", what a novel is a kind of, is joined to "write" as an act.
            if doing.intersection(nouns.acts_at(kind)):
                found |= {who, "itself"} if kind == sense else {who}
                break
            if kind != sense and any(doing.intersection(nouns.acts_at(other)) for word in nouns.words_at(kind) for other in nouns.senses(word)):
                found.add(who)
                break
            todo.extend(nouns.kinds_above(kind))
    return frozenset(found)


#: The pointer from a part to the whole it is part of: Nairobi to Kenya, Kenya to Africa.
_PART_OF = b"#p"


@functools.lru_cache(maxsize=4096)
def lies_in(place: str, region: str) -> bool | None:
    """Whether ``place`` is ``region`` or a part of it, however many steps up. None where WordNet has not both as places."""
    nouns = _nouns()
    if nouns is None:
        return None
    here, there = ([at for at in nouns.senses("_".join(name.lower().split())) if is_a(at, "location") or is_a(at, "land")] for name in (place, region))
    if not here or not there:
        return None
    seen, left = set(), list(here)
    while left:
        if (at := left.pop()) not in seen:
            seen.add(at)
            left += nouns.points_at(at, _PART_OF, b"n")
    return bool(seen & set(there))


@functools.lru_cache(maxsize=4096)
def comes_under(thing: str, words: tuple[str, ...]) -> bool:
    """Whether what WordNet writes of ``thing``, or of a kind it belongs to, speaks of the first of ``words``: coffee is a beverage, "any liquid
    suitable for drinking", so it is something to drink."""
    nouns, verbs = _nouns(), _verbs()
    if nouns is None or verbs is None or not words:
        return False
    names = "_".join(thing.lower().split()), thing.lower().split()[-1]
    senses = next((held for name in names if (held := nouns.senses(name))), [])[:1]
    wanted = words[0]
    forms = {wanted, wanted + "ing", re.sub(r"e$", "", wanted) + "ing", re.sub(r"([bdgmnpt])$", r"\1\1ing", wanted)}
    return any(forms & set(re.findall(r"[a-z]+", nouns.definition_at(above).lower())) for at in senses for above in _all_above(at) if len(_all_above(above)) > 4)
