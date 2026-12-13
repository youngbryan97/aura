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

And for another: whether a verb can say that something goes on. "Keep", "go on", "carry on" and "proceed" each share a
sense with "continue"; "stop", "quit", "close", "finish" and "start" share none (core/language/
what_she_is_asked_to_do.py, asks_to_go_on_with).
"""
from __future__ import annotations

import functools
import logging
import os
import sys
import zipfile
from pathlib import Path

from core.runtime.lockdep import checked_lock

__all__ = ["can_name_a_thing", "gives_a_name", "noun_senses_of_kind", "says_it_goes_on", "senses_with_a_body"]

logger = logging.getLogger("Language.WhatAWordNames")

_LOADING = checked_lock("language.what_a_word_names.loading")

#: The pointers that say a sense is a kind of another, or an instance of it, in WordNet's data files.
_IS_A = (b"@", b"@i")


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

    def kinds_above(self, offset: int) -> list[int]:
        """The senses this sense is said to be a kind or an instance of."""
        end = self.data.find(b"\n", offset)
        fields = self.data[offset:end].split(b" | ", 1)[0].split()
        words = int(fields[3], 16)
        at = 4 + 2 * words
        pointers = int(fields[at])
        above = []
        for k in range(pointers):
            symbol, target, pos = fields[at + 1 + 4 * k], fields[at + 2 + 4 * k], fields[at + 3 + 4 * k]
            if symbol in _IS_A and pos == self.pos:
                above.append(int(target))
        return above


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
