"""The words of a parsed sentence as her readers of statements take them, and the small words English joins, counts and denies with.

A word is what it is by where it stands. "Will" at the head of a sentence is a name if the text writes it with a capital where nothing
opens, "A" in "vitamin A" is no article, and "drinks" can be a verb though the grammar took it for a noun.
"""
from __future__ import annotations

import functools
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["ARTICLES", "BESIDE", "CARRIES_A_CLAIM", "DENIES", "EVERY", "EVERYBODY", "JOINS", "MAY", "NOBODY", "NOT", "SOMEBODY", "WHO", "Word", "bare", "can_be_done", "can_say_what_is_done", "does", "names_in", "without_asides", "words_of"]

EVERY = frozenset({"every", "each", "all", "any"})
EVERYBODY = frozenset({"everyone", "everybody", "everything", "anyone", "anybody", "anything", "whoever", "whatever", "whichever"})
NOBODY = frozenset({"nobody", "nothing", "none"})
SOMEBODY = frozenset({"someone", "somebody", "something"})
WHO = frozenset({"who", "that", "which"})
DENIES = frozenset({"not", "n't", "never", "no", "cannot"})
JOINS = frozenset({"and", "or", "nor", "but", "yet"})
#: What a claim is taken apart at. None of these can be inside what is said of somebody.
CARRIES_A_CLAIM = (EVERY | EVERYBODY | NOBODY | SOMEBODY | WHO | DENIES | JOINS | frozenset(
    {"some", "neither", "either", "both", "if", "unless", "only", "whose", "whom", "then", "than", "because", "although", "though", "while",
     "when", "whenever", "until", "except", "most", "many", "few", "several", "how", "what", "where", "why", "there", "it", "this", "these",
     "those", "such", "other", "another", "same", "else", ",", ":", ";", "?"}))
ARTICLES = frozenset({"a", "an", "the"})
#: Beside a claim these change nothing it says.
BESIDE = frozenset({"too", "also", "always", "however", "indeed", "therefore", "hence", "thus", "so", "necessarily", "certainly", "surely", "clearly", "well", "as"})
MAY = frozenset({"may", "might", "could", "should", "would", "must", "shall", "ought"})
#: Words a name may have in it with a capital, and then they are no such word.
_SMALL = CARRIES_A_CLAIM | ARTICLES | BESIDE | MAY
_BETWEEN = BESIDE | {"in", "addition", "otherwise", "else", "moreover", "furthermore", "again", "what", "is", "more", "at", "the", "same", "time"}
_QUOTES, _OPENS_AFTER = "\"“”''`", ".:;,!?"


@dataclass(frozen=True, slots=True)
class Word:
    low: str
    root: str
    pos: str
    tag: str
    text: str
    start: int

    @property
    def stop(self) -> int:
        return self.start + len(self.text)


def names_in(tokens: Iterable[Any]) -> frozenset[str]:
    """The words a text writes with a capital where nothing opens. They are names there and at the head of a sentence, whatever else
    they can mean: "Will says Drew lies"."""
    found, opens = set(), True
    for one in tokens:
        if one.is_space or one.text in _QUOTES:
            opens |= "\n" in one.text or one.text in _QUOTES
            continue
        if not opens and one.text[:1].isupper() and one.text[1:].islower() and one.lower_ not in _SMALL:
            found.add(one.text)
        opens = one.text in _OPENS_AFTER
    return frozenset(found)


def words_of(tokens: Sequence[Any], roots: dict[str, str] | None = None, names: Collection[str] = ()) -> tuple[Word, ...]:
    """The words of a parsed sentence, without quotation marks. Each has the one root it has in the whole text, for the grammar gives
    "follower" one root as a name and another as a noun. ``names`` are its words that are names wherever they stand."""
    kept, opens = [], True
    for one in tokens:
        if one.is_space or one.text in _QUOTES:
            continue
        if one.text in names:
            kept.append(Word(one.lower_, one.lower_, "PROPN", "NNP", one.text, one.idx))
            opens = False
            continue
        # The "A" of "vitamin A" and the "AS" of "AS Roma" belong to a name: a small word has a capital only where something opens.
        low = one.text if not opens and one.text[0].isupper() and one.lower_ in _SMALL else one.lower_
        kept.append(Word(low, (roots or {}).get(one.lower_, one.lemma_.lower()) if low == one.lower_ else one.lower_, one.pos_, one.tag_, one.text, one.idx))
        opens = one.text in _OPENS_AFTER
    return tuple(kept)


def bare(words: Sequence[Word]) -> tuple[Word, ...]:
    """``words`` without the marks at their ends and the small words beside a claim."""
    kept = list(words)
    while kept and (kept[-1].low in ".,;:!?-" or kept[-1].low in ("too", "also", "however", "either") or [one.low for one in kept[-2:]] == ["as", "well"]):
        del kept[-2 if kept[-1].low == "well" else -1:]
    while kept and kept[0].low in (*".,;:-", "also"):
        kept.pop(0)
    return tuple(kept)


def without_asides(words: Sequence[Word]) -> tuple[Word, ...]:
    """``words`` without what stands between two commas after an "and" or an "or": "and, in addition, not a friend of Ben"."""
    kept: list[Word] = []
    at = 0
    while at < len(words):
        if words[at].low == "," and kept and kept[-1].low in JOINS and (
                ends := next((stop for stop in range(at + 1, min(at + 7, len(words))) if words[stop].low == ","), 0)) and all(
                one.low in _BETWEEN for one in words[at + 1:ends]):
            at = ends + 1
            continue
        kept.append(words[at])
        at += 1
    return tuple(kept)

NOT = Word("not", "not", "PART", "RB", "not", 0)


def does(word: Word) -> bool:
    """Whether the word is a verb that says what somebody does or is. "Adore" has a capital in "I Adore You", and is part of a name."""
    return word.text.islower() and (word.pos == "AUX" or word.tag in ("VBZ", "VBP", "VBD"))


@functools.lru_cache(maxsize=4096)
def can_be_done(word: str) -> bool:
    from core.language.what_a_word_names import an_act_of

    return an_act_of(word) is not None


def can_say_what_is_done(word: Word) -> bool:
    """Whether the word may be a verb here, whatever the grammar took it for."""
    return word.pos in ("VERB", "AUX") or word.pos in ("NOUN", "ADJ") and word.text.islower() and can_be_done(word.root)

