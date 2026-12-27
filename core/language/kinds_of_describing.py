"""What sort of thing a describing word says: how big, how old, what shape or color, where from, what it is made of or for.

WordNet ties "large" to size and "archaic", through "old", to age. "Congolese" pertains to a country, "circular" comes from a shape, "wool"
is a material and "typing" something done. A word that says none of these says what somebody thinks of the thing. Nothing here lists words:
the sorts are named, and what belongs to each is looked up.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Iterable

from core.language.what_a_word_names import _all_above, is_a

__all__ = ["SORTS", "THOUGHT_OF_IT", "may_be_what_it_is_made_of", "says_how_good", "sort_of_describing"]

THOUGHT_OF_IT = "thought"
#: Each sort and the nouns WordNet keeps it under.
_UNDER = {
    "size": ("size", "dimension", "stature"), "age": ("age", "oldness"), "shape": ("shape",), "color": ("color", "hue"), "origin": ("location", "island", "inhabitant"),
    "material": ("material", "fabric", "metal", "substance", "solid"), "purpose": ("activity",),
}
SORTS = (THOUGHT_OF_IT, *_UNDER)
#: How many of a word's meanings, the most often met first, are asked.
_USUAL = 2
#: The ties of an adjective in WordNet's data: to what it is a value of, to one like it, to the noun it is about, and to one it is made from.
_VALUE_OF, _LIKE, _ABOUT, _MADE_FROM = b"=", b"&", b"\\", b"+"


def _is_one(senses: Iterable[int], sort: str) -> bool:
    from core.language.what_a_word_names import _nouns

    # By what "material" most often means: it is also what a book is written from, and a secret would be one.
    nouns = _nouns()
    roots = {at for name in _UNDER[sort] for at in nouns.senses(name)[:1 if sort == "material" else None]} if nouns else set()
    return any(roots & _all_above(sense) for sense in senses)


def _names_a(words: Iterable[str], sort: str) -> bool:
    """Whether one of ``words`` is, as most often met, of the sort: the "wood" in what "wooden" is said to mean."""
    from core.language.what_a_word_names import _nouns

    return (nouns := _nouns()) is not None and any(_is_one(nouns.senses(word)[:1], sort) for word in words)


def _by_its_ties(word: str) -> str | None:
    """The sort an adjective's usual meanings put it in, by what WordNet ties each to. None where WordNet has no such adjective."""
    from core.language.what_a_word_names import _of_degree

    parts = _of_degree()
    if not parts or not (senses := parts[0][0].senses(word.replace("-", "_")) or parts[0][0].senses(word)):
        return None
    return next((sort for sense in senses[:_USUAL] if (sort := _of_one_meaning(sense)) != THOUGHT_OF_IT), THOUGHT_OF_IT)


def _of_one_meaning(sense: int) -> str:
    from core.language.what_a_word_names import _of_degree

    adjectives = _of_degree()[0][0]
    values = list(adjectives.points_at(sense, _VALUE_OF, b"n"))
    if not values:
        values = [value for pos in (b"a", b"s") for near in adjectives.points_at(sense, _LIKE, pos) for value in adjectives.points_at(near, _VALUE_OF, b"n")]
    about, of = adjectives.points_at(sense, _ABOUT, b"n"), adjectives.points_at(sense, _MADE_FROM, b"n")
    said = set(re.findall(r"[a-z]+", adjectives.definition_at(sense)))
    if "color" in said or _is_one(values, "color"):
        return "color"
    for sort in ("size", "age"):
        if _is_one(values, sort):
            return sort
    if _is_one([*about, *of], "origin"):
        return "origin"
    if _is_one([*about, *of], "shape") or said & {"shape", "shaped"}:
        return "shape"
    if _is_one([*about, *of], "material") or "made" in said and _names_a(said, "material"):
        return "material"
    if not values and _names_a_time(adjectives.definition_at(sense)):
        return "age"  # "belonging to the Middle Ages"
    return "size" if "size" in said and not values else THOUGHT_OF_IT


def _names_a_time(definition: str) -> bool:
    """Whether a meaning says what time a thing belongs to: the thing said right after "belonging to" or "relating to"."""
    from core.language.what_a_word_names import names_a_kind_of, one_of_them

    told = re.search(r"\b(?:belonging|relating|existing)\b.*?\b(?:to|in)\b (.*?)(?:;|,|\bbefore\b|$)", definition)
    return told is not None and any(names_a_kind_of(one, "time_period") or names_a_kind_of(one, "time") for word in re.findall(r"[a-z]+", told[1].lower()) for one in {word, one_of_them(word) or word})


@functools.lru_cache(maxsize=4096)
def says_how_good(word: str) -> bool:
    """Whether the word puts a thing somewhere between the ends of a quality, as "good", "ugly" and "obnoxious" do and "military" does not."""
    from core.language.what_a_word_names import _of_degree

    parts = _of_degree()
    adjectives = parts[0][0] if parts else None
    sense = next(iter(adjectives.senses(word.lower())), None) if adjectives else None
    if sense is None:
        return False
    near = (sense, *(one for pos in (b"a", b"s") for one in adjectives.points_at(sense, _LIKE, pos)))
    return any(is_a(value, "quality") for one in near for value in adjectives.points_at(one, _VALUE_OF, b"n"))


def may_be_what_it_is_made_of(word: str) -> bool:
    """Whether the word names a material in one of its two most usual meanings, whatever else it is: stone and bronze are colors too."""
    from core.language.what_a_word_names import _nouns

    nouns = _nouns()
    return nouns is not None and any(_is_one([sense], "material") or "material" in nouns.definition_at(sense).split() for sense in nouns.senses(word.lower())[:_USUAL])


@functools.lru_cache(maxsize=4096)
def sort_of_describing(word: str) -> str | None:
    """The sort of thing ``word`` says of what it stands before; None where nothing here knows the word."""
    from core.language.what_a_word_names import _nouns, _verbs, one_of_them

    word = word.lower()
    nouns, verbs = _nouns(), _verbs()
    if nouns is None or verbs is None:
        return None
    if word.endswith("ing") and len(word) > 5 and any(verbs.senses(one) for one in (word[:-3], f"{word[:-3]}e", word[:-4])):
        # What a thing is for. "Driving rain" has an adjective of its own, and "a driving car" has not.
        return "purpose"
    named = nouns.senses(word.replace("-", "_"))[:1]
    if _is_one(named, "color"):
        return "color"
    found = _by_its_ties(word)
    if found == THOUGHT_OF_IT and (led := word.split("-", 1)[0]) != word and (first := _by_its_ties(led)) in ("age", "size"):
        # An old-fashioned hat is said to be out of fashion: how old it is, by the word it begins with.
        return first
    if found is None and _is_one(nouns.senses(word)[:_USUAL], "age"):
        return "age"
    if found in (None, THOUGHT_OF_IT) and (_is_one(named, "material") or named and "material" in nouns.definition_at(named[0]).split()):
        return "material"
    if found is not None:
        return found
    for ending, sort in (("sized", "size"), ("size", "size"), ("shaped", "shape"), ("like", "")):
        stem = word[:-len(ending)].strip("-")
        if word.endswith(ending) and len(stem) > 1:
            return sort or ("shape" if one_of_them(stem) and _is_one(nouns.senses(stem), "shape") else None)
    return next((sort for sort in ("purpose", "shape") if _is_one(named, sort)), None)
