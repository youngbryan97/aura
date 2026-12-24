"""What an adjective measures, and towards which end of it: "tall" is much stature or height, "cheap" is little price.

WordNet ties an adjective to what it is a value of ("old" and "young" to age), and says in its definition which end it stands for: "high in
stature", "relatively low in price", "of comparatively little physical weight". The few words below are the ones those definitions put an
end in. They are read there and nowhere else, so nothing here knows any adjective.
"""
from __future__ import annotations

import functools
import re

__all__ = ["measured_by", "measures"]

_LITTLE = frozenset({"low", "little", "small", "less", "below", "lacking", "wanting", "limited", "early", "before", "without", "short", "near"})
_MUCH = frozenset({"high", "great", "greater", "above", "large", "long", "much", "over", "advanced", "after", "excess"})
_TURNED = frozenset({"not", "neither", "no", "free"})
_VALUE_OF, _NEAR = b"=", b"&"


def _end_said(definition: str) -> int:
    """1 where ``definition`` says much of it, -1 where it says little."""
    turned = False
    for word in re.findall(r"[a-z]+", definition):
        if word in _TURNED:
            turned = True
        elif word in _LITTLE or word in _MUCH:
            return -1 if (word in _LITTLE) != turned else 1
        elif turned and (said := _end_of(word)):
            return -said
    return -1 if turned else 1


@functools.lru_cache(maxsize=1024)
def _end_of(adjective: str) -> int:
    """The end ``adjective`` stands for by its first sense, where that one is defined by no other adjective turned round. 0 for no word."""
    from core.language.what_a_word_names import _of_degree

    if not (parts := _of_degree()) or not (senses := parts[0][0].senses(adjective)):
        return 0
    said = parts[0][0].definition_at(senses[0])
    return 0 if _TURNED & set(said.split()) else _end_said(said)


@functools.lru_cache(maxsize=2048)
def measures(adjective: str) -> tuple[tuple[frozenset[str], int], ...]:
    """What each sense of ``adjective`` measures, by the nouns that name it, with 1 where it is much of that and -1 where little."""
    from core.language.what_a_word_names import _nouns, _of_degree

    parts, nouns = _of_degree(), _nouns()
    if not parts or nouns is None:
        return ()
    adjectives, found = parts[0][0], []
    for sense in adjectives.senses(adjective.lower()):
        said = adjectives.definition_at(sense)
        of, end = adjectives.points_at(sense, _VALUE_OF, b"n"), _end_said(said)
        if not of:
            # "Chilly" is kept beside "cold", and stands for the end that does.
            for near in (*adjectives.points_at(sense, _NEAR, b"a"), *adjectives.points_at(sense, _NEAR, b"s")):
                if beside := adjectives.points_at(near, _VALUE_OF, b"n"):
                    of, end = [*of, *beside], _end_said(adjectives.definition_at(near))
        named = {word for one in of for word in nouns.words_at(one)}
        # "high in price", "having a high price"
        named |= {word for hit in re.findall(r"\bin ([a-z]+)|\b(?:high|low|great|little) (?!in\b)([a-z]+)", said) for word in hit if word and nouns.senses(word)}
        if named:
            found.append((frozenset(named), end))
    return tuple(found)


def _place_of(adjective: str, names: frozenset[str]) -> int | None:
    """Which of its senses, by how often they are met, first measures one of ``names``."""
    return next((at for at, (named, _) in enumerate(measures(adjective)) if named & names), None)


@functools.lru_cache(maxsize=2048)
def measured_by(adjective: str, names: frozenset[str]) -> int:
    """1 where ``adjective`` is much of what one of ``names`` names, -1 where little, 0 where it measures none of them.

    A word has far senses in which it measures almost anything: a "heavy" sleep is a deep one, and a "small" child a young one. So one of its
    first two senses has to, or the first sense of its opposite: "short" is of the height as "tall" is."""
    from core.language.what_a_word_names import opposites

    at = _place_of(adjective, names)
    if at is None or at > 1 and not any(_place_of(other, names) == 0 for other in opposites(adjective) or ()):
        return 0
    return measures(adjective)[at][1]
