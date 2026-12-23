"""Whose a figure in a reply is: a reading of hers, or a quantity of the thing she was asked about.

Her instruments have the names other things have. Energy, valence, fatigue and total pressure are readings of hers, and they
are words of physics, chemistry and medicine. LIVE 23 December 2026, on a question of fact: a figure beside "energy" was
replaced in her finished answer by her own reserve. "The total pressure is 1.00 atm" would have been sent as "0.44 atm", and
"the kinetic energy is 5.2 J" as "62.0 J".

A reading of hers is a bare fraction, and the sentence or the question says that it is hers. A number that counts something
or has a unit is no such reading, and neither is the energy of the photon.
"""
from __future__ import annotations

import re
from typing import Any

from core.language import english_grammar

__all__ = ["is_a_reading_of_hers"]

#: Readings whose names nothing but a machine has.
_ONLY_A_MACHINE_HAS = frozenset({"cpu_pressure", "memory_pressure", "operational_health", "substrate_energy", "substrate_focus"})
_MINE_OR_YOURS = (["1"], ["2"])


def _sentence_around(text: str, start: int, end: int) -> tuple[str, int]:
    before = max((match.end() for match in re.finditer(r"(?<=[.!?])\s+|\n", text[:start])), default=0)
    after = re.search(r"[.!?](?=\s|$)|\n", text[end:])
    return text[before:end + after.start() if after else len(text)], before


def _counts_or_measures(figure: Any) -> bool:
    """"5.2 J", "8 electrons", "30% of patients": the number belongs to a unit or to what it counts."""
    if figure.dep_ == "nummod" and figure.head.i > figure.i and figure.head.lower_ not in ("percent", "%"):
        return True
    last = figure
    if last.i + 1 < len(last.doc) and last.nbor().lower_ in ("%", "percent"):
        last = last.nbor()
    if last.i + 1 >= len(last.doc):
        return False
    following = last.nbor()
    if following.lower_ == "of":
        return True
    return following.pos_ in ("NOUN", "PROPN", "SYM", "X") and following.dep_ != "npadvmod" and not following.is_punct


def _said_to_be_whose(name: Any, words: range) -> bool | None:
    """True for "my energy" and "I'm at 0.3 energy", False for "the photon's energy", "kinetic energy" and "the energy of the
    gas", None where nothing says."""
    if name.dep_ in ("compound", "amod", "nmod") and name.head.i not in words:
        return False
    for child in name.children:
        if child.dep_ == "poss":
            return child.pos_ == "PRON" and child.morph.get("Person") in _MINE_OR_YOURS
    for child in name.children:
        if child.dep_ == "prep" and child.lower_ == "of":
            return any(one.pos_ == "PRON" and one.morph.get("Person") in _MINE_OR_YOURS for one in child.children)
    if name.dep_ == "pobj":
        verb = next((above for above in name.ancestors if above.pos_ in ("VERB", "AUX")), None)
        if verb is not None and any(child.dep_ == "nsubj" and child.morph.get("Person") == ["1"] for child in verb.children):
            return True
    if any(child.i not in words and child.dep_ in ("compound", "amod") for child in name.children):
        return False
    return None


def is_a_reading_of_hers(
    text: str, metric: str, name: tuple[int, int], figure: tuple[int, int], *, about_her: bool | None = None,
) -> bool:
    """Whether the figure is given as a reading of hers. ``about_her`` says whether the person asked about her, and None that
    it is not known: a bare figure is then taken as hers, as it always was."""
    sentence, at = _sentence_around(text, min(name[0], figure[0]), max(name[1], figure[1]))
    bare = metric in _ONLY_A_MACHINE_HAS or about_her is not False
    document = english_grammar.parse(sentence)
    if document is None:
        return bare and not re.match(r"\s*[^\W\d_]", text[figure[1]:])
    named = [word for word in document if at + word.idx < name[1] and at + word.idx + len(word) > name[0] and not word.is_punct]
    number = next((word for word in document if at + word.idx <= figure[0] < at + word.idx + len(word)), None)
    if not named or number is None:
        return bare
    if _counts_or_measures(number) and number.head not in named:
        return False
    whose = _said_to_be_whose(named[-1], range(named[0].i, named[-1].i + 1))
    return bare if whose is None else whose
