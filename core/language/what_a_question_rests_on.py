"""Whether a question can be worked out by itself, or speaks of what the rest of a message tells of.

"Let m and M be the least and the greatest value of that. Find mM." asks for a product, and worked out by itself it comes to nothing but
"mM" again. "The sign [x] stands for the greatest whole number up to x. What is [-1.2]?" gives brackets a meaning, and worked out by
itself it comes to the wrong number. A letter or a sign that is told of in one sentence means the same in the next.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

__all__ = ["speaks_of_what_is_told", "tells_something"]

_IN_SIGNS = re.compile(r"\$\$.+?\$\$|\$[^$]+\$|\\\[.+?\\\]|\\\(.+?\\\)", re.DOTALL)
_COMMAND = re.compile(r"\\[A-Za-z]+")
#: Signs with no meaning that everybody gives them: what they stand for is told where they are used.
_GIVEN_A_MEANING = frozenset("[]|@#&~⌊⌋⌈⌉<>◇△□★∗⊕⊗")


def _spoken_of(text: str) -> tuple[set[str], set[str]]:
    """The letters that stand for something in ``text``, and the signs in it."""
    letters: set[str] = set()
    signs: set[str] = set()
    for part in _IN_SIGNS.findall(text):
        inside = _COMMAND.sub(" ", re.sub(r"^(?:\$\$?|\\[\[(])|(?:\$\$?|\\[\])])$", "", part))
        letters |= set(re.findall(r"[A-Za-z]", inside))
        signs |= set(inside) & _GIVEN_A_MEANING
    outside = _IN_SIGNS.sub(" ", text)
    letters |= set(re.findall(r"(?<![\w'’.])[A-Za-z](?![\w'’]|\.[A-Za-z])", outside)) - {"a", "A", "I"}
    signs |= set(outside) & _GIVEN_A_MEANING
    return letters, signs


def tells_something(sentence: str) -> bool:
    """Whether a sentence that is put as an order says that something is so: "Let p be the least of them", "Suppose y is negative".

    What is so is a clause with a subject of its own inside the order. "Tell me what y is" has one too, and asks: its clause has a
    word in it that stands for what is wanted.
    """
    from core.language.english_grammar import parse

    # A formula is one name to the grammar, whatever signs it is written in.
    document = parse(_IN_SIGNS.sub("Q", sentence))
    if document is None:
        return False
    return any(
        inside.dep_ in ("ccomp", "advcl") and any(one.dep_ in ("nsubj", "nsubjpass", "expl") for one in inside.children)
        and not any(one.tag_ in ("WP", "WDT", "WRB", "WP$") for one in inside.subtree)
        for root in document if root.head == root for inside in root.children
    )


def speaks_of_what_is_told(question: str, told: Sequence[str]) -> bool:
    """Whether a letter or a sign of ``question`` is one that something in ``told``, the sentences that ask nothing, speaks of too."""
    letters, signs = _spoken_of(question)
    if not letters and not signs:
        return False
    return any(letters & others or signs & marks for others, marks in map(_spoken_of, told))
