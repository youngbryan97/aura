"""Which spoken comparisons describe a point and which describe a set?"""
from __future__ import annotations

import re

# Direction of truth immediately below, at, above the stated boundary.
RELATIONS = {
    "at least": (">=", "011"), "no less than": (">=", "011"),
    "at most": ("<=", "110"), "no more than": ("<=", "110"), "no greater than": ("<=", "110"),
    "more than": (">", "001"), "greater than": (">", "001"), "above": (">", "001"), "over": (">", "001"),
    "less than": ("<", "100"), "below": ("<", "100"), "under": ("<", "100"),
    "fewer than": ("<", "100"), "no fewer than": (">=", "011"), "up to": ("<=", "110"),
    "exactly": ("==", "010"), "equal to": ("==", "010"),
}

# In a passage, a bare value marks a point only in an affirmative observation.
# Keep punctuation between sentences distinct from a number's decimal point.
_PHRASE = re.compile(r"(?<!\d)\.|\.(?!\d)|[;?!]")
_VALUE = re.compile(r"(?<!\w)[+−-]?[0-9]+(?:[./][0-9]+)?\b|\bhow (?:much|many)\b")
_PREFIX = re.compile(
    r"\b(?P<op>" + "|".join(sorted(RELATIONS, key=len, reverse=True)) + r")\s*$"
)
_APPROXIMATE = re.compile(
    r"\b(?:about|nearly|roughly|almost|approximately|around|somewhere near|close to|"
    r"between|more or less|just over|just under|at (?:a )?(?:minimum|maximum))\s*$"
)
_TAIL = re.compile(r"\b(?:or (?:more|less|fewer|so|above|below)|at (?:least|most)|give or take)\b")
_UNASSERTED = re.compile(
    r"\b(?:never|not|cannot|neither|nor|without|no|might|maybe|possibly|probably|suppose|unless)\b|n['’]t\b"
)
_MODAL = re.compile(r"\b(?:may|could|would|should|can)\b")
_NOUN_CONTEXT = re.compile(r"\b(?:a|the|each|every|per|one|\d+) $")


def unasserted_observation(text: str, *, question: bool = False) -> bool:
    """Identify explicit polarity and modality that withhold an observation."""
    normalized = text.casefold()
    return bool(_UNASSERTED.search(normalized)) or not question and any(
        modal[0] != "can" or not _NOUN_CONTEXT.search(normalized[:modal.start()])
        for modal in _MODAL.finditer(normalized)
    )


def require_point_observations(text: str) -> None:
    """Reject non-singletons before any frame can turn them into training points.

    The same comparison carries the same truth table in counting and in
    observation problems. Uncertain readings and denied propositions supply
    no equalities, even when their words recur in every case.
    """
    normalized = " ".join(text.casefold().split())
    start = 0
    for stop in (*_PHRASE.finditer(normalized), None):
        sentence = normalized[start:stop.start() if stop else None]
        start = stop.end() if stop else len(normalized)
        quantities = tuple(_VALUE.finditer(sentence))
        if not quantities:
            continue
        question = stop is not None and stop[0] == "?"
        if unasserted_observation(sentence, question=question):
            raise ValueError("A denied or hypothetical quantity is not an observed value.")
        previous = 0
        for index, quantity in enumerate(quantities):
            before = sentence[previous:quantity.start()]
            after = sentence[quantity.end():quantities[index + 1].start() if index + 1 < len(quantities) else None]
            previous = quantity.end()
            if _APPROXIMATE.search(before) or _TAIL.search(after):
                raise ValueError("An approximate value or range cannot supply an exact observation.")
            if match := _PREFIX.search(before):
                if RELATIONS[match["op"]][1] != "010" or _PREFIX.search(before[:match.start()]):
                    raise ValueError("A bound cannot supply an exact observation.")
