"""Bound a detached nominal denial without relying on punctuation attachment."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def contrastive_apposition(anchor: Any) -> tuple[Any, Any, tuple[Any, ...]] | None:
    """Find a wholly delimited, negated alternative to an affirmative nominal."""
    sentence = anchor.sent
    if anchor.i + 3 >= sentence.end:
        return None
    opening, negation = anchor.doc[anchor.i + 1:anchor.i + 3]
    if opening.text != "," or negation.dep_ != "neg":
        return None
    closing = next((word for word in anchor.doc[negation.i + 1:sentence.end] if word.text == ","), None)
    if closing is None:
        return None
    phrase = tuple(anchor.doc[negation.i + 1:closing.i])
    # The surrounding relation denotes a nominal slot. The domain reader
    # proves the alternative's type, even when an identifier is tagged ADJ.
    alternatives = [word for word in phrase if word.head == anchor and word.dep_ == "appos"]
    if len(alternatives) != 1:
        return None
    alternative, = alternatives
    if negation.head not in (anchor, alternative) or any(
        word != alternative and (word.dep_ not in {"amod", "compound", "det", "nummod", "poss"}
                                 or word.head not in phrase)
        for word in phrase
    ):
        return None
    return opening, closing, phrase


def mask_apposition(
    request: str, opening: Any, closing: Any, original_offset: Callable[[int], int],
) -> str:
    """Preserve original offsets while independently reading the affirmative clause."""
    begin = original_offset(opening.idx)
    end = original_offset(closing.idx + len(closing.text))
    return request[:begin] + " " * (end - begin) + request[end:]
