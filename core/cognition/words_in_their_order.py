"""Which of several phrases has its describing words in the right order: "a lovely old leather bag" and not "a leather old lovely bag".

A text may show the order by phrases that keep it, as somebody would who made up a language of their own, and then what they show is all
that counts (core/reasoning/an_order_from_examples.py). Where a text shows none, the order is English's, as the article on adjectives in her
library states it (core/language/order_of_describing.json). What sort a word is of is looked up (core/language/kinds_of_describing.py).
"""
from __future__ import annotations

import functools
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from core.language.options_offered import Offered, options_offered

__all__ = ["RightlyOrdered", "asked_which_order"]

_STATED = Path(__file__).resolve().parents[1] / "language" / "order_of_describing.json"
_SHOWN = re.compile(r"\((\d{1,4})\)\s*([^()\n]+?)\s*(?=\(\d{1,4}\)|\n|$)")


@dataclass(frozen=True, slots=True)
class RightlyOrdered:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@functools.lru_cache(maxsize=4096)
def _sorts(phrase: str) -> tuple[str, ...] | None:
    """The sorts of the words that describe the thing ``phrase`` ends on, in their order. None where one of them is not known."""
    from core.language.kinds_of_describing import may_be_what_it_is_made_of, sort_of_describing
    from core.language.what_a_word_names import one_of_them

    words = [word for word in re.findall(r"[a-z][a-z'-]*", phrase.lower()) if word not in ("a", "an", "the")]
    if len(words) < 2:
        return None
    # A thing may have a name of two words: a trash can, a car key, a fire extinguisher.
    thing = 2 if len(words) > 2 and (one_of_them(" ".join(words[-2:])) or one_of_them("".join(words[-2:]))) else 1
    while len(words) - thing > 1 and sort_of_describing(words[-thing - 1]) is None:
        thing += 1
    found = [sort_of_describing(word) for word in words[:-thing]]
    if found.count("color") > 1:
        # A thing has one color: in "a grey stone hut" the stone is what it is made of.
        made = [at for at, sort in enumerate(found) if sort == "color" and may_be_what_it_is_made_of(words[at])]
        if len(made) == 1:
            found[made[0]] = "material"
    return None if None in found or not found else tuple(one for one in found if one)


def _shown_in(text: str) -> tuple[tuple[int, int], list[str]] | None:
    """Phrases a text numbers one after the other in a line, and where they stand."""
    hits = list(_SHOWN.finditer(text))
    run = [hit for at, hit in enumerate(hits) if int(hit[1]) == at + 1]
    return ((run[0].start(), run[-1].end()), [hit[2].strip(" ,.;") for hit in run]) if len(run) > 1 else None


def _speaks_of_the_order(sentence: str) -> bool:
    """Whether a sentence is about the order of describing words, and calls it right."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import names_a_kind_of, opposites

    read = parse(" ".join(sentence.split()))
    if read is None:
        return False
    nouns = {one.lemma_.lower() for one in read if one.pos_ in ("NOUN", "PROPN", "ADJ")}
    about = any(names_a_kind_of(noun, "modifier") for noun in nouns) and any(names_a_kind_of(noun, "ordering") or names_a_kind_of(noun, "order") for noun in nouns)
    wrong = (opposites("correct") or frozenset()) | (opposites("right") or frozenset())
    return about and not any(one.lemma_.lower() in wrong or one.dep_ == "neg" for one in read)


@functools.cache
def _of_english() -> tuple[str, ...]:
    return tuple(json.loads(_STATED.read_text(encoding="utf-8"))["order"])


def _in_order(phrases: Sequence[str], shown: Sequence[str]) -> list[bool] | None:
    from core.reasoning.an_order_from_examples import Order

    rows = [_sorts(phrase) for phrase in phrases]
    if any(row is None for row in rows):
        return None
    if shown:
        order = Order.shown_by([row for one in shown if (row := _sorts(one)) is not None])
        kept = [order.keeps(row) for row in rows if row] if order else [None]
        # A phrase the examples say too little of is not one they show to be right. That none is right takes knowing it of each.
        return [one is True for one in kept] if True in kept or None not in kept else None
    order = Order.shown_by([_of_english()])
    kept = [order.keeps(row) is True for row in rows if row] if order else []
    return kept if kept.count(True) == 1 else None


def _said_as_asked(offered: Offered, right: Sequence[str], asks_for_one: bool) -> str | None:
    if not right:
        none = [one.label for one in offered.options if re.match(r"\s*none\b", one.says, re.IGNORECASE)]
        return none[0] if len(none) == 1 else None
    return (f"({right[0]})" if len(right) == 1 else None) if asks_for_one else "".join(right)


@functools.lru_cache(maxsize=8)
def asked_which_order(text: str) -> RightlyOrdered | None:
    """Which of the phrases a text offers keep the order of describing words it asks about; None where it asks something else, or where the
    order of one of them is not known."""
    if (offered := options_offered(text)) is None or not re.search(r"\border|sequence|arrange", text, re.IGNORECASE):
        return None
    shown = _shown_in(text[:offered.span[0]])
    before = text[:shown[0][0]] if shown else ""
    asking = text[shown[0][1] if shown else 0:offered.span[0]].strip()
    asks = asking[:asking.index("?") + 1] if "?" in asking else asking
    if not _speaks_of_the_order(asks) or shown and not _speaks_of_the_order(before):
        return None
    phrases = [one for one in offered.options if not re.match(r"\s*none\b", one.says, re.IGNORECASE)]
    several = bool(re.search(r"\ball\b", text[text.index(asking):], re.IGNORECASE)) or len(phrases) < len(offered.options)
    kept = _in_order([one.says for one in phrases], shown[1] if shown else ())
    if kept is None:
        return None
    said = _said_as_asked(offered, [one.label for one, right in zip(phrases, kept, strict=True) if right], not several)
    start = text.index(asks)
    how = f"The order was worked out from {len(shown[1])} phrases that keep it." if shown else "English puts what somebody thinks of a thing first, then its size, age, shape, color, origin, material and purpose."
    return RightlyOrdered((((start, start + len(asks)), said),), how) if said else None
