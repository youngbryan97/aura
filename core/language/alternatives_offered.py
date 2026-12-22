"""The things somebody offers a choice between: "tea or coffee", "the ocean or the mountains", "jazz, folk or blues".

Read from the grammar: names or noun phrases joined by "or", where the one who is to choose is the one spoken to. That is
an order whose doer is left out ("choose one: tea or coffee"), a question whose subject is "you" ("would you rather have
tea or coffee?"), or nothing but the things themselves ("tea or coffee?"). "Is Paris or London bigger?" asks about the two
of them and offers neither. Whether a preference is what is asked for is not read here (core/language/her_view.py).

Things only. "Watch a film or listen to music" offers two acts, and "should I take the train or drive" is somebody else's
to decide.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from core.language.english_grammar import parse
from core.language.typography import quotation_spans

__all__ = ["Offer", "alternatives_offered"]

ORDERED, ASKED, NAMED = "ordered", "asked", "named"

_A_THING = ("NN", "NNS", "NNP", "NNPS", "VBG")


@dataclass(frozen=True)
class Offer:
    #: What is offered, in the asker's words and order.
    things: tuple[str, ...]
    #: How it is put to her: an order ("pick one: rain or snow"), a question ("do you like chess or go"), which may be
    #: after what she did or does and not what she would rather, or only the things ("tea or coffee?").
    put_as: str


def _joined(first: Any) -> list[Any]:
    """``first`` and what goes on from it, where the last of them is joined by "or"."""
    joined = [first]
    while (after := next((child for child in joined[-1].children if child.dep_ == "conj"), None)) is not None:
        joined.append(after)
    if len(joined) < 2:
        return []
    joins = [child.lemma_.lower() for one in joined for child in one.children if child.dep_ == "cc"]
    return joined if joins and set(joins) == {"or"} else []


def _phrase(head: Any) -> str:
    """The words of one of them: its own, without the article or what it is joined to."""

    def own(token: Any) -> Iterator[Any]:
        for child in token.children:
            if child.dep_ not in ("cc", "conj", "punct", "det", "advmod") and child.dep_ != "appos":
                yield from own(child)
        yield token

    words = sorted(own(head), key=lambda token: token.i)
    return " ".join("".join(token.text_with_ws for token in words).split())


def _put_to_her_as(first: Any) -> str:
    """How the one spoken to is given the choice that begins with ``first``; "" where it is not theirs."""
    if first.dep_ == "ROOT":
        return NAMED
    verb = next((token for token in first.ancestors if token.pos_ in ("VERB", "AUX")), None)
    while verb is not None:
        subject = next((child for child in verb.children if child.dep_ in ("nsubj", "nsubjpass")), None)
        if subject is not None:
            return ASKED if subject.morph.get("Person") == ["2"] and first not in subject.subtree else ""
        if verb.dep_ not in ("xcomp", "conj"):
            return ORDERED if verb.tag_ == "VB" and first.dep_ not in ("nsubj", "nsubjpass") else ""
        verb = verb.head
    return ""


def alternatives_offered(text: str) -> Offer | None:
    """The choice a person offers her; None where the message offers none."""
    said = " ".join(str(text or "").split())
    document = parse(said) if said else None
    if document is None:
        return None
    quoted = quotation_spans(said)
    for token in document:
        if token.dep_ == "conj" and token.head.tag_ in _A_THING or token.tag_ not in _A_THING:
            continue
        joined = _joined(token)
        if (joined and all(one.tag_ in _A_THING for one in joined) and (put_as := _put_to_her_as(token))
                and not any(start <= one.idx < stop for one in joined for start, stop in quoted)):
            return Offer(tuple(dict.fromkeys(_phrase(one) for one in joined)), put_as)
    return None
