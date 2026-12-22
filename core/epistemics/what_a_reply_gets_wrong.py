"""What another party on its page has just said that a source of hers says otherwise of, with the sentence that does.

Each thing it said is held against passages of her library by her own reader of what a source says of a claim
(core/epistemics/what_a_source_says_of_it.py): the same act between the same things, and a part of it that is denied, or
is another year, another figure or another holder of the one place there is. A sum she works out for herself. A claim is held against it only where a
sentence of a source says otherwise and no source read beside it bears the claim out. Anything else is silence.

Until 21 December 2026 a year in the claim was set beside any year in a passage with the same leading words. On 40 plain
claims read against her library it held something against 6 of the 20 that were false, each time a sentence that did not
say otherwise ("The Golden Gate Bridge is described in Frommer's travel guide as ..."), and against 2 of the 20 that
were true. On the same 40 her reader held one of the false ones against it, by the sentence that dates it, and none of
the true ones. One article seldom says a thing in a sentence of its own, so she passes over most of what is wrong.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

__all__ = ["GroundedContradiction", "factcheck_reply", "passages_on", "what_it_names"]

logger = logging.getLogger("Aura.WebInterlocutor.Factcheck")

#: Passages on a claim: each a dict with at least {text, source}.
CorpusSearch = Callable[[str, int], list[dict[str, Any]]]
#: Documents her library's search gives for a claim, beside those titled by what the claim names.
_FOUND = 3


@dataclass
class GroundedContradiction:
    interlocutor_claim: str
    counter_evidence: str
    source: str
    signal: str = "her source says otherwise"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def what_it_names(claim: str) -> list[str]:
    """What a claim speaks of, as an article would be titled: each noun of it with what narrows it."""
    from core.language.english_grammar import parse

    read = parse(claim)
    names: list[str] = []
    for chunk in read.noun_chunks if read is not None else ():
        words = [word for word in chunk if word.dep_ not in ("det", "poss", "nummod") and word.pos_ not in ("PRON", "DET", "NUM")]
        if words:
            names += [" ".join(word.text for word in words),
                      " ".join([*(word.text for word in words[:-1]), words[-1].lemma_])]
    return list(dict.fromkeys(names))


def passages_on(claim: str, limit: int = _FOUND) -> list[dict[str, Any]]:
    """What her library holds on a claim: the articles titled by what it names, and those its search finds."""
    from core.knowledge.local_corpus import get_local_corpus_store

    library = get_local_corpus_store()
    if not library.has_documents():
        return []
    names = what_it_names(claim)
    own = {name.casefold(): name for name in names}
    found = {hit.doc_id: hit for family in library.titled_many(names).values() for hit in family if hit.title.casefold() in own}
    found.update((hit.doc_id, hit) for hit in library.search(claim, limit))
    return [{"text": library.body(hit.doc_id), "source": hit.source, "title": hit.title} for hit in found.values()]


def factcheck_reply(reply: str, *, corpus_search: CorpusSearch = passages_on, within_s: float = 60.0) -> list[GroundedContradiction]:
    """What ``reply`` says that a source says otherwise of, in the order it was said. What is not read ``within_s`` is
    left unread. Read off the event loop: her grammar may load."""
    from core.epistemics.what_a_sentence_says import what_is_claimed
    from core.epistemics.what_a_source_says_of_it import what_a_source_says_of_it
    from core.language.what_she_is_asked_to_do import sentences_of
    from core.reasoning.mechanisms import arithmetic_equality_terms, arithmetic_equality_values

    held_against: list[GroundedContradiction] = []
    until = time.monotonic() + within_s
    for claim in sentences_of(reply):
        if time.monotonic() >= until:
            break
        if (sides := arithmetic_equality_terms(claim)) is not None and (values := arithmetic_equality_values(sides)) is not None:
            if values[0] != values[1]:
                held_against.append(GroundedContradiction(claim, f"{sides[0]} = {values[0]}.", "her own calculation"))
            continue
        if what_is_claimed(claim) is None:
            continue
        try:
            passages = corpus_search(claim, _FOUND) or []
        except (RuntimeError, OSError, TypeError, ValueError) as exc:
            logger.debug("Her library could not be searched for a claim: %s", exc)
            continue
        read = [(*what_a_source_says_of_it(claim, str(one.get("text") or "")), one) for one in passages]
        if any(says == "holds" for says, _sentence, _one in read):
            continue
        against = next(((sentence, one) for says, sentence, one in read if says == "refuted" and sentence), None)
        if against is not None:
            sentence, one = against
            held_against.append(GroundedContradiction(
                claim, " ".join(sentence.split()), str(one.get("source") or one.get("title") or "local_corpus")))
    return held_against
