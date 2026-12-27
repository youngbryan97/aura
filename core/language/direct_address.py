"""Expose the grammatical shell around a direct modal request."""
from __future__ import annotations

from typing import Any

from core.language.what_she_is_asked_to_do import denied_predicates, directed_predicates


def direct_modal_shells(document: Any) -> frozenset[int]:
    """Identify modal auxiliaries and listener pronouns in admitted requests.

    The content and all other modifiers stay available to the consumer.
    An interrogative about the act, quote, report, or denial supplies no
    request shell.
    """
    directed = directed_predicates(document)
    denied = denied_predicates(document)
    shells = set()
    for sentence in document.sents:
        predicate = sentence.root
        if predicate.i not in directed or any(sentence.start <= index < sentence.end for index in denied):
            continue
        listeners = tuple(child for child in predicate.children
                          if child.dep_ == "nsubj" and child.tag_ == "PRP" and child.lemma_.lower() == "you")
        modals = tuple(child for child in predicate.children if child.dep_ == "aux" and child.tag_ == "MD")
        if len(listeners) != 1 or len(modals) != 1:
            continue
        listener, = listeners
        modal, = modals
        if modal.i < listener.i < predicate.i and set(listener.subtree) == {listener}:
            shells.update((modal.i, listener.i))
    return frozenset(shells)
