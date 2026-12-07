"""Bind an explicitly named inquiry to its registered source owner."""

from __future__ import annotations

import hashlib
import time
from typing import Any

from core.cognition.what_each_input_is import (
    ReferenceFrame,
    ReferenceObservation,
    _source_qualified_inquiry,
    held_in,
    what_each_input_is,
)
from core.conversation.our_shared_past import SharedPastScope, current_shared_past_scope
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.language.english_grammar import parse
from core.runtime.argument_types import ArgumentType, InquiryContent
from core.runtime.inquiry_source_contract import InquirySource
from core.runtime.named_referents import name_key


def _source_name_matches(mention: str, label: str) -> bool:
    if name_key(mention) == name_key(label):
        return True

    # A second-person possessive licenses a reference by resource type.
    # Keep every expressed restriction. "Your library" can refer to the
    # owned Local Reference Library, while "your audio library" cannot.
    phrase, title = parse(mention), parse(label)
    if phrase is None or title is None:
        return False
    spans, labels = tuple(phrase.sents), tuple(title.sents)
    if len(spans) != 1 or len(labels) != 1:
        return False
    head, named = spans[0].root, labels[0].root
    if head.pos_ != "NOUN" or head.lemma_.casefold() != named.lemma_.casefold():
        return False
    possessors = [word for word in head.children if word.dep_ == "poss"]
    if len(possessors) != 1 or "2" not in possessors[0].morph.get("Person"):
        return False
    expressed = {word.lemma_.casefold() for word in head.subtree if word.i != head.i and word not in possessors}
    observed = {word.lemma_.casefold() for word in named.subtree if word.i != named.i}
    return expressed <= observed


def _active_scope() -> SharedPastScope | None:
    scope, custody = current_shared_past_scope(), current_turn_evidence_custody()
    if (scope is None or custody is None or not scope.principal_surface or scope.session_id != custody.session_id
            or not custody.admits_current_execution()):
        return None
    return scope


def bind_registered_inquiry_arguments(
    owner: Any, form: type, request: str, *, scope: SharedPastScope | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Read from an observed catalog, leaving unmatched source requests open.

    The caller checks current capability registration and read scope. The
    exact conversational scope is inherited from request custody unless an
    already authenticated owner supplies it directly.
    """
    provider = getattr(owner, "inquiry_sources", None)
    if not callable(provider):
        return None, ""
    contracts = [(name, rule) for name, info in form.model_fields.items() for rule in info.metadata
                 if isinstance(rule, InquiryContent) and rule.source_identity is not None]
    if len(contracts) != 1:
        return None, ""
    (field, contract), = contracts
    observations = held_in(request)
    reading = _source_qualified_inquiry(request, observations, hashlib.sha256(request.encode()).hexdigest())
    if reading is None:
        return None, ""
    relation, topic, _ = reading
    if relation is None or topic is None:
        return None, ""
    mention, predicate, preposition = relation

    # The resource contract decides which grammatical relation it owns.
    if preposition:
        accepted = (preposition == getattr(owner, "inquiry_locator", None)
                    and predicate in getattr(owner, "inquiry_locator_predicates", ()))
    else:
        accepted = predicate == getattr(owner, "inquiry_source_predicate", None)
    if not accepted:
        return None, ""
    sources = tuple(source for source in provider() if isinstance(source, InquirySource))
    matched = {item for item in sources if _source_name_matches(mention, item.label)}
    if not matched:
        return None, ""
    if len(matched) != 1:
        return None, "The named inquiry source is ambiguous in the active catalog"
    source, = matched
    if source.identity != contract.source_identity:
        return None, ""
    if not source.available:
        return None, "The named inquiry source is registered but its collection could not be read"
    scope = scope if scope is not None else _active_scope()
    if scope is None or not scope.principal_id or not scope.session_id:
        return None, "The named inquiry source needs an authenticated turn scope"

    now = time.time()
    witnessed = ReferenceObservation(source.identity, ArgumentType.INQUIRY_SOURCE, mention,
                                     scope.principal_id, scope.session_id, now, frozenset({source.root}),
                                     inquiry_predicate=predicate, inquiry_preposition=preposition)
    frame = ReferenceFrame(scope.principal_id, scope.session_id, now, (witnessed,))
    bound = what_each_input_is(form, observations, said=request, finds_out=True, references=frame,
                               near=lambda *_: {}, order=lambda *_: None)
    query = bound.came_from.get(field)
    if not bound.ready or query is None or query.inquiry_source != witnessed:
        return None, "The named source and complete query could not both be bound"
    extra = dict(source.parameters)
    if extra.keys() & bound.given.keys():
        return None, "The inquiry conflicts with the active source's scope"
    return bound.given | extra, ""
