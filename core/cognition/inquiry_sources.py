"""Bind an explicitly named inquiry to its registered source owner."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any

from core.cognition.what_each_input_is import (
    ReferenceFrame,
    ReferenceObservation,
    _A_QUESTION,
    _in_plain_words,
    _read_as_asked,
    _source_qualified_inquiry,
    _written_in,
    requested_predicates,
    the_verbs_asked_of_her,
    held_in,
    what_each_input_is,
)
from core.conversation.our_shared_past import SharedPastScope, current_shared_past_scope
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.language.english_grammar import parse
from core.runtime.argument_types import ArgumentType, InquiryContent
from core.runtime.inquiry_source_contract import InquirySource
from core.runtime.named_referents import name_key


@dataclass(frozen=True, slots=True)
class _OwnedSourceDescription:
    name: str
    kind: str
    modifiers: frozenset[str]


def _owned_source_description(mention: str) -> _OwnedSourceDescription | None:
    """Read a nominal source restricted to a resource held by the addressee."""
    # The source originally filled a nominal slot in the clause. Keep that
    # constraint when reading the detached span, where a noun like “books”
    # can otherwise be read as a finite verb.
    phrase = parse("in " + mention)
    spans = tuple(phrase.sents) if phrase is not None else ()
    if len(spans) != 1:
        return None
    locator = spans[0].root
    nominal = [word for word in locator.children if word.dep_ == "pobj" and word.pos_ in {"NOUN", "PROPN"}]
    if len(nominal) != 1 or nominal[0].left_edge.i != locator.i + 1 or nominal[0].right_edge.i != spans[0].end - 1:
        return None
    head, = nominal
    possessors = [word for word in head.children if word.dep_ == "poss"]
    if (head.pos_ not in {"NOUN", "PROPN"} or len(possessors) != 1 or "2" not in possessors[0].morph.get("Person")
            or any(word.dep_ == "conj" or word.pos_ in {"VERB", "AUX"} for word in head.subtree)):
        return None
    name_words = [word for word in head.subtree if word not in possessors]
    name = " ".join(word.text for word in name_words)
    expressed = frozenset(word.lemma_.casefold() for word in name_words if word != head)
    return _OwnedSourceDescription(name, head.lemma_.casefold(), expressed)


def _source_name_matches(mention: str, owned: _OwnedSourceDescription | None, label: str) -> bool:
    if name_key(mention) == name_key(label):
        return True
    if owned is None:
        return False
    if name_key(owned.name) == name_key(label):
        return True
    # Keep every restriction of a possessive source description when matching
    # it against the resource owner's catalog.
    title = parse(label)
    labels = tuple(title.sents) if title is not None else ()
    if len(labels) != 1:
        return False
    named = labels[0].root
    if named.lemma_.casefold() != owned.kind:
        return False
    observed = {word.lemma_.casefold() for word in named.subtree if word.i != named.i}
    return owned.modifiers <= observed


def _active_scope() -> SharedPastScope | None:
    scope, custody = current_shared_past_scope(), current_turn_evidence_custody()
    if (scope is None or custody is None or not scope.principal_surface or scope.session_id != custody.session_id
            or not custody.admits_current_execution()):
        return None
    return scope


def admits_inquiry_relation(owner: Any, relation: tuple[str, str, str]) -> bool:
    """Use the capability's grammar contract before resolving a source name."""
    _, predicate, preposition = relation
    if not preposition:
        return predicate == getattr(owner, "inquiry_source_predicate", None)
    return (preposition == getattr(owner, "inquiry_locator", None)
            and predicate in getattr(owner, "inquiry_locator_predicates", ()))



def points_back_to_an_inquiry(request: str) -> bool:
    """Prove only the need for a reference, leaving its subject unresolved."""
    from core.language.search_request import read_search_request

    read = read_search_request(request, grammar_only=True)
    if read.decided_by != "instruction" or not read.about_the_world or read.query:
        return False
    if _written_in(request):
        return False
    document, _ = _read_as_asked(request)
    if document is None or len(tuple(document.sents)) != 1 or len(requested_predicates(document)) != 1:
        return False
    return sum(part.reference for part in held_in(request)) == 1

def _instruction_topic(request: str, observations: list[Any]) -> str:
    """Keep a single established search direction and its owned topic."""
    from core.language.search_request import read_search_request

    search = read_search_request(request, grammar_only=True)
    if search.decided_by != "instruction" or not search.about_the_world or not search.query:
        return ""
    written = _written_in(request)
    # A URL or a path is a separate access contract, even when it is
    # mentioned alongside a search direction.
    if any(sort not in {"number", "quoted words"} for sort, *_ in written):
        return ""
    plain, _ = _in_plain_words(request, written)
    document, _ = _read_as_asked(plain)
    if document is None or len(the_verbs_asked_of_her(plain) or ()) != 1:
        return ""
    sentences = tuple(document.sents)
    predicates = requested_predicates(document)
    if not (1 <= len(sentences) <= 2) or predicates != {sentence.root.i for sentence in sentences}:
        return ""
    if len(sentences) == 2:
        questions = [item for item in observations if item.asks and item.part == _A_QUESTION and item.at is not None]
        if len(questions) != 1:
            return ""
        question, = questions
        begin, end = question.at
        remainder = (request[:begin] + " " + request[end:]).strip(" .?!;")
        alone = read_search_request(remainder, grammar_only=True)
        return search.query if (question.value == search.query and alone.decided_by == "instruction"
                                and alone.about_the_world and not alone.query) else ""
    observed = {
        item.at for item in observations if item.at is not None and item.value == search.query
        and not (item.reference or item.asks or item.outside)
    }
    if len(observed) != 1:
        return ""
    (begin, end), = observed
    prefix = read_search_request(request[:begin], grammar_only=True)
    if (prefix.decided_by != "instruction" or not prefix.about_the_world or prefix.query
            or request[end:].strip(" .?!;")):
        return ""
    return search.query


def _default_inquiry(
    owner: Any, field: str, contract: InquiryContent, request: str, observations: list[Any],
) -> tuple[dict[str, Any] | None, str]:
    identity = getattr(owner, "default_inquiry_source", None)
    if not identity or contract.qualified_source_identity != identity:
        return None, ""
    topic = _instruction_topic(request, observations)
    if not topic:
        return None, ""
    sources = {source for source in owner.inquiry_sources() if isinstance(source, InquirySource)
               and source.identity == identity and not source.parameters}
    if len(sources) != 1 or _active_scope() is None:
        return None, ""
    source, = sources
    if not source.available:
        return None, "The registered search source is currently unavailable"
    return {field: topic}, ""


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
                 if isinstance(rule, InquiryContent) and (rule.source_identity or rule.qualified_source_identity)]
    if len(contracts) != 1:
        return None, ""
    (field, contract), = contracts
    observations = held_in(request)
    reading = _source_qualified_inquiry(
        request, observations, hashlib.sha256(request.encode()).hexdigest(),
        admits_relation=lambda relation: admits_inquiry_relation(owner, relation),
    )
    if reading is None:
        return _default_inquiry(owner, field, contract, request, observations)
    relation, topic, _ = reading
    if relation is None or topic is None:
        return None, ""
    mention, predicate, preposition = relation

    owned = _owned_source_description(mention)
    sources = tuple(source for source in provider() if isinstance(source, InquirySource))
    matched = {item for item in sources
               if any(_source_name_matches(mention, owned, label) for label in (item.label, *item.aliases))}
    if not matched:
        return None, "The named source could not be identified in Aura’s catalog. Which source should Aura use?" if owned else ""
    if len(matched) != 1:
        return None, "The named inquiry source is ambiguous in the active catalog"
    source, = matched
    if source.identity != (contract.source_identity or contract.qualified_source_identity):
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
