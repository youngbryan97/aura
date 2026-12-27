"""Bind an explicitly named inquiry to its registered source owner."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

from core.cognition.what_each_input_is import (
    _A_QUESTION,
    _ASKED_AS,
    _ASKS_WITH,
    Held,
    InquiryScopeGap,
    ReferenceFrame,
    ReferenceObservation,
    _back,
    _caller_beneficiary_terms,
    _could_be,
    _held_in,
    _in_plain_words,
    _read_as_asked,
    _source_qualified_inquiry,
    _written_in,
    denied_predicates,
    directed_predicates,
    held_in,
    requested_predicates,
    the_verbs_asked_of_her,
    what_each_input_is,
)
from core.conversation.our_shared_past import SharedPastScope, current_shared_past_scope
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.language.contrastive_apposition import contrastive_apposition, mask_apposition
from core.language.english_grammar import (
    LARGE, PARSER, UNIVERSAL, fronted_preposition, parse, prepositional_complements, proves_nominal_operand,
)
from core.runtime.argument_types import (
    ArgumentType,
    InquiryContent,
    InquiryModifier,
    InquiryResultCondition,
    InquiryResultCount,
)
from core.runtime.inquiry_source_contract import InquirySource
from core.runtime.named_referents import name_key
from core.runtime.pending_arguments import PendingArguments

_SOURCE_SNAPSHOT: ContextVar[dict[int, tuple[InquirySource, ...]] | None] = ContextVar(
    "inquiry_sources_for_request", default=None,
)


@contextmanager
def share_inquiry_sources() -> Iterator[None]:
    """Read each source owner once while comparing interpretations of one request."""
    if _SOURCE_SNAPSHOT.get() is not None:
        yield
        return
    token = _SOURCE_SNAPSHOT.set({})
    try:
        yield
    finally:
        _SOURCE_SNAPSHOT.reset(token)


def registered_inquiry_sources(owner: Any) -> tuple[InquirySource, ...]:
    provider = getattr(owner, "inquiry_sources", None)
    if not callable(provider):
        return ()
    snapshot = _SOURCE_SNAPSHOT.get()
    identity = id(owner)
    if snapshot is not None and identity in snapshot:
        return snapshot[identity]
    sources = tuple(source for source in provider() if isinstance(source, InquirySource))
    if snapshot is not None:
        snapshot[identity] = sources
    return sources


@dataclass(frozen=True, slots=True)
class ReferencedInquiry(PendingArguments):
    """A proved source and settings whose topic is a discourse reference."""

    topic_span: tuple[int, int]


@dataclass(frozen=True, slots=True)
class _OwnedSourceDescription:
    name: str
    kind: str
    modifiers: frozenset[str]
    speaker_owned: bool


def _owned_source_description(head: Any, terms: tuple[Any, ...]) -> _OwnedSourceDescription | None:
    """Read a source described as held by a participant in this turn."""
    possessors = [word for word in terms if word.head == head and word.dep_ == "poss"]
    if (head.pos_ not in {"NOUN", "PROPN"} or len(possessors) != 1
            or not {"1", "2"}.intersection(possessors[0].morph.get("Person"))
            or any(word.dep_ == "conj" or (word.pos_ in {"VERB", "AUX"}
                   and not (word.dep_ == "amod" and word.head == head and "Part" in word.morph.get("VerbForm")))
                   for word in terms)):
        return None
    name_words = [word for word in terms if word not in possessors]
    name = " ".join(word.text for word in name_words)
    expressed = frozenset(word.lemma_.casefold() for word in name_words if word != head)
    return _OwnedSourceDescription(name, head.lemma_.casefold(), expressed, "1" in possessors[0].morph.get("Person"))


def _source_name_matches(
    mention_key: str, owned: _OwnedSourceDescription | None, source: InquirySource, label: str, *,
    scope_only: bool = False,
) -> bool:
    label_key = name_key(label)
    if mention_key == label_key:
        return True
    if owned is None:
        return False
    if owned.speaker_owned and not source.principal_owned:
        return False
    if name_key(owned.name) == label_key:
        return True
    # Keep every restriction of a possessive source description when matching
    # it against the resource owner's catalog.
    title = parse(label)
    labels = tuple(title.sents) if title is not None else ()
    if len(labels) != 1:
        return False
    named = labels[0].root
    if owned.kind not in {named.lemma_.casefold(), source.record_kind}:
        return False
    observed = {word.lemma_.casefold() for word in named.subtree if word.i != named.i}
    if source.access:
        observed.add(source.access)
    return scope_only or owned.modifiers <= observed


def _source_parameter(kind: Any, terms: tuple[Any, ...]) -> tuple[str, str] | None:
    if not terms or terms[-1] != kind:
        return None
    name = " ".join(word.text for word in terms if word != kind and word.dep_ != "det"
                    and not (word.dep_ == "poss" and {"1", "2"}.intersection(word.morph.get("Person"))))
    return kind.lemma_, name_key(name)


def _source_nominal(mention: str) -> tuple[Any, tuple[Any, ...]] | None:
    """Read a detached source name using a nominal frame."""
    phrase = parse("in " + mention, PARSER)
    sentences = tuple(phrase.sents) if phrase is not None else ()
    if len(sentences) != 1:
        return None
    sentence, = sentences
    head = sentence.root
    objects = [word for word in head.children if word.dep_ == "pobj" and word.pos_ in {"NOUN", "PROPN"}]
    if len(objects) != 1:
        return None
    noun, = objects
    if noun.left_edge.i != head.i + 1 or noun.right_edge.i != sentence.end - 1:
        return None
    return noun, tuple(noun.subtree)


def _matching_sources(
    mention: str, sources: Iterable[InquirySource], *, scope_only: bool = False,
    observed_nominal: tuple[Any, tuple[Any, ...]] | None = None,
) -> set[InquirySource]:
    """Read the reference once before comparing it to the current holdings."""
    candidates = tuple(sources)
    if not candidates:
        return set()
    key = name_key(mention)
    nominal = observed_nominal or _source_nominal(mention)
    owned = _owned_source_description(*nominal) if nominal is not None else None
    parameter = _source_parameter(*nominal) if nominal is not None and any(
        source.parameters for source in candidates
    ) else None
    return {
        source for source in candidates
        if any(_source_name_matches(key, owned, source, label, scope_only=scope_only)
               for label in (source.label, *source.aliases))
        or (parameter is not None and (owned is None or not owned.speaker_owned or source.principal_owned)
            and any(field == parameter[0] and name_key(value) == parameter[1] for field, value in source.parameters))
    }


def _enclosing_sources(source: InquirySource, catalog: tuple[InquirySource, ...]) -> set[InquirySource]:
    """Read registered ancestry while preserving each ancestor's constraints."""
    ancestors = {source}
    while source.parent_label:
        parents = [entry for entry in catalog
                   if entry.identity == source.identity and entry.label == source.parent_label]
        if len(parents) != 1:
            break
        parent, = parents
        if (parent in ancestors or not parent.available
                or not set(parent.parameters) <= set(source.parameters)):
            break
        ancestors.add(parent)
        source = parent
    return ancestors


def _active_scope() -> SharedPastScope | None:
    scope, custody = current_shared_past_scope(), current_turn_evidence_custody()
    if (scope is None or custody is None or not scope.principal_surface or scope.session_id != custody.session_id
            or not custody.admits_current_execution()):
        return None
    return scope


def _requested_result_count(
    form: type, root: Any, *, delivery: bool, allow_implicit: bool = False,
) -> tuple[str, Any, set[int]] | str | None:
    """Prove the governing result noun and the count specified for it."""
    from core.conversation.request_coverage import _count_value

    fields = [
        (name, info, rule) for name, info in form.model_fields.items() for rule in info.metadata
        if isinstance(rule, InquiryResultCount) and (not delivery or rule.delivers(root.lemma_))
    ]
    nouns = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.pos_ == "NOUN"]
    if len(fields) != 1 or len(nouns) != 1:
        return None
    name, info, rule = fields[0]
    audience: set[int] = set()
    if delivery and (rule.addressed_to_caller(root.lemma_) or root.lemma_ == rule.presentation):
        recipients = [
            ({word.i}, word) for word in root.children if word.dep_ in {"dative", "iobj"} and word.pos_ == "PRON"
        ]
        recipients.extend(
            ({edge.i, word.i}, word) for edge in root.children
            if edge.dep_ in {"prep", "dative"} and edge.lemma_ == "to"
            for word in edge.children if word.dep_ == "pobj" and word.pos_ == "PRON"
        )
        if len(recipients) > 1 or (not recipients and rule.addressed_to_caller(root.lemma_)):
            return None
        if recipients:
            (audience, recipient), = recipients
            if ("1" not in recipient.morph.get("Person") or "Sing" not in recipient.morph.get("Number")
                    or tuple(recipient.children)):
                return None
    noun, = nouns
    if not rule.names_unit(noun.lemma_):
        return None
    tokens = {root.i, noun.i, *audience}
    tokens.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    quantity = [word for word in noun.children if word.dep_ == "nummod" and word.like_num]
    if not quantity:
        # A sentence-initial imperative can pull the immediately following
        # numeral onto its verb. The adjacent result nominal supplies the
        # unit only when there is no intervening argument or punctuation.
        quantity = [word for word in root.children if word.dep_ == "nummod" and word.like_num
                    and root.i < word.i == noun.left_edge.i - 1]
    if not quantity:
        if not allow_implicit:
            return None
        articles = [word for word in noun.children if word.dep_ == "det"]
        if not articles and "Plur" in noun.morph.get("Number"):
            # An unquantified plural leaves the source's default in force.
            return name, None, tokens
        if (len(articles) == 1 and "Ind" in articles[0].morph.get("Definite")
                and "Art" in articles[0].morph.get("PronType") and "Sing" in noun.morph.get("Number")):
            valid, value = _could_be(Held(1, "number", rule.unit, "what was said"), info)
            if valid:
                return name, value, tokens | {articles[0].i}
        return None
    if len(quantity) != 1:
        return "The source needs one unambiguous result count."
    numeral, = quantity
    modifiers = tuple(word for word in numeral.subtree if word != numeral and not word.is_punct)
    if modifiers and (
        tuple(word.lemma_ for word in modifiers) != ("up", "to")
        or any(word.head != numeral or word.dep_ != "quantmod" for word in modifiers)
        or tuple(word.i for word in modifiers) != (numeral.i - 2, numeral.i - 1)
    ):
        return "The source cannot represent that count constraint."
    count = _count_value(numeral.text)
    if count is None:
        return "The requested result count could not be read."
    valid, value = _could_be(Held(count, "number", rule.unit, "what was said"), info)
    if not valid:
        return "The requested count is outside this source's supported range."
    return name, value, tokens | {numeral.i, *(word.i for word in modifiers)}


def _requested_result_conditions(
    form: type, root: Any, *, delivery: bool, inline_result: Any = None,
) -> tuple[dict[str, bool], set[int]]:
    """Read conditions on declared results, outside the topic's argument span."""
    conditions = [(name, rule) for name, info in form.model_fields.items() for rule in info.metadata
                  if isinstance(rule, InquiryResultCondition) and info.annotation is bool]
    if not conditions:
        return {}, set()
    units = [rule for info in form.model_fields.values() for rule in info.metadata
             if isinstance(rule, InquiryResultCount)
             and (not delivery or rule.delivers(root.lemma_))]
    def detached(word: Any) -> bool:
        begin = word.left_edge.i
        return begin > root.i and word.doc[begin - 1].text == ","

    nouns = [word for word in root.children if word.pos_ == "NOUN"
             and any(rule.names_unit(word.lemma_) for rule in units) and word.dep_ in {"dobj", "obj", "conj", "appos"}
             and (word == inline_result or word.dep_ in {"dobj", "obj"} and delivery or detached(word))]
    if not nouns:
        return {}, set()
    anchor, *others = nouns
    if any(not detached(word) or word.lemma_ != anchor.lemma_ for word in others):
        return {}, set()
    descriptors = [(word, noun) for noun in nouns for word in noun.children
                   if word.dep_ == "amod" and word.tag_ in {"JJ", "VBN"}]
    # A detached, negated participle can carry the result noun explicitly
    # or inherit it from the delivery clause.
    descriptors.extend((word, anchor) for word in root.children if word.dep_ in {"conj", "dep"}
                       and word.tag_ == "VBN" and word.left_edge.i > anchor.i and detached(word))
    bound: dict[str, bool] = {}
    covered = set()
    for descriptor, noun in descriptors:
        children = tuple(descriptor.children)
        negatives = [word for word in children if word.dep_ == "neg" and "Neg" in word.morph.get("Polarity")]
        objects = [word for word in children if word.dep_ in {"dobj", "obj"} and word.lemma_ == noun.lemma_
                   and word.pos_ == "NOUN" and not tuple(word.children)]
        if len(negatives) > 1 or len(objects) > 1 or len(negatives) + len(objects) != len(children):
            continue
        candidates = [name for name, rule in conditions
                      if rule.predicate == descriptor.lemma_ and rule.negated == bool(negatives)]
        if len(candidates) != 1:
            continue
        bound[candidates[0]] = True
        covered.update((noun.i, descriptor.i, *(word.i for word in (*negatives, *objects))))
    return (bound, covered) if bound else ({}, set())


def _other_source_named(mention: str, chosen: InquirySource) -> bool:
    """An exclusion needs a different observed source in the current catalog."""
    from core.cognition.invoking_herself import discoverable_skills
    from core.skills.action_scope import resolve_skill_target

    candidates = set()
    for registration in discoverable_skills().values():
        if getattr(registration, "enabled", True):
            candidates.update(_matching_sources(mention, registered_inquiry_sources(resolve_skill_target(registration))))
    if len(candidates) != 1:
        return False
    denied, = candidates
    if denied.identity != chosen.identity:
        return denied.root != chosen.root
    # A collection does not exclude its enclosing library. The same
    # selector with incompatible parameters proves disjoint collections.
    denied_parameters = dict(denied.parameters)
    return any(field in denied_parameters and name_key(denied_parameters[field]) != name_key(value)
               for field, value in chosen.parameters)


def _source_exclusion(topic: Any, source: InquirySource) -> tuple[Any, ...] | None:
    """Read a contrasted source beside a topic from its complete syntax."""
    rivals = [word for word in topic.children if word.dep_ == "appos" and word.i > topic.i]
    for rival in rivals:
        begin = rival.left_edge.i
        lead = topic.doc[topic.i + 1:begin]
        negatives = [word for word in lead if word.dep_ == "neg" and word.head == topic]
        if len(negatives) != 1 or any(not word.is_punct and word != negatives[0] for word in lead):
            continue
        mention = " ".join(word.text for word in rival.subtree if word.dep_ != "det" or word.head != rival)
        if rival.right_edge != topic.right_edge or not _other_source_named(mention, source):
            return None
        return (*lead, *rival.subtree)
    return ()


def _inquiry_selection_purposes(owner: Any, contract: InquiryContent, governor: Any) -> tuple[tuple[Any, Any], ...]:
    """Find complete purpose phrases naming the declared inquiry event."""
    operation = getattr(owner, "inquiry_object_operation", None)
    nominalizations = {operation}
    nominalizations.update(predicate + particle for predicate, particle in contract.topic_particles)
    return tuple(
        (edge, noun) for edge in governor.children if edge.dep_ == "prep" and edge.lemma_ == "for"
        for noun in edge.children if noun.dep_ == "pobj" and noun.lemma_ in nominalizations
        and noun.pos_ == "NOUN" and all(
            child.dep_ == "det" and "Art" in child.morph.get("PronType") for child in noun.children
        )
    )


def _source_selection_act(owner: Any, contract: InquiryContent, predicate: Any) -> bool:
    """Recognize a catalog selection by the inquiry it explicitly serves."""
    if predicate.lemma_ == getattr(owner, "inquiry_source_selection", None):
        return True
    if predicate.lemma_ != "use":
        return False
    objects = [word for word in predicate.children if word.dep_ in {"obj", "dobj"}]
    if len(objects) != 1:
        return False
    purposes = [phrase for head in (predicate, *objects) for phrase in _inquiry_selection_purposes(owner, contract, head)]
    return len(purposes) == 1


def _displaced_topic_terms(uncovered: set[Any], topic: Any | None) -> tuple[Any, ...]:
    """Propose one contiguous operand for independent grammatical verification."""
    if any(word.dep_ in {"mark", "nsubj", "nsubjpass", "csubj", "aux", "auxpass", "neg", "cc", "conj"}
           for word in uncovered):
        return ()
    first = min(word.i for word in uncovered)
    last = max(word.i for word in uncovered)
    if topic is not None:
        if first != topic.right_edge.i + 1:
            return ()
        first = topic.left_edge.i
        uncovered = uncovered | set(topic.subtree)
    document = next(iter(uncovered)).doc
    terms = tuple(document[first:last + 1])
    return terms if all(word.is_space or (word in uncovered and not word.is_punct) for word in terms) else ()


def _fronted_nominal_topic_is_scoped(topic: Any, source: InquirySource) -> bool:
    """Keep conditions and competing locations outside the unquoted operand."""
    if any(word.dep_ in {"advcl", "parataxis"} for word in topic.subtree):
        return False
    for edge in topic.subtree:
        if edge.dep_ != "prep":
            continue
        for place in prepositional_complements(edge):
            if place.pos_ not in {"NOUN", "PROPN"}:
                continue
            if any(word.dep_ == "poss" and word.pos_ == "PRON" for word in place.children):
                return False
            mention = " ".join(word.text for word in place.subtree if word.dep_ != "det" or word.head != place)
            if _other_source_named(mention, source):
                return False
    return True


def _read_direct_source(
    owner: Any, form: type, field: str, contract: InquiryContent, request: str,
    scope: SharedPastScope | None, *, grammar: str = PARSER, question: Held | None = None,
    expected_source: InquirySource | None = None,
) -> tuple[dict[str, Any] | None, str | PendingArguments]:
    """Bind a direct source object or a source location with a separate topic."""
    operation = getattr(owner, "inquiry_object_operation", None)
    if operation is None:
        return None, ""
    written = _written_in(request)
    if question is not None and question.at is not None:
        written.append(("inquiry question", question.value, *question.at))
        written.sort(key=lambda literal: literal[2])
    plain, positions = _in_plain_words(request, written)
    document, ahead = _read_as_asked(plain, grammar=grammar)
    if document is None:
        return None, ""
    acts = [document[index].lemma_.casefold() for index in sorted(directed_predicates(document))]
    requested = requested_predicates(document)
    sentences = tuple(document.sents)
    fronted = fronted_preposition(sentences[0].root) if len(sentences) == 1 else None
    directive_behind_source = not requested and fronted is not None
    if directive_behind_source:
        root = sentences[0].root
        suffix = document[root.i:sentences[0].end].text
        suffix = suffix[:1].upper() + suffix[1:]
        directed, _ = _read_as_asked(suffix, grammar=grammar)
        acts = [directed[i].lemma_.casefold() for i in sorted(directed_predicates(directed))] if directed is not None else []
        if acts == [root.lemma_.casefold()]:
            requested = {root.i}
    carriers = getattr(owner, "inquiry_operation_carriers", frozenset())
    selections = {position for position in requested if _source_selection_act(owner, contract, document[position])}
    location_acts = getattr(owner, "inquiry_locator_predicates", frozenset())
    if not acts or not (selections or ({operation} | carriers | location_acts).intersection(acts)):
        return None, ""
    sources = None
    readings = []
    unresolved_source = False
    modes = [(name, rule.adjective) for name, info in form.model_fields.items() for rule in info.metadata
             if isinstance(rule, InquiryModifier) and info.annotation is bool]
    topic_relations = {"for"}
    for info in form.model_fields.values():
        for rule in info.metadata:
            if isinstance(rule, InquiryResultCount):
                topic_relations.update((rule.topic_relation, *rule.topic_aliases))

    def span(start: Any, end: Any) -> tuple[int, int]:
        return _back(written, start.idx - ahead), _back(written, end.idx + len(end.text) - ahead)

    def text(begin: int, end: int) -> str:
        return next((value for _, value, first, last in written if (first, last) == (begin, end)),
                    request[begin:end])

    def literal_subjects(predicate: Any) -> tuple[tuple[Any, Any | None], ...]:
        direct = ((word, None) for word in predicate.children if word.dep_ in {"dobj", "obj"})
        phrasal = (
            (word, particle) for particle in predicate.children
            if particle.dep_ in {"prep", "prt"}
            and (predicate.lemma_, particle.lemma_) in contract.topic_particles
            for word in particle.children if word.dep_ in {"pobj", "obj"}
        )
        return tuple(
            (word, particle) for word, particle in (*direct, *phrasal)
            if (index := positions.get(word.idx - ahead)) is not None and written[index][0] == "quoted words"
        )

    def declared_particles(predicate: Any) -> tuple[Any, ...]:
        return tuple(
            word for word in predicate.children
            if (predicate.lemma_, word.lemma_) in contract.topic_particles and (
                word.dep_ == "prt" or (word.dep_ == "prep" and word.tag_ == "RP" and not tuple(word.children))
            )
        )

    for position in requested:
        predicate = document[position]
        governing_act = predicate.lemma_.casefold()
        children = tuple(predicate.children)
        nouns = [(noun, None) for noun in children if noun.dep_ in {"dobj", "obj"}
                 and (position in selections or governing_act in ({operation} | carriers))]
        for topic, _ in literal_subjects(predicate):
            nouns.extend((noun, edge) for edge in (*children, *topic.children)
                         if edge.dep_ == "prep" and admits_inquiry_relation(owner, ("", governing_act, edge.lemma_))
                         for noun in edge.children if noun.dep_ == "pobj")
        nouns.extend((noun, edge) for edge in children if edge.dep_ == "prep"
                     and admits_inquiry_relation(owner, ("", governing_act, edge.lemma_))
                     for noun in edge.children if noun.dep_ == "pobj"
                     and ((edge == fronted and len(declared_particles(predicate)) == 1)
                          or any(child.dep_ == "prep" and child.lemma_ == "for"
                                 for child in (*children, *noun.children))))
        for noun, source_locator in dict.fromkeys(nouns):
            if noun.pos_ not in {"NOUN", "PROPN"}:
                continue
            if sources is None:
                identity = contract.source_identity or contract.qualified_source_identity
                sources = tuple(source for source in registered_inquiry_sources(owner) if source.identity == identity)
            nominal = governing_act != operation and noun.lemma_.casefold() == operation
            if governing_act in carriers and not nominal:
                continue
            topics_for_noun = topic_relations if nominal else {"for"}
            qualifications = [(word, name) for word in noun.children if nominal and word.dep_ == "amod"
                              and word.pos_ == "ADJ" and not tuple(word.children)
                              for name, adjective in modes if word.lemma_ == adjective]
            chosen_modes = {name: True for _, name in qualifications}
            mode_tokens = {word for word, _ in qualifications}
            if len(chosen_modes) != len(qualifications) or len(mode_tokens) != len(qualifications):
                return None, "The requested inquiry settings are ambiguous."
            purposes = ({edge for edge, _ in _inquiry_selection_purposes(owner, contract, noun)}
                        if position in selections else set())
            if expected_source is None and (apposition := contrastive_apposition(noun)):
                opening, closing, alternative = apposition
                head = next(word for word in alternative if word.head == noun)
                denied = " ".join(text(*span(word, word)) for word in alternative
                                  if word.dep_ != "det" or word.head != head)
                affirmative = " ".join(text(*span(word, word)) for word in noun.subtree
                                       if word.i < opening.i and not (word.is_punct or word.is_space)
                                       and word not in mode_tokens
                                       and (word.dep_ != "det" or word.head != noun)
                                       and (not nominal or word != noun))
                chosen = _matching_sources(affirmative, sources)
                if len(chosen) == 1:
                    source, = chosen
                    if not _other_source_named(denied, source):
                        return None, "The source exclusion conflicts with the requested source or could not be verified."
                    projected = mask_apposition(request, opening, closing, lambda index: _back(written, index - ahead))
                    direct, problem = _read_direct_source(owner, form, field, contract, projected, scope,
                                                          grammar=grammar, question=question, expected_source=source)
                    return direct, problem or ("" if direct is not None else
                                               "The remaining source request could not be verified.")
            attached = tuple(edge for edge in noun.children if edge.dep_ == "prep" and edge.lemma_ in topics_for_noun
                             and edge not in purposes)
            if len(attached) > 1:
                continue
            before = len(readings)
            possible_scope = False
            for locator in (None, *attached):
                excluded = {word for edge in purposes for word in edge.subtree}
                if locator is not None:
                    excluded.update(locator.subtree)
                if fronted is not None and source_locator == fronted:
                    excluded.add(document[predicate.i - 1])
                terms = tuple(word for word in noun.subtree
                              if word not in excluded and word not in mode_tokens and not word.is_space
                              and (word.dep_ != "det" or word.head != noun) and (not nominal or word != noun))
                mention = " ".join(text(*span(word, word)) for word in terms)
                observed = None if nominal else (noun, terms)
                matches = _matching_sources(mention, sources, observed_nominal=observed)
                if matches:
                    readings.append((predicate, noun, source_locator, locator, matches, chosen_modes, topics_for_noun))
                elif contract.source_identity and _matching_sources(
                    mention, sources, scope_only=True, observed_nominal=observed,
                ):
                    possible_scope = True
            unresolved_source |= possible_scope and len(readings) == before
    if unresolved_source:
        return None, "The source description has a restriction the catalog could not verify."
    if not readings:
        return None, ""
    if (any(len(reading[4]) != 1 for reading in readings)
            or (directive_behind_source and not any(reading[2] == fronted for reading in readings))):
        return None, "Which registered source should Aura search?"
    reading = readings[0]
    additional_scope_tokens = set()
    if len(readings) > 1:
        # All locators must restrict one act and its same explicitly bounded
        # topic. A narrower source discharges the broader constraints only
        # when the registered catalog declares the containment.
        if (len({item[0] for item in readings}) != 1
                or len({item[2] for item in readings}) != len(readings)
                or any(item[2] is None or item[3] is not None or item[5] for item in readings)):
            return None, "Which registered source should Aura search?"
        scopes = [(item, next(iter(item[4]))) for item in readings]
        sources_named = {source for _, source in scopes}
        narrow = [(item, source) for item, source in scopes if source.available
                  and sources_named <= _enclosing_sources(source, sources)]
        if len(narrow) != 1:
            return None, "Which registered source should Aura search?"
        reading, _ = narrow[0]
        additional_scope_tokens = {word.i for _, _, locator, *_ in readings for word in locator.subtree}
    predicate, noun, source_locator, attached_locator, matched, chosen_modes, topic_markers = reading
    source, = matched
    if expected_source is not None and source != expected_source:
        return None, "The remaining clauses do not identify the same source."
    if not source.available:
        return None, "The named inquiry source is currently unavailable."
    scope = scope if scope is not None else _active_scope()
    if scope is None or not scope.principal_id or not scope.session_id:
        return None, "The named inquiry source needs an authenticated turn scope."

    # The source establishes ownership even when independent clauses or
    # unresolved qualifiers prevent this reader from establishing the effect.
    locators = tuple(predicate.children) + ((attached_locator,) if attached_locator is not None else ())
    complements = [(edge, child) for edge in locators
                   if edge != source_locator and edge.dep_ in {"prep", "dative"} and edge.lemma_ in topic_markers
                   for child in prepositional_complements(edge)]
    beneficiaries = {(edge, person) for edge, person in complements if edge.head == predicate and edge.lemma_ == "for"
                     and person.pos_ == "PRON" and "1" in person.morph.get("Person")
                     and "Sing" in person.morph.get("Number") and not tuple(person.children)}
    settings = ({phrase for head in (predicate, noun) for phrase in _inquiry_selection_purposes(owner, contract, head)}
                if predicate.i in selections else set())
    topics = [pair for pair in complements if pair[0].dep_ == "prep" and pair not in beneficiaries | settings]
    particles = [word for word in predicate.children if word.dep_ == "prt"]
    if any((predicate.lemma_, word.lemma_) not in contract.topic_particles for word in particles):
        return None, ""
    if source_locator is not None:
        for literal_topic, particle in literal_subjects(predicate):
            if particle != source_locator:
                topics.append((None, literal_topic))
                if particle is not None:
                    particles.append(particle)
    fronted_particles = declared_particles(predicate) if source_locator is not None and source_locator == fronted else ()
    if len(fronted_particles) == 1:
        particle, = fronted_particles
        particles.append(particle)
        topics.extend((None, word) for word in predicate.children
                      if word.dep_ in {"dobj", "obj"} and word.pos_ in {"NOUN", "PROPN"}
                      and word.left_edge.i == particle.i + 1 and (None, word) not in topics)
    fixed = dict(source.parameters)
    if fixed.keys() & chosen_modes.keys():
        return None, "The requested settings conflict with the source's scope."
    fixed.update(chosen_modes)
    conditions, result_terms = _requested_result_conditions(form, predicate, delivery=False)
    if fixed.keys() & conditions.keys():
        return None, "The requested result condition conflicts with the source's settings."
    fixed.update(conditions)
    remaining = requested - {predicate.i}
    if remaining or acts.count(predicate.lemma_.casefold()) != 1:
        if not topics and acts == [operation]:
            observations = held_in(request)
            question = _instruction_topic(request, observations)
            if question and field not in fixed:
                return fixed | {field: question}, ""
        return None, "More information is needed to bind the topic to that source."
    if len(topics) > 1:
        return None, "More information is needed to bind the topic to that source."
    covered = {predicate.i, *result_terms, *additional_scope_tokens,
               *(word.i for word in (*noun.subtree, *particles))}
    if source_locator is not None:
        covered.add(source_locator.i)
    covered.update(word.i for pair in beneficiaries for word in pair)
    covered.update(word.i for edge, _ in settings for word in edge.subtree)
    literal = None
    if topics:
        location, topic = topics[0]
        if location is not None:
            covered.update(word.i for word in location.subtree)
        else:
            literal = positions.get(topic.idx - ahead)
            if literal is None:
                covered.update(word.i for word in topic.subtree)
            else:
                covered.add(topic.i)
                covered.update(word.i for word in topic.children
                               if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    else:
        # The source can already be closed while the direct topic is an
        # indefinite placeholder. Keep that absence attached to this act.
        placeholders = [word for word in predicate.children if word.dep_ in {"obj", "dobj"}
                        and word.pos_ == "PRON" and "Ind" in word.morph.get("PronType")
                        and not tuple(word.children) and word.idx - ahead not in positions]
        if len(placeholders) == 1:
            covered.add(placeholders[0].i)
    inspected = document if topics else predicate.sent
    uncovered = {word for word in inspected if word.idx >= ahead and word.i not in covered
                 and not (word.is_punct or word.is_space
                          or (word.head == predicate and word.dep_ in {"nsubj", "aux", "intj"}))}

    def recover_topic(value: str) -> dict[str, Any] | None:
        if grammar != PARSER or len(sentences) != 1 or field in fixed:
            return None
        predicate_at = predicate.idx - ahead
        for parser in (LARGE, UNIVERSAL):
            alternate, offset = _read_as_asked(plain, grammar=parser)
            if alternate is None or len(tuple(alternate.sents)) != 1:
                continue
            act = next(alternate.sents).root
            if (act.idx - offset, act.lemma_) != (predicate_at, predicate.lemma_):
                continue
            alternative, _ = _read_direct_source(
                owner, form, field, contract, request, scope, grammar=parser, expected_source=source,
            )
            if alternative == fixed | {field: value}:
                return alternative
        return None

    if uncovered:
        if literal is None and question is None:
            topic = topics[0][1] if topics else None
            terms = _displaced_topic_terms(uncovered, topic)
            if terms and (topic is not None or (
                len(fronted_particles) == 1 and terms[0].i == fronted_particles[0].i + 1
            )):
                recovered = recover_topic(text(*span(terms[0], terms[-1])))
                if recovered is not None:
                    return recovered, ""
        return None, "The named source owns this search, but part of the requested effect is still open."
    if field in fixed:
        return None, "The inquiry conflicts with the named source's scope."
    if not topics:
        return None, PendingArguments(operation, fixed, frozenset({field}),
                                      "What should Aura look up in that source?")
    location, topic = topics[0]
    if question is not None:
        if question.at != span(topic.left_edge, topic.right_edge):
            return None, ""
        valid, query = _could_be(question, form.model_fields[field])
        return (fixed | {field: query}, "") if valid else (None, "")
    if literal is not None:
        sort, value, first, last = written[literal]
        observed = next((item for item in held_in(request) if item.sort == sort and item.at == (first, last)
                         and item.value == value and not (item.outside or item.asks or item.reference)), None)
        valid, query = _could_be(observed, form.model_fields[field]) if observed is not None else (False, None)
        return (fixed | {field: query}, "") if valid else (None, "The topic does not fit the selected source.")
    if location is None and not _fronted_nominal_topic_is_scoped(topic, source):
        return None, "The unquoted topic includes a condition or a location whose scope is unresolved."
    # An indefinite result object can carry the actual subject as its sole
    # modifier. Its grammatical role asks for any matching record.
    modifiers = tuple(topic.children)
    if topic.pos_ == "PRON" and topic.morph.get("PronType") == ["Ind"] and len(modifiers) == 1:
        modifier, = modifiers
        subjects = prepositional_complements(modifier)
        if len(subjects) == 1 and modifier.dep_ == "prep" and any(
            rule.marks_topic(modifier.lemma_) for info in form.model_fields.values()
            for rule in info.metadata if isinstance(rule, InquiryResultCount)
        ):
            topic, = subjects
    exclusions = _source_exclusion(topic, source)
    if exclusions is None:
        return None, "The request contrasts the topic with a source that could not be excluded."
    topic_words = tuple(word for word in topic.subtree if word not in exclusions and not (word.is_punct or word.is_space))
    if not topic_words:
        return None, "The topic could not be separated from its source."
    observations = held_in(request) if grammar == PARSER else _held_in(request, "what was said", grammar=grammar)
    topic_span = span(topic_words[0], topic_words[-1])
    value = text(*topic_span)
    interrogative = topic.dep_ == "pcomp" and topic.pos_ in {"VERB", "AUX"}
    observation = next((item for item in observations if item.at == topic_span and item.value == value
                        and item.asks == interrogative and not item.outside), None)
    nominal_gerund = topic.tag_ == "VBG" and all(
        word == topic or word.dep_ in {"compound", "amod", "det", "poss"} for word in topic_words
    )
    if observation is None and topic.dep_ == "pobj" and nominal_gerund:
        # A gerund can head the exact opaque operand of an already bound
        # source relation. No verbal claim is inferred from that span.
        observation = Held(value, "words", "requested topic", "what was said", topic_span)
    if observation is not None and observation.reference:
        return None, ReferencedInquiry(operation, fixed, frozenset({field}),
                                       "What should Aura look up in that source?", topic_span)
    if observation is None:
        # A verbal complement can be a rival reading of the same topic span.
        # Recovery rechecks the governing act, source and settings, and
        # requires the alternate parse to consume the entire original span.
        if (alternative := recover_topic(value)) is not None:
            return alternative, ""
        if location is not None and not any(first < topic_span[1] and last > topic_span[0]
                                            for _, _, first, last in written) and proves_nominal_operand(value):
            # The request proved the source and the topic's full boundary.
            # A nominal frame can verify the operand independently of the
            # parser's verbal attachment to the original source locator.
            observation = Held(value, "words", "requested topic", "what was said", topic_span)
        else:
            return None, PendingArguments(operation, fixed, frozenset({field}),
                                          "What exact topic should Aura look up in that source?")
    valid, query = _could_be(observation, form.model_fields[field])
    if not valid:
        return None, "The named source could not accept that topic."
    return fixed | {field: query}, ""


def _read_embedded_source_inquiry(
    owner: Any, form: type, field: str, contract: InquiryContent, request: str, scope: SharedPastScope | None,
) -> tuple[dict[str, Any] | None, str]:
    """Isolate a complete question whose predicate displaced the source instruction."""
    written = _written_in(request)
    plain, _ = _in_plain_words(request, written)
    document = parse(plain)
    sentences = tuple(document.sents) if document is not None else ()
    if len(sentences) != 1 or denied_predicates(document):
        return None, ""
    sentence, = sentences
    directed = directed_predicates(document)
    if len(directed) > 1:
        return None, ""
    end = len(request.rstrip(" \t.?!"))
    frame = "I wonder "
    readings = []
    for marker in sentence:
        if (marker.tag_ not in _ASKS_WITH or marker.i <= sentence.start
                or document[marker.i - 1].tag_ != "IN" or any(index >= marker.i for index in directed)):
            continue
        start = _back(written, marker.idx)
        if any(start < hi and lo < end for _, _, lo, hi in written):
            continue
        topic = request[start:end]
        observed = Held(topic, "words", _A_QUESTION, "what was said", (start, end), asks=True)
        args = None
        for grammar in (PARSER, LARGE, UNIVERSAL):
            projection = parse(frame + topic, grammar)
            if (projection is None or len(tuple(projection.sents)) != 1
                    or directed_predicates(projection) or denied_predicates(projection)):
                continue
            embedded = [word for word in projection if word.dep_ == "ccomp" and word.head.idx < len(frame)
                        and word.pos_ in {"VERB", "AUX"} and word.left_edge.idx == len(frame)
                        and word.right_edge.idx + len(word.right_edge.text) == len(frame + topic)]
            if len(embedded) != 1:
                continue
            [clause] = embedded
            adjuncts = [term for term in clause.children if term.dep_ in {"prep", "advcl", "parataxis"}]
            if not adjuncts:
                args, _ = _read_direct_source(owner, form, field, contract, request, scope, question=observed)
            # Keep an adjunct only if the original parse also owns the
            # same full complement. The counted reader must still prove
            # the topic marker, count and source.
            elif not (all(term.dep_ == "prep" for term in adjuncts) and any(
                head.dep_ == "pcomp" and head.left_edge == marker and _back(
                    written, head.right_edge.idx + len(head.right_edge.text),
                ) == end for head in document[marker.i - 1].children
            )):
                continue
            if args is None:
                args, _ = _read_counted_source_inquiry(owner, form, field, contract, request, scope, question=observed)
            if args is not None:
                break
        if args is not None and args not in readings:
            readings.append(args)
    return (readings[0], "") if len(readings) == 1 else (None, "")


def admits_inquiry_relation(owner: Any, relation: tuple[str, str, str]) -> bool:
    """Use the capability's grammar contract before resolving a source name."""
    _, predicate, preposition = relation
    if not preposition:
        return predicate == getattr(owner, "inquiry_source_predicate", None)
    return (preposition == getattr(owner, "inquiry_locator", None)
            and predicate in getattr(owner, "inquiry_locator_predicates", ()))


def _read_open_particle_topic(
    owner: Any, field: str, contract: InquiryContent, request: str, scope: SharedPastScope | None,
) -> str | PendingArguments:
    """Keep a pronoun open when the particle and named source establish its role."""
    if not contract.topic_particles or _written_in(request):
        return ""
    document, ahead = _read_as_asked(request)
    if document is None or len(tuple(document.sents)) != 1:
        return ""
    root = next(document.sents).root
    if root.tag_ != "VB" or requested_predicates(document):
        return ""
    pronouns = [word for word in root.children if word.dep_ == "nsubj" and word.pos_ == "PRON"
                and ("Dem" in word.morph.get("PronType") or
                     "3" in word.morph.get("Person") and "Sing" in word.morph.get("Number")
                     and "Neut" in word.morph.get("Gender"))
                and not tuple(word.children)
                and word.i == root.i + 1]
    if len(pronouns) != 1:
        return ""
    pronoun, = pronouns
    particles = [word for word in root.children if word.dep_ == "prt" and word.i == pronoun.i + 1
                 and (root.lemma_, word.lemma_) in contract.topic_particles]
    locators = [(edge, noun) for governor in (root, *particles) for edge in governor.children
                if edge.dep_ == "prep" and edge.i == pronoun.i + 2
                and admits_inquiry_relation(owner, ("", root.lemma_, edge.lemma_))
                for noun in edge.children if noun.dep_ == "pobj" and noun.pos_ in {"NOUN", "PROPN"}]
    if len(particles) != 1:
        return ""
    identity = contract.source_identity or contract.qualified_source_identity
    available = tuple(source for source in registered_inquiry_sources(owner) if source.identity == identity)
    readings = []
    for locator, noun in locators:
        if all(word == noun or word.dep_ in {"det", "amod", "compound", "poss"} for word in noun.subtree):
            name = " ".join(word.text for word in noun.subtree if word.dep_ != "det" or word.head != noun)
            readings.extend((source, {word.i for word in locator.subtree}) for source in _matching_sources(name, available))
    readings.extend((source, {marker.i}) for marker in root.children
                    if marker.dep_ == "advmod" and marker.i > particles[0].i and not tuple(marker.children)
                    for source in available if any(name_key(marker.text) == name_key(label) for label in source.adverbial_labels))
    if len(readings) != 1:
        return ""
    (source, source_terms), = readings
    covered = {root.i, pronoun.i, particles[0].i, *source_terms, *_caller_beneficiary_terms(root)}
    covered.update(word.i for word in root.children if word.dep_ == "intj")
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in document if word.idx >= ahead):
        return ""
    scope = scope or _active_scope()
    if scope is None or not scope.principal_id or not scope.session_id or not source.available:
        return "The selected source is unavailable for this turn."
    if field in dict(source.parameters):
        return "The inquiry conflicts with the selected source's settings."
    location = pronoun.idx - ahead
    return ReferencedInquiry(
        getattr(owner, "inquiry_object_operation"), dict(source.parameters), frozenset({field}),
        "What should Aura look up in that source?", (location, location + len(pronoun.text)),
    )


def _read_open_source_topic(
    owner: Any, form: type, field: str, contract: InquiryContent, request: str, scope: SharedPastScope | None,
) -> str | PendingArguments:
    """Keep an identified source when the requested topic has no bound value."""
    if _written_in(request):
        return ""
    document, ahead = _read_as_asked(request)
    sentences = tuple(document.sents) if document is not None else ()
    if len(sentences) != 1:
        return ""
    sentence, = sentences
    root = sentence.root
    if directed_predicates(document) != {root.i} or requested_predicates(document) != {root.i}:
        return ""
    delivery = any(isinstance(rule, InquiryResultCount) and rule.delivers(root.lemma_)
                   for info in form.model_fields.values() for rule in info.metadata)
    particles = [word for word in root.children if word.dep_ == "prt" and
                 (root.lemma_, word.lemma_) in contract.topic_particles]
    beneficiaries = _caller_beneficiary_terms(root)
    direct = [word for word in root.children if word.dep_ in {"dobj", "obj", "iobj", "dative"}]
    topical = [word for edge in root.children if edge.dep_ == "prep" and edge.lemma_ == "for"
               for word in edge.children if word.dep_ == "pobj" and tuple(edge.children) == (word,)
               and word.i not in beneficiaries]
    objects = direct + topical
    references = [word for word in objects if word.dep_ in {"dobj", "obj", "pobj"}
                  and all(child.dep_ == "prep" for child in word.children)
                  and word.pos_ == "PRON" and ("3" in word.morph.get("Person") or
                                              "Dem" in word.morph.get("PronType"))]
    # A complement marker sometimes occupies the nominal object slot even
    # though there is no clause. Keep the typed open input without granting
    # that unproved attachment a reference to earlier messages.
    open_objects = [word for word in objects if word.dep_ in {"dobj", "obj"} and word.pos_ == "SCONJ"
                    and word.tag_ == "IN" and not tuple(word.children)]
    indefinites = [
        word for word in objects if word.pos_ == "PRON" and "Ind" in word.morph.get("PronType")
        and word.dep_ in {"dobj", "obj", "pobj"}
    ]
    particles.extend(
        particle for operand in indefinites for particle in operand.children
        if particle.dep_ in {"advmod", "prt"} and particle.i == operand.i + 1
        and not tuple(particle.children) and (root.lemma_, particle.lemma_) in contract.topic_particles
    )
    if len(particles) > 1:
        return ""
    # An indefinite can specify the grammatical object without choosing a
    # topic. Keep its source and modifiers under the same coverage check.
    if delivery:
        if objects:
            return ""
    elif len(objects) != 1 or objects[0] not in references + open_objects + indefinites:
        return ""

    locators = [
        (edge, noun) for governor in (root, *particles, *references, *indefinites) for edge in governor.children if edge.dep_ == "prep"
        and (admits_inquiry_relation(owner, ("", root.lemma_, edge.lemma_))
             or delivery and edge.lemma_ == "from" and edge.right_edge.i < root.i)
        for noun in edge.children if noun.dep_ == "pobj" and noun.pos_ in {"NOUN", "PROPN"}
    ]
    if len(locators) != 1:
        return ""
    (locator, noun), = locators
    covered = {root.i, *beneficiaries,
               *(word.i for word in (*references, *open_objects, *indefinites, *particles, *locator.subtree))}
    covered.update(word.head.i for word in (*references, *indefinites) if word in topical)
    covered.update(word.i for word in root.children if word.dep_ in {"intj", "aux", "nsubj"})
    if any(word.i not in covered and not (word.is_punct or word.is_space)
           for word in document if word.idx >= ahead):
        return ""
    if any(word.dep_ not in {"det", "amod", "compound", "poss"} for word in noun.subtree if word != noun):
        return ""
    mention = " ".join(word.text for word in noun.subtree if word.dep_ != "det" or word.head != noun)
    identity = contract.source_identity or contract.qualified_source_identity
    matches = _matching_sources(mention, (source for source in registered_inquiry_sources(owner)
                                          if source.identity == identity))
    if len(matches) != 1:
        return ""
    source, = matches
    scope = scope or _active_scope()
    if scope is None or not scope.principal_id or not scope.session_id or not source.available:
        return "The selected source is unavailable for this turn."
    settings = dict(source.parameters)
    if field in settings:
        return "The inquiry conflicts with the selected source's settings."
    operation = getattr(owner, "inquiry_object_operation")
    question = "What should Aura look up in that source?"
    if references:
        reference, = references
        location = reference.idx - ahead
        return ReferencedInquiry(operation, settings, frozenset({field}), question,
                                 (location, location + len(reference.text)))
    return PendingArguments(operation, settings, frozenset({field}), question)


def _unsettled_catalog_locator(owner: Any, form: type, request: str, identity: str) -> bool:
    """Recognize ownership when a source attaches to either the act or its topic."""
    written = _written_in(request)
    plain, _ = _in_plain_words(request, written)
    document, ahead = _read_as_asked(plain)
    if document is None:
        return False
    mentions = []
    results = [rule for info in form.model_fields.values() for rule in info.metadata
               if isinstance(rule, InquiryResultCount)]
    requested = requested_predicates(document)
    if not requested:
        # A fronted source can make an imperative's root read as a noun.
        # Recover the act only where the remainder parses as that same request.
        requested = frozenset(
            root.i for sentence in document.sents for root in (sentence.root,)
            if root.lemma_.casefold() in getattr(owner, "inquiry_locator_predicates", ())
            and any(child.dep_ == "prep" and child.right_edge.i + 1 < root.i
                    and document[child.right_edge.i + 1].text == "," for child in root.children)
            and the_verbs_asked_of_her(document[root.i:sentence.end].text) == [root.lemma_.casefold()]
        )
    for position in requested:
        predicate = document[position]
        for locator in predicate.subtree:
            if locator.dep_ != "prep":
                continue
            result = locator.head
            delivery = [rule for rule in results if predicate.lemma_ in {rule.delivery, rule.delivery_to_caller}
                        and result.head == predicate and result.dep_ in {"dobj", "obj"}
                        and rule.names_unit(result.lemma_)
                        and locator.lemma_ in {"from", getattr(owner, "inquiry_locator", None)}]
            if not delivery and not admits_inquiry_relation(owner, ("", predicate.lemma_, locator.lemma_)):
                continue
            for argument in locator.children:
                if argument.dep_ != "pobj" or argument.pos_ not in {"NOUN", "PROPN"}:
                    continue
                # A separately delimited topic can attach to the source in
                # the parse. Retain source ownership even when some other
                # part of the binding, such as a result qualifier, is open.
                quoted_topic_terms = {word.i for edge in argument.children if edge.dep_ == "prep"
                                      and any(rule.marks_topic(edge.lemma_) for rule in delivery)
                                      and any(begin <= _back(written, word.idx - ahead) < stop
                                              for word in edge.children if word.dep_ == "pobj"
                                              for sort, _, begin, stop in written if sort == "quoted words")
                                      for word in edge.subtree}
                words = [word for word in argument.subtree if word.i not in quoted_topic_terms
                         and (word.dep_ != "det" or word.head != argument)]
                if not words or any(word.pos_ in {"VERB", "AUX"} for word in words):
                    continue
                start = _back(written, words[0].idx - ahead)
                stop = _back(written, words[-1].idx + len(words[-1].text) - ahead)
                mention = next((value for _, value, begin, end in written if (begin, end) == (start, stop)),
                               request[start:stop])
                mentions.append(mention)
    if not mentions:
        return False
    sources = tuple(source for source in registered_inquiry_sources(owner) if source.identity == identity)
    return any(_matching_sources(mention, sources) for mention in mentions)


def points_back_to_an_inquiry(request: str) -> bool:
    """Prove that a read asks to carry its entire earlier binding forward."""
    from core.language.search_request import read_search_request

    read = read_search_request(request, grammar_only=True)
    if read.decided_by != "instruction" or not read.about_the_world or read.query or read.explicit_web_source:
        return False
    if _written_in(request):
        return False
    document, ahead = _read_as_asked(request)
    if document is None or len(tuple(document.sents)) != 1:
        return False
    root = next(iter(document.sents)).root
    if requested_predicates(document) != {root.i}:
        return False
    references = [part.at for part in held_in(request) if part.reference and part.at is not None]
    if len(references) != 1:
        return False
    (start, stop), = references
    covered = {root.i}
    for word in document:
        if start <= word.idx - ahead < stop:
            covered.add(word.i)
            if word.dep_ == "pobj" and word.head.dep_ == "prep" and word.head.head == root:
                covered.add(word.head.i)
        elif word.head == root and (word.dep_ in {"aux", "auxpass", "prt", "intj"}
                                   or (word.dep_ == "nsubj" and "2" in word.morph.get("Person"))):
            covered.add(word.i)
    # A stated source, exclusion, or manner can change how the read should
    # run. Until it is bound by a source contract it cannot be carried over.
    return all(word.i in covered or word.idx < ahead or word.is_punct or word.is_space for word in document)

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



def _counted_inquiry(
    form: type, field: str, request: str, topic: str, observations: list[Held],
) -> tuple[dict[str, Any] | None, str]:
    """Split an explicit number of source documents from the subject."""
    from dataclasses import replace

    from core.conversation.request_coverage import _count_value

    declared = [(name, rule) for name, info in form.model_fields.items() for rule in info.metadata
                if isinstance(rule, InquiryResultCount)]
    if not declared:
        return {field: topic}, ""
    written = _written_in(request)
    plain, _ = _in_plain_words(request, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return {field: topic}, ""
    root = next(document.sents).root
    source = {item.at for item in observations if item.value == topic and item.at is not None and not item.asks}
    if len(source) != 1:
        return {field: topic}, ""
    outer, = source
    matches = []
    for noun in root.children:
        if noun.dep_ not in {"dobj", "obj"} or noun.pos_ != "NOUN":
            continue
        begin = _back(written, noun.left_edge.idx - ahead)
        end = _back(written, noun.right_edge.idx + len(noun.right_edge.text) - ahead)
        if (begin, end) != outer:
            continue
        counts = [word for word in noun.children if word.dep_ == "nummod" and word.like_num]
        if len(counts) != 1:
            continue
        numeral, = counts
        for name, rule in declared:
            if not rule.names_unit(noun.lemma_.casefold()):
                continue
            qualifiers = [word for word in noun.children if word.dep_ == "prep" and rule.marks_topic(word.lemma_)]
            if len(qualifiers) != 1:
                return None, "The counted source request needs one clearly attached topic."
            qualifier, = qualifiers
            subjects = [word for word in qualifier.children if word.dep_ in {"pobj", "pcomp"}]
            if (len(subjects) != 1 or any(word not in (numeral, qualifier) and not word.is_punct for word in noun.children)
                    or numeral.i + 1 != noun.i or noun.i + 1 != qualifier.i):
                return None, "The counted result request has a qualifier the source cannot verify."
            matches.append((name, numeral, subjects[0]))
    if not matches:
        return {field: topic}, ""
    if len(matches) != 1:
        return None, "The counted source request has more than one binding."
    name, numeral, subject = matches[0]
    count = _count_value(numeral.text)
    start = _back(written, numeral.idx - ahead)
    stop = _back(written, numeral.idx + len(numeral.text) - ahead)
    begin = _back(written, subject.left_edge.idx - ahead)
    end = _back(written, subject.right_edge.idx + len(subject.right_edge.text) - ahead)
    found = [item for item in observations if item.at == (begin, end) and not (item.asks or item.outside or item.reference)]
    anchor = next((item for item in observations if item.at == outer and item.value == topic), None)
    if count is None or not found or anchor is None:
        return None, "The count and the complete subject could not both be established."
    if len({item.value for item in found}) != 1:
        return None, "The counted source request has more than one subject."
    candidate = replace(anchor, value=count, sort="number", at=(start, stop))
    permitted, limit = _could_be(candidate, form.model_fields[name])
    if not permitted:
        return None, "The requested count is outside this source’s supported range."
    return {field: found[0].value, name: limit}, ""

def _default_inquiry(
    owner: Any, form: type, field: str, contract: InquiryContent, request: str, observations: list[Held],
) -> tuple[dict[str, Any] | None, str]:
    identity = getattr(owner, "default_inquiry_source", None)
    if not identity or contract.qualified_source_identity != identity:
        return None, ""
    topic = _instruction_topic(request, observations)
    if not topic and identity == "public_web":
        from core.language.action_authority import action_source
        from core.language.stated_window import public_edition

        edition = public_edition(request, question=True)
        if edition and action_source(request).allows(0, len(request)):
            topic = edition[0]
    if not topic:
        return None, ""
    sources = {source for source in registered_inquiry_sources(owner)
               if source.identity == identity and not source.parameters}
    if len(sources) != 1 or _active_scope() is None:
        return None, ""
    source, = sources
    if not source.available:
        return None, "The registered search source is currently unavailable"
    return _counted_inquiry(form, field, request, topic, observations)


def _inquiry_delivery_setting(
    form: type, request: str,
) -> tuple[str, str | dict[str, Any]] | None:
    """Find a complete delivery clause over results declared by the source."""
    from core.cognition.artifact_property_clauses import property_clause_spans

    written = _written_in(request)
    document, ahead = _read_as_asked(_in_plain_words(request, written)[0])
    if document is None:
        return None
    spans = property_clause_spans(request, document, ahead, written)
    if len(spans) == 2:
        (_, anchor_end), (start, end) = spans
        if 0 < anchor_end <= start < end <= len(request):
            clause = tuple(word for word in document if start <= _back(written, word.idx - ahead) < end)
            setting = _read_delivery_clause(form, document, clause)
            if setting is not None:
                return request[:anchor_end], setting

    # Independently prove an addressed suffix against the result schema. The
    # whole-sentence parse can attach it to a topic instead of the inquiry.
    # Keep embedded finite clauses and protected literals intact.
    rules = tuple(rule for info in form.model_fields.values() for rule in info.metadata
                  if isinstance(rule, InquiryResultCount))
    for separator in reversed(document):
        if (separator.dep_ != "cc" or separator.lemma_ != "and"
                or separator.i + 1 >= separator.sent.end):
            continue
        candidate = document[separator.i + 1]
        if (candidate.dep_ != "conj" or candidate.head != separator.head
                or not any(rule.delivers(candidate.lemma_) for rule in rules)
                or any(parent.dep_ in {"pcomp", "ccomp", "relcl"}
                       or (parent.dep_ != "ROOT" and any(child.dep_ in {"nsubj", "csubj"} for child in parent.children))
                       for parent in separator.ancestors)):
            continue
        boundary = _back(written, separator.idx - ahead)
        start = _back(written, candidate.idx - ahead)
        if not 0 < boundary < start < len(request) or any(
                first <= boundary < stop or first <= start < stop for _, _, first, stop in written):
            continue
        suffix, prefix = request[start:], request[:boundary].rstrip(" ,")
        literals = _written_in(suffix)
        detached = parse(_ASKED_AS + _in_plain_words(suffix, literals)[0])
        offset = len(_ASKED_AS)
        if detached is None or len(tuple(detached.sents)) != 1:
            continue
        setting = _read_delivery_clause(form, detached, tuple(word for word in detached if word.idx >= offset))
        if setting is not None:
            return prefix, setting
        root = next(detached.sents).root
        if root.idx == offset and isinstance(_requested_result_count(form, root, delivery=True), tuple):
            return prefix, "The result delivery includes a condition Aura could not bind."
    return None


def _delivered_source_link(form: type, root: Any, count: int) -> set[int]:
    """Bind the result's own address when the source always supplies one."""
    rules = [rule for info in form.model_fields.values() for rule in info.metadata
             if isinstance(rule, InquiryResultCount) and rule.delivers(root.lemma_) and rule.provides_source_link]
    if len(rules) != 1:
        return set()
    rule, = rules
    results = [word for word in root.children
               if word.dep_ in {"dobj", "obj"} and rule.names_unit(word.lemma_)]
    if len(results) != 1:
        return set()
    result, = results
    prepositions = [word for head in (result, root) for word in head.children
                    if word.dep_ == "prep" and word.lemma_ == "with"]
    if len(prepositions) != 1:
        return set()
    edge, = prepositions
    objects = tuple(edge.children)
    if len(objects) != 1 or objects[0].dep_ != "pobj" or objects[0].lemma_ != "link":
        return set()
    link, = objects
    possessive = "its" if count == 1 else "their"
    if not any(word.dep_ == "poss" and word.lower_ == possessive for word in link.children):
        return set()
    if any(tuple(word.children) or (word.dep_, word.lower_) not in {("poss", possessive), ("compound", "source")}
           for word in link.children):
        return set()
    return {edge.i, *(word.i for word in link.subtree)}


def _read_delivery_clause(form: type, document: Any, clause: tuple[Any, ...]) -> str | dict[str, Any] | None:
    requested = requested_predicates(document)
    predicates = [word for word in clause if word.i in requested]
    if len(predicates) != 1 or predicates[0].i not in directed_predicates(document):
        return None
    root, = predicates
    count = _requested_result_count(form, root, delivery=True)
    conditions, result_terms = _requested_result_conditions(form, root, delivery=True)
    if count is None and not conditions:
        return None
    if isinstance(count, str):
        return count
    settings: dict[str, Any] = dict(conditions)
    covered = {root.i, *result_terms}
    if count is not None:
        name, value, count_terms = count
        settings[name] = value
        covered.update(count_terms)
        covered.update(_delivered_source_link(form, root, value))
    if any(word.i not in covered and not (word.is_space or word.is_punct) for word in clause):
        return None
    return settings


def _read_adverbial_inquiry(
    owner: Any, form: type, field: str, contract: InquiryContent, request: str, scope: SharedPastScope | None,
) -> tuple[dict[str, Any] | None, str | PendingArguments]:
    """Read an act's registered medium from a complete grammatical attachment."""
    written = _written_in(request)
    doc, ahead = _read_as_asked(_in_plain_words(request, written)[0])
    sentences = tuple(doc.sents) if doc is not None else ()
    if len(sentences) != 1:
        return None, ""
    root = sentences[0].root
    if (root.lemma_ not in getattr(owner, "inquiry_locator_predicates", ())
            or requested_predicates(doc) != {root.i} or the_verbs_asked_of_her(doc.text) != [root.lemma_]):
        return None, ""
    adverbs = [word for word in root.children if word.dep_ == "advmod" and not tuple(word.children)]
    if not adverbs:
        return None, ""
    identity = contract.source_identity or contract.qualified_source_identity
    choices = {(source, adverb) for source in registered_inquiry_sources(owner) if source.identity == identity for adverb in adverbs
               if any(name_key(adverb.text) == name_key(label) for label in source.adverbial_labels)}
    if len(choices) != 1:
        return None, ""
    source, marker = next(iter(choices))
    scope = scope or _active_scope()
    if scope is None or not scope.principal_id or not scope.session_id or not source.available:
        return None, "The selected source is unavailable for this turn."
    topics = [(None, word) for word in root.children if word.dep_ in {"dobj", "obj", "ccomp"}]
    topics.extend((edge, noun) for edge in root.children if edge.dep_ == "prep" and edge.lemma_ == "for"
                  for noun in edge.children if noun.dep_ in {"pobj", "pcomp"})
    if len(topics) != 1:
        return None, "The requested medium is clear. Which topic should Aura look up?"
    relation, topic = topics[0]
    covered = {root.i, marker.i, *(word.i for word in topic.subtree)}
    covered.update(word.i for word in root.children if word.dep_ in {"aux", "nsubj", "intj", "prt"})
    if relation is not None:
        covered.add(relation.i)
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in doc if word.idx >= ahead):
        observations = held_in(request)
        complete_topic = _instruction_topic(request, observations)
        if complete_topic and not source.parameters:
            return _counted_inquiry(form, field, request, complete_topic, observations)
        return None, "The selected medium has an unresolved search qualifier."
    span = (_back(written, topic.left_edge.idx - ahead),
            _back(written, topic.right_edge.idx + len(topic.right_edge.text) - ahead))
    interrogative = topic.dep_ in {"ccomp", "pcomp"} and topic.pos_ in {"VERB", "AUX"}
    observations = [item for item in held_in(request) if item.at == span and item.asks == interrogative
                    and not item.outside]
    if observations and all(item.reference for item in observations):
        return None, ReferencedInquiry(getattr(owner, "inquiry_object_operation"), dict(source.parameters),
                                       frozenset({field}), "What should Aura look up in that source?", span)
    if not observations or any(item.reference for item in observations) or len({item.value for item in observations}) != 1:
        return None, PendingArguments(getattr(owner, "inquiry_object_operation"), dict(source.parameters),
                                      frozenset({field}), "What should Aura look up in that source?")
    valid, value = _could_be(observations[0], form.model_fields[field])
    if not valid or field in dict(source.parameters):
        return None, "The topic does not fit the selected source's input contract."
    return dict(source.parameters) | {field: value}, ""


def _inquiry_with_separate_source(
    owner: Any, form: type, field: str, contract: InquiryContent, request: str, scope: SharedPastScope | None,
) -> tuple[dict[str, Any] | None, str]:
    """Compose a counted topic and a separately addressed source selection."""
    written = _written_in(request)
    doc, ahead = _read_as_asked(_in_plain_words(request, written)[0])
    sentences = tuple(doc.sents) if doc is not None else ()
    if len(sentences) != 2 or {sentence.root.i for sentence in sentences} != requested_predicates(doc):
        return None, ""
    selections = [sentence for sentence in sentences if _source_selection_act(owner, contract, sentence.root)]
    if len(selections) != 1:
        return None, ""
    selected, = selections
    topic_clause, = [sentence for sentence in sentences if sentence != selected]
    begin = _back(written, selected.start_char - ahead)
    end = _back(written, selected.end_char - ahead)
    _, gap = _read_direct_source(owner, form, field, contract, request[begin:end], scope)
    if not isinstance(gap, PendingArguments) or gap.missing != {field}:
        return None, ""
    root = topic_clause.root
    setting = _requested_result_count(form, root, delivery=True)
    if isinstance(setting, str):
        return None, setting
    if setting is None:
        return None, ""
    name, count, covered = setting
    matches = []
    for term in root.children:
        if term.i not in covered or term.dep_ not in {"dobj", "obj"}:
            continue
        for relation in term.children:
            if relation.dep_ != "prep" or not any(
                isinstance(rule, InquiryResultCount) and rule.marks_topic(relation.lemma_)
                for rule in form.model_fields[name].metadata
            ):
                continue
            matches.extend((relation, word) for word in relation.children if word.dep_ in {"pobj", "pcomp"})
    if len(matches) != 1:
        return None, ""
    relation, subject = matches[0]
    covered.update(word.i for word in relation.subtree)
    if any(word.i not in covered and not (word.is_space or word.is_punct) for word in topic_clause):
        return None, ""
    subject_span = (_back(written, subject.left_edge.idx - ahead),
                    _back(written, subject.right_edge.idx + len(subject.right_edge.text) - ahead))
    values = {item.value for item in held_in(request) if item.at == subject_span
              and not (item.reference or item.asks or item.outside)}
    if len(values) != 1 or gap.observed.keys() & {name, field}:
        return None, ""
    value, = values
    valid, query = _could_be(Held(value, "words", "requested topic", "what was said", subject_span), form.model_fields[field])
    return (dict(gap.observed) | {field: query, name: count}, "") if valid else (None, "")


def _read_counted_source_inquiry(
    owner: Any, form: type, field: str, contract: InquiryContent, request: str,
    scope: SharedPastScope | None, *, question: Held | None = None,
) -> tuple[dict[str, Any] | None, str | InquiryScopeGap]:
    """Bind a typed query result and preserve its independently named collection."""
    written = _written_in(request)
    if question is not None and question.at is not None:
        written.append(("inquiry question", question.value, *question.at))
        written.sort(key=lambda literal: literal[2])
    plain, positions = _in_plain_words(request, written)
    doc, ahead = _read_as_asked(plain)
    sentences = tuple(doc.sents) if doc is not None else ()
    if len(sentences) != 1:
        return None, ""
    sentence, = sentences
    root = sentence.root
    acts = requested_predicates(doc)
    fronted = fronted_preposition(root)
    if acts == {root.i}:
        directive = doc.text
    elif not acts and fronted is not None:
        remainder, _ = _read_as_asked(doc[root.i:sentence.end].text)
        directive = remainder.text if remainder is not None else ""
    else:
        return None, ""
    if the_verbs_asked_of_her(directive) != [root.lemma_]:
        return None, ""
    delivery = root.lemma_ not in getattr(owner, "inquiry_locator_predicates", ())
    count = _requested_result_count(form, root, delivery=delivery, allow_implicit=True)
    if not isinstance(count, tuple):
        return None, ""
    name, amount, covered = count
    rules = [rule for rule in form.model_fields[name].metadata if isinstance(rule, InquiryResultCount)]
    location_word = getattr(owner, "inquiry_locator", None)
    results = [word for word in root.children if word.i in covered and word.dep_ in {"obj", "dobj"}]
    identity = contract.source_identity or contract.qualified_source_identity
    catalog = tuple(source for source in registered_inquiry_sources(owner) if source.identity == identity)
    if len(results) != 1:
        return None, ""
    result, = results
    location_words = {location_word, "from"}

    def source_objects(*governors: Any) -> list[tuple[Any, Any]]:
        return [
            (edge, noun) for governor in governors
            for edge in governor.children if edge.dep_ == "prep" and edge.lemma_ in location_words
            for noun in edge.children if noun.dep_ == "pobj" and noun.pos_ in {"NOUN", "PROPN"}
        ]

    def named_source(noun: Any, marker: Any) -> tuple[str, set[InquirySource]]:
        # Account for a topic attached to the collection ("on the shelf
        # about ...") without dropping any other qualifier on that noun.
        nested = set(marker.subtree) if marker.head == noun else set()
        mention = " ".join(word.text for word in noun.subtree if word not in nested
                           and (word.dep_ != "det" or word.head != noun))
        return mention, _matching_sources(mention, catalog)

    sources = source_objects(root, result)
    topics = [
        (edge, topic)
        for governor in (result, root, *(noun for _, noun in sources))
        for edge in governor.children if edge.dep_ == "prep" and result.i < edge.i
        and any(rule.marks_topic(edge.lemma_) for rule in rules)
        and (governor in (result, root) or governor.i < edge.i and named_source(governor, edge)[1])
        for topic in edge.children if topic.dep_ in {"pobj", "pcomp"}
    ]
    if len(topics) > 1:
        # A shared preposition can serve either role. Require the other
        # phrase to be a complete source name under this assignment.
        topics = [
            (edge, topic) for edge, topic in topics
            if all((other, noun) in sources and named_source(noun, edge)[1]
                   for other, noun in topics if other != edge)
        ]
    if len(topics) != 1:
        return None, ""
    (marker, topic), = topics
    locators = []
    for edge, noun in sources + source_objects(topic):
        if edge != marker:
            mention, matches = named_source(noun, marker)
            locators.extend((edge, mention, source) for source in matches)
    if not locators and acts == {root.i}:
        # A modifier of the counted result names the collection directly.
        # Require the complete modifier's name to match a catalog entry.
        for modifier in result.children:
            if modifier.dep_ not in {"compound", "amod"} or modifier.right_edge.i >= result.i:
                continue
            terms = tuple(modifier.subtree)
            if any(word.pos_ in {"VERB", "AUX"} or word.dep_ in {"neg", "cc", "conj"} for word in terms):
                continue
            mention = " ".join(word.text for word in terms)
            locators.extend((modifier, mention, source) for source in _matching_sources(mention, catalog))
    if len(locators) != 1:
        return None, ""
    (locator, mention, source), = locators
    if not acts and locator != fronted:
        return None, ""
    nested_topic_terms = set(marker.subtree) if marker.head in locator.subtree else set()
    locator_terms = {word.i for word in locator.subtree if word not in nested_topic_terms}
    ambiguous_attachment = False
    literal = positions.get(topic.idx - ahead)
    if literal is not None and written[literal][0] in {"quoted words", "inquiry question"}:
        sort, value, first, last = written[literal]
        topic_terms = {word.i for word in topic.subtree if word.idx - ahead >= 0
                       and first <= _back(written, word.idx - ahead) < last}
    else:
        # A collection introduced by its registered parameter can be
        # separated even if parsing attached it to the topic noun.
        if locator.head == topic:
            nominal = _source_nominal(mention)
            selected = _source_parameter(*nominal) if nominal is not None else None
            ambiguous_attachment = selected is None or not any(
                key == selected[0] and name_key(value) == selected[1] for key, value in source.parameters
            )
        terms = tuple(word for word in topic.subtree if word.i not in locator_terms and not word.is_punct)
        if not terms or any(terms[0].i <= index <= terms[-1].i for index in locator_terms):
            return None, ""
        if nested_topic_terms and any(
            word.dep_ == "prep" and (
                word.lemma_ == "from" or any(rule.marks_topic(word.lemma_) for rule in rules)
                or any(term.dep_ == "poss" for term in word.subtree)
            ) for word in terms
        ):
            return None, "The topic includes another possible source or subject. Delimit the topic explicitly."
        first = _back(written, terms[0].idx - ahead)
        last = _back(written, terms[-1].idx + len(terms[-1].text) - ahead)
        sort, value = "words", request[first:last]
        topic_terms = {word.i for word in terms}
    covered.update((marker.i, *topic_terms, *locator_terms))
    conditions, condition_terms = _requested_result_conditions(form, root, delivery=delivery, inline_result=result)
    covered.update(condition_terms)
    for phrase in result.children:
        if phrase.dep_ == "det" and "Art" in phrase.morph.get("PronType"):
            covered.add(phrase.i)
        if phrase.dep_ not in {"amod", "compound"}:
            continue
        modifiers = {word.lemma_.casefold() for word in phrase.subtree}
        for base in catalog:
            if base.parameters:
                continue
            label = parse(base.label)
            facts = {word.lemma_.casefold() for word in label} if label is not None else set()
            if modifiers <= facts | {base.access, base.record_kind}:
                covered.update(word.i for word in phrase.subtree)
                break
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           for word in doc if word.idx >= ahead):
        return None, ""
    scope = scope or _active_scope()
    if not source.available or scope is None or not scope.principal_id or not scope.session_id:
        return None, "The selected source is unavailable for this turn."
    settings = dict(source.parameters)
    if settings.keys() & {field, name, *conditions}:
        return None, "The inquiry conflicts with the selected source's scope."
    clause_topic = topic.dep_ == "pcomp" and topic.pos_ in {"VERB", "AUX"} and topic.i not in acts
    if question is not None:
        if question.at != (first, last) or question.value != value or sort != "inquiry question":
            return None, ""
        sort, clause_topic = question.sort, True
    if not clause_topic and not any(
        item.at == (first, last) and item.value == value and not (item.asks or item.reference or item.outside)
        for item in held_in(request)
    ):
        return None, ""
    observation = Held(value, sort, "scoped topic", "what was said", (first, last))
    valid, query = _could_be(observation, form.model_fields[field])
    if not valid:
        return None, ""
    settings.update(conditions)
    if amount is not None:
        settings[name] = amount
    if not ambiguous_attachment:
        return settings | {field: query}, ""

    return None, _inquiry_scope_gap(request, written, ahead, root, topic, locator, first, last, settings)


def _inquiry_scope_gap(
    request: str, written: list[tuple[str, str, int, int]], ahead: int, root: Any,
    topic: Any, locator: Any, first: int, last: int, settings: dict[str, Any],
) -> InquiryScopeGap | str:
    qualifier_start = _back(written, locator.left_edge.idx - ahead)
    qualifier_end = _back(written, locator.right_edge.idx + len(locator.right_edge.text) - ahead)
    full_end = _back(written, topic.right_edge.idx + len(topic.right_edge.text) - ahead)
    message = "Does the named source specify where to look, or is it part of the topic?"
    if not first < last <= qualifier_start < qualifier_end == full_end or request[last:qualifier_start].strip():
        return message
    qualifier = request[qualifier_start:qualifier_end]
    full_topic = request[first:full_end]
    quote = next((mark for mark in ("`", '"', "'") if mark not in full_topic), "")
    if not quote or "\n" in full_topic or "\r" in full_topic:
        return message
    directive = request[:first]
    if _back(written, root.idx - ahead) == 0:
        directive = directive[:1].lower() + directive[1:]
    prefix = f"{qualifier[:1].upper() + qualifier[1:]}, {directive}"
    suffix = request[full_end:]
    restatements = (f"{prefix}{quote}{request[first:last]}{quote}{suffix}",
                    f"{prefix}{quote}{full_topic}{quote}{suffix}")
    return InquiryScopeGap(
        hashlib.sha256(request.encode()).hexdigest(), (qualifier_start, qualifier_end), (first, full_end), (first, last),
        f"Does ‘{qualifier}’ name the source to search, or is it part of the topic?",
        restatements, tuple(settings.items()),
    )


def _unresolved_topic_locator(
    owner: Any, field: str, contract: InquiryContent, request: str, scope: SharedPastScope | None,
) -> InquiryScopeGap | str:
    """Keep a trailing catalog locator open when it is inside an ordinary topic."""
    written = _written_in(request)
    plain, _ = _in_plain_words(request, written)
    document, ahead = _read_as_asked(plain)
    sentences = tuple(document.sents) if document is not None else ()
    if len(sentences) != 1:
        return ""
    root = sentences[0].root
    if requested_predicates(document) != {root.i} or directed_predicates(document) != {root.i}:
        return ""
    topics = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.pos_ in {"NOUN", "PROPN"}]
    particles = [word for word in root.children if word.dep_ == "prt"]
    if len(topics) != 1 or any((root.lemma_, word.lemma_) not in contract.topic_particles for word in particles):
        return ""
    topic, = topics
    covered = {root, *topic.subtree, *particles}
    covered.update(word for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if any(word not in covered and not (word.is_punct or word.is_space)
           for word in sentences[0] if word.idx >= ahead):
        return ""
    catalog = tuple(source for source in registered_inquiry_sources(owner)
                    if source.identity == (contract.source_identity or contract.qualified_source_identity))
    solutions = []
    for locator in topic.subtree:
        if (locator.dep_ != "prep" or locator.right_edge != topic.right_edge
                or not admits_inquiry_relation(owner, ("", root.lemma_, locator.lemma_))):
            continue
        nouns = [word for word in locator.children if word.dep_ == "pobj" and word.pos_ in {"NOUN", "PROPN"}]
        if len(nouns) != 1:
            continue
        noun, = nouns
        mention = " ".join(word.text for word in noun.subtree if word.dep_ != "det" or word.head != noun)
        solutions.extend((locator, source) for source in _matching_sources(mention, catalog))
    if len(solutions) != 1:
        return ""
    (locator, source), = solutions
    scope = scope or _active_scope()
    if not source.available or scope is None or not scope.principal_id or not scope.session_id:
        return "The selected source is unavailable for this turn."
    settings = dict(source.parameters)
    if field in settings:
        return ""
    terms = tuple(word for word in topic.subtree if word.i < locator.left_edge.i and not word.is_punct)
    if not terms:
        return ""
    first = _back(written, terms[0].idx - ahead)
    last = _back(written, terms[-1].idx + len(terms[-1].text) - ahead)
    return _inquiry_scope_gap(request, written, ahead, root, topic, locator, first, last, settings)


def bind_registered_inquiry_arguments(
    owner: Any, form: type, request: str, *, scope: SharedPastScope | None = None,
    allow_default_source: bool = True,
) -> tuple[dict[str, Any] | None, str | PendingArguments | InquiryScopeGap]:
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
    combined, problem = _inquiry_with_separate_source(owner, form, field, contract, request, scope)
    if combined is not None or problem:
        return combined, problem
    delivery = _inquiry_delivery_setting(form, request)
    if delivery is not None:
        anchor, setting = delivery
        arguments, gap = bind_registered_inquiry_arguments(
            owner, form, anchor, scope=scope, allow_default_source=allow_default_source,
        )
        if arguments is not None or isinstance(gap, PendingArguments):
            if isinstance(setting, str):
                return None, setting
            supplied = arguments if arguments is not None else gap.observed
            if supplied.keys() & setting.keys() or (isinstance(gap, PendingArguments) and gap.missing & setting.keys()):
                return None, "The requested delivery settings conflict with another binding."
            if isinstance(gap, PendingArguments):
                return None, replace(gap, observed=supplied | setting)
            return supplied | setting, ""
        if isinstance(gap, InquiryScopeGap):
            # This gap describes the anchor only. The current turn owns the
            # whole request, including the separate delivery settings.
            supplied = dict(gap.retained_settings)
            if isinstance(setting, str) or supplied.keys() & setting.keys():
                return None, "The requested delivery settings conflict with another binding."
            return None, replace(
                gap, utterance_digest=hashlib.sha256(request.encode()).hexdigest(),
                restatements=tuple(message + request[len(anchor):] for message in gap.restatements)
                if gap.restatements is not None else None,
                retained_settings=tuple((supplied | setting).items()),
            )
        if gap:
            return None, gap
    arguments, gap = _bind_inquiry_source_or_topic(owner, form, field, contract, request, scope, allow_default_source)
    if arguments is not None and delivery is not None:
        return None, "Aura could not link the result delivery to a complete source inquiry."
    return arguments, gap


def _bind_inquiry_source_or_topic(
    owner: Any, form: type, field: str, contract: InquiryContent, request: str,
    scope: SharedPastScope | None, allow_default_source: bool,
) -> tuple[dict[str, Any] | None, str | PendingArguments | InquiryScopeGap]:
    for reader in (_read_embedded_source_inquiry, _read_direct_source, _read_adverbial_inquiry, _read_counted_source_inquiry):
        direct, problem = reader(owner, form, field, contract, request, scope)
        if direct is not None or problem:
            return direct, problem
    if gap := _unresolved_topic_locator(owner, field, contract, request, scope):
        return None, gap
    observations = held_in(request)
    reading = _source_qualified_inquiry(
        request, observations, hashlib.sha256(request.encode()).hexdigest(),
        admits_relation=lambda relation: admits_inquiry_relation(owner, relation),
        allow_reference_topic=True,
        topic_particles=contract.topic_particles,
    )
    if (reading is None or reading[0] is None) and (
        open_topic := (_read_open_particle_topic(owner, field, contract, request, scope)
                       or _read_open_source_topic(owner, form, field, contract, request, scope))
    ):
        return None, open_topic
    if (reading is None or reading[0] is None) and _unsettled_catalog_locator(
        owner, form, request, contract.source_identity or contract.qualified_source_identity,
    ):
        return None, "The request names a registered source. Aura still needs its topic or qualifiers clarified."
    if reading is None:
        if allow_default_source:
            return _default_inquiry(owner, form, field, contract, request, observations)
        return None, ""
    relation, topic, _ = reading
    if relation is None or topic is None:
        return None, ""
    mention, predicate, preposition = relation

    nominal = _source_nominal(mention)
    owned = _owned_source_description(*nominal) if nominal is not None else None
    sources = registered_inquiry_sources(owner)
    matched = _matching_sources(mention, sources)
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
    if topic.reference and topic.at is not None:
        return None, ReferencedInquiry(getattr(owner, "inquiry_object_operation"), dict(source.parameters),
                                       frozenset({field}), "What should Aura look up in that source?", topic.at)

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
    arguments = bound.given | extra
    written = _written_in(request)
    document, _ = _read_as_asked(_in_plain_words(request, written)[0])
    if document is not None:
        sentence, = tuple(document.sents)  # The source proof covers one sentence.
        count = _requested_result_count(form, sentence.root, delivery=False)
        if isinstance(count, str):
            return None, count
        if count is not None:
            name, value, _ = count
            if name in arguments and arguments[name] != value:
                return None, "The requested count conflicts with another binding."
            arguments[name] = value
    return arguments, ""
