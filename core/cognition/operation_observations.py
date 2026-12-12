"""Bind a question about an observable property to its declared read effect."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any

from core.cognition.what_each_input_is import (
    _ITSELF,
    Held,
    Inputs,
    _argument_metadata,
    _back,
    _could_be,
    _in_plain_words,
    _read_as_asked,
    _role_words,
    _semantic_type,
    _written_in,
    held_in,
    requested_predicates,
)
from core.runtime.argument_types import (
    ArgumentRole,
    ClauseContent,
    OperationBudget,
    OperationObservation,
    OptionArguments,
    PrepositionalOperand,
    operation_argument_contracts,
)
from core.runtime.pending_arguments import PendingArguments


def read_addressed_operation_instrument(
    form: type, said: str, *, selector: str, operations: Mapping[str, OptionArguments], eligible: Collection[str],
) -> Inputs | None:
    """Bind an observed operand and an explicit observation instrument."""
    instrument = getattr(form, "operation_endpoint_instrument", None)
    if not instrument:
        return None
    carriers = getattr(form, "operation_carriers", ())
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    root = next(doc.sents).root
    if root.lemma_ != instrument[0] or requested_predicates(doc) != {root.i}:
        return None
    operands = [word for word in root.children
                if word.dep_ in {"obj", "dobj"} and word.idx - ahead in positions]
    carriers_of_method = [(head, noun) for head in root.children for noun in head.children
                          if ((head.dep_ == "prep" and head.lemma_ == instrument[1] and noun.dep_ == "pobj")
                              or (head.dep_ == "advcl" and head.tag_ == "VBG" and head.lemma_ in carriers
                                  and noun.dep_ in {"obj", "dobj"}))]
    if len(operands) != 1 or len(carriers_of_method) != 1:
        return None
    operand, = operands
    (carrier, event), = carriers_of_method
    labels = {rule.label for rule in _argument_metadata(form.model_fields[selector]) if isinstance(rule, ArgumentRole)}
    declared = {name.casefold(): name for name in operations if name.casefold() in eligible}
    operators = [word for word in event.children
                 if word.dep_ in {"compound", "amod"} and word.text.casefold() in declared]
    if event.lemma_ not in labels or len(operators) != 1:
        return None
    operator, = operators
    selected = declared[operator.text.casefold()]
    conjunctions = [word for word in event.children if word.dep_ == "cc" and word.lemma_ == "and" and word.i > event.i]
    if len(conjunctions) > 1:
        return None
    setting_start = None
    settings = {}
    if conjunctions:
        from core.cognition.artifact_property_clauses import read_property_clause

        conjunction, = conjunctions
        setting_start = _back(written, conjunction.idx + len(conjunction.text) - ahead)
        suffix = said[setting_start:]
        setting_start += len(suffix) - len(suffix.lstrip())
        permitted = operations[selected].optional & getattr(form, "operation_property_fields", frozenset())
        carrier_text = "Use "
        settings = read_property_clause(form, carrier_text + said[setting_start:], allowed_fields=permitted)
        if not settings or any(item.at is None for item in settings.values()):
            return None
    covered = {root, operand, carrier, event, operator}
    covered.update(word for word in root.children if word.dep_ in {"aux", "nsubj", "intj"})
    covered.update(word for owner in (operand, event) for word in owner.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    boundary = conjunctions[0].i if conjunctions else len(doc)
    if (max(word.i for word in covered) >= boundary
            or any(word not in covered and word.idx >= ahead and not (word.is_punct or word.is_space)
                   for word in doc[:boundary])):
        return None

    sort, value, start, stop = written[positions[operand.idx - ahead]]
    digest = hashlib.sha256(said.encode()).hexdigest()
    observed = Held(value, sort, "operation operand", "what was said", (start, stop), utterance_digest=digest)
    projected = []
    for name, info in form.model_fields.items():
        metadata = _argument_metadata(info)
        if (ClauseContent.DIRECT_OPERAND not in metadata
                or not any(isinstance(rule, OperationObservation) and rule.operation == selected for rule in metadata)
                or not operations[selected].accepts_supplied({name}) or operations[selected].required - {name}):
            continue
        valid, typed = _could_be(observed, info, _semantic_type(info))
        if valid:
            projected.append((name, typed))
    if len(projected) != 1:
        return None
    (name, typed), = projected
    if not operations[selected].accepts_supplied({name, *settings}):
        return None
    left = _back(written, operator.idx - ahead)
    right = _back(written, operator.idx + len(operator.text) - ahead)
    readings = {
        selector: Held(selected, "operation", "instrument named by the request", "what was said",
                       (left, right), utterance_digest=digest),
        name: replace(observed, value=typed),
    }
    if setting_start is not None:
        for field, item in settings.items():
            low, high = item.at
            offset = setting_start - len(carrier_text)
            readings[field] = replace(item, at=(low + offset, high + offset),
                                      construction_span=(setting_start, len(said)), utterance_digest=digest)
    return Inputs({field: item.value for field, item in readings.items()}, readings)


def read_nominal_operation_budget(
    form: type, said: str, *, selector: str, operations: Mapping[str, OptionArguments], eligible: Collection[str],
) -> Inputs | None:
    """Bind an exact operation and the measured allowance attached to it."""
    budgets = [(field, info, rule) for field, info in form.model_fields.items()
               for rule in _argument_metadata(info) if isinstance(rule, OperationBudget)]
    if not budgets:
        return None
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    sentences = tuple(document.sents) if document is not None else ()
    if len(sentences) != 1:
        return None
    root = sentences[0].root
    relevant = [(field, info, spec) for field, info, spec in budgets if spec.predicate == root.lemma_]
    if len(relevant) != 1 or requested_predicates(document) != {root.i}:
        return None
    budget_name, budget_info, spec = relevant[0]
    operand_info = form.model_fields.get(spec.anchor)
    if operand_info is None or ClauseContent.DIRECT_OPERAND not in _argument_metadata(operand_info):
        return None
    roles = {role.label for role in _argument_metadata(form.model_fields[selector]) if isinstance(role, ArgumentRole)}
    objects = [word for word in root.children if word.dep_ in {"obj", "dobj"}]
    direct_events = [(word, None, None) for word in objects if word.lemma_ in roles]
    allocated = [(event, amount, relation) for amount in objects for owner in (amount, root)
                 for relation in owner.children if relation.dep_ == "prep" and relation.lemma_ == "for"
                 and relation.i == amount.i + 1
                 for event in relation.children if event.dep_ == "pobj" and event.lemma_ in roles]
    events = direct_events + allocated
    if not events:
        return _allocate_to_infinitive(
            form, said, selector, operations, eligible, root, ahead, written, objects, budget_name, budget_info, spec,
        )
    if len(events) != 1:
        return None
    event, fronted_amount, allocation = events[0]
    operators = [word for word in document if word.text in operations and word.i + 1 == event.i
                 and ((word.head == event and word.dep_ in {"amod", "compound"})
                      or (word.head == root and word.dep_ in {"dative", "iobj"}))]
    if len(operators) != 1:
        return None
    operator, = operators
    allowed = operations[operator.text]
    if (operator.text.casefold() not in eligible or allowed.required - {spec.anchor, budget_name}
            or not allowed.accepts_supplied({spec.anchor, budget_name})):
        return None
    relations = {rule.preposition for rule in _argument_metadata(operand_info)
                 if isinstance(rule, PrepositionalOperand) and rule.anchor is None}
    endpoints = [(edge, noun, positions[noun.idx - ahead])
                 for owner in (root, event, operator) for edge in owner.children
                 if edge.dep_ in {"prep", "dative"} and edge.pos_ == "ADP" and edge.lemma_ in relations
                 for noun in edge.children if noun.dep_ == "pobj" and noun.idx - ahead in positions]
    if len(endpoints) != 1:
        return None
    edge, noun, index = endpoints[0]
    sort, value, start, stop = written[index]
    endpoint = Held(value, sort, "operation operand", "what was said", (start, stop))
    valid, typed = _could_be(endpoint, operand_info, _semantic_type(operand_info))
    if not valid:
        return None

    if fronted_amount is None:
        amounts = [word for owner in (root, event, noun) for word in owner.children
                   if (word.dep_ == "npadvmod" or owner == noun and word.dep_ == "appos")
                   and word.left_edge.i > noun.i]
        if len(amounts) != 1:
            return None
        terms = tuple(amounts[0].subtree)
    else:
        terms = tuple(word for word in fronted_amount.subtree if word.i < allocation.i)
        if not terms or tuple(document[terms[0].i:allocation.i]) != terms:
            return None
    first, last = terms[0], terms[-1]
    start = _back(written, first.idx - ahead)
    stop = _back(written, last.idx + len(last.text) - ahead)
    carrier = "Use "
    readings = [held for held in held_in(carrier + said[start:stop]) if held.measure is not None
                and held.at == (len(carrier), len(carrier) + stop - start)]
    if len(readings) != 1:
        return None
    limit, = readings
    valid, seconds = _could_be(limit, budget_info, _semantic_type(budget_info))
    if not valid:
        return None
    covered = {root.i, event.i, operator.i, edge.i, noun.i, *(word.i for word in terms)}
    if allocation is not None:
        covered.add(allocation.i)
    covered.update(word.i for owner in (event, operator, noun) for word in owner.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if any(word.idx >= ahead and word.i not in covered and not (word.is_space or word.is_punct) for word in document):
        return None

    digest = hashlib.sha256(said.encode()).hexdigest()
    operation_span = (_back(written, operator.idx - ahead),
                      _back(written, operator.idx + len(operator.text) - ahead))
    return Inputs({selector: operator.text, spec.anchor: typed, budget_name: seconds}, {
        selector: Held(operator.text, "operation", "requested operation", "what was said", operation_span,
                       utterance_digest=digest),
        spec.anchor: replace(endpoint, value=typed, utterance_digest=digest),
        budget_name: replace(limit, value=seconds, at=(start, stop), utterance_digest=digest),
    })


def _allocate_to_infinitive(
    form: type, said: str, selector: str, operations: Mapping[str, OptionArguments], eligible: Collection[str],
    root: Any, ahead: int, written: Sequence[tuple[str, str, int, int]], objects: Sequence[Any], budget_name: str,
    budget_info: Any, spec: OperationBudget,
) -> Inputs | None:
    """Allocate a closed measured allowance to an infinitival operation."""
    from core.cognition.what_each_input_is import bind_exact_operation_request

    actions = [word for word in root.children if word.dep_ == "xcomp" and word.tag_ == "VB"]
    if len(objects) != 1 or len(actions) != 1:
        return None
    (amount,), (action,) = objects, actions
    marker = action.doc[action.i - 1]
    terms = tuple(amount.subtree)
    if marker.tag_ != "TO" or marker.head != action or terms[-1].i != marker.i - 1:
        return None
    covered = {root.i, *(word.i for word in terms), *(word.i for word in action.subtree)}
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if any(word.idx >= ahead and word.i not in covered and not (word.is_space or word.is_punct) for word in root.sent):
        return None
    start = _back(written, terms[0].idx - ahead)
    end = _back(written, terms[-1].idx + len(terms[-1].text) - ahead)
    clause = "Use " + said[start:end]
    readings = [held for held in held_in(clause) if held.measure is not None and held.at == (len("Use "), len(clause))]
    if len(readings) != 1:
        return None
    reading, = readings
    valid, seconds = _could_be(reading, budget_info, _semantic_type(budget_info))
    if not valid:
        return None

    begin = _back(written, action.idx - ahead)
    bound, _ = bind_exact_operation_request(form, said[begin:], eligible=eligible, action_selector=selector)
    if bound is None or spec.anchor not in bound.given or budget_name in bound.given:
        return None
    given = bound.given | {budget_name: seconds}
    operation = operations.get(given.get(selector))
    if operation is None or not operation.accepts_supplied(given.keys() - {selector}):
        return None

    digest = hashlib.sha256(said.encode()).hexdigest()

    def shifted(span: tuple[int, int] | None) -> tuple[int, int] | None:
        return None if span is None else (span[0] + begin, span[1] + begin)

    originals = {
        name: replace(held, at=shifted(held.at), construction_span=shifted(held.construction_span),
                      clause_at=None if held.clause_at is None else held.clause_at + begin,
                      component_spans=tuple((left + begin, right + begin) for left, right in held.component_spans),
                      utterance_digest=digest)
        for name, held in bound.came_from.items()
    }
    originals[budget_name] = replace(reading, value=seconds, at=(start, end), utterance_digest=digest)
    return replace(bound, given=given, came_from=originals)


def declared_operation_observations(
    form: type, selector: str, eligible: Collection[str],
) -> tuple[tuple[str, OperationObservation], ...]:
    """Project the property questions supported by this read contract."""
    declarations = tuple(
        (name, rule) for name, info in form.model_fields.items() for rule in _argument_metadata(info)
        if isinstance(rule, OperationObservation) and rule.operation.casefold() in eligible
    )
    if not declarations:
        return ()
    contracts = operation_argument_contracts(form, selector)
    return tuple(
        (field, rule) for field, rule in declarations
        if (contract := contracts.get(rule.operation)) is not None
        and field != selector and field not in contract.inactive
    )


def read_operation_observation(
    form: type, said: str, *, selector: str, eligible: Collection[str],
) -> tuple[tuple[OperationObservation, ...], Inputs | PendingArguments | None] | None:
    """Recognize a requested property, then establish whether its read may run.

    A property and its operand can be identified before the request proves an
    invocation. Keep that scope so a supporting read cannot switch operations.
    """
    declarations = declared_operation_observations(form, selector, eligible)
    if not declarations:
        return None
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    primary = _read_property_request(form, said, declarations, selector, written, plain, positions)
    if primary is None or primary[1] is not None or len(written) != 1 or written[0][0] == "number":
        return primary
    # Use a second projection of the same opaque operand. A personal
    # pronoun cannot turn the following verb into a compound noun.
    position, = positions
    start = written[0][2]
    stop = position + len(_ITSELF)
    alternative = plain[:start] + " " * (position - start) + "it".ljust(len(_ITSELF)) + plain[stop:]
    restored = _read_property_request(form, said, declarations, selector, written, alternative, positions)
    if restored is not None and restored[1] is not None and set(restored[0]) <= set(primary[0]):
        return restored
    return primary


def _read_property_request(
    form: type, said: str, declarations: Sequence[tuple[str, OperationObservation]], selector: str,
    written: Sequence[tuple[str, str, int, int]], plain: str, positions: Mapping[int, int],
) -> tuple[tuple[OperationObservation, ...], Inputs | PendingArguments | None] | None:
    document, ahead = _read_as_asked(plain)
    if document is None:
        return None
    sentences = tuple(document.sents)
    if not sentences:
        return None
    root = sentences[0].root
    imperative = any(rule.request_predicate == root.lemma_ for _, rule in declarations)
    if root.lemma_ == "be":
        questions = [word for word in root.children if word.tag_ == "WP" and word.lemma_ == "what" and word.dep_ == "attr"]
        properties = [word for word in root.children if word.dep_ == "nsubj" and word.pos_ == "NOUN"]
        if len(questions) != 1 or len(properties) != 1:
            return None
        property_head, = properties
        property_words = _role_words(property_head)
        predicate_matches = "Pres" in root.morph.get("Tense")
        label = " ".join(word.lemma_.casefold() for word in property_words)
        candidates = [
            (field, rule, operand, {questions[0].i, edge.i})
            for field, rule in declarations if rule.label == label
            for edge in property_head.children if edge.dep_ == "prep" and edge.lemma_ == rule.relation
            for operand in edge.children if operand.dep_ == "pobj" and operand.idx - ahead in positions
        ]
    elif imperative:
        properties = [word for word in root.children if word.dep_ in {"obj", "dobj"} and word.pos_ == "NOUN"]
        if len(properties) != 1:
            return None
        property_head, = properties
        property_words = _role_words(property_head)
        label = " ".join(word.lemma_.casefold() for word in property_words)
        courtesy = {word.i for word in root.children if word.dep_ in {"aux", "nsubj", "intj"}}
        candidates = [
            (field, rule, operand, {edge.i, *courtesy})
            for field, rule in declarations if rule.label == label and rule.request_predicate == root.lemma_
            for edge in property_head.children if edge.dep_ == "prep" and edge.lemma_ == rule.relation
            for operand in edge.children if operand.dep_ == "pobj" and operand.idx - ahead in positions
        ]
        predicate_matches = True
    else:
        auxiliaries = [word for word in root.children if word.dep_ == "aux"]
        subjects = [word for word in root.children if word.dep_ == "nsubj" and word.idx - ahead in positions]
        properties = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.pos_ == "NOUN"]
        if len(auxiliaries) != 1 or len(properties) != 1:
            return None
        auxiliary, = auxiliaries
        subject_proved = len(subjects) == 1
        if not subjects and all(word.dep_ != "nsubj" for word in root.children):
            # The neutral literal placeholder can attach as a compound of
            # the predicate. The question still names the property and its
            # operand, but the attachment cannot authorize an operation.
            subjects = [word for word in root.children if word.dep_ == "compound"
                        and word.idx - ahead in positions and auxiliary.i < word.i == root.i - 1]
        if len(subjects) != 1:
            return None
        operand, = subjects
        property_head, = properties
        questions = [word for word in property_head.children if word.dep_ == "det" and word.tag_ in {"WDT", "WP"}]
        if len(questions) != 1 or not questions[0].i < property_head.i < auxiliary.i < operand.i < root.i:
            return None
        property_words = _role_words(property_head)
        label = " ".join(word.lemma_.casefold() for word in property_words)
        candidates = [
            (field, rule, operand, {questions[0].i, auxiliary.i})
            for field, rule in declarations if rule.label == label
        ]
        predicate_matches = subject_proved and "Pres" in auxiliary.morph.get("Tense")
    admitted = []
    digest = hashlib.sha256(said.encode()).hexdigest()
    for field, rule, operand, grammar in candidates:
        sort, literal, begin, end = written[positions[operand.idx - ahead]]
        observed = Held(literal, sort, "operand of an observed property", "what was said", (begin, end),
                        utterance_digest=digest)
        info = form.model_fields[field]
        valid, value = _could_be(observed, info, _semantic_type(info))
        if valid:
            admitted.append((field, rule, operand, grammar, observed, value))
    if not admitted:
        return None
    owned_rules = tuple(dict.fromkeys(candidate[1] for candidate in admitted))
    compatible = [candidate for candidate in admitted
                  if root.lemma_ in {"be", candidate[1].source_predicate, candidate[1].request_predicate}]
    if root.lemma_ == "be":
        # Distinct lexical descriptions of the same read operation say
        # the same thing when the question uses a copula.
        by_effect = {}
        for candidate in compatible:
            field, rule, operand, *_ = candidate
            by_effect[(field, rule.operation, rule.result_field, operand.i)] = candidate
        compatible = list(by_effect.values())
    if not predicate_matches or len(compatible) != 1:
        return owned_rules, None
    (field, rule, operand, grammar, observed, value), = compatible
    covered = {root.i, operand.i, *grammar, *(word.i for word in property_words)}
    covered.update(
        word.i for noun in (property_head, operand) for word in noun.children
        if word.dep_ == "det" and "Art" in word.morph.get("PronType")
    )
    if (len(sentences) != 1 or not (imperative or said.rstrip().endswith("?"))
            or requested_predicates(document) != {root.i}
            or any(word.i not in covered and not (word.is_punct or word.is_space)
                   for word in document if word.idx >= ahead)):
        return owned_rules, None
    given = {selector: rule.operation, field: value}
    missing = operation_argument_contracts(form, selector)[rule.operation].required - given.keys()
    if missing:
        names = ", ".join(name.replace("_", " ") for name in sorted(missing))
        return (rule,), PendingArguments(
            rule.operation.casefold(), given, frozenset(missing), f"What should Aura use for {names}?",
        )
    property_span = (
        _back(written, property_words[0].idx - ahead),
        _back(written, property_head.idx + len(property_head.text) - ahead),
    )
    return (rule,), Inputs(
        given=given,
        came_from={
            selector: Held(rule.operation, "operation", "observed property", observed.source, property_span,
                           utterance_digest=digest),
            field: observed,
        },
    )
