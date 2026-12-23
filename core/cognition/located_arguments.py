"""Prove which typed operand a declared action refers to and where it applies."""
from __future__ import annotations

import re
from collections.abc import Callable, Set
from dataclasses import replace
from typing import Any

from core.cognition.what_each_input_is import (
    Held,
    _argument_metadata,
    _back,
    _caller_beneficiary_terms,
    _could_be,
    _covered_quantity_clause,
    _in_plain_words,
    _literal_option_tokens,
    _read_as_asked,
    _semantic_type,
    _written_in,
    displaced_request_predicate,
    held_in,
    requested_predicates,
    the_verbs_asked_of_her,
    what_each_input_is,
)
from core.language.english_grammar import LARGE, UNIVERSAL, proves_nominal_operand
from core.language.what_she_is_asked_to_do import denied_predicates, directed_predicates
from core.runtime.argument_types import (
    ArgumentRole,
    ArgumentType,
    DeliveryAudience,
    LiteralAction,
    LocatedAction,
    NamedOperation,
    OperationBudget,
    OwnedCollectionQuery,
    PrepositionalOperand,
    QuotedProperty,
    RecentCollection,
    ScheduledDelivery,
)
from core.runtime.pending_arguments import PendingArguments


def read_named_operation(
    form: Any, said: str, resolve: Callable[[ArgumentType, str], str | None],
) -> tuple[dict[str, Any] | None, str, str]:
    """Check one complete nominal operand against the capability's current inventory."""
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None, "", ""
    root = next(document.sents).root
    if requested_predicates(document) != {root.i} or the_verbs_asked_of_her(document.text) != [root.lemma_]:
        return None, "", ""
    declarations = [(name, info, rule) for name, info in form.model_fields.items()
                    for rule in _argument_metadata(info) if isinstance(rule, NamedOperation) and rule.predicate == root.lemma_]
    if len(declarations) != 1:
        return None, "", ""
    field, info, action = declarations[0]
    objects = [word for word in root.children if word.dep_ in {"obj", "dobj"}]
    # Where nothing is its object, the resource may be carried by an adposition the operation declares for it.
    locators = [word for word in root.children if not objects and word.dep_ == "prep" and word.lemma_ in action.locators
                and any(child.dep_ == "pobj" for child in word.children)]
    if len(locators) > 1:
        return None, "", ""
    if locators:
        objects = [child for child in locators[0].children if child.dep_ == "pobj"]
    operands = _anchored_operands(form, field, root, said, written, ahead, leaving_out=frozenset(locators))
    if operands is None:
        return None, "", ""
    carried, carried_words, carried_spans = operands
    descriptors = [word for word in objects if word.lemma_ in {action.role, action.designation}]
    if len(descriptors) > 1:
        return None, "", ""
    if descriptors:
        descriptor, = descriptors
        subjects = [word for word in objects if word != descriptor]
        if not subjects:
            subjects = [word for word in descriptor.children if word.dep_ in {"compound", "amod", "appos"}]
    else:
        subjects = objects
    if not subjects:
        return None, action.operation, "Which installed resource should Aura use?"
    # A name may contain several spellings but is one contiguous constituent.
    name_tokens = sorted({word for subject in subjects for word in subject.subtree
                          if word.dep_ != "det" or "Art" not in word.morph.get("PronType")}, key=lambda word: word.i)
    if (not name_tokens or tuple(document[name_tokens[0].i:name_tokens[-1].i + 1]) != tuple(name_tokens)
            or any(word.pos_ not in {"NOUN", "PROPN", "ADJ", "NUM"} and word.tag_ != "HYPH" for word in name_tokens)):
        return None, "", ""
    begin = _back(written, name_tokens[0].idx - ahead)
    end = _back(written, name_tokens[-1].idx + len(name_tokens[-1].text) - ahead)
    index = positions.get(name_tokens[0].idx - ahead)
    # A literal inside an operand the operation declares is that operand's; any other is unaccounted for.
    elsewhere = [item for item in written
                 if not any(start <= item[2] and item[3] <= stop for start, stop in carried_spans)]
    if index is not None:
        sort, value, begin, end = written[index]
        if sort != "quoted words" or len(name_tokens) != 1 or len(elsewhere) != 1:
            return None, "", ""
    elif elsewhere:
        return None, "", ""
    else:
        value = said[begin:end]
    covered = {root.i, *(word.i for word in descriptors), *(word.i for word in name_tokens), *carried_words}
    covered.update(word.i for word in locators)
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    covered.update(word.i for word in document if word.head.i in covered and word.dep_ == "det"
                   and "Art" in word.morph.get("PronType"))
    if any(word.i not in covered and not (word.is_space or word.is_punct) for word in document if word.idx >= ahead):
        return None, "", ""
    literal = Held(value, "words", action.role, "what was said", (begin, end))
    valid, _ = _could_be(literal, info, action.operand_type)
    identity = resolve(action.operand_type, value) if valid else None
    if identity is None:
        return None, action.operation, "The named resource could not be verified in the current inventory."
    valid, accepted = _could_be(Held(identity, "words", action.role, "inventory"), info, action.operand_type)
    if not valid or action.selector not in form.model_fields or action.selector == field or action.selector in carried:
        return None, action.operation, "The observed resource does not fit this operation's contract."
    return {**carried, field: accepted, action.selector: action.operation}, action.operation, ""


def _anchored_operands(
    form: Any, anchor: str, root: Any, said: str, written: list[tuple[str, str, int, int]], ahead: int,
    *, leaving_out: frozenset[Any] = frozenset(),
) -> tuple[dict[str, Any], set[int], list[tuple[int, int]]] | None:
    """What the adpositions on ``root`` carry into the fields declared for them on ``anchor``: each field's value, the
    words read, and where in what was said each value lies. An adposition no field declares is left unread, for the
    caller to refuse as words it cannot account for. None where one is read more than one way, or carries nothing its
    field can hold."""
    observed: list[Held] | None = None
    arguments: dict[str, Any] = {}
    words: set[int] = set()
    spans: list[tuple[int, int]] = []
    for locator in root.children:
        if locator.dep_ != "prep" or locator in leaving_out:
            continue
        fields = [name for name, info in form.model_fields.items() if any(
            isinstance(rule, PrepositionalOperand) and rule.anchor in {anchor, None}
            and rule.preposition == locator.lemma_ for rule in _argument_metadata(info))]
        objects = [word for word in locator.children if word.dep_ == "pobj"]
        if not fields:
            continue
        if len(fields) != 1 or len(objects) != 1 or fields[0] in arguments:
            return None
        name, = fields
        operand = sorted(objects[0].subtree, key=lambda word: word.i)
        span = (_back(written, operand[0].idx - ahead), _back(written, operand[-1].idx + len(operand[-1].text) - ahead))
        if observed is None:
            observed = held_in(said)
        info = form.model_fields[name]
        readings = [_could_be(item, info, _semantic_type(info)) for item in observed
                    if item.at == span and not item.outside]
        valid = [value for fits, value in readings if fits]
        if not valid or any(value != valid[0] for value in valid):
            return None
        arguments[name] = valid[0]
        words.update((locator.i, *(word.i for word in operand)))
        spans.append(span)
    return arguments, words, spans


def _instrumental_literal_action(
    form: Any, said: str, root: Any, ahead: int, written: list[tuple[str, str, int, int]],
    declarations: list[tuple[str, Any, LocatedAction]],
) -> tuple[dict[str, Any] | None, str, PendingArguments | None]:
    """An explicit instrument can own the action in its infinitival complement."""
    if root.lemma_ != "use" or requested_predicates(root.doc) != {root.i}:
        return None, "", None
    from core.cognition.what_each_input_is import bind_exact_literal_action

    instruments = [word for word in root.children if word.dep_ in {"dobj", "obj"}]
    actions = [word for word in root.children if word.dep_ == "xcomp" and word.pos_ == "VERB"]
    if len(instruments) != 1 or len(actions) != 1:
        return None, "", None
    instrument, = instruments
    action, = actions
    infinitives = [word for word in action.children if word.tag_ == "TO" and word.i + 1 == action.i]
    if len(infinitives) != 1 or any(
        word != instrument and (word.dep_ != "det" or "Art" not in word.morph.get("PronType"))
        for word in instrument.subtree
    ):
        return None, "", None
    applicable = [(info, contract) for _, info, contract in declarations
                  if contract.nominal == instrument.lemma_ and contract.predicate == action.lemma_
                  and not (contract.missing or contract.caller or contract.locator_is_value)]
    if len(applicable) != 1:
        return None, "", None
    info, contract = applicable[0]
    selectors = {entry.fixed_input for entry in _argument_metadata(info) if isinstance(entry, LiteralAction)
                 and entry.predicate == action.lemma_ and entry.fixed_input and entry.fixed_input[1] == contract.operation}
    if len(selectors) != 1:
        return None, "", None
    selector, = selectors
    terms = {root.i, infinitives[0].i, *(word.i for word in instrument.subtree)}
    terms.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if any(word.i not in terms and not (word.is_space or word.is_punct) for word in root.sent if word.i < action.i):
        return None, "", None
    begin = _back(written, action.idx - ahead)
    bound, _, _ = bind_exact_literal_action(form, said[begin:])
    validate = getattr(form, "literal_action_gap", None)
    if bound is None or bound.get(selector[0]) != selector[1] or not callable(validate) or validate(bound):
        return None, "", None
    return {name: value for name, value in bound.items() if name != selector[0]}, contract.operation, None


def _unresolved_type_modifiers(operand: Any, spec: LocatedAction) -> set[int]:
    return {word.i for word in operand.children if word.lemma_ in spec.unresolved_modifiers
            and word.dep_ in {"compound", "amod"} and not tuple(word.children)}


def _unresolved_located_literal(
    form: Any, said: str, root: Any, ahead: int, written: list[tuple[str, str, int, int]],
    begins: dict[int, int], declarations: list[tuple[str, Any, LocatedAction]],
) -> PendingArguments | None:
    """Keep the exact settings when the requested action names its operand only by type."""
    kinds = [(field, spec) for field, _, spec in declarations
             if spec.predicate == root.lemma_ and spec.unresolved_nominal and spec.missing == (field,)]
    if len(kinds) != 1:
        return None
    field, spec = kinds[0]
    operands = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.lemma_ == spec.unresolved_nominal]
    if len(operands) != 1:
        return None
    operand, = operands
    articles = {word.i for word in operand.children if word.dep_ == "det" and "Art" in word.morph.get("PronType")}
    kind = _unresolved_type_modifiers(operand, spec)
    covered = {root.i, operand.i, *articles, *kind}
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    observed = held_in(said)
    arguments = {}
    for locator in root.children:
        if locator.dep_ != "prep":
            continue
        fields = [name for name, info in form.model_fields.items() if any(
            isinstance(rule, PrepositionalOperand) and rule.anchor == field and rule.preposition == locator.lemma_
            for rule in _argument_metadata(info)
        )]
        values = [(word, written[index]) for word in locator.children
                  if word.dep_ == "pobj" and (index := begins.get(word.idx - ahead)) is not None]
        if len(fields) != 1 or len(values) != 1:
            continue
        name, = fields
        word, (_, literal, start, end) = values[0]
        info = form.model_fields[name]
        readings = [_could_be(item, info, _semantic_type(info)) for item in observed
                    if item.at == (start, end) and item.value == literal and not item.outside]
        valid = [value for fits, value in readings if fits]
        if not valid or any(value != valid[0] for value in valid) or name in arguments:
            return None
        arguments[name] = valid[0]
        covered.update((locator.i, word.i, *(child.i for child in word.children if child.dep_ == "det")))
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           for word in root.sent if word.idx >= ahead):
        return None
    # A bare operand belongs to no one action: "Run a command." could be a game's, a chat's or a terminal's. A declared
    # kind ("a shell command") or a setting observed for this action ("in '/tmp'") makes it this action's.
    if not (kind or arguments):
        return None
    return PendingArguments(spec.operation, arguments, frozenset({field}), spec.question)


def _caller_possessor(noun: Any) -> Any | None:
    possessors = [word for word in noun.children if word.dep_ == "poss"]
    if len(possessors) == 1 and "1" in possessors[0].morph.get("Person") and "Sing" in possessors[0].morph.get("Number"):
        return possessors[0]
    return None


def names_caller_collection(form: Any, said: str) -> bool:
    """Keep an owned name out of a public lookup inferred by another reader."""
    kinds = {kind for field in form.model_fields.values() for rule in _argument_metadata(field)
             if isinstance(rule, RecentCollection) for kind in {rule.collection, *rule.members}}
    kinds.update(rule.collection for field in form.model_fields.values() for rule in _argument_metadata(field)
                 if isinstance(rule, OwnedCollectionQuery))
    if not kinds:
        return False
    document, _ = _read_as_asked(_in_plain_words(said, _written_in(said))[0])
    return document is not None and any(word.lemma_ in kinds and _caller_possessor(word) is not None for word in document)


def _owned_query_source(predicate: Any, spec: OwnedCollectionQuery) -> tuple[Any, Any] | None:
    if predicate.lemma_ != spec.predicate:
        return None
    sources = []
    for noun in predicate.children:
        if noun.dep_ not in {"dobj", "obj"} or noun.lemma_ != spec.collection:
            continue
        caller = _caller_possessor(noun)
        if caller is not None and all(
            word == caller or (word.dep_ == "prep" and word.lemma_ == spec.relation) for word in noun.children
        ):
            sources.append((noun, caller))
    return sources[0] if len(sources) == 1 else None


def _recover_owned_collection_query(
    form: Any, said: str, plain: str, document: Any, ahead: int,
    written: list[tuple[str, str, int, int]], positions: dict[int, int],
    declarations: list[tuple[str, OwnedCollectionQuery]],
) -> tuple[dict[str, Any] | None, str, PendingArguments | None] | None:
    """Recover a missing topic reading with the same observed act and owner."""
    if len(tuple(document.sents)) != 1:
        return None
    acts = requested_predicates(document)
    displaced = displaced_request_predicate(document) if not acts else None
    anchors = [
        (field, spec, verb.idx - ahead, source[0].idx - ahead)
        for verb in document
        if (acts == {verb.i} or verb == displaced)
        and not any(word.dep_ == "neg" for word in verb.children)
        for field, spec in declarations if (source := _owned_query_source(verb, spec)) is not None
    ]
    if len(anchors) != 1:
        return None
    (field, spec, predicate_at, source_at), = anchors
    for grammar in (LARGE, UNIVERSAL):
        alternative, offset = _read_as_asked(plain, grammar=grammar)
        if alternative is None or len(tuple(alternative.sents)) != 1:
            continue
        root = next(alternative.sents).root
        source = _owned_query_source(root, spec)
        if (source is None or root.idx - offset != predicate_at or source[0].idx - offset != source_at
                or directed_predicates(alternative) != {root.i}):
            continue
        result = _read_owned_collection_query(form, said, alternative, root, offset, written, positions, [(field, spec)])
        if result is not None:
            return result
    return None


def _read_owned_collection_query(
    form: Any, said: str, document: Any, root: Any, ahead: int,
    written: list[tuple[str, str, int, int]], positions: dict[int, int],
    declarations: list[tuple[str, OwnedCollectionQuery]],
) -> tuple[dict[str, Any] | None, str, PendingArguments | None] | None:
    """Own each part of a scoped query, including separately typed time."""
    from core.language.stated_window import named_calendar_month

    if len(tuple(document.sents)) != 1 or requested_predicates(document) != {root.i}:
        return None
    readings = []
    for field, spec in declarations:
        if root.lemma_ != spec.predicate or not {spec.month, spec.year} <= form.model_fields.keys():
            continue
        if spec.fixed_input is not None and (
            spec.fixed_input[0] == field or spec.fixed_input[0] not in form.model_fields
        ):
            continue
        found = _owned_query_source(root, spec)
        if found is None:
            continue
        source, caller = found
        topics = [(edge, noun) for owner in (source, root) for edge in owner.children
                  if edge.dep_ == "prep" and edge.lemma_ == spec.relation
                  for noun in edge.children if (noun.dep_ == "pobj" and noun.pos_ in {"NOUN", "PROPN"})
                  or (noun.dep_ == "pcomp" and noun.tag_ == "VBG")]
        if len(topics) > 1:
            continue
        covered = {root, source, caller}
        covered.update(word for word in root.children if word.dep_ in {"intj", "nsubj", "aux"})
        arguments = {spec.fixed_input[0]: spec.fixed_input[1]} if spec.fixed_input is not None else {}
        if topics:
            (edge, topic), = topics
            nominal = {topic}
            nominal.update(part for part in topic.children if part.dep_ in {"det", "amod", "compound"}
                           and not tuple(part.children))
            if topic.dep_ == "pcomp":
                objects = [part for part in topic.children if part.dep_ in {"dobj", "obj"}
                           and part.pos_ in {"NOUN", "PROPN"}]
                if len(objects) != 1:
                    continue
                target, = objects
                nominal.add(target)
                nominal.update(part for part in target.children if part.dep_ in {"det", "amod", "compound"}
                               and not tuple(part.children))
            covered.update((edge, *nominal))
            index = positions.get(topic.idx - ahead)
            if index is not None and written[index][0] == "quoted words":
                arguments[field] = written[index][1]
            elif index is None and all(part.idx - ahead not in positions for part in nominal):
                first = min(nominal, key=lambda word: word.i)
                last = max(nominal, key=lambda word: word.i)
                if last.i - first.i + 1 != len(nominal):
                    continue
                start = _back(written, first.idx - ahead)
                stop = _back(written, last.idx + len(last.text) - ahead)
                arguments[field] = said[start:stop]
            else:
                continue
            periods = [(edge, noun, month) for owner in (root, topic) for edge in owner.children
                       if edge.dep_ == "prep" and edge.lemma_ in spec.period_relations
                       for noun in edge.children if noun.dep_ == "pobj" and noun.pos_ in {"NOUN", "PROPN"}
                       and (month := named_calendar_month(noun.text)) is not None]
            if len(periods) > 1:
                continue
            if periods:
                (edge, noun, month), = periods
                years = [part for part in noun.children
                         if part.dep_ == "nummod" and part.i == noun.i + 1 and part.text.isdecimal() and len(part.text) == 4]
                covered.update((edge, noun, *years))
                arguments[spec.month] = month
                if years:
                    arguments[spec.year] = int(years[0].text)
        uncovered = {part for part in document if part.idx >= ahead and part not in covered
                     and not (part.is_punct or part.is_space)}
        if uncovered:
            if not topics or index is not None or spec.month in arguments:
                continue
            tail = tuple(document[topic.left_edge.i:max(part.i for part in uncovered) + 1])
            if not tail or tail[0].i != edge.i + 1 or tail[-1] not in uncovered or not uncovered <= set(tail):
                continue
            if any(part not in uncovered | nominal and not part.is_space for part in tail):
                continue
            stop = _back(written, tail[-1].idx + len(tail[-1].text) - ahead)
            value = said[start:stop]
            if any(first < stop and last > start for _, _, first, last in written) or not proves_nominal_operand(value):
                continue
            arguments[field] = value
        if field not in arguments:
            readings.append((None, spec.operation, PendingArguments(
                spec.operation, arguments, frozenset({field}), "What should Aura look for in this collection?",
            )))
        elif spec.month in arguments and spec.year not in arguments:
            readings.append((None, spec.operation, PendingArguments(
                spec.operation, arguments, frozenset({spec.year}), "Which year should Aura search?",
            )))
        else:
            readings.append((arguments, spec.operation, None))
    return readings[0] if len(readings) == 1 else None


def _collection_result_window(document: Any, root: Any, source: Any, spec: RecentCollection,
                              acts: frozenset[int], caller_owned: bool) -> tuple[Any, Any] | None:
    if acts == {root.i}:
        if source.lemma_ in spec.members:
            return root, source
        windows = [(prep, noun) for owner in (root, source) for prep in owner.children
                   if prep.dep_ == "prep" and prep.lemma_ == spec.preposition
                   for noun in prep.children if noun.dep_ == "pobj" and noun.lemma_ in spec.members]
    elif caller_owned and spec.delivery and len(acts) == 2:
        delivery, = acts - {root.i}
        verb = document[delivery]
        if verb.lemma_ != spec.delivery or not (verb.dep_ == "ROOT" or verb.dep_ == "conj" and verb.head == root):
            return None
        windows = [(verb, noun) for noun in verb.children if noun.dep_ in {"obj", "dobj"}
                   and (noun.lemma_ in spec.members or noun.like_num and any(
                       child.dep_ == "det" and "Def" in child.morph.get("Definite") for child in noun.children
                   ))]
    else:
        return None
    return windows[0] if len(windows) == 1 else None


def _read_recent_collection(
    form: Any, document: Any, root: Any, ahead: int, declarations: list[tuple[str, RecentCollection]],
) -> tuple[dict[str, Any] | None, str, PendingArguments | None] | None:
    """Prove the collection, ordering boundary and number belonging to one act."""
    from core.conversation.request_coverage import _count_value

    acts = requested_predicates(document)
    if root.i not in acts:
        return None
    matches = []
    owned = set()
    for field, spec in declarations:
        if root.lemma_ != spec.predicate:
            continue
        sources = [word for word in root.children if word.dep_ in {"obj", "dobj"}
                   and word.lemma_ in {spec.collection, *spec.members}]
        if len(sources) != 1:
            continue
        source, = sources
        possessor = _caller_possessor(source)
        if source.lemma_ in spec.members and possessor is None:
            continue
        owned.add(spec.operation)
        window = _collection_result_window(document, root, source, spec, acts, possessor is not None)
        if window is None:
            continue
        carrier, noun = window
        counts = [noun] if noun.like_num else [word for word in noun.children if word.dep_ == "nummod" and word.like_num]
        edges = []
        for word in noun.children:
            if word.dep_ != "amod":
                continue
            modifiers = tuple(word.children)
            if not modifiers and (word.lemma_ == "last" or word.tag_ == "JJS" and word.lemma_ == "late"):
                edges.append({word.i})
            elif (word.lemma_ == spec.order_property and len(modifiers) == 1 and modifiers[0].dep_ == "advmod"
                  and modifiers[0].lemma_ == "most" and "Sup" in modifiers[0].morph.get("Degree")
                  and not tuple(modifiers[0].children)):
                edges.append({word.i, modifiers[0].i})
        restriction = [word for parent in {source, noun} for word in parent.children
                       if word.dep_ == "amod" and word.lemma_ == spec.restriction]
        order_counts = {0, 1} if spec.ordered_by_default else {1}
        if len(counts) != 1 or len(edges) not in order_counts or len(restriction) != bool(spec.restriction):
            continue
        count, = counts
        size = _count_value(count.text)
        if size is None or not 1 <= size <= spec.maximum:
            continue
        covered = {root.i, source.i, carrier.i, noun.i, count.i, *(word.i for word in restriction)}
        covered.update(*edges)
        covered.update(word.i for parent in (source, noun) for word in parent.children
                       if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
        if possessor is not None:
            covered.add(possessor.i)
        covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
        if carrier.dep_ == "conj":
            covered.update(word.i for word in root.children if word.dep_ == "cc" and word.i < carrier.i
                           and "Cmp" in word.morph.get("ConjType"))
        if any(word.i not in covered and not (word.is_space or word.is_punct) for word in document if word.idx >= ahead):
            continue
        arguments = {field: size}
        if spec.selection is not None:
            selection, value = spec.selection
            if selection == field or selection not in form.model_fields:
                continue
            arguments[selection] = value
        matches.append((arguments, spec.operation, None))
    if len(matches) == 1:
        return matches[0]
    if len(owned) == 1:
        operation, = owned
        return None, operation, PendingArguments(
            operation, {}, frozenset({"collection_window"}),
            "Which entries from that collection should Aura read? Specify the ordering, count, and any filters.",
        )
    return None


def _read_literal_operation_budget(
    form: Any, said: str, root: Any, ahead: int, written: list[tuple[str, str, int, int]],
    amounts: list[Any], declarations: list[tuple[str, Any, LocatedAction]], budgets: list[tuple[str, Any, OperationBudget]],
) -> tuple[dict[str, Any] | None, str, PendingArguments | None]:
    """Allocate a measured duration to a literal operation in its declared medium."""
    quoted = {(lo, hi): (kind, value) for kind, value, lo, hi in written}
    literals = []
    for operand in root.children:
        if operand.dep_ not in {"iobj", "dative", "obj", "dobj"}:
            continue
        first, last = operand.left_edge, operand.right_edge
        offset = (_back(written, first.idx - ahead), _back(written, last.idx + len(last.text) - ahead))
        if offset in quoted and not any(term.dep_ != "det" for term in operand.children):
            literals.append((operand, offset))
    if len(literals) != 1:
        return None, "", None
    operand, address = literals[0]
    sort, literal = quoted[address]
    measured_amounts = []
    carrier = "Use "
    for amount in amounts:
        first, last = amount.left_edge, amount.right_edge
        if first.i <= operand.i:
            continue
        start = _back(written, first.idx - ahead)
        end = _back(written, last.idx + len(last.text) - ahead)
        measured_amounts.extend(
            (amount, value) for value in held_in(carrier + said[start:end])
            if value.measure is not None and value.at == (len(carrier), len(carrier) + end - start)
        )
    if len(measured_amounts) != 1:
        return None, "", None
    (amount, measure), = measured_amounts
    last = amount.right_edge
    placements = [(edge, noun) for edge in root.children if edge.dep_ == "prep" and edge.i > last.i
                  for noun in edge.children if noun.dep_ == "pobj" and noun.pos_ == "NOUN"
                  and all(word == noun or word.dep_ == "det" and "Art" in word.morph.get("PronType")
                          for word in noun.subtree)]
    if len(placements) != 1:
        return None, "", None
    edge, noun = placements[0]
    covered = {root.i, *(word.i for word in operand.subtree), *(word.i for word in amount.subtree),
               edge.i, *(word.i for word in noun.subtree)}
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if any(word.idx >= ahead and word.i not in covered and not (word.is_space or word.is_punct)
           for word in root.sent):
        return None, "", None
    meanings = {
        (name, rule.operation) for name, _, rule in declarations if rule.operand_type is not None
        and rule.preposition == edge.lemma_ and rule.nominal == noun.lemma_ and not rule.missing
        and not rule.locator_is_value and not rule.caller
    }
    matches = [(duration, info, spec.anchor, operation) for duration, info, spec in budgets
               for anchor, operation in meanings if spec.anchor == anchor]
    if len(matches) != 1:
        return None, "", None
    duration, info, anchor, operation = matches[0]
    operand_info = form.model_fields[anchor]
    valid, value = _could_be(Held(literal, sort, "allocated operation operand", "what was said", address),
                            operand_info, _semantic_type(operand_info))
    measured, delay = _could_be(measure, info, _semantic_type(info))
    if not valid or not measured:
        return None, "", None
    return {anchor: value, duration: delay}, operation, None


def _read_budgeted_operation(
    form: Any, said: str, root: Any, ahead: int, written: list[tuple[str, str, int, int]],
    declarations: list[tuple[str, Any, LocatedAction]],
) -> tuple[dict[str, Any] | None, str, PendingArguments | None]:
    """Keep the allowance local to its proved operation and its caller."""
    budgets = [(name, info, rule) for name, info in form.model_fields.items()
               for rule in _argument_metadata(info)
               if isinstance(rule, OperationBudget) and rule.predicate == root.lemma_]
    if not budgets:
        return None, "", None
    amounts = [word for word in root.children if word.dep_ in {"obj", "dobj"}]
    actions = [word for word in root.subtree if word.pos_ == "VERB"
               and (word.dep_ == "xcomp" and word.head == root or word.dep_ == "acl" and word.head in amounts)]
    if not actions:
        return _read_literal_operation_budget(form, said, root, ahead, written, amounts, declarations, budgets)
    if len(amounts) != 1:
        return None, "", None
    amount, = amounts
    if len(actions) != 1:
        return None, "", None
    action, = actions
    if any(word.dep_ in {"nsubj", "nsubjpass"} for word in action.children):
        return None, "", None
    infinitives = [word for word in action.children if word.tag_ == "TO" and word.i + 1 == action.i]
    if len(infinitives) != 1:
        return None, "", None
    infinitive, = infinitives
    terms = sorted(set(amount.subtree) - set(action.subtree), key=lambda word: word.i)
    if not terms or tuple(root.doc[terms[0].i:infinitive.i]) != tuple(terms):
        return None, "", None
    covered = {root.i, *(word.i for word in terms), *(word.i for word in action.subtree)}
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if any(word.idx >= ahead and word.i not in covered and not (word.is_space or word.is_punct)
           for word in root.sent):
        return None, "", None

    start = _back(written, terms[0].idx - ahead)
    stop = _back(written, terms[-1].idx + len(terms[-1].text) - ahead)
    measure_text = "Use " + said[start:stop]
    measured = [value for value in held_in(measure_text)
                if value.measure is not None and value.at == (len("Use "), len(measure_text))]
    if len(measured) != 1:
        return None, "", None
    measure, = measured
    begin = _back(written, action.idx - ahead)
    supplied, operation, pending = read_located_action(form, said[begin:], _read_budget=False)
    if supplied is None and pending is None:
        return None, "", None
    anchors = {name for name, _, rule in declarations
               if rule.predicate == action.lemma_ and rule.operation == operation}
    available = supplied if supplied is not None else pending.observed
    compatible = [(name, info) for name, info, rule in budgets if rule.anchor in anchors and
                  (rule.anchor in available or pending is not None and rule.anchor in pending.missing)]
    if len(compatible) != 1:
        return None, "", None
    (name, info), = compatible
    valid, value = _could_be(measure, info, _semantic_type(info))
    if not valid or name in available or pending is not None and name in pending.missing:
        return None, "", None
    arguments = available | {name: value}
    if supplied is not None:
        return arguments, operation, None
    return None, operation, replace(pending, observed=arguments)


def _result_presentation(root: Any, requests: Set[int]) -> tuple[str, set[int]] | None:
    """Read an in-chat request to show a field belonging to the same act."""
    if root.i not in requests or len(requests) != 2 or denied_predicates(root.doc):
        return None
    (index,) = requests - {root.i}
    show = root.doc[index]
    if show.lemma_ != "show" or show.dep_ != "conj" or show.head != root or show.i < root.i:
        return None
    links = [word for word in root.children if word.dep_ == "cc" and word.lemma_ == "and"
             and root.i < word.i < show.i]
    objects = [word for word in show.children if word.dep_ in {"obj", "dobj"}]
    if len(links) != 1 or len(objects) != 1:
        return None
    (noun,) = objects
    modifiers = [word for word in noun.children if not word.is_punct]
    if len(modifiers) != 1:
        return None
    (possessor,) = modifiers
    if (possessor.dep_ != "poss" or "Neut" not in possessor.morph.get("Gender")
            or "3" not in possessor.morph.get("Person") or "Sing" not in possessor.morph.get("Number")
            or tuple(possessor.children)):
        return None
    covered = {show.i, noun.i, possessor.i, links[0].i}
    covered.update(word.i for word in show.children if word.dep_ in {"dative", "iobj"}
                   and word.pos_ == "PRON" and "1" in word.morph.get("Person")
                   and "Sing" in word.morph.get("Number") and not tuple(word.children))
    if any(word.i not in covered and not (word.is_space or word.is_punct) for word in show.subtree):
        return None
    return noun.lemma_.casefold(), covered


def _read_delimited_operand(
    form: Any, said: str, declarations: list[tuple[str, Any, LocatedAction]],
) -> tuple[dict[str, Any] | None, str, PendingArguments | None]:
    """Find one typed operand span and check the surrounding request as a whole."""
    accepts = getattr(form, "accepts_delimited_operand", None)
    if not callable(accepts) or not 0 < len(said) <= 4096 or "\n" in said or "`" in said:
        return None, "", None

    spans = set()
    for field, _, action in declarations:
        if action.operand_type is not ArgumentType.QUOTED_TEXT or action.locator_is_value:
            continue
        verbs = list(re.finditer(rf"\b{action.predicate}\s+", said, re.IGNORECASE))
        locators = list(re.finditer(rf"\s+{action.preposition}\s+", said, re.IGNORECASE))
        if len(verbs) * len(locators) > 16:
            return None, "", None
        for verb in verbs:
            for locator in locators:
                start, stop = verb.end(), locator.start()
                if start < stop and accepts(field, said[start:stop]):
                    spans.add((start, stop, field, action.operation))
    if len(spans) != 1:
        return None, "", None
    start, stop, field, operation = spans.pop()
    operand = said[start:stop]
    # The wrapper is used only by the grammar. The dispatched value must
    # still be identical to the caller's original operand.
    args, bound, gap = read_located_action(form, f"{said[:start]}`{operand}`{said[stop:]}", _read_delimited=False)
    if args is None or bound != operation or args.get(field) != operand:
        return None, "", None
    return args, bound, gap


def read_located_action(
    form: Any, said: str, *, _read_budget: bool = True, _read_delimited: bool = True,
    scheduled_reply_to: str = "",
) -> tuple[dict[str, Any] | None, str, PendingArguments | None]:
    """Keep the literal value and its locator on the same affirmative act."""
    scheduled = [(field, rule) for field, info in form.model_fields.items() for rule in _argument_metadata(info)
                 if isinstance(rule, ScheduledDelivery)]
    if len(scheduled) == 1:
        from core.cognition.scheduled_arguments import read_scheduled_arguments

        message, spec = scheduled[0]
        schedule = read_scheduled_arguments(said)
        if schedule is None and scheduled_reply_to == spec.operation:
            # A linked answer can supply the complements of the established
            # scheduling action. The existing reader must account for all
            # the answer's text before projecting the delay and payload.
            schedule = read_scheduled_arguments(f"Remind me {said}")
        if spec.delay_field in form.model_fields and schedule is not None:
            fields = {message: schedule.message, spec.delay_field: schedule.delay}
            supplied = {field: value for field, value in fields.items() if value is not None}
            missing = fields.keys() - supplied.keys()
            if not missing:
                return supplied, spec.operation, None
            question = "What should the reminder say?" if schedule.delay is not None else (
                "When should Aura remind you?" if schedule.message is not None else
                "When should Aura remind you, and what should the reminder say?"
            )
            return None, spec.operation, PendingArguments(spec.operation, supplied, missing, question)
    declarations = [
        (name, info, rule) for name, info in form.model_fields.items()
        for rule in _argument_metadata(info) if isinstance(rule, LocatedAction)
    ]
    recent = [(name, rule) for name, info in form.model_fields.items() for rule in _argument_metadata(info)
              if isinstance(rule, RecentCollection)]
    owned = [(name, rule) for name, info in form.model_fields.items() for rule in _argument_metadata(info)
             if isinstance(rule, OwnedCollectionQuery)]
    if not declarations and not recent and not owned:
        return None, "", None
    if _read_delimited and (typed := _read_delimited_operand(form, said, declarations))[1]:
        return typed
    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    sentences = tuple(document.sents) if document is not None else ()
    if not sentences:
        return None, "", None
    root = sentences[0].root
    if recent and (window := _read_recent_collection(form, document, root, ahead, recent)):
        return window
    if owned:
        query = _read_owned_collection_query(form, said, document, root, ahead, written, begins, owned)
        if query is None:
            query = _recover_owned_collection_query(form, said, plain, document, ahead, written, begins, owned)
        if query is not None:
            return query
    if len(sentences) != 1:
        return None, "", None
    requests = requested_predicates(document)
    verbs = the_verbs_asked_of_her(document.text)
    presentation = None
    if requests != {root.i} or verbs != [root.lemma_]:
        if not any(rule.presented_fields for _, _, rule in declarations) or verbs != [root.lemma_, "show"]:
            return None, "", None
        presentation = _result_presentation(root, requests)
        if presentation is None:
            return None, "", None
    if _read_budget and presentation is None:
        budgeted = _read_budgeted_operation(form, said, root, ahead, written, declarations)
        if budgeted[1]:
            return budgeted
    if root.lemma_ == "use" and presentation is None:
        return _instrumental_literal_action(form, said, root, ahead, written, declarations)
    observed = held_in(said)
    readings = []
    for field, info, contract in declarations:
        if contract.predicate != root.lemma_ or (presentation is not None
                                                  and presentation[0] not in contract.presented_fields):
            continue
        objects = [word for word in root.children if word.dep_ in {"obj", "dobj"}]
        if len(objects) != 1:
            continue
        object_, = objects
        formats = [
            (prep, noun) for owner in (root, object_) for prep in owner.children
            if contract.result_format and prep.dep_ == "prep" and prep.lemma_ == "as"
            for noun in prep.children if noun.dep_ == "pobj" and noun.lemma_ == contract.result_format
        ]
        if len(formats) > 1:
            continue
        governors = (root, object_, *(value for _, value in formats))
        locators = [
            (prep, noun)
            for governor in governors for prep in governor.children
            if prep.dep_ == "prep" and prep.lemma_ == contract.preposition
            for noun in prep.children if noun.dep_ == "pobj" and noun.pos_ in {"NOUN", "PROPN"}
        ]
        if len(locators) != 1:
            continue
        (prep, noun), = locators
        value, descriptor = (noun, object_) if contract.locator_is_value else (object_, noun)
        if descriptor.lemma_.casefold() != contract.nominal:
            continue
        index = begins.get(value.idx - ahead)
        if contract.caller:
            if (written or value.pos_ != "PRON" or "1" not in value.morph.get("Person")
                    or "Sing" not in value.morph.get("Number")):
                continue
        elif contract.unresolved_nominal:
            if written or value.pos_ != "NOUN" or value.lemma_ != contract.unresolved_nominal:
                continue
        elif index is None:
            continue
        covered = {root.i, object_.i, prep.i, noun.i}
        if presentation is not None:
            covered.update(presentation[1])
        if contract.unresolved_nominal:
            covered.update(_unresolved_type_modifiers(value, contract))
            covered.update(_caller_beneficiary_terms(root))
        covered.update(word.i for pair in formats for word in pair)
        medium = getattr(form, "literal_artifact_medium", "")
        covered.update(word.i for word in descriptor.children if medium and word.lemma_.casefold() == medium
                       and word.dep_ in {"compound", "amod"} and not tuple(word.children))
        if contract.delivery_medium is not None:
            relation, channel = contract.delivery_medium
            channels = [(edge, word) for owner in (root, descriptor) for edge in owner.children
                        if edge.dep_ == "prep" and edge.lemma_ == relation
                        for word in edge.children if word.dep_ == "pobj" and word.lemma_ == channel
                        and not tuple(word.children)]
            if len(channels) != 1:
                continue
            covered.update(word.i for word in channels[0])
        covered.update(child.i for word in (object_, noun) for child in word.children
                       if child.dep_ == "det" and "Art" in child.morph.get("PronType"))
        covered.update(child.i for child in descriptor.children if child.dep_ == "poss"
                       and child.pos_ in {"PRON", "DET"} and "2" in child.morph.get("Person"))
        covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
        args = {}
        if not (contract.caller or contract.unresolved_nominal):
            assert index is not None
            literal = written[index]
            candidates = [item for item in observed if item.at == literal[2:] and item.value == literal[1]]
            values = [_could_be(item, info, contract.operand_type) for item in candidates]
            admitted = [item for fits, item in values if fits]
            if not admitted or any(value != admitted[0] for value in admitted[1:]):
                continue
            args[field] = admitted[0]
            if len(written) > 1:
                # Both the medium and every additional literal must belong to
                # this same action. The selector and its scope are set later.
                inputs = what_each_input_is(form, observed, said=said, near=lambda *_: {}, order=lambda *_: None)
                source = inputs.came_from.get(field)
                if (not inputs.ready or source is None or source.at != literal[2:]
                        or inputs.given.get(field) != args[field]):
                    continue
                selectors = {
                    rule.fixed_input for rule in _argument_metadata(info)
                    if isinstance(rule, LiteralAction) and rule.predicate == contract.predicate
                    and rule.fixed_input is not None and rule.fixed_input[1] == contract.operation
                }
                options = {}
                for name, part in inputs.came_from.items():
                    if name == field or part.at is None and any(
                        name == selector and inputs.given[name] == expected for selector, expected in selectors
                    ):
                        continue
                    option = form.model_fields[name]
                    quantity = _covered_quantity_clause(part, option, root, written, ahead, inputs.came_from)
                    if quantity is not None:
                        start, stop = quantity
                        options[name] = {word.i for word in root.sent if start <= _back(written, word.idx - ahead) < stop}
                    else:
                        options[name] = _literal_option_tokens(document, ahead, written, root, source, part, option)
                if not options or any(not tokens or tokens & covered for tokens in options.values()):
                    continue
                covered.update(*options.values())
                args.update({name: inputs.given[name] for name in options})
        if any(word.i not in covered and not (word.is_space or word.is_punct) for word in document if word.idx >= ahead):
            continue
        if contract.missing:
            pending = PendingArguments(contract.operation, args, frozenset(contract.missing), contract.question)
            readings.append((None, contract.operation, pending))
        else:
            fixed = [
                rule.fixed_input for rule in _argument_metadata(info)
                if isinstance(rule, LiteralAction) and rule.predicate == contract.predicate and rule.fixed_input
                and rule.fixed_input[1] == contract.operation
            ]
            if fixed:
                check = getattr(form, "literal_action_gap", None)
                if len(fixed) != 1 or not callable(check) or check(args | dict(fixed)):
                    continue
            readings.append((args, contract.operation, None))
    if len(readings) == 1:
        return readings[0]
    if not readings and presentation is None:
        open_operand = _unresolved_located_literal(form, said, root, ahead, written, begins, declarations)
        if open_operand is not None:
            return None, open_operand.operation, open_operand
    return None, "", None


def read_audience_gap(form: Any, said: str) -> PendingArguments | None:
    """Detect a coordinated speech act when its audience has no scoped recipient."""
    contracts = [(name, rule) for name, info in form.model_fields.items() for rule in _argument_metadata(info)
                 if isinstance(rule, DeliveryAudience)]
    if not contracts:
        return None
    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    root = next(doc.sents).root
    requested = requested_predicates(doc)
    if written:
        if len(written) != 1 or written[0][0] != "quoted words" or requested != {root.i}:
            return None
        if all(rule.delivery != root.lemma_ for _, rule in contracts):
            return None
        if pending := _quoted_audience_gap(form, root, contracts, requested, ahead, written, begins):
            return pending
        for grammar in (LARGE, UNIVERSAL):
            alternative, offset = _read_as_asked(plain, grammar=grammar)
            if alternative is None or len(tuple(alternative.sents)) != 1:
                continue
            alternative_root = next(alternative.sents).root
            if (alternative_root.idx - offset, alternative_root.lemma_) != (root.idx - ahead, root.lemma_):
                continue
            if pending := _quoted_audience_gap(form, alternative_root, contracts,
                                              requested_predicates(alternative), offset, written, begins):
                return pending
        return None
    addresses = [
        (contract, word) for _, contract in contracts if root.lemma_ == contract.delivery
        for word in root.children if word.dep_ == "conj" and word.lemma_ == contract.address
        and requested == {root.i, word.i}
    ]
    if len(addresses) != 1:
        return None
    contract, address = addresses[0]
    addressed_content = [child for child in address.children if child.dep_ in {"ccomp", "xcomp"}]
    recipients = [
        word for word in address.children
        if word.dep_ in {"obj", "dobj", "iobj", "dative"} and (
            word.pos_ == "PRON" and "Ind" in word.morph.get("PronType")
            or word.pos_ in {"NOUN", "PROPN"} and (addressed_content or word.dep_ in {"iobj", "dative"})
        )
    ]
    if len(recipients) != 1:
        return None
    recipient, = recipients
    if recipient.pos_ != "PRON":
        start = _back(written, recipient.left_edge.idx - ahead)
        stop = _back(written, recipient.right_edge.idx + len(recipient.right_edge.text) - ahead)
        # Preserve a delivery qualifier attached to the addressing verb
        # without deciding whether it identifies the audience or the medium.
        if len(addressed_content) == 1 and addressed_content[0].left_edge.i > recipient.right_edge.i:
            stop = _back(written, addressed_content[0].left_edge.idx - ahead)
        return PendingArguments(contract.operation or contract.delivery, {}, frozenset({"audience"}),
                                f"Where should Aura deliver this for ‘{said[start:stop].rstrip()}’?")
    return PendingArguments(contract.operation or contract.delivery, {}, frozenset({"audience"}),
                            "Who should hear it? Aura can speak here if that’s what you mean.")


def _quoted_audience_gap(
    form: Any, root: Any, contracts: list[tuple[str, DeliveryAudience]], requested: frozenset[int],
    ahead: int, written: list[tuple[str, str, int, int]], begins: dict[int, int],
) -> PendingArguments | None:
    declarations = [(field, rule) for field, rule in contracts if rule.delivery == root.lemma_]
    if requested != {root.i} or len(declarations) != 1 or len(written) != 1:
        return None
    field, rule = declarations[0]
    sort, value, start, end = written[0]
    operands = [word for word in root.children if word.dep_ in {"obj", "dobj"}
                and begins.get(word.idx - ahead) == 0]
    if sort != "quoted words" or len(operands) != 1:
        return None
    operand, = operands
    info = form.model_fields[field]
    actions = [spec for spec in _argument_metadata(info) if isinstance(spec, LiteralAction)
               and spec.predicate == root.lemma_]
    manners = {((spec.particle,) if spec.particle else ()) + spec.manner for spec in actions}
    manners.update(rule.manners)
    patterns = []
    for declared in manners - {()}:
        words = tuple(root.doc[operand.i + 1:operand.i + 1 + len(declared)])
        if tuple(word.lemma_ for word in words) == declared and all(
            (word.pos_ in {"ADV", "PART"} or word.dep_ == "prt")
            and word.head in {root, operand, *words} for word in words
        ):
            patterns.append(words)
    if len(patterns) > 1 or (not patterns and () not in manners):
        return None
    manner = patterns[0] if patterns else ()
    receivers = [(edge, word) for owner in (root, operand, *manner) for edge in owner.children
                 if edge.dep_ == "prep" and edge.lemma_ == "to"
                 for word in edge.children if word.dep_ == "pobj" and "Ind" in word.morph.get("PronType")
                 and not tuple(word.children)]
    if len(receivers) != 1:
        return None
    edge, recipient = receivers[0]
    covered = {root.i, operand.i, edge.i, recipient.i, *(word.i for word in manner)}
    covered.update(word.i for word in operand.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if any(word.i not in covered and not (word.is_punct or word.is_space)
           for word in root.sent if word.idx >= ahead):
        return None
    held = Held(value, sort, "quoted content", "what was said", (start, end))
    valid, typed = _could_be(held, info, _semantic_type(info))
    if not valid:
        return None
    return PendingArguments(rule.operation or rule.delivery, {field: typed}, frozenset({"audience"}),
                            "Who should hear it? Aura can speak here if that’s what you mean.")


def read_coordinated_option(
    form: Any, said: str, document: Any, ahead: int, begins: dict[int, int],
    written: list[tuple[str, str, int, int]],
) -> PendingArguments | None:
    """Read a coordinated property assignment inside one incomplete action."""
    if len(written) != 2:
        return None
    root = next(document.sents).root
    actions = [action for info in form.model_fields.values() for action in _argument_metadata(info)
               if isinstance(action, LiteralAction) and action.predicate == root.lemma_
               and not action.particle and action.requires_option]
    secondary = [word for word in root.children if word.dep_ == "conj"]
    additive = [word for word in root.children if word.dep_ == "cc" and word.lemma_ == "and"]
    if len(actions) != 1 or len(secondary) != 1 or len(additive) != 1:
        return None
    action, = actions
    setter, = secondary
    if requested_predicates(document) != {root.i, setter.i} or not root.i < additive[0].i < setter.i:
        return None
    declarations = []
    for name, info in form.model_fields.items():
        metadata = _argument_metadata(info)
        if any(isinstance(rule, QuotedProperty) and rule.predicate == setter.lemma_ for rule in metadata):
            labels = {label for role in metadata if isinstance(role, ArgumentRole)
                      for label in (role.label, role.designation) if label}
            declarations.extend(
                (name, info, noun) for noun in setter.children if noun.dep_ in {"obj", "dobj"} and noun.lemma_ in labels
            )
    if len(declarations) != 1:
        return None
    field, info, noun = declarations[0]
    operands = [word for word in root.children if word.dep_ in {"obj", "dobj"} and begins.get(word.idx - ahead) == 0]
    properties = [word for word in document[noun.i + 1:] if begins.get(word.idx - ahead) == 1
                  and word.head in (setter, noun) and word.dep_ in {"obj", "dobj", "appos"}
                  and all(part.dep_ == "det" and part.head == word for part in document[noun.i + 1:word.i])]
    if len(operands) != 1 or len(properties) != 1 or written[1][0] != "quoted words":
        return None
    target, = operands
    value, = properties
    covered = {root.i, setter.i, additive[0].i, target.i, noun.i, value.i}
    covered.update(word.i for head in (target, noun, value) for word in head.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if any(word.i not in covered and not (word.is_space or word.is_punct) for word in document if word.idx >= ahead):
        return None
    arguments = {}
    observations = held_in(said)
    for literal, name, contract in zip(written, (action.requires_option, field),
                                      (form.model_fields[action.requires_option], info), strict=True):
        candidates = [_could_be(item, contract, _semantic_type(contract)) for item in observations
                      if item.at == literal[2:] and item.value == literal[1] and not item.outside]
        values = [value for valid, value in candidates if valid]
        if not values or any(value != values[0] for value in values):
            return None
        arguments[name] = values[0]
    missing = frozenset(action.required_inputs) - arguments.keys()
    if not missing:
        return None
    names = ", ".join(name.replace("_", " ") for name in sorted(missing))
    return PendingArguments(action.pending_operation or action.predicate, arguments, missing, f"The request still needs {names}.")
