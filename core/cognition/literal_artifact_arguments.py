"""Bind user-stated properties of a named artifact to a capability's fields."""
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from typing import Any

from core.cognition.what_each_input_is import (
    Held,
    _argument_metadata,
    _back,
    _caller_beneficiary_terms,
    _could_be,
    _in_plain_words,
    _read_as_asked,
    _role_label,
    _role_words,
    _semantic_type,
    held_in,
    share_held_observations,
    what_each_input_is,
)
from core.language.concepts import object_class_of
from core.language.english_grammar import LARGE, UNIVERSAL, binding_parser, prepositional_complements
from core.language.what_she_is_asked_to_do import directed_predicates
from core.runtime.argument_types import (
    ArgumentRole,
    ArtifactSubject,
    ClauseContent,
    LiteralAction,
    PrepositionalOperand,
    QuotedNominalProperty,
    QuotedProperty,
)
from core.runtime.pending_arguments import PendingArguments


def artifact_recipient(
    form: Any, root: Any, action: LiteralAction, written: Sequence[tuple[str, str, int, int]],
    begins: dict[int, int], ahead: int,
) -> tuple[Any, Any] | None:
    """Resolve one typed recipient of the requested artifact."""
    info = form.model_fields.get(action.recipient)
    if info is None or ClauseContent.DIRECT_OPERAND not in _argument_metadata(info):
        return None
    kind = _semantic_type(info)
    if kind is None:
        return None
    artifacts = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.lemma_ == action.object_kind]
    if action.object_kind is not None and len(artifacts) != 1:
        return None
    artifact = artifacts[0] if artifacts else root
    direct = [word for word in root.children if (artifact == root or word.i < artifact.i)
              and word.dep_ in {"dobj", "obj", "iobj", "dative"}]
    relations = {role.preposition for role in _argument_metadata(info) if isinstance(role, PrepositionalOperand)}
    heads = (root, artifact) if root != artifact else (root,)
    addressed = [word for head in heads for edge in head.children if edge.dep_ == "prep" and edge.lemma_ in relations
                 for word in edge.children if word.dep_ == "pobj"]
    recipients = []
    for word in (*direct, *addressed):
        index = begins.get(word.idx - ahead)
        if index is None:
            continue
        sort, value, begin, end = written[index]
        literal = Held(value, sort, "recipient of the named artifact", "what was said", (begin, end))
        valid, bound = _could_be(literal, info, kind)
        if valid:
            recipients.append((bound, word))
    return recipients[0] if len(recipients) == 1 else None


def read_literal_artifact(
    form: Any, said: str, document: Any, ahead: int,
    written: Sequence[tuple[str, str, int, int]], begins: dict[int, int],
    root: Any, content: str, action: LiteralAction, *,
    action_markers: Collection[int] = (), recipient: tuple[Any, Any] | None = None,
    on_pending: Callable[[PendingArguments], None] | None = None,
) -> tuple[dict[str, Any] | None, str, str]:
    """Project independent properties while keeping scope on the requested object."""
    artifacts = [word for word in root.children if word.dep_ in {"dobj", "obj"}
                 and word.lemma_ == action.object_kind]
    if action.object_kind is None and recipient is not None:
        artifact = recipient[1]
    elif len(artifacts) == 1:
        artifact, = artifacts
    else:
        return None, "", ""
    operation = " ".join(filter(None, (action.predicate, action.particle)))
    observations = held_in(said)
    fields = form.model_fields
    quoted = {
        word.i: written[index] for word in document if (index := begins.get(word.idx - ahead)) is not None
        and written[index][0] == "quoted words"
    }
    covered = {root.i, artifact.i, *action_markers}
    covered.update(word.i for word in artifact.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    medium = getattr(form, "literal_artifact_medium", None)
    covered.update(word.i for word in artifact.children if word.dep_ in {"amod", "compound"}
                   and word.lemma_ == medium and not any(word.children))
    for word in root.children:
        if word.dep_ in {"nsubj", "aux", "intj"}:
            covered.add(word.i)
        if (action.to_caller and word.dep_ in {"iobj", "dative", "dobj", "obj"} and word.pos_ == "PRON"
                and "1" in word.morph.get("Person") and "Sing" in word.morph.get("Number")):
            covered.add(word.i)
    if action.to_caller:
        covered.update(_caller_beneficiary_terms(root, artifact))
    nested_owners = {}
    supplied = {}
    if action.recipient is not None:
        if recipient is None:
            return None, operation, "The artifact needs one proven recipient."
        value, address = recipient
        supplied[action.recipient] = value
        covered.add(address.i)
        if address.dep_ == "pobj":
            covered.add(address.head.i)
        covered.update(word.i for word in address.children
                       if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    identified_by: set[int] = set()
    literal_settings: set[int] = set()
    for name, info in fields.items():
        metadata = _argument_metadata(info)
        labels = {role.label for role in metadata if isinstance(role, ArgumentRole)}
        locators = {role.preposition for role in metadata if isinstance(role, PrepositionalOperand)}
        if not labels or not locators:
            continue
        for prep in (*root.children, *artifact.children):
            if prep.dep_ != "prep" or prep.lemma_ not in locators:
                continue
            nouns = [word for word in prep.children if word.dep_ == "pobj" and word.lemma_ in labels]
            if len(nouns) != 1:
                continue
            noun, = nouns
            terms = {word.i for word in noun.children if word.dep_ in {"compound", "amod", "poss"}}
            if not terms:
                continue
            values = {item.value for item in observations if item.role_label == noun.lemma_ and item.at is not None
                      and set(_within_span(noun, item, written, ahead)) == terms and isinstance(item.value, str)}
            if len(values) != 1 or name in supplied:
                return None, operation, "One artifact setting could not be identified."
            supplied[name], = values
            nested_owners[noun.i] = supplied[name]
            covered.update((prep.i, noun.i, *terms))
            covered.update(word.i for word in noun.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    declared = [(name, role) for name, info in fields.items() for role in _argument_metadata(info)
                if isinstance(role, QuotedProperty)]
    seen_quotes = set()

    def read_relative_properties(identification: bool) -> str:
        for name, role in declared:
            if role.identifies != identification:
                continue
            for predicate in document:
                if predicate.i in covered or predicate.lemma_ != role.predicate:
                    continue
                content_adjunct = (
                    not identification and name == content and predicate.tag_ == "VBG" and predicate.i > artifact.i
                    and ((predicate.dep_ == "advcl" and predicate.head == root)
                         or (predicate.dep_ == "acl" and predicate.head.i in literal_settings
                             and predicate.i == predicate.head.i + 1))
                    and not any(word.dep_ in {"nsubj", "nsubjpass", "aux", "auxpass", "mark", "neg"}
                                for word in predicate.children)
                )
                if predicate.dep_ not in {"acl", "relcl"} and not content_adjunct:
                    continue
                if identification and (
                    predicate.dep_ != "acl" or predicate.head != artifact or predicate.i <= artifact.i
                    or predicate.tag_ not in {"VBD", "VBN"}
                    or any(word.dep_ in {"nsubj", "nsubjpass", "aux", "auxpass", "mark", "neg"}
                           for word in predicate.children)
                ):
                    continue
                operands = [word for word in predicate.children if word.dep_ in {"obj", "dobj"} and word.i in quoted]
                if len(operands) != 1:
                    continue
                term, = operands
                sort, value, begin, end = quoted[term.i]
                # A final content clause may attach to the address in the
                # parse even though the address already fills the recipient.
                after_recipient = (
                    not identification and name == content and recipient is not None
                    and predicate.head == recipient[1] and predicate.dep_ == "acl" and predicate.tag_ == "VBG"
                    and predicate.i == recipient[1].i + 1
                    and not any(word.dep_ in {"nsubj", "nsubjpass", "aux", "auxpass", "mark", "neg"}
                                for word in predicate.children)
                )
                if predicate.head != artifact and (
                    identification or predicate.head.i not in nested_owners or nested_owners[predicate.head.i] == value
                ) and not (after_recipient or content_adjunct):
                    continue
                observed = next((item for item in observations if item.sort == sort and item.at == (begin, end)
                                 and item.value == value and not item.outside), None)
                if observed is None or name in supplied or term.i in seen_quotes:
                    return "The quoted artifact properties have competing assignments."
                valid, accepted = _could_be(observed, fields[name])
                if not valid:
                    return "The literal property does not fit the artifact’s input contract."
                supplied[name] = accepted
                seen_quotes.add(term.i)
                if identification:
                    nested_owners[term.i] = value
                    identified_by.add(predicate.i)
                covered.update((predicate.i, term.i))
                covered.update(word.i for word in term.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
                covered.update(word.i for word in predicate.children if word.dep_ == "nsubj"
                               and "Rel" in word.morph.get("PronType"))
        return ""

    if problem := read_relative_properties(True) or read_relative_properties(False):
        return None, operation, problem
    for name, info in fields.items():
        metadata = _argument_metadata(info)
        labels = {label for rule in metadata if isinstance(rule, ArgumentRole)
                  for label in (rule.label, rule.designation) if label}
        locators = {rule.preposition for rule in metadata
                    if isinstance(rule, (PrepositionalOperand, QuotedNominalProperty))}
        for prep in document:
            if (prep.dep_ != "prep" or prep.lemma_ not in locators or prep.i in covered
                    or (prep.head not in (root, artifact) and prep.head.i not in seen_quotes | identified_by)):
                continue
            holders = [noun for noun in prep.children if noun.dep_ == "pobj" and _role_label(noun) in labels]
            if len(holders) != 1:
                continue
            holder, = holders
            operands = [word for word in document[holder.i + 1:] if word.i in quoted
                        and ((word.head in (holder, prep.head) and word.dep_ in {"appos", "pobj", "oprd"})
                             or (word.head == root and (
                                 word.dep_ in {"obj", "dobj"}
                                 or word.dep_ == "npadvmod" and any(isinstance(rule, QuotedNominalProperty)
                                                                   for rule in metadata))
                                 and (prep.head in (root, artifact) or prep.head.i in identified_by)))
                        and all(part.dep_ == "det" and part.head == word for part in document[holder.i + 1:word.i])]
            if len(operands) != 1:
                continue
            word, = operands
            sort, value, begin, end = quoted[word.i]
            observed = next((item for item in observations if item.sort == sort and item.at == (begin, end)
                             and item.value == value and not item.outside), None)
            if observed is None or name in supplied or word.i in seen_quotes:
                return None, operation, "The quoted artifact properties have competing assignments."
            valid, accepted = _could_be(observed, info)
            if not valid:
                return None, operation, "The literal property does not fit the artifact’s input contract."
            supplied[name] = accepted
            seen_quotes.add(word.i)
            literal_settings.add(word.i)
            covered.update((prep.i, word.i, *(part.i for part in _role_words(holder))))
            covered.update(term.i for term in (*word.children, *holder.children)
                           if term.dep_ == "det" and "Art" in term.morph.get("PronType"))
            if any(field == name and rule.identifies for field, rule in declared):
                nested_owners[word.i] = value

    if problem := read_relative_properties(False):
        return None, operation, problem
    if ClauseContent.QUOTATION in _argument_metadata(fields[content]):
        closing = [word for word in root.sent if word.i in quoted and word.i not in seen_quotes
                   and (word.head == artifact and word.dep_ == "appos"
                        or word.head == root and word.dep_ in {"obj", "dobj"})]
        # A colon attaches a literal payload to the preceding closed artifact.
        # Punctuation elsewhere cannot turn a second operand into the content.
        if len(closing) == 1:
            word, = closing
            sort, value, begin, end = quoted[word.i]
            prefix = said[:begin].rstrip()
            if prefix.endswith(":") and content not in supplied and all(
                token.i in covered or token.is_punct or token.is_space
                or token.dep_ == "det" and token.head == word and "Art" in token.morph.get("PronType")
                for token in root.sent if ahead <= token.idx < word.idx
            ):
                observed = next((item for item in observations if item.sort == sort and item.at == (begin, end)
                                 and item.value == value and not item.outside), None)
                valid, accepted = _could_be(observed, fields[content]) if observed is not None else (False, None)
                if valid:
                    supplied[content] = accepted
                    covered.add(word.i)
                    covered.update(token.i for token in word.children if token.dep_ == "det"
                                   and "Art" in token.morph.get("PronType"))
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           for word in document if word.idx >= ahead):
        return None, operation, "The artifact request contains an unverified qualifier."
    pending_operation = action.pending_operation or operation
    if action.fixed_input is not None:
        field, value = action.fixed_input
        if field not in fields or field in supplied and supplied[field] != value:
            return None, operation, "The request has a conflicting action selector."
        supplied[field] = value
        pending_operation = value
    missing = frozenset({content, *action.required_inputs}) - supplied.keys()
    if missing:
        question = (getattr(form, "literal_content_question", "What exact words should the artifact carry?")
                    if missing == {content} else "The request still needs " + ", ".join(sorted(missing)) + ".")
        if on_pending is not None:
            on_pending(PendingArguments(pending_operation, supplied, missing, question))
        return None, operation, question
    return supplied, operation, ""


def _within_span(noun: Any, item: Held, written: Sequence[tuple[str, str, int, int]], ahead: int) -> list[int]:
    assert item.at is not None
    return [word.i for word in noun.subtree if item.at[0] <= _back(written, word.idx - ahead) < item.at[1]]



def _is_caller_object(word: Any) -> bool:
    morph = word.morph
    return (word.pos_ == "PRON" and "1" in morph.get("Person") and "Sing" in morph.get("Number")
            and "Acc" in morph.get("Case") and not any(child for child in word.children if not child.is_punct))


def caller_artifact_complement(root: Any) -> tuple[Any, Any] | None:
    """Read an accusative caller before a nominal artifact complement.

    A dependency parse can attach both operands as a nominal complement
    instead of separate objects. Only an explicit caller in object case and
    a noun licensed by the artifact declaration can close that reading.
    """
    alternatives = []
    for noun in root.children:
        if noun.dep_ != "ccomp" or noun.pos_ not in {"NOUN", "PROPN"}:
            continue
        subjects = [word for word in noun.children if word.dep_ == "nsubj"]
        if (len(subjects) == 1 and subjects[0].i < noun.i and _is_caller_object(subjects[0])
                and not any(word.dep_ in {"aux", "auxpass", "cop", "mark", "neg"} for word in noun.children)):
            alternatives.append((noun, subjects[0]))
    return alternatives[0] if len(alternatives) == 1 else None


def _reattach_depiction(
    form: Any, said: str, root: Any, artifact: Any, ahead: int, written: Sequence[tuple[str, str, int, int]],
    content: str, action: LiteralAction, description: ArtifactSubject, adjuncts: tuple[Any, ...],
) -> tuple[dict[str, Any], str, str] | None:
    """Retry a displaced modifier only within the same stated depiction."""
    if not action.object_kind:
        return None
    edges = [word for word in artifact.children if word.dep_ == "prep" and word.lemma_ == description.relation]
    if len(edges) != 1:
        return None
    subjects = prepositional_complements(edges[0])
    if len(subjects) != 1 or any(
        word.tag_ not in {"VBG", "VBN"} or word.i <= subjects[0].right_edge.i
        or any(child.dep_ in {"mark", "nsubj", "nsubjpass", "csubj", "aux", "auxpass", "neg"}
               for child in word.children)
        for word in adjuncts
    ):
        return None
    plain, _ = _in_plain_words(said, written)
    root_at, artifact_at, relation_at, subject_at = (
        word.idx - ahead for word in (root, artifact, edges[0], subjects[0])
    )
    displaced = {word.idx - ahead for word in adjuncts}
    for grammar in (LARGE, UNIVERSAL):
        alternate, offset = _read_as_asked(plain, grammar=grammar)
        if alternate is None or len(tuple(alternate.sents)) != 1:
            continue
        act = next(alternate.sents).root
        if act.idx - offset != root_at or act.lemma_ != root.lemma_ or directed_predicates(alternate) != {act.i}:
            continue
        depictions = [subject for nominal in act.children if nominal.idx - offset == artifact_at
                      and nominal.dep_ in {"obj", "dobj"} and nominal.lemma_ == artifact.lemma_
                      for edge in nominal.children if edge.idx - offset == relation_at and edge.dep_ == "prep"
                      and edge.lemma_ == description.relation
                      for subject in prepositional_complements(edge) if subject.idx - offset == subject_at]
        if len(depictions) != 1 or not displaced <= {
            word.idx - offset for word in depictions[0].subtree if word.dep_ == "acl"
        }:
            continue
        with binding_parser(grammar), share_held_observations():
            arguments, operation, gap = read_artifact_description(
                form, said, alternate, offset, written, act, content, action, description, recover_attachment=False,
            )
        if arguments is not None:
            return arguments, operation, gap
    return None


def read_artifact_description(
    form: Any, said: str, document: Any, ahead: int, written: Sequence[tuple[str, str, int, int]],
    root: Any, content: str, action: LiteralAction, description: ArtifactSubject, *,
    on_pending: Callable[[PendingArguments], None] | None = None,
    on_artifact_medium: Callable[[str, str, dict[str, Any]], None] | None = None,
    recover_attachment: bool = True,
) -> tuple[dict[str, Any] | None, str, str]:
    """Own the content span separately from quantities, style and exclusions."""
    from core.cognition.artifact_property_clauses import (
        attached_instruments, declared_product, prenominal_options, product_governed_by_artifact,
        trailing_named_sequence,
    )

    operation = description.operation or action.predicate
    objects = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.pos_ in {"NOUN", "PROPN"}]
    def bounds(token: Any) -> tuple[int, int]:
        return (_back(written, token.idx - ahead), _back(written, token.idx + len(token.text) - ahead))

    recovered_options: dict[str, int] = {}
    recovered_terms: set[int] = set()
    caller = None
    if not objects and action.object_kind and (complement := caller_artifact_complement(root)):
        artifact, caller = complement
        objects = [artifact]
    if not objects and action.object_kind and (recovered := product_governed_by_artifact(form, said, root, bounds)):
        artifact, recovered_options, recovered_terms = recovered
        if not recovered_options:
            return None, operation, "The dimensions are outside the artifact’s input contract."
        objects = [artifact]
    unspecified = any(word.dep_ in {"dobj", "obj"} and "Ind" in word.morph.get("PronType")
                      and not any(not child.is_punct for child in word.children) for word in root.children)
    question = getattr(form, "literal_content_question", "What should the artifact depict?")
    if (not objects and unspecified and action.requires_option and all(
            word == root or word.is_punct or word.is_space
            or (word.head == root and (word.dep_ in {"nsubj", "aux", "intj", "dobj", "obj"}
                or word.dep_ == "dative" and "1" in word.morph.get("Person")))
            for word in root.sent if word.idx >= ahead)):
        if on_pending is not None:
            on_pending(PendingArguments(action.pending_operation or operation, {}, frozenset({content}), question))
        return None, operation, question
    if len(objects) != 1:
        return None, "", ""
    artifact, = objects
    if action.object_kind:
        kinds = object_class_of(action.object_kind) or frozenset({action.object_kind})
        if artifact.lemma_.casefold() not in kinds:
            return None, "", ""

    after = next((word.i for word in root.sent if word.i > artifact.i and word.dep_ == "prep"
                  and word.lemma_ == description.relation), artifact.i) if action.object_kind else artifact.i
    attached = attached_instruments(form, said, root, artifact, content, bounds, after=after)
    if attached is None:
        return None, operation, "An artifact option could not be resolved."
    instruments, instrument_terms, instrument_spans = attached
    if action.object_kind:
        nominal = prenominal_options(form, said, artifact, bounds)
        if nominal is None or nominal[0].keys() & instruments.keys():
            return None, operation, "More than one expression supplies the same option."
        properties, terms, spans = nominal
        instruments.update(properties)
        instrument_terms.update(terms)
        instrument_spans.extend(spans)
    adjuncts = tuple(word for word in root.children if word.dep_ == "advcl" and word.i not in instrument_terms)
    if adjuncts:
        if recover_attachment and (recovered := _reattach_depiction(
            form, said, root, artifact, ahead, written, content, action, description, adjuncts,
        )):
            return recovered
        return None, "", ""
    observations = [held for held in held_in(said) if held.at is None or not any(
        begin <= held.at[0] <= held.at[1] <= end for begin, end in instrument_spans
    )]
    bound = what_each_input_is(form, observations, said=said, near=lambda *_: {}, order=lambda *_: None)
    if bound.open.keys() - {content} or not bound.assignment_complete:
        return None, operation, "Some artifact settings could not both be established."

    # The parser can hang a closing "please" on the verb as an adverb. By its part of speech it is still how the thing is asked.
    covered = {root.i, *(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"} or word.pos_ == "INTJ")}
    if caller is not None:
        covered.add(caller.i)
    if action.object_kind:
        covered.update(_caller_beneficiary_terms(artifact))
    for word in root.children:
        if word.dep_ not in {"iobj", "dative", "prep"}:
            continue
        if word.dep_ in {"iobj", "dative"} and _is_caller_object(word):
            covered.add(word.i)
        elif word.lemma_ == "for":
            recipients = tuple(word.children)
            if len(recipients) == 1 and recipients[0].dep_ == "pobj" and _is_caller_object(recipients[0]):
                covered.update((word.i, recipients[0].i))
    arguments = dict(bound.given)
    if instruments.keys() & arguments.keys():
        return None, operation, "More than one expression supplies the same option."
    arguments.update(instruments)
    if recovered_options.keys() & arguments.keys():
        return None, operation, "More than one expression supplies the same dimensions."
    arguments.update(recovered_options)
    option_terms = recovered_terms | instrument_terms
    if coordinates := trailing_named_sequence(form, root, artifact, bounds):
        sizes, occupied = coordinates
        if not sizes or sizes.keys() & arguments.keys():
            return None, operation, "The artifact dimensions could not all be established."
        arguments.update(sizes)
        option_terms.update(occupied)
    if action.object_kind:
        modifiers = [word for word in artifact.subtree
                     if word.i < artifact.i and word.dep_ != "det" and word.i not in option_terms]
        if modifiers and not any(word.dep_ == "neg" or word.is_punct for word in modifiers):
            start, stop = bounds(modifiers[0])[0], bounds(modifiers[-1])[1]
            product = declared_product(form, said[start:stop], start)
            if product:
                if product.keys() & arguments.keys():
                    return None, operation, "More than one expression supplies the same dimensions."
                arguments.update(product)
                option_terms.update(word.i for word in modifiers)
    if action.object_kind or any(sort == "quoted words" and begin == bounds(artifact)[0]
                                 for sort, _, begin, _ in written):
        for group, unit, preposition in getattr(form, "literal_product_units", ()):
            for edge in document:
                if (edge.dep_ != "prep" or edge.lemma_ != preposition
                        or edge.head != root and edge.head not in artifact.subtree):
                    continue
                terms = tuple(edge.subtree)
                if terms and terms[-1].lemma_ != unit and edge.right_edge.i + 1 < root.sent.end:
                    # The parser can read the product separator as a sibling
                    # preposition. The declared product grammar still has to
                    # account for every token of the combined quantity.
                    tail = document[edge.right_edge.i + 1]
                    if tail.dep_ == "prep" and tail.head == edge.head:
                        terms += tuple(tail.subtree)
                if not terms or terms[0] != edge or terms[-1].lemma_ != unit:
                    continue
                notation, noun = terms[1:-1], terms[-1]
                if (not notation or noun.pos_ != "NOUN"
                        or any(word.i != edge.i + offset for offset, word in enumerate(terms))):
                    return None, operation, "The artifact dimensions need a complete ordered quantity."
                start, stop = bounds(notation[0])[0], bounds(notation[-1])[1]
                product = declared_product(form, said[start:stop], start, group=group)
                if not product or product.keys() & arguments.keys():
                    return None, operation, "The artifact dimensions could not both be established."
                arguments.update(product)
                option_terms.update((edge.i, noun.i, *(word.i for word in notation)))
    for name, held in bound.came_from.items():
        if name == content or held.at is None:
            return None, operation, "An artifact option has no source span."
        metadata = _argument_metadata(form.model_fields[name])
        if held.component_spans and held.result_group:
            left, right = held.construction_span or (
                min(a for a, _ in held.component_spans), max(b for _, b in held.component_spans),
            )
            option_terms.update(word.i for word in document if left <= bounds(word)[0] < right)
        elif held.clause_content is ClauseContent.EXCLUSION:
            values = [word for word in document if held.at[0] <= bounds(word)[0] < held.at[1]]
            if not values or values[0].i <= root.i:
                return None, operation, "An exclusion could not be attached to the request."
            # The underlying binder has already proved this separate adjunct.
            candidate = document[values[0].i - 1]
            if candidate.dep_ != "prep" or candidate.head != root:
                return None, operation, "An exclusion could not be attached to the request."
            option_terms.update((candidate.i, *(word.i for word in values)))
        else:
            labels = {role.label for role in metadata if isinstance(role, ArgumentRole)}
            prepositions = {locator.preposition for locator in metadata if isinstance(locator, PrepositionalOperand)}
            tokens = {word.i for word in document if held.at[0] <= bounds(word)[0] < held.at[1]}
            nouns = [word for word in document if word.lemma_ in labels and word.dep_ == "pobj"
                     and word.head.dep_ == "prep" and word.head.lemma_ in prepositions
                     and tokens and tokens <= {part.i for part in word.subtree}]
            if len(nouns) != 1:
                return None, operation, "An artifact option could not be separated from what it should show."
            noun, = nouns
            option_terms.update((noun.i, noun.head.i, *tokens))
            option_terms.update(word.i for word in noun.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))

    needs_medium = action.option_fields and not any(name in arguments for name in action.option_fields)
    if needs_medium and on_artifact_medium is None:
        return None, "", ""
    if action.object_kind:
        locators = [
            word for word in document if word.lemma_ == description.relation and word.dep_ == "prep"
            and (word.head == artifact or word.head.i in option_terms)
        ]
        artifact_terms = {artifact.i, *(word.i for word in artifact.children
                                        if word.dep_ == "det" and "Art" in word.morph.get("PronType"))}
        covered.update(artifact_terms)
        if not locators and on_pending is not None and all(
                word.i in covered or word.i in option_terms or word.is_punct or word.is_space
                for word in root.sent if word.idx >= ahead):
            on_pending(PendingArguments(action.pending_operation or operation, arguments, frozenset({content}), question))
        if len(locators) != 1:
            return None, operation, question
        locator, = locators
        # The declared relation owns a depiction span. A gerund or a
        # clause can fill that span without becoming a requested action.
        subjects = prepositional_complements(locator)
        if len(subjects) != 1:
            return None, operation, "What should the artifact depict?"
        subject, = subjects
        first = subject.left_edge.i
        covered.add(locator.i)
        covered.update(_caller_beneficiary_terms(subject))
    else:
        subject = artifact
        first = artifact.left_edge.i

    start = bounds(subject)[0]
    literal = next(((text, begin, end) for sort, text, begin, end in written
                    if sort == "quoted words" and begin == start), None)
    if literal is not None:
        value, start, stop = literal
        scene = [word for word in document[first:root.sent.end] if start <= bounds(word)[0] < stop]
    else:
        end = min((index for index in option_terms if index > first), default=root.sent.end)
        scene = [word for word in document[first:end] if not word.is_punct and not word.is_space]
        # A closing "for me, please" is how the picture is asked for and nothing in it.
        while scene and scene[-1].i in covered:
            scene.pop()
        if not scene:
            return None, operation, "What should the artifact depict?"
        start, stop = bounds(scene[0])[0], bounds(scene[-1])[1]
        value = said[start:stop]
    if not value.strip() or any(word.i in option_terms for word in scene):
        return None, operation, "The subject conflicts with an artifact setting."
    covered.update((*(word.i for word in scene), *option_terms))
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           for word in document if word.idx >= ahead):
        return None, operation, "The artifact request has an unaccounted qualifier."
    if needs_medium:
        # A complete subject can support a choice of medium. Prove the
        # explicit spelling through the registered binder before offering it.
        kinds = {entry.object_kind for entry in _argument_metadata(form.model_fields[content])
                 if isinstance(entry, LiteralAction) and entry.predicate == action.predicate
                 and entry.object_kind and not entry.property_assignment and entry.fixed_input == action.fixed_input}
        quote = next((mark for mark in ("`", '"', "'") if mark not in value), "")
        if len(kinds) == 1 and not arguments and quote and not any(c in value for c in "\r\n"):
            kind, = kinds
            article = "an" if kind[0] in "aeiou" else "a"
            message = f"{action.predicate.capitalize()} {article} {kind} {description.relation} {quote}{value}{quote}"
            assert on_artifact_medium is not None
            on_artifact_medium(f"{article} {kind}", message, {content: value})
        return None, "", ""
    return arguments | {content: value}, operation, ""
