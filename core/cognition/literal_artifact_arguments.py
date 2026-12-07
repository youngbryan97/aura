"""Bind user-stated properties of a named artifact to a capability's fields."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from core.cognition.what_each_input_is import Held, _argument_metadata, _back, _could_be, held_in
from core.runtime.argument_types import ArgumentRole, LiteralAction, PrepositionalOperand, QuotedProperty


def read_literal_artifact(
    form: Any, said: str, document: Any, ahead: int,
    written: Sequence[tuple[str, str, int, int]], begins: dict[int, int],
    root: Any, content: str, action: LiteralAction,
) -> tuple[dict[str, Any] | None, str, str]:
    """Project independent properties while keeping scope on the requested object."""
    artifacts = [word for word in root.children if word.dep_ in {"dobj", "obj"}
                 and word.lemma_ == action.object_kind]
    if len(artifacts) != 1:
        return None, "", ""
    artifact, = artifacts
    operation = action.predicate
    observations = held_in(said)
    fields = form.model_fields
    quoted = {
        word.i: written[index] for word in document if (index := begins.get(word.idx - ahead)) is not None
        and written[index][0] == "quoted words"
    }
    covered = {root.i, artifact.i}
    covered.update(word.i for word in artifact.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    for word in root.children:
        if word.dep_ in {"nsubj", "aux", "intj"}:
            covered.add(word.i)
        if (action.to_caller and word.dep_ in {"iobj", "dative", "dobj", "obj"} and word.pos_ == "PRON"
                and "1" in word.morph.get("Person") and "Sing" in word.morph.get("Number")):
            covered.add(word.i)
    nested_owners = {}
    supplied = {}
    for name, info in fields.items():
        metadata = _argument_metadata(info)
        labels = {role.label for role in metadata if isinstance(role, ArgumentRole)}
        locators = {role.preposition for role in metadata if isinstance(role, PrepositionalOperand)}
        if not labels or not locators:
            continue
        for prep in artifact.children:
            if prep.dep_ != "prep" or prep.lemma_ not in locators:
                continue
            nouns = [word for word in prep.children if word.dep_ == "pobj" and word.lemma_ in labels]
            if len(nouns) != 1:
                continue
            noun, = nouns
            terms = {word.i for word in noun.children if word.dep_ in {"compound", "amod", "poss"}}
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
    for identification in (True, False):
        for name, role in declared:
            if role.identifies != identification:
                continue
            for predicate in document:
                if predicate.lemma_ != role.predicate or predicate.dep_ not in {"acl", "relcl"}:
                    continue
                if identification and (predicate.dep_ != "acl" or predicate.tag_ != "VBN"):
                    continue
                operands = [word for word in predicate.children if word.dep_ in {"obj", "dobj"} and word.i in quoted]
                if len(operands) != 1:
                    continue
                term, = operands
                sort, value, begin, end = quoted[term.i]
                if predicate.head != artifact and (
                    identification or predicate.head.i not in nested_owners or nested_owners[predicate.head.i] == value
                ):
                    continue
                observed = next((item for item in observations if item.sort == sort and item.at == (begin, end)
                                 and item.value == value and not item.outside), None)
                if observed is None or name in supplied or term.i in seen_quotes:
                    return None, operation, "The quoted artifact properties have competing assignments."
                valid, accepted = _could_be(observed, fields[name])
                if not valid:
                    return None, operation, "The literal property does not fit the artifact’s input contract."
                supplied[name] = accepted
                seen_quotes.add(term.i)
                if identification:
                    nested_owners[term.i] = value
                covered.update((predicate.i, term.i))
                covered.update(word.i for word in term.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
                covered.update(word.i for word in predicate.children if word.dep_ == "nsubj"
                               and "Rel" in word.morph.get("PronType"))
    if content not in supplied:
        return None, operation, "What exact words should the artifact carry?"
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           for word in document if word.idx >= ahead):
        return None, operation, "The artifact request contains an unverified qualifier."
    return supplied, operation, ""


def _within_span(noun: Any, item: Held, written: Sequence[tuple[str, str, int, int]], ahead: int) -> list[int]:
    assert item.at is not None
    return [word.i for word in noun.subtree if item.at[0] <= _back(written, word.idx - ahead) < item.at[1]]
