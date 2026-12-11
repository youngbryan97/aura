"""Read the arguments of an explicit delayed reminder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RequestedReminder:
    """A reminder the person asked for, parsed but not yet stored."""

    text: str
    delay_s: float


@dataclass(frozen=True, slots=True)
class ScheduledArguments:
    """Observed inputs to an affirmative scheduled delivery."""

    message: str | None = None
    delay: float | None = None


def requested_reminder(user_message: Any) -> RequestedReminder | None:
    """Adapt an exact scheduled delivery to the legacy reminder store."""
    read = read_scheduled_arguments(user_message)
    if read is None or read.message is None or read.delay is None:
        return None
    return RequestedReminder(read.message, read.delay)


def read_scheduled_arguments(user_message: Any) -> ScheduledArguments | None:
    """Prove one scheduled delivery and retain the inputs the person supplied."""
    from core.cognition.what_each_input_is import (
        _back,
        _in_plain_words,
        _read_as_asked,
        _written_in,
        held_in,
        requested_predicates,
    )
    from core.engineering.units import QuantityInput, parse_quantity

    raw = str(user_message or "").strip()
    if not raw or len(raw) > 4096 or not raw[0].isalpha():
        return None
    written = _written_in(raw)
    plain, _ = _in_plain_words(raw, written)
    document, ahead = _read_as_asked(plain[:1].upper() + plain[1:])
    sentences = tuple(document.sents) if document is not None else ()
    if len(sentences) != 1:
        return None
    root = sentences[0].root
    if requested_predicates(document) != {root.i}:
        return None

    def caller(word: Any) -> bool:
        return word.pos_ == "PRON" and "1" in word.morph.get("Person") and "Sing" in word.morph.get("Number")

    def source_span(first: Any, last: Any) -> tuple[int, int]:
        return (_back(written, first.idx - ahead),
                _back(written, last.idx + len(last.text) - ahead))

    objects = [word for word in root.children if word.dep_ in {"dobj", "obj", "iobj", "dative"} and word.pos_ != "ADP"]
    destinations = [word for word in objects if caller(word) and not tuple(word.children)]
    artifacts = [word for word in objects if word.pos_ == "NOUN" and word.lemma_ in {"reminder", "timer", "alarm", "nudge"}]
    if root.lemma_ in {"remind", "nudge"} and len(objects) == len(destinations) == 1:
        artifact = None
    elif root.lemma_ in {"set", "give"} and len(artifacts) == 1 and len(objects) == len(destinations) + 1:
        artifact, = artifacts
        if not any(word.dep_ == "det" and "Ind" in word.morph.get("Definite") for word in artifact.children):
            return None
    else:
        return None

    covered = {root.i, *(word.i for word in destinations)}
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    heads = (root, artifact) if artifact is not None else (root,)
    if artifact is not None:
        covered.add(artifact.i)
        covered.update(word.i for word in artifact.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))

    qualifiers = [(edge, word) for head in heads for edge in head.children
                  if edge.pos_ == "ADP" and edge.dep_ in {"prep", "dative"}
                  for word in edge.children if word.dep_ == "pobj"]
    recipients = [(edge, word) for edge, word in qualifiers
                  if edge.lemma_ == "for" and caller(word) and not tuple(word.children)]
    if len(destinations) + len(recipients) > 1:
        return None
    covered.update(word.i for pair in recipients for word in pair)

    delays = [(edge, unit) for edge, unit in qualifiers if edge.lemma_ in {"in", "after", "for"}
              and (edge, unit) not in recipients and unit.pos_ in {"NOUN", "PROPN", "SYM"}]
    if len(delays) > 1:
        return None
    seconds = None
    if delays:
        edge, unit = delays[0]
        modifiers = tuple(word for word in unit.children if word.dep_ in {"nummod", "det", "predet"})
        amount_terms = tuple(word for modifier in modifiers for word in modifier.subtree)
        terms = tuple(document[unit.i - len(amount_terms):unit.i + 1])
        if terms != (*amount_terms, unit) or edge.i + 1 != terms[0].i:
            return None
        first, last = source_span(terms[0], unit)
        amount = raw[first:last]
        if len(modifiers) == 1 and modifiers[0].dep_ == "det" and "Ind" in modifiers[0].morph.get("Definite"):
            amount = "one " + unit.text
        elif len(modifiers) == 1 and all(word.pos_ == "NUM" or word.tag_ == "HYPH" for word in amount_terms):
            from core.voice.duplex.spoken_form import number_words

            numeral = raw[first:source_span(unit, unit)[0]].strip().casefold()
            possible = range(20, 100, 10) if len(amount_terms) == 1 else range(21, 100)
            value = next((candidate for candidate in possible if number_words(candidate) == numeral), None)
            if value is not None:
                amount = f"{value} {unit.text}"
        carrier = "Use "
        readings = [item.measure for item in held_in(carrier + amount)
                    if item.measure is not None and item.at == (len(carrier), len(carrier + amount))]
        try:
            if len(readings) == 1:
                seconds = float(QuantityInput("s").value_of(readings[0]))
            elif not readings:
                seconds = parse_quantity(amount).to("s")
            else:
                return None
        except (ArithmeticError, KeyError, ValueError):
            return None
        if not math.isfinite(seconds) or seconds <= 0.0:
            return None
        covered.update((edge.i, *(word.i for word in terms)))

    # The complement is text to deliver later. It cannot supply a condition
    # on the scheduling action or authorize a second operation.
    message_owners = (*heads, unit) if delays else heads
    messages = [(child, marker) for head in message_owners for child in head.children
                for marker in child.children if (
                    child.dep_ in {"xcomp", "acl", "advcl", "relcl"} and marker.tag_ == "TO"
                    and not any(word.dep_ in {"nsubj", "nsubjpass"} for word in child.children)
                    or child.dep_ == "ccomp" and marker.dep_ == "mark" and marker.lemma_ == "that"
                    or child.dep_ == "prep" and child.lemma_ == "about" and marker.dep_ == "pobj"
                )]
    if len(messages) > 1:
        return None
    if messages:
        child, marker = messages[0]
        payload = marker if child.dep_ == "prep" else child
        words = [word for word in payload.subtree if word != marker or marker == payload]
        if any(word.dep_ == "advcl" and word != payload for word in words):
            return None
        while words and words[-1].is_punct:
            words.pop()
        if not words:
            return None
        low, high = source_span(words[0], words[-1])
        text = next((literal for kind, literal, begin, end in written
                     if kind == "quoted words" and (begin, end) == (low, high)), raw[low:high])
        covered.update((child.i, marker.i, *(word.i for word in words)))
    elif artifact is not None and artifact.lemma_ in {"timer", "alarm"}:
        first, last = source_span(root, artifact)
        text = raw[first:last]
    else:
        text = None

    if any(word.idx >= ahead and word.i not in covered and not (word.is_punct or word.is_space)
           for word in document):
        return None
    return ScheduledArguments(message=text, delay=seconds)
