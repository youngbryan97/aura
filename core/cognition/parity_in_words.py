"""Bind reflection properties to a named mathematical function."""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

from core.cognition.words_of_numbers import State, Way, is_value, verb_is

if TYPE_CHECKING:
    from core.cognition.what_a_phrase_comes_to import _Reader

_PARITY = {"odd": -1, "even": 1}


def declarations(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    source = reader.word(at).tex.strip()
    found = re.fullmatch(r"([A-Za-z])(?:\s*\(\s*([A-Za-z])\s*\))?", source)
    if not found or reader.word(at + 1).lemma != "be":
        return
    name, parameter = found.groups()
    step = at + 2
    step += int(reader.word(step).tag == "DT")
    sign = _PARITY.get(reader.word(step).low)
    if sign is None or state.function_parities.get(name, sign) != sign:
        return
    end = step + 1
    if reader.word(end).lemma in ("function", "mapping", "map"):
        end += 1
    elif parameter is None:
        return
    yield replace(state, function_parities={**state.function_parities, name: sign}), end


def classification(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    """The interrogative copula supplies an expression and classification choices."""
    word = reader.word(at)
    if word.lemma != "be" or word.tag not in ("VBZ", "VBP"):
        return
    for expression, end, after in reader.value(at + 1, state.next_question()):
        if not is_value(expression):
            continue
        labels = set()
        step = end
        while reader.word(step).low in ("even", "odd", "neither", "both"):
            label = reader.word(step).low
            if label in labels:
                break
            labels.add(label)
            step += 1
            separated = False
            if reader.said(step, ","):
                step += 1
                separated = True
            if reader.said(step, "or"):
                step += 1
                separated = True
            if not separated:
                if {"even", "odd"} <= labels:
                    yield replace(after, asked=("functional parity", expression, frozenset(labels))), step
                break


def projection(reader: _Reader, at: int, state: State) -> Iterator[Way]:
    if reader.said(at, "of"):
        for expression, end, after in reader.value(at + 1, state):
            if is_value(expression):
                yield ("functional parity", expression, frozenset({"odd", "even", "both", "neither"})), end, after


def response_choices(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    """A list of quoted choices narrows the output of the proved classification."""
    if not state.asked:
        return
    prior = state.asked if state.asked[0] == "functional parity" else state.asked[1]
    if not isinstance(prior, tuple) or prior[:1] != ("functional parity",):
        return
    word = reader.word(at)
    if word.tag != "VB" or not any(verb_is(word.lemma, base) for base in ("enter", "write", "answer")):
        return
    step = at + 1 + int(reader.said(at + 1, "only"))
    choices: dict[str, str] = {}
    while reader.word(step).tag == "``" and reader.word(step + 2).tag == "''":
        label = reader.word(step + 1)
        if label.low in choices or label.low not in prior[2]:
            return
        choices[label.low] = label.text
        step += 3
        comma = reader.said(step, ",")
        step += int(comma)
        if reader.said(step, "or"):
            step += 1
        elif not comma:
            if len(choices) >= 2:
                yield replace(state, form=("classification wording", choices)), step
            return
