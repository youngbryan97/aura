"""Bind reflection properties to a named mathematical function."""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

from core.cognition.words_of_numbers import State, Way, definitions, is_value, verb_is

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


def _a_function(reader: _Reader, at: int) -> int:
    """Behind the noun for a function, or ``at`` where there is none."""
    return at + 1 if reader.word(at).lemma in ("function", "mapping", "map") else at


def _what_is_classified(reader: _Reader, at: int, state: State) -> Iterator[Way]:
    """An expression, or a function said by its rule in the place of one: "$x^2$", "f(x) = x^2 + 1", "the function g(t) = t^3"."""
    named = _a_function(reader, at + int(reader.word(at).tag == "DT"))
    for start in dict.fromkeys((at, named)):
        for expression, end, after in reader.value(start, state):
            if is_value(expression):
                yield expression, end, after
        if reader.word(start).tag == "MATH" and (rule := reader._whole_cond(start, state)) is not None:
            functions, rest = definitions(rule, state.functions)
            if len(functions) == 1 and not rest.relations and not rest.tests:
                (name, (parameters, result)), = functions.items()
                if len(parameters) == 1 and is_value(result) and name not in state.function_parities:
                    yield result, start + 1, replace(state, functions={**state.functions, **functions})


def classification(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    """The interrogative copula supplies an expression and classification choices."""
    word = reader.word(at)
    if word.lemma != "be" or word.tag not in ("VBZ", "VBP"):
        return
    for expression, end, after in _what_is_classified(reader, at + 1, state.next_question()):
        labels = set()
        step = end
        while True:
            named = step + int(reader.word(step).lemma in ("a", "an"))
            label = reader.word(named).low
            if label not in (("even", "odd") if named > step else ("even", "odd", "neither", "both")) or label in labels:
                break
            labels.add(label)
            step = _a_function(reader, named + 1) if label in _PARITY else named + 1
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
