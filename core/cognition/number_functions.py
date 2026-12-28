"""Bind a function declaration to its own parameter list and result."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import chain
from typing import TYPE_CHECKING, Any

from core.cognition.words_of_numbers import State, definitions, is_value, tex_of, verb_is

if TYPE_CHECKING:
    from core.cognition.what_a_phrase_comes_to import _Reader


def _formula(reader: _Reader, at: int, state: State) -> Iterator[tuple[dict[str, Any], int, State]]:
    """Read the complement of the function description as an exact definition."""
    head = reader.word(at)
    if reader.said(at, "such", "that"):
        start = at + 2
    elif head.low in ("where", "with"):
        start = at + 1
    elif (head.tag == "VBN" and reader.word(at + 1).low in ("as", "by") and
          any(verb_is(head.lemma, verb) for verb in ("define", "give", "specify"))):
        start = at + 2
    else:
        start = at
    condition = reader._whole_cond(start, state)
    if condition is not None:
        known, remainder = definitions(condition, state.functions)
        if known and not remainder.relations and not remainder.tests:
            yield known, start + 1, state


def _mapping(reader: _Reader, at: int, state: State, name: str) -> Iterator[tuple[dict[str, Any], int, State]]:
    """A relative clause supplies one binding per parameter and one result."""
    starts = at + int(reader.word(at).low in ("that", "which"))
    verb = reader.word(starts)
    if verb.tag not in ("VBG", "VBZ", "VBP") or not any(verb_is(verb.lemma, root) for root in ("map", "send", "take")):
        return
    for params, end, now in reader.listed(starts + 1, state):
        if (not params or any(not getattr(value, "is_Symbol", False) for value in params)
                or len(set(params)) != len(params) or not reader.said(end, "to")):
            continue
        for result, stop, after in reader.value(end + 1, now):
            if is_value(result):
                yield {name: (params, result)}, stop, after


def function_declarations(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    """A description of a function serves as its definition, with exact scope."""
    name = reader.word(at).tex.strip()
    if not (len(name) == 1 and name.isascii() and name.isalpha()) or name in state.functions:
        return
    if any(label.name == name for label in state.collections):
        return
    if not reader.said(at + 1, "be"):
        return
    head = at + 2
    head += int(reader.word(head).tag == "DT")
    if reader.word(head).lemma not in ("function", "map", "mapping"):
        return
    start = head + 1 + int(reader.said(head + 1, ","))
    formulas = ((found, end, after, True) for found, end, after in _formula(reader, start, state))
    mappings = ((found, end, after, False) for found, end, after in _mapping(reader, start, state, name))
    for found, end, after, has_lhs in chain(formulas, mappings):
        if set(found) == {name}:
            words = tuple(word for word in reader.words[start:end] if word.tag == "MATH")
            known_functions = reader.functions.union(state.functions)
            writings = [written for word in words if (written := tex_of(word.tex, known_functions))]
            from_source = tuple(divisor for written in writings for divisor in written.denominators)
            from_prose = tuple(divisor for divisor in after.required_nonzero if divisor not in state.required_nonzero)
            nested = _erased_call_guards(writings, state, found[name][1], has_lhs)
            if nested is None:
                continue
            guards = tuple(dict.fromkeys((*from_source, *from_prose, *nested)))
            yield replace(after, functions={**after.functions, **found},
                          function_guards={**after.function_guards, name: guards} if guards else after.function_guards,
                          function_guard_words=after.function_guard_words.union(words),
                          required_nonzero=state.required_nonzero), end


def _erased_call_guards(writings: list[Any], state: State, body: Any, has_lhs: bool) -> tuple[Any, ...] | None:
    """Carry the preconditions of calls that algebra removed from the body."""
    calls = [call for written in writings for call in written.function_calls]
    if has_lhs and calls:
        calls.pop(0)
    guards = []
    for call in calls:
        if body.has(call):
            continue
        key = call.func.__name__.removesuffix("^-1")
        declared = state.functions.get(key)
        if declared is None or len(declared[0]) != len(call.args):
            return None
        local = state.function_guards.get(key, ())
        if local and call.func.__name__.endswith("^-1"):
            return None  # The inverse's argument is not an input to its definition.
        moved = dict(zip(declared[0], call.args, strict=True))
        guards.extend(divisor.xreplace(moved) for divisor in local)
    return tuple(guards)
