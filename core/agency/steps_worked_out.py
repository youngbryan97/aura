"""The steps of something asked in any words, each with what it is to be given: her planner, her binder and the Floor
joined, with no model in any of them.

Each could do one part of this and none could do it alone.

- Her binder (core/cognition/operation_requests.py) reads an act exactly, its inputs with it, or says what is missing. It
  knows only the acts its abilities have declared: of 41 acts written for her own abilities on 19 December 2026 it read 8.
- Her planner (core/cognition/working_out_how.py) says which abilities an objective in any words calls for, and nothing of
  what to give them.
- Her reader of inputs (core/cognition/what_each_input_is.py) fills in a chosen ability from what was said. Nothing chose
  one for it.
- The Floor (core/cognition/floor_problem.py) settles a formal problem exactly, and was given one only where it was all
  that was asked.

So each part of a request goes to the surest of them that can read it: the binder where one ability reads it exactly, the
Floor where it is a formal problem, and the planner for the rest. What a planned step needs comes from its own words, and
what they leave out from an earlier step that gives a thing of that name.

What it will not do:

- It leaves nothing out in silence. A part that nothing of hers does, an input still missing, or a word of the request that
  a step would pass over is said, and nothing is run.
- It is less sure of an ability than it has to be, and takes it, only where the ability fits all of what is said.
- A step chosen by the planner can only read or compute. What changes anything needs the binder's exact reading, in a
  request of its own, as before.
- Where an ability came to nothing, the same words are worked out again without it, and every step of that only reads. An
  ability that would pass over any of the words is no other way of doing them: "in your own library" is not the web.
"""
from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

logger = logging.getLogger("Aura.Agency.StepsWorkedOut")

__all__ = ["Given", "WorkedOut", "steps_worked_out"]

#: How sure the planner is to be that one of her own abilities is called for, as the logarithm of the odds. It is the most any
#: of fifty everyday remarks (what_fits.EVERYDAY), which ask for nothing, reached for any of the 89 she had ready on 19
#: December 2026. Even odds was settled on abilities described in a line each, and kept the right one for 13 of 41 acts
#: written for hers. This keeps 18, and 2 wrong ones, each of which still has to be given what it needs.
CALLED_FOR = -0.93
#: How sure it has to be where the ability only reads, everything it needs is in the words that ask for it, and no word is left
#: over: that speaks for it too. On 19 December 2026, over 30 requests and the fifty everyday remarks, the right abilities that
#: fitted so came down to -2.84. The likeliest wrong one that fitted came to -4.36 on the requests, and to -5.2 on the remarks.
WHERE_IT_FITS = -3.5
#: What a word of a request is, where leaving it out would leave out some of what was asked.
_SAYS_SOMETHING = frozenset({"NOUN", "PROPN", "NUM", "ADJ"})


@dataclass(frozen=True, slots=True)
class Given:
    """One step: the ability, the words that ask for it, what it is given of them, and what it takes of earlier steps, by
    their places and the name each gives it under."""

    tool: str
    said: str
    arguments: dict[str, Any]
    takes: dict[str, tuple[int, str]] = field(default_factory=dict)
    after: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class WorkedOut:
    """The steps, or why there are none to run yet."""

    steps: tuple[Given, ...] = ()
    still_open: str = ""


class _Open(ValueError):
    """Something a step cannot do without is not settled."""


def _the_parts(said: str) -> list[tuple[str, int, tuple[int, ...]]] | None:
    """Each part of ``said`` that asks for something, where it begins, and the parts it waits for. None where what was said is
    that something is not to be done."""
    from core.cognition.operation_requests import operation_clauses
    from core.cognition.working_out_how import what_is_asked

    clauses = operation_clauses(said)
    if clauses is not None and clauses.denied:
        return None
    if clauses is not None and len(clauses.parts) > 1:
        parts, start = [], 0
        for index, words in enumerate(clauses.parts):
            start = said.index(words, start)
            parts.append((words, start, clauses.dependencies(index)))
            start += len(words)
        return parts
    return [(words, at, ()) for words, at in what_is_asked(said)]


@lru_cache(maxsize=256)
def _words_for(name: str, purpose: str, inputs: str) -> frozenset[str]:
    """What an ability's own name, purpose and inputs speak of."""
    from core.language.english_grammar import parse

    read = parse(f"{name.replace('_', ' ')}. {purpose} {inputs}")
    return frozenset(word.lemma_.casefold() for word in read) if read is not None else frozenset()


def _passed_over(words: str, used: Sequence[tuple[int, int]], registration: Any, form: Any) -> list[str]:
    """What ``words`` say that neither the ability nor anything it is given speaks of."""
    from core.language.english_grammar import parse

    read = parse(words)
    if read is None:
        return []
    fields = dict(getattr(form, "model_fields", None) or {})
    speaks_of = _words_for(str(getattr(registration, "name", "")), str(getattr(registration, "description", "") or ""),
                           " ".join(f"{name.replace('_', ' ')}. {info.description or ''}" for name, info in fields.items()))
    return [word.text for word in read if word.pos_ in _SAYS_SOMETHING and word.lemma_.casefold() not in speaks_of
            and not any(start <= word.idx < end for start, end in used)]


def _gives(name: str, registration: Any) -> frozenset[str]:
    from core.cognition.invoking_herself import _the_class
    from core.skills.what_each_gives import named_in_its_code, what_each_has_given

    return named_in_its_code(_the_class(registration)) | frozenset(what_each_has_given().get(name) or ())


def _filled(tool: str, registration: Any, words: str, before: Sequence[Given], catalog: Mapping[str, Any],
            local: Collection[str]) -> Given:
    """A step chosen by the planner, with what it is to be given. Raises ``_Open`` with what is not settled."""
    from core.cognition.invoking_herself import (
        _can_stay_within,
        _stays_within,
        _validated_skill_arguments,
        form_of,
        observe_read_arguments,
    )
    from core.cognition.what_each_input_is import held_in, what_each_input_is

    if not _can_stay_within(registration, "read_only"):
        raise _Open(f"{tool} changes something, so it needs one exact request of its own: {words}")
    exact, gap = observe_read_arguments(registration, words)
    if exact is not None:
        return Given(tool, words, exact)
    if gap:
        raise _Open(gap if isinstance(gap, str) else gap.question)
    form, has = form_of(registration), held_in(words)
    given: dict[str, Any] = {}
    takes: dict[str, tuple[int, str]] = {}
    used: list[tuple[int, int]] = []
    if form is not None:
        got = what_each_input_is(form, has, said=words, finds_out=True)
        if not got.assignment_complete or got.hers_to_word:
            raise _Open(f"{tool} has no settled input for {', '.join([*got.open, *got.hers_to_word])}")
        given, used = dict(got.given), [one.at for one in got.came_from.values() if one.at is not None]
        for name, why in got.open.items():
            givers = [place for place, step in enumerate(before) if step.tool in catalog and not {tool, step.tool} & set(local)
                      and name in _gives(step.tool, catalog[step.tool])]
            giver = givers[-1] if givers else None
            if giver is None:
                raise _Open(f"{tool} needs {name.replace('_', ' ')}: {why}")
            takes[name] = (giver, name)
    if not takes and any(one.reference for one in has):
        raise _Open(f"What does this refer to: {words}")
    if passed_over := _passed_over(words, used, registration, form):
        raise _Open(f"{tool} would leave out {', '.join(passed_over)}")
    if not takes:
        checked, why = _validated_skill_arguments(registration, given=given, inquiry="")
        if checked is None:
            raise _Open(why or f"{tool} does not take that")
        given = checked
    if not _stays_within(registration, given, "read_only"):
        raise _Open(f"{tool} would change something, so it needs one exact request of its own: {words}")
    return Given(tool, words, given, takes)


def steps_worked_out(said: str, catalog: Mapping[str, Any], *, solver: str = "", local: Collection[str] = (),
                     without: Collection[tuple[str, str]] = ()) -> WorkedOut | None:
    """The steps ``said`` takes of the abilities in ``catalog``, with what each is given. ``solver`` is the tool a formal
    problem goes to, and ``local`` the tools that run in the engine itself, whose results pass on by ports of their own.
    ``without`` is what came to nothing: words of ``said``, and the ability that was used for them. None where nothing of hers
    is called for, or it cannot be read now. Not on her event loop."""
    from core.cognition.floor_source import floor_problem_from_message
    from core.cognition.invoking_herself import _can_stay_within, share_registered_argument_schemas
    from core.cognition.native_problem import native_directive_input
    from core.cognition.operation_requests import read_operations
    from core.cognition.what_each_input_is import share_held_observations
    from core.cognition.working_out_how import worked_out

    parts = _the_parts(said)
    if not parts:
        return None
    if without:
        catalog = {name: one for name, one in catalog.items() if _can_stay_within(one, "read_only")}
    came_to_nothing = [{tool for used_for, tool in without if words in used_for or used_for in words} for words, _at, _after in parts]
    with share_registered_argument_schemas(), share_held_observations():
        exact = [read_operations(words, {name: one for name, one in catalog.items() if name not in out} if out else catalog)
                 for (words, _at, _after), out in zip(parts, came_to_nothing, strict=True)]
        formal = [bool(solver) and (native_directive_input(words) is not None or floor_problem_from_message(words) is not None)
                  for words, _at, _after in parts]
        settled = [len(readings) == 1 or solved for readings, solved in zip(exact, formal, strict=True)]
        left_out = {solver, *(tool for _used_for, tool in without)} if without else ()
        purposes = {name: str(getattr(one, "description", "") or "") for name, one in catalog.items() if name not in left_out}
        planned = [] if all(settled) else worked_out(said, purposes, called_for=CALLED_FOR, down_to=WHERE_IT_FITS)
        if planned is None or not (planned or any(settled)):
            return None
        sure = [one for one in planned if one.sure]
        steps: list[Given] = []
        of_part: list[list[int]] = []
        try:
            for place, (words, at, after) in enumerate(parts):
                end = parts[place + 1][1] if place + 1 < len(parts) else len(said)
                mine: list[Given] = []
                if formal[place] and solver not in came_to_nothing[place]:
                    mine.append(Given(solver, words, {"problem": words}))
                elif len(exact[place]) == 1:
                    reading, = exact[place]
                    if reading.arguments is None:
                        asks = reading.pending.question if reading.pending is not None else reading.gap
                        raise _Open(asks or f"What is needed for: {words}")
                    mine.append(Given(reading.name, words, reading.arguments))
                else:
                    taken = {step.tool for step in steps}
                    again = bool(came_to_nothing[place])
                    for one in () if again else sure:
                        if at <= one.at < end and one.way not in taken:
                            mine.append(_filled(one.way, catalog[one.way], words, [*steps, *mine], catalog, local))
                    for one in () if mine else planned:
                        if (again or not one.sure) and at <= one.at < end and one.way not in taken:
                            try:
                                mine.append(_filled(one.way, catalog[one.way], words, steps, catalog, local))
                                break
                            except _Open:
                                continue
                if not mine and not (steps or sure or any(settled)):
                    return None
                if not mine:
                    raise _Open(f"Nothing of hers was found that does this part: {words}")
                waits = {step for part in after for step in of_part[part]}
                of_part.append(list(range(len(steps), len(steps) + len(mine))))
                for step in mine:
                    needs = waits | {giver for giver, _name in step.takes.values()}
                    steps.append(Given(step.tool, step.said, step.arguments, step.takes, tuple(sorted(needs))))
        except _Open as why:
            logger.info("worked out %d of the steps of what was asked; one is still open", len(steps))
            return WorkedOut(still_open=str(why))
    return WorkedOut(tuple(steps))
