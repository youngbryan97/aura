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
what they leave out from an earlier step that gives a thing of that name. A question that points back to another part ("what
is on it") is put in full first (core/language/questions_in_full.py), since each part is read by itself.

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
from contextlib import suppress
from dataclasses import dataclass, field, replace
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
    #: The words a thing taken is put in, at {}: "when {} died".
    put_in: dict[str, str] = field(default_factory=dict)
    inquiry_source: str = ""


@dataclass(frozen=True, slots=True)
class WorkedOut:
    """The steps, or why there are none to run yet."""

    steps: tuple[Given, ...] = ()
    still_open: str = ""
    source_directed: bool = False


class _Open(ValueError):
    """Something a step cannot do without is not settled."""


def _the_parts(said: str) -> tuple[str, list[tuple[str, int, tuple[int, ...]]]] | None:
    """Return the planner's text and the parts with their offsets and dependencies."""
    from core.cognition.operation_requests import has_operation_prerequisite, operation_clauses
    from core.cognition.working_out_how import what_is_asked
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import denied_predicates

    clauses = operation_clauses(said)
    if clauses is None and has_operation_prerequisite(said):
        return None
    if (clauses is not None and clauses.denied) or ((read := parse(said)) is not None and denied_predicates(read)):
        return None
    parts: list[tuple[str, int, tuple[int, ...]]] = []
    if clauses is not None and len(clauses.parts) > 1:
        start = 0
        if clauses.normalized:
            sentences = []
            for index, words in enumerate(clauses.parts):
                parts.append((words, start, clauses.dependencies(index)))
                sentence = words if words.endswith((".", "!", "?")) else words + "."
                sentences.append(sentence)
                start += len(sentence) + 1
            said = " ".join(sentences)
        else:
            for index, words in enumerate(clauses.parts):
                start = said.find(words, start)
                if start < 0:
                    return None
                parts.append((words, start, clauses.dependencies(index)))
                start += len(words)
    else:
        parts = [(words, at, ()) for words, at in what_is_asked(said)]
    return said, _with_joined_questions_apart(parts)


def _with_joined_questions_apart(parts: Sequence[tuple[str, int, tuple[int, ...]]]) -> list[tuple[str, int, tuple[int, ...]]]:
    """``parts``, with each question joined to another under one act as a part of its own."""
    from core.language.questions_in_full import joined_questions

    apart: list[tuple[str, int, tuple[int, ...]]] = []
    now_at: list[list[int]] = []
    for words, at, after in parts:
        waits = tuple(sorted(place for part in after for place in now_at[part]))
        begins, now = 0, []
        for stop, start in [*joined_questions(words), (len(words), len(words))]:
            now.append(len(apart))
            apart.append((words[begins:stop], at + begins, waits))
            begins = start
        now_at.append(now)
    return apart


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
    from core.cognition.invoking_herself import _the_class, result_form_of
    from core.skills.what_each_gives import named_in_its_code, what_each_has_given

    form = result_form_of(registration)
    declared = frozenset(form.model_fields) if form is not None else frozenset()
    declared -= {"ok", "success", "status", "verification"}
    return declared | named_in_its_code(_the_class(registration)) | frozenset(what_each_has_given().get(name) or ())


def _declared_topic_reader(words: str, catalog: Mapping[str, Any]) -> str | None:
    """Find an unambiguous, affirmatively requested inquiry in the registered schemas."""
    from core.cognition.invoking_herself import _can_stay_within, registered_argument_schema
    from core.cognition.what_each_input_is import _read_as_asked, inquiry_scope_gap
    from core.language.questions_in_full import points_back
    from core.language.what_she_is_asked_to_do import denied_predicates, requested_predicates

    read, _ = _read_as_asked(words)
    if read is None or len(sentences := tuple(read.sents)) != 1 or denied_predicates(read):
        return None
    root = sentences[0].root
    if (requested_predicates(read) != {root.i} or root.i + 2 >= sentences[0].end
            or root.tag_ != "VB"):
        return None
    subject_reference = any(
        word.pos_ in {"PRON", "DET"} and word.dep_ != "expl"
        and (word.dep_ == "poss" or "3" in word.morph.get("Person") or "Dem" in word.morph.get("PronType"))
        for word in read[root.i + 2:sentences[0].end]
    )
    if subject_reference or any(not expletive for _start, _end, expletive in points_back(words)) or inquiry_scope_gap(words):
        return None
    particle = read[root.i + 1]
    pair = (root.lemma_.casefold(), particle.text.casefold())
    matches = []
    for name, registration in catalog.items():
        if not getattr(registration, "enabled", True):
            continue
        schema = registered_argument_schema(registration)
        properties = schema.get("properties") if isinstance(schema, Mapping) else None
        if not isinstance(properties, Mapping):
            continue
        for field in properties.values():
            if not isinstance(field, Mapping):
                continue
            phrases = field.get("auraInquiryTopicParticles")
            if isinstance(phrases, (tuple, list)) and any(
                isinstance(entry, (tuple, list)) and tuple(entry) == pair for entry in phrases
            ):
                matches.append((name, field))
    if len(matches) != 1:
        return None
    ((name, field),) = matches
    if {"auraInquirySource", "auraOptionalInquirySource"} & field.keys():
        # Source-qualified requests belong to the reader that knows where the
        # query will be sent. A grammatical match cannot admit that delivery.
        return None
    return name if _can_stay_within(catalog[name], "read_only") else None


def _asked_of_it(info: Any, words: str) -> tuple[str, tuple[int, int]] | None:
    """What ``words`` ask to have looked up, where the input takes that: what follows the act it declares ("look up"), or the
    question they ask. One about her or whoever asks it is in no reference."""
    from core.cognition.what_each_input_is import _argument_metadata
    from core.language.questions_in_full import the_question_in, what_follows
    from core.runtime.argument_types import InquiryContent

    rule = next((rule for rule in _argument_metadata(info) if isinstance(rule, InquiryContent)), None)
    if rule is None:
        return None
    if (topic := what_follows(words, rule.topic_particles)) is not None:
        return words[slice(*topic)], topic
    asks = the_question_in(words)
    if asks is None:
        return None
    if asks[2]:
        raise _Open(f"No reference holds {words[asks[0]:asks[1]]}")
    return words[asks[0]:asks[1]], asks[:2]


def _filled(tool: str, registration: Any, words: str, before: Sequence[Given], catalog: Mapping[str, Any],
            local: Collection[str]) -> Given:
    """A step chosen by the planner, with what it is to be given. Raises ``_Open`` with what is not settled."""
    from core.agency.task_result_bindings import registered_result_input, registered_result_port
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
            if (asks := _asked_of_it(form.model_fields[name], words)) is not None:
                given[name], at = asks
                used.append(at)
                continue
            accepted = registered_result_input(registration, name)
            givers = [
                place for place, step in enumerate(before) if step.tool in catalog and not {tool, step.tool} & set(local)
                and name in _gives(step.tool, catalog[step.tool])
                and registered_result_port(catalog[step.tool], name).annotation == accepted
            ]
            if not givers:
                raise _Open(f"{tool} needs {name.replace('_', ' ')}: {why}")
            if len(givers) != 1:
                choices = ", ".join(before[place].said for place in givers)
                raise _Open(f"Which {name.replace('_', ' ')} should I use for {words}? It could come from: {choices}")
            giver, = givers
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


def _asked_about_them(step: Given, before: Sequence[Given], giver: int, whom: Sequence[tuple[int, int, bool]],
                      registration: Any) -> Given:
    """``step``, which asks about whoever the question before it was after ("when he died"), to be given who that was once it
    is known. ``whom`` is where its words say so. Raises ``_Open`` where the step before was not asked who."""
    from core.agency.task_result_bindings import WHO_IT_WAS
    from core.cognition.invoking_herself import form_of
    from core.cognition.what_each_input_is import _argument_metadata
    from core.language.questions_in_full import the_question_in
    from core.runtime.argument_types import InquiryContent
    from core.search.who_it_was import put_as_said

    def its_question(given: Given, info: Any) -> str | None:
        fields = dict(getattr(form_of(info), "model_fields", None) or {})
        return next((name for name, one in fields.items() if name in given.arguments
                     and any(isinstance(rule, InquiryContent) for rule in _argument_metadata(one))), None)

    name = its_question(step, registration)
    asks = str(step.arguments[name]) if name is not None else ""
    # By itself: a full stop after it can change what her grammar makes of it.
    alone = the_question_in(asks)
    first = its_question(before[giver], registration) if before[giver].tool == step.tool else None
    asked = str(before[giver].arguments[first]) if first is not None else ""
    if (name is None or alone is None or asks[slice(*alone[:2])] != asks or put_as_said(asked) is None
            or step.said.count(asks) != 1 or "{" in step.said or "}" in step.said):
        raise _Open(f"Who does this ask about: {step.said}")
    begins = step.said.index(asks)
    words = step.said[:begins + len(asks)]
    for start, stop, whose in reversed(whom):
        words = words[:start] + ("{}'s" if whose else "{}") + words[stop:]
    return Given(step.tool, step.said, {key: value for key, value in step.arguments.items() if key != name},
                 {**step.takes, name: (giver, f"{WHO_IT_WAS}{asked}")}, step.after, put_in={name: words[begins:]})


def steps_worked_out(said: str, catalog: Mapping[str, Any], *, solver: str = "", local: Collection[str] = (),
                     without: Collection[tuple[str, str]] = (), source_only: bool = False) -> WorkedOut | None:
    """The steps ``said`` takes of the abilities in ``catalog``, with what each is given. ``solver`` is the tool a formal
    problem goes to, and ``local`` the tools that run in the engine itself, whose results pass on by ports of their own.
    ``without`` is what came to nothing: words of ``said``, and the ability that was used for them. None where nothing of hers
    is called for, or it cannot be read now. Not on her event loop."""
    from core.language.questions_in_full import in_full

    return _worked_out(in_full(said), said, catalog, solver, local, without, source_only=source_only)


def _worked_out(said: str, spoken: str, catalog: Mapping[str, Any], solver: str, local: Collection[str],
                without: Collection[tuple[str, str]], *, source_only: bool = False) -> WorkedOut | None:
    """The steps ``said`` takes, where ``spoken`` is the request as it was said, before its questions were put in full."""
    from core.cognition.floor_source import floor_problem_from_message
    from core.cognition.invoking_herself import _can_stay_within, _stays_within, share_registered_argument_schemas
    from core.cognition.inquiry_sources import share_inquiry_sources
    from core.cognition.native_problem import native_directive_input
    from core.cognition.operation_requests import read_operations
    from core.cognition.registered_inquiries import read_registered_inquiries
    from core.cognition.what_each_input_is import share_held_observations
    from core.cognition.working_out_how import worked_out
    from core.language.questions_in_full import in_full, points_back, whoever_it_was

    reading = _the_parts(said)
    if reading is None or not reading[1]:
        return None
    prepared, parts = reading
    normalized = prepared != said
    said = prepared
    ends = [at for _words, at, _after in parts[1:]] + [len(said)]
    everything = catalog
    if without:
        catalog = {name: one for name, one in catalog.items() if _can_stay_within(one, "read_only")}
    came_to_nothing = [{tool for used_for, tool in without if words in used_for or used_for in words} for words, _at, _after in parts]
    with share_registered_argument_schemas(), share_held_observations(), share_inquiry_sources():
        inquiries = [read_registered_inquiries(words, catalog, include_default_source=False) for words, _at, _after in parts]
        if source_only and not any(inquiries):
            return None
        exact = [read_operations(words, {name: one for name, one in catalog.items() if name not in out} if out else catalog)
                 for (words, _at, _after), out in zip(parts, came_to_nothing, strict=True)]
        formal = [bool(solver) and (native_directive_input(words) is not None or floor_problem_from_message(words) is not None)
                  for words, _at, _after in parts]
        inquiries = [inquiry if not readings and not solved else []
                     for inquiry, readings, solved in zip(inquiries, exact, formal, strict=True)]
        source_directed = any(inquiries)
        if source_only and not source_directed:
            return None
        declared = [
            _declared_topic_reader(words, catalog)
            if not readings and not solved and not omitted and not inquiry else None
            for (words, _at, _after), readings, solved, omitted, inquiry in zip(parts, exact, formal, came_to_nothing, inquiries, strict=True)
        ]
        settled = [len(readings) == 1 or solved or tool is not None or bool(inquiry)
                   for readings, solved, tool, inquiry in zip(exact, formal, declared, inquiries, strict=True)]
        left_out = {solver, *(tool for _used_for, tool in without)} if without else ()
        purposes = {name: str(getattr(one, "description", "") or "") for name, one in catalog.items() if name not in left_out}
        planned = [] if all(settled) else worked_out(said, purposes, called_for=CALLED_FOR, down_to=WHERE_IT_FITS)
        if planned is None or not (planned or any(settled)):
            return WorkedOut(still_open="The other parts of this source request could not be resolved.",
                             source_directed=True) if source_directed else None
        sure = [one for one in planned if one.sure]
        # What a question still points back to. "It" can stand for nothing ("what time it is"), so as a question's subject it is
        # put in full only where nothing is sure of the question as it stands.
        somebody = whoever_it_was(said)
        whom = [[(start - at, stop - at, whose) for start, stop, whose in somebody if place and at <= start < end]
                for place, ((_words, at, _after), end) in enumerate(zip(parts, ends, strict=True))]
        back = [[may_be_nothing for start, _stop, may_be_nothing in points_back(said)
                 if at <= start < end and start - at not in {begins for begins, _ends, _whose in theirs}] if not known else []
                for (_words, at, _after), end, known, theirs in zip(parts, ends, settled, whom, strict=True)]
        unread = [(at, end) for (_words, at, _after), end, words_back in zip(parts, ends, back, strict=True)
                  if any(words_back) and not any(at <= one.at < end for one in sure)]
        if not normalized and unread and (fuller := in_full(said, stands_for_something_in=unread)) != said:
            return _worked_out(fuller, spoken, everything, solver, local, without, source_only=source_only)
        steps: list[Given] = []
        of_part: list[list[int]] = []
        try:
            for place, (words, at, after) in enumerate(parts):
                end = ends[place]
                mine: list[Given] = []
                if formal[place] and solver not in came_to_nothing[place]:
                    mine.append(Given(solver, words, {"problem": words}))
                elif len(exact[place]) == 1:
                    reading, = exact[place]
                    if reading.arguments is None:
                        asks = reading.pending.question if reading.pending is not None else reading.gap
                        raise _Open(asks or f"What is needed for: {words}")
                    mine.append(Given(reading.name, words, reading.arguments))
                elif inquiries[place]:
                    if len(inquiries[place]) != 1:
                        raise _Open(f"Which source should I use for: {words}")
                    name, _registration, identity, arguments, gap = inquiries[place][0]
                    if name in came_to_nothing[place]:
                        raise _Open(f"The requested source came to nothing: {words}")
                    if arguments is None:
                        raise _Open((gap if isinstance(gap, str) else gap.question) or f"What is needed for: {words}")
                    mine.append(Given(name, words, arguments, inquiry_source=identity))
                elif (tool := declared[place]) is not None:
                    mine.append(_filled(tool, catalog[tool], words, steps, catalog, local))
                else:
                    # A question put in full asks more of what the part before was about, so it goes first to what that went to.
                    on = words not in spoken or bool(whom[place])
                    taken = set() if on else {step.tool for step in steps}
                    again = bool(came_to_nothing[place])
                    for tool in [steps[before].tool for before in of_part[place - 1]] if on and place else ():
                        if tool in catalog and tool not in came_to_nothing[place] and not mine:
                            with suppress(_Open):
                                mine.append(_filled(tool, catalog[tool], words, steps, catalog, local))
                    if whom[place]:
                        givers = of_part[place - 1]
                        mine = [_asked_about_them(one, steps, givers[-1], whom[place], catalog[one.tool]) for one in mine if givers]
                        if not mine:
                            raise _Open(f"Who does this ask about: {words}")
                    # And the part before goes to what that question calls for, where it calls for nothing itself.
                    after_it = parts[place + 1:place + 2]
                    further = ends[place + 1] if after_it and (after_it[0][0] not in spoken or whom[place + 1]) else end
                    for one in () if mine or again else sure:
                        if at <= one.at < end:
                            mine.append(_filled(one.way, catalog[one.way], words, [*steps, *mine], catalog, local))
                    own = [one for one in planned if (again or not one.sure) and at <= one.at < end]
                    # Read a fresh clause's own arguments even when it calls for
                    # a capability used earlier. An implicit carry from later
                    # text still has to avoid inheriting an unrelated step.
                    borrowed = [one for one in planned if end <= one.at < further and one.way not in taken]
                    for one in () if mine else [*own, *borrowed]:
                        try:
                            mine.append(_filled(one.way, catalog[one.way], words, steps, catalog, local))
                            break
                        except _Open:
                            continue
                    if mine and not all(back[place]):
                        raise _Open(f"What does this refer to: {words}")
                if not mine and not (steps or sure or any(settled)):
                    return None
                if not mine:
                    raise _Open(f"Nothing of hers was found that does this part: {words}")
                waits = {step for part in after for step in of_part[part]}
                of_part.append([])
                for step in mine:
                    needs = tuple(sorted(waits | {giver for giver, _name in step.takes.values()}))
                    same = len(steps)
                    # A read may be shared only when it has the same prerequisites.
                    # Explicit ordering asks for a fresh invocation. An effect
                    # must stay visible to the plan's separate admission check.
                    if not waits and (
                        step.tool == solver or (step.tool in catalog and _stays_within(
                            catalog[step.tool], step.arguments, "read_only",
                        ))
                    ):
                        identity = (step.tool, step.arguments, step.takes, step.put_in, needs, step.inquiry_source)
                        same = next((index for index, one in enumerate(steps) if (
                            one.tool, one.arguments, one.takes, one.put_in, one.after, one.inquiry_source,
                        ) == identity), len(steps))
                    of_part[-1].append(same)
                    if same == len(steps):
                        steps.append(replace(step, after=needs))
        except _Open as why:
            logger.info("worked out %d of the steps of what was asked; one is still open", len(steps))
            return WorkedOut(still_open=str(why), source_directed=source_directed)
    return WorkedOut(tuple(steps), source_directed=source_directed)
