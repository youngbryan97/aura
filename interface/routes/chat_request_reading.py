"""What the reader of ordinary requests made of one, as the readings the binder already knows how to check and carry out.

It is asked where no exact reading named anything to do (chat_registered_binding.py). What it returns goes where theirs goes: the
tool's own form validates the inputs, the registry says how far the action reaches, and what is missing is asked for. So it can
choose nothing here that a sentence the exact reader knows could not have chosen."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from core.cognition.operation_requests import OperationReading
from core.cognition.reading_a_request import Read, parts_of, tools_that_say
from core.cognition.registered_inquiries import InquiryReading, inquiry_registrations
from core.runtime.pending_arguments import PendingArguments
from core.skills.file_operation import FileOperationSkill
from interface.routes.chat_file_binding import FileReading

__all__ = ["Asked", "all_in_any_words", "read_in_any_words"]

Readings = tuple[list[OperationReading], FileReading | None, list[InquiryReading]]


@dataclass(frozen=True, slots=True)
class Asked:
    """One part of a request: where it is, and its one reading, or None where it is nothing a tool is asked for."""

    at: tuple[int, int]
    readings: Readings | None


def read_in_any_words(said: str, catalog: Mapping[str, Any]) -> Readings | None:
    """The one reading of ``said``, or None where it asks for nothing here or for more than one thing. Not on the event loop."""
    asked = all_in_any_words(said, catalog)
    return asked[0].readings if len(asked) == 1 else None


def all_in_any_words(said: str, catalog: Mapping[str, Any]) -> tuple[Asked, ...]:
    """Each part of ``said`` in the order it is said; nothing where it asks for nothing here. Not on the event loop."""
    from core.cognition.what_each_input_is import literals_under_denial
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.structured_input import extract_supplied_material
    from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN

    if markdown_fences(said) or extract_supplied_material(said).has_material or literals_under_denial(said):
        return ()
    offered = {name: one for name, one in catalog.items() if name not in NOT_OFFERED_TO_A_TURN and getattr(one, "enabled", True)}
    tools = tools_that_say(offered.items())
    return tuple(Asked(part.at, None if part.read is None
                       else _of_one(part.read, offered[part.read.tool], tools[part.read.tool], said, part.at))
                 for part in parts_of(said, tools))


def _of_one(read: Read, registration: Any, form: type, said: str, at: tuple[int, int]) -> Readings | None:
    from core.cognition.invoking_herself import _validated_skill_arguments

    read = _of_what_there_is(read, registration)
    if _asks_the_world(said, at, read, registration):
        return None
    if read.open:
        asked: Mapping[str, str] = getattr(form, "asked_for", {})
        pending = PendingArguments(read.action or _object_operation(registration) or read.tool, read.arguments, frozenset(read.open),
                                   " ".join(asked[name] for name in read.open))
        return _as_theirs(read, registration, None, pending)
    arguments, _ = _validated_skill_arguments(registration, given=read.arguments, inquiry="")
    return None if arguments is None else _as_theirs(read, registration, arguments, None)


def _asks_the_world(said: str, at: tuple[int, int], read: Read, registration: Any) -> bool:
    """Whether what was read as a job for a tool is part of a question that wants an answer and no tool.

    "According to the Holm wiki, how many years did the siege last?" says what it wants to know. It speaks of nobody here, orders
    nothing, and names no place she has, so there is nothing to ask back, no list of findings to give and nothing to do. Her answer
    looks in her library as every answer does. "Which of my collections is it in?" speaks of somebody here, and "Who won, and save
    it to notes.txt" orders something.

    LIVE 23 December 2026: one of 300 questions of fact came back as "What is to be looked for? Which collection is it looked for
    in?" and was never answered. Of 2,163 others, five were taken for a search or a notification."""
    from core.cognition.inquiry_sources import registered_inquiry_sources
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import directed_predicates, question_operator
    from core.skills.action_scope import resolve_skill_target
    from core.skills.catalog_policy import effect_scope_of

    sources = registered_inquiry_sources(resolve_skill_target(registration))
    places = {name for source in sources for name, _ in source.parameters}
    if not read.open and not (places and places.isdisjoint(read.given)):
        return False
    if not sources and effect_scope_of(read.tool, registration) in {"pure_compute", "read_only"}:
        return False
    grammar = parse(said)
    if grammar is None:
        return False
    about = [one for one in grammar.sents if one.start_char < at[1] and at[0] < one.end_char and one.text.strip()]
    ordered = [grammar[index].idx for index in directed_predicates(grammar)]
    return (bool(about) and all(question_operator(one.text) for one in about) and not any(at[0] <= index < at[1] for index in ordered)
            and not any({"1", "2"} & set(word.morph.get("Person")) for one in about for word in one if word.pos_ in {"PRON", "DET"}))


def _of_what_there_is(read: Read, registration: Any) -> Read:
    """Each input that names one of a tool's own places, as that place is called. One that is no place it has is left open."""
    from core.cognition.inquiry_sources import registered_inquiry_sources
    from core.skills.action_scope import resolve_skill_target

    there: dict[str, list[str]] = {}
    for source in registered_inquiry_sources(resolve_skill_target(registration)):
        for name, value in source.parameters:
            there.setdefault(name, []).append(value)
    given, unknown = dict(read.given), []
    for name, values in there.items():
        if name not in given:
            continue
        said = str(given.pop(name)).casefold()
        called = [value for value in values if value.casefold() in said or said in value.casefold()]
        if len(called) == 1:
            given[name] = called[0]
        else:
            unknown.append(name)
    return Read(read.tool, read.selector, read.action, given, (*read.open, *unknown), read.sure)


def _object_operation(registration: Any) -> str:
    from core.skills.action_scope import resolve_skill_target

    return str(getattr(resolve_skill_target(registration), "inquiry_object_operation", "") or "")


def _as_theirs(read: Read, registration: Any, arguments: dict[str, Any] | None, pending: PendingArguments | None) -> Readings | None:
    from core.skills.action_scope import (
        action_effect_scope,
        declared_action_name,
        resolve_skill_target,
    )
    from core.skills.catalog_policy import effect_scope_of

    if read.tool == FileOperationSkill.name:
        return [], FileReading(registration, arguments=arguments, pending=pending), []
    sources = {identity for annotation in ("auraInquirySource", "auraOptionalInquirySource")
               for _, _, _, identity in inquiry_registrations({read.tool: registration}, annotation)}
    if len(sources) == 1:
        return [], None, [(read.tool, registration, sources.pop(), arguments, pending or "")]
    scope: str | None = effect_scope_of(read.tool, registration)
    if arguments is not None:
        target = resolve_skill_target(registration)
        scope = action_effect_scope(target, declared_action_name(target, arguments), scope, arguments=arguments)
        if not scope:
            return None
    question = pending.question if pending is not None else ""
    return [OperationReading(read.tool, registration, read.action or read.tool, scope, arguments, question, pending)], None, []
