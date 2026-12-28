"""What the reader of ordinary requests made of one, as the readings the binder already knows how to check and carry out.

It is asked where no exact reading named anything to do (chat_registered_binding.py). What it returns goes where theirs goes: the
tool's own form validates the inputs, the registry says how far the action reaches, and what is missing is asked for. So it can
choose nothing here that a sentence the exact reader knows could not have chosen."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from core.cognition.operation_requests import OperationReading
from core.cognition.reading_a_request import Read, parts_of, tools_that_say
from core.cognition.registered_inquiries import InquiryReading, inquiry_registrations
from core.runtime.pending_arguments import PendingArguments
from core.skills.file_operation import FileOperationSkill
from interface.routes.chat_file_binding import FileReading

if TYPE_CHECKING:
    from core.cognition.references_in_requests import Mention
    from core.conversation.rolling_dialogue import DialogueWindow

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
    return _read_parts(said, catalog)


def _read_parts(
    said: str, catalog: Mapping[str, Any], *, across_turns: tuple[Mention, DialogueWindow | None] | None = None,
) -> tuple[Asked, ...]:
    from core.cognition.declared_request import declared_parts
    from core.cognition.inquiry_sources import registered_inquiry_sources
    from core.cognition.what_each_input_is import literals_under_denial
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.structured_input import extract_supplied_material
    from core.skills.action_scope import declared_action_scopes, resolve_skill_target
    from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN, effect_scope_of

    if markdown_fences(said) or extract_supplied_material(said).has_material or literals_under_denial(said):
        return ()
    offered = {name: one for name, one in catalog.items() if name not in NOT_OFFERED_TO_A_TURN and getattr(one, "enabled", True)}
    tools = tools_that_say(offered.items())

    def eligible(name: str) -> bool:
        if effect_scope_of(name, offered[name]) != "read_only":
            return False
        target = resolve_skill_target(offered[name])
        return not declared_action_scopes(target) and not registered_inquiry_sources(target)

    if across_turns is None:
        parts = declared_parts(said, tools, eligible)
        if parts is None:
            parts = parts_of(said, tools)
    else:
        from core.cognition.references_in_requests import referred_part

        mention, window = across_turns
        binding = referred_part(said, tools, eligible, window, mention)
        parts = (binding,) if binding is not None else ()
    return tuple(Asked(part.at, None if part.read is None
                       else _of_one(part.read, offered[part.read.tool], tools[part.read.tool], said, part.at))
                 for part in parts)


def _of_one(read: Read, registration: Any, form: type, said: str, at: tuple[int, int]) -> Readings | None:
    from core.cognition.invoking_herself import _validated_skill_arguments

    if not read.argument_sources:
        read = _of_what_there_is(read, registration)
    if (_asks_the_world(said, at, read, registration, _kinds_it_makes(form)) or _asks_for_words_instead(said, at, read, form)
            or _is_to_be_written_in_her_reply(said, at, form)
            or _was_given_the_order_itself(said, at, read)):
        return None
    if read.open:
        asked: Mapping[str, str] = getattr(form, "asked_for", {})
        pending = PendingArguments(read.action or _object_operation(registration) or read.tool, read.arguments, frozenset(read.open),
                                   " ".join(asked[name] for name in read.open))
        return _as_theirs(read, registration, None, pending)
    arguments, _ = _validated_skill_arguments(registration, given=read.arguments, inquiry="")
    return None if arguments is None else _as_theirs(read, registration, arguments, None)


def _kinds_it_makes(form: type) -> dict[str, list[str]]:
    """What kind of thing each input of a tool has it make, where the tool declares one: a picture."""
    from core.runtime.argument_types import LiteralAction

    return {name: kinds for name, field in getattr(form, "model_fields", {}).items()
            if (kinds := [one.object_kind for one in field.metadata if isinstance(one, LiteralAction) and one.object_kind])}


def _asks_the_world(said: str, at: tuple[int, int], read: Read, registration: Any, makes: Mapping[str, Any]) -> bool:
    """Whether what was read as a job for a tool is part of a question that wants an answer and no tool.

    "According to the Holm wiki, how many years did the siege last?" says what it wants to know. It speaks of nobody here, orders
    nothing, and names no place she has, so there is nothing to ask back, no list of findings to give and nothing to do. Her answer
    looks in her library as every answer does. "Which of my collections is it in?" speaks of somebody here, and "Who won, and save
    it to notes.txt" orders something.

    LIVE 23 December 2026: one of 300 questions of fact came back as "What is to be looked for? Which collection is it looked for
    in?" and was never answered. Of 2,163 others, five were taken for a search or a notification.

    A tool that makes a thing is not called for by what is told in such a question either. "John draws a star in the
    sand. How many ways can he place ten shells on it?" was read as an order for a picture (24 December 2026)."""
    from core.cognition.inquiry_sources import registered_inquiry_sources
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import directed_predicates, question_operator
    from core.skills.action_scope import resolve_skill_target
    from core.skills.catalog_policy import effect_scope_of

    sources = registered_inquiry_sources(resolve_skill_target(registration))
    places = {name for source in sources for name, _ in source.parameters}
    if not makes and not read.open and not (places and places.isdisjoint(read.given)):
        return False
    if not sources and effect_scope_of(read.tool, registration) in {"pure_compute", "read_only"}:
        return False
    grammar = parse(said)
    if grammar is None:
        return False
    about = [one for one in grammar.sents if one.start_char < at[1] and at[0] < one.end_char and one.text.strip()]
    ordered = [grammar[index].idx for index in directed_predicates(grammar)]
    asks = [bool(question_operator(one.text)) or bool(makes) and one.text.rstrip().endswith("?") for one in (grammar.sents if makes else about)]
    if not (any(asks) and all(map(_tells_of_something, about)) and not _orders_it_plainly(grammar, at) if makes else all(asks)):
        return False
    return (bool(about) and not any(at[0] <= index < at[1] for index in ordered)
            and not any({"1", "2"} & set(word.morph.get("Person")) for one in about for word in one if word.pos_ in {"PRON", "DET"}))


def _tells_of_something(sentence: Any) -> bool:
    """Whether a sentence says that something is so. "How about a picture of a kite that flies?" has no verb of its own that does, and "A picture of a kite
    would help" says what would be so: both ask for the picture (25 December 2026). In a question "would" is only how it is put."""
    from core.language.what_she_is_asked_to_do import question_operator

    own = [word for word in sentence if word.tag_ in ("VBZ", "VBD", "VBP", "MD")
           and not any(over.dep_ in ("acl", "relcl", "ccomp") for over in (word, *word.ancestors))]
    wished = any(word.lower_ in ("would", "'d", "’d") and word.head == sentence.root for word in own) and not question_operator(sentence.text)
    return bool(own) and not wished and any(word.dep_ in ("nsubj", "nsubjpass") for word in sentence)


def _orders_it_plainly(grammar: Any, at: tuple[int, int]) -> bool:
    """Whether what is asked for begins with a bare verb that nobody is said to do: "Paint a kite, and who flew the first one?" """
    first = next((word for word in grammar if at[0] <= word.idx < at[1] and not word.is_punct and not word.is_space), None)
    return first is not None and first.tag_ == "VB" and not any(word.dep_ in ("nsubj", "nsubjpass", "aux", "mark") and word.i < first.i for word in first.children)


def _asks_for_words_instead(said: str, at: tuple[int, int], read: Read, form: type) -> bool:
    """Whether a tool that makes one kind of thing was read into a request to make something of words, which her answer gives.

    "Create a table with a seven day itinerary" was taken for a picture, so she stopped to ask whether she might paint it (23 December 2026).
    What kind of thing a tool makes is in its own declaration. A request that sets the size or style of what is made means the tool's kind."""
    from core.language.a_text_asked_for import is_words, only_words_are_to_be_made

    declared = _kinds_it_makes(form)
    kinds = {kind for of_it in declared.values() for kind in of_it}
    return (bool(kinds) and not any(map(is_words, kinds)) and not any(name != read.selector and not declared.get(name) for name in read.given)
            and only_words_are_to_be_made(said, at))


def _is_to_be_written_in_her_reply(said: str, at: tuple[int, int], form: type) -> bool:
    """Whether a tool that only puts words before whoever asks was read into a request to write something.

    "Write a short notice telling residents that the gate is locked at 9" was taken for a desktop notification, and came back as a request
    for permission (27 December 2026). A notice in her reply is before whoever asked for it already. The tool is meant where the request
    names what the tool makes: "write me a notification"."""
    from core.language.a_text_asked_for import the_texts_to_be_written
    from core.runtime.argument_types import LiteralAction

    actions = [one for field in getattr(form, "model_fields", {}).values() for one in field.metadata if isinstance(one, LiteralAction)]
    if not any(one.to_caller for one in actions):
        return False
    texts = the_texts_to_be_written(said, at)
    return bool(texts) and texts.isdisjoint({one.object_kind for one in actions})


def _was_given_the_order_itself(said: str, at: tuple[int, int], read: Read) -> bool:
    """Whether the words taken for one of a tool's inputs begin with the asking: "Create a tent" as what a picture shows. The reader has then
    not found what the tool is to work with, so nothing says the request is one for that tool.

    MEASURED 23 December 2026: of 1,376 inputs written out by hand for 1,164 requests, none of more than one word held the request's own order."""
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans
    from core.language.what_she_is_asked_to_do import directed_predicates

    grammar = parse(said)
    if grammar is None:
        return False
    quoted = quotation_spans(said)
    order = next((grammar[index] for index in sorted(directed_predicates(grammar)) if at[0] <= grammar[index].idx < at[1]
                  and not any(start <= grammar[index].idx < end for start, end in quoted)), None)
    if order is None:
        return False
    given = [(said.find(value, *at), len(value)) for name, value in read.given.items() if name != read.selector and isinstance(value, str)]
    return any(0 <= start <= order.idx and order.idx + len(order) < start + size for start, size in given)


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
    return [OperationReading(read.tool, registration, read.action or read.tool, scope, arguments, question, pending,
                             argument_sources=read.argument_sources)], None, []
