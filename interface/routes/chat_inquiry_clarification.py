"""Clarify a lookup before choosing which words leave the conversation."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any

from core.cognition.invoking_herself import discoverable_skills, observe_read_arguments
from core.cognition.what_each_input_is import InquiryScopeGap
from core.conversation.our_shared_past import current_shared_past_scope
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN


@dataclass(frozen=True, slots=True)
class BindingChoice:
    role: str
    label: str
    message: str


@dataclass(frozen=True, slots=True)
class BindingClarification:
    kind: str
    question: str
    choices: tuple[BindingChoice, ...]


def _query_field(registration: Any, annotation: str) -> tuple[str, str] | None:
    schema = getattr(registration, "schema_def", None)
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    if not isinstance(properties, Mapping):
        return None
    fields = [
        (field, contract[annotation]) for field, contract in properties.items()
        if isinstance(contract, Mapping) and isinstance(contract.get(annotation), str) and contract[annotation]
    ]
    return fields[0] if len(fields) == 1 else None


def _lookup_restatement(qualifier: str, topic: str) -> str:
    if not topic or "\n" in topic or "\r" in topic:
        return ""
    quote = next((one for one in ("`", '"', "'") if one not in topic), "")
    if not quote:
        return ""
    return f"{qualifier[0].upper()}{qualifier[1:]}, search {quote}{topic}{quote}"


def _active_owner(said: str) -> bool:
    scope = current_shared_past_scope()
    custody = current_turn_evidence_custody()
    return (scope is not None and scope.principal_surface == "owner" and bool(scope.principal_id)
            and custody is not None and custody.session_id == scope.session_id and custody.admits_current_execution()
            and 0 < len(said) <= 4096)


def build_inquiry_clarification(said: str) -> BindingClarification | None:
    """Offer both meanings only when each binds to one current read contract."""
    if not _active_owner(said):
        return None

    registrations = [
        (name, registration, query[0])
        for name, registration in discoverable_skills().items()
        if name not in NOT_OFFERED_TO_A_TURN and (query := _query_field(registration, "auraOptionalInquirySource"))
    ]
    gaps: set[InquiryScopeGap] = set()
    for _, registration, _ in registrations:
        arguments, gap = observe_read_arguments(registration, said)
        if arguments is not None or (gap and not isinstance(gap, InquiryScopeGap)):
            return None
        if isinstance(gap, InquiryScopeGap):
            gaps.add(gap)
    if len(gaps) != 1:
        return None
    gap, = gaps
    if gap.utterance_digest != sha256(said.encode()).hexdigest():
        return None

    qualifier = said[slice(*gap.qualifier_span)]
    if not qualifier:
        return None
    readings = (
        ("source", "Use the phrase as the search source", said[slice(*gap.topic_without_qualifier)]),
        ("topic", "Keep the phrase in the topic", said[slice(*gap.topic_with_qualifier)]),
    )
    owners = set()
    choices = []
    for role, label, topic in readings:
        message = _lookup_restatement(qualifier, topic)
        if not message:
            return None
        possible = []
        for name, registration, field in registrations:
            arguments, detail = observe_read_arguments(registration, message)
            if detail or (arguments is not None and arguments.get(field) != topic):
                return None
            if arguments is not None:
                possible.append(name)
        if len(possible) != 1:
            return None
        owners.add(possible[0])
        choices.append(BindingChoice(role, label, message))
    if len(owners) != 1:
        return None
    return BindingClarification("inquiry_scope", gap.question, tuple(choices))


def _registered_source_clarification(said: str) -> BindingClarification | None:
    """Offer actual local holdings when the person's source name is unresolved."""
    from core.cognition.invoking_herself import form_of
    from core.cognition.what_each_input_is import (
        _source_qualified_inquiry,
        held_in,
        what_each_input_is,
    )
    from core.runtime.inquiry_source_contract import InquirySource
    from core.skills.action_scope import resolve_skill_target

    registrations = [
        (registration, *query)
        for name, registration in discoverable_skills().items()
        if name not in NOT_OFFERED_TO_A_TURN and (query := _query_field(registration, "auraInquirySource"))
    ]
    pending = []
    for registration, field, identity in registrations:
        arguments, gap = observe_read_arguments(registration, said)
        if arguments is not None:
            return None
        if isinstance(gap, str) and gap:
            pending.append((registration, field, identity))
    if len(pending) != 1:
        return None
    registration, field, identity = pending[0]
    observations = held_in(said)
    reading = _source_qualified_inquiry(said, observations, sha256(said.encode()).hexdigest())
    if reading is None:
        return None
    relation, topic, spans = reading
    if relation is None or topic is None or len(spans) != 2 or spans[0].at is None:
        return None
    start, stop = spans[0].at

    form = form_of(registration)
    provider = getattr(resolve_skill_target(registration), "inquiry_sources", None)
    if form is None or not callable(provider):
        return None
    partial = what_each_input_is(form, observations, said=said, finds_out=True,
                                 near=lambda *_: {}, order=lambda *_: None)
    unaffected = {name: value for name, value in partial.given.items() if name != field}
    choices = []
    for source in provider():
        if not isinstance(source, InquirySource) or not source.available or source.identity != identity:
            continue
        message = said[:start] + f"the {source.label}" + said[stop:]
        bindings, detail = observe_read_arguments(registration, message)
        if (not detail and bindings is not None and bindings.get(field) == topic.value
                and all(bindings.get(name) == value for name, value in (unaffected | dict(source.parameters)).items())):
            choices.append(BindingChoice("source", f"Use {source.label}", message))
    if not choices:
        return None
    return BindingClarification("registered_source", "Which registered source should Aura search?", tuple(choices))


def _display_clarification(said: str) -> BindingClarification | None:
    """Offer chat display only when the registered file reader can serve it."""
    from core.cognition.invoking_herself import form_of
    from core.cognition.what_each_input_is import display_restatement
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.structured_input import extract_supplied_material
    from core.skills.file_operation import FileOperationSkill

    if (markdown_fences(said) or extract_supplied_material(said).has_material
            or FileOperationSkill.name in NOT_OFFERED_TO_A_TURN):
        return None
    registration = discoverable_skills().get(FileOperationSkill.name)
    if registration is None or not getattr(registration, "enabled", True):
        return None
    form = form_of(registration)
    message = display_restatement(form, said, read_operation="read") if form is not None else None
    if message is None:
        return None
    arguments, gap = observe_read_arguments(registration, message)
    if arguments is None or gap:
        return None
    return BindingClarification(
        "display_medium",
        "Show the requested text here? For a physical copy, specify the printer.",
        (BindingChoice("display", "Show here", message),),
    )


def build_binding_clarification(said: str) -> BindingClarification | None:
    if not _active_owner(said):
        return None
    readings = [one for read in (build_inquiry_clarification, _registered_source_clarification, _display_clarification)
                if (one := read(said)) is not None]
    return readings[0] if len(readings) == 1 else None


async def serve_binding_clarification(clarification: BindingClarification, *, said: str) -> Any:
    """Deliver choices as a runtime notice rather than as generated speech."""
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.runtime.turn_outcome import current_turn
    from interface.routes import chat_no_reply

    outcome = current_turn()
    if outcome is not None:
        outcome.record_receipt("binding_clarification", {
            "kind": clarification.kind,
            "request_digest": sha256(said.encode()).hexdigest(),
            "readings": [choice.role for choice in clarification.choices],
        }, once=True)
    return await chat_no_reply.no_reply_response(
        why=the_runtimes_notice(why=clarification.question),
        status="binding_clarification",
        user_message=said,
        binding_choices=[asdict(choice) for choice in clarification.choices],
    )
