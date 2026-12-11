"""Resolve and execute inquiries owned by a registered source."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any

from fastapi.responses import JSONResponse

from core.cognition.inquiry_sources import ReferencedInquiry, registered_inquiry_sources
from core.cognition.invoking_herself import (
    discoverable_skills,
    observe_read_arguments,
    registered_argument_schema,
)
from core.cognition.what_each_input_is import InquiryScopeGap
from core.conversation.our_shared_past import current_shared_past_scope
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.runtime.pending_arguments import PendingArguments
from core.runtime.tool_result_contracts import tool_requires_reconciliation
from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN
from interface.routes.chat_http_shapes import OperationOutput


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
    capability: str


def _query_field(registration: Any, annotation: str) -> tuple[str, str] | None:
    schema = registered_argument_schema(registration)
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


def _source_registrations(
    annotation: str, *, catalog: Mapping[str, Any] | None = None,
) -> Iterator[tuple[str, Any, str, str]]:
    from core.skills.action_scope import resolve_skill_target

    for name, registration in (catalog if catalog is not None else discoverable_skills()).items():
        if name not in NOT_OFFERED_TO_A_TURN and (query := _query_field(registration, annotation)):
            owner = getattr(resolve_skill_target(registration), "inquiry_registration", name)
            if owner == name:
                yield name, registration, *query


def build_inquiry_clarification(
    said: str, catalog: Mapping[str, Any],
) -> BindingClarification | None:
    """Offer both meanings only when each binds to one current read contract."""
    if not _active_owner(said):
        return None

    registrations = tuple(dict.fromkeys(
        (name, field, identity) for annotation in ("auraOptionalInquirySource", "auraInquirySource")
        for name, _, field, identity in _source_registrations(annotation, catalog=catalog)
    ))
    gaps: set[InquiryScopeGap] = set()
    for name, _, _ in registrations:
        arguments, gap = observe_read_arguments(catalog[name], said)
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
        ("topic", "Search that source and keep the phrase in the topic", said[slice(*gap.topic_with_qualifier)]),
    )
    owners = set()
    choices = []
    for index, (role, label, topic) in enumerate(readings):
        message = gap.restatements[index] if gap.restatements is not None else _lookup_restatement(qualifier, topic)
        if not message:
            return None
        possible = []
        for name, field, _ in registrations:
            arguments, detail = observe_read_arguments(catalog[name], message)
            if detail or (arguments is not None and (arguments.get(field) != topic
                          or any(arguments.get(key) != value for key, value in gap.retained_settings))):
                return None
            if arguments is not None:
                possible.append(name)
        if len(possible) != 1:
            return None
        owners.add(possible[0])
        choices.append(BindingChoice(role, label, message))
    if len(owners) != 1:
        return None
    owner, = owners
    return BindingClarification("inquiry_scope", gap.question, tuple(choices), owner)


def _registered_source_clarification(said: str, catalog: Mapping[str, Any]) -> BindingClarification | None:
    """Offer actual local holdings when the person's source name is unresolved."""
    from core.cognition.inquiry_sources import admits_inquiry_relation
    from core.cognition.invoking_herself import form_of
    from core.cognition.what_each_input_is import (
        _source_qualified_inquiry,
        held_in,
        what_each_input_is,
    )
    from core.skills.action_scope import resolve_skill_target

    pending = []
    for name, registration, field, identity in _source_registrations("auraInquirySource", catalog=catalog):
        arguments, gap = observe_read_arguments(registration, said)
        if arguments is not None:
            return None
        if isinstance(gap, str) and gap:
            pending.append((name, registration, field, identity))
    if len(pending) != 1:
        return None
    name, registration, field, identity = pending[0]
    observations = held_in(said)
    target = resolve_skill_target(registration)
    reading = _source_qualified_inquiry(
        said, observations, sha256(said.encode()).hexdigest(),
        admits_relation=lambda relation: admits_inquiry_relation(target, relation),
    )
    if reading is None:
        return None
    relation, topic, spans = reading
    if relation is None or topic is None or len(spans) != 2 or spans[0].at is None:
        return None
    start, stop = spans[0].at

    form = form_of(registration)
    if form is None:
        return None
    partial = what_each_input_is(form, observations, said=said, finds_out=True,
                                 near=lambda *_: {}, order=lambda *_: None)
    unaffected = {name: value for name, value in partial.given.items() if name != field}
    choices = []
    for source in registered_inquiry_sources(target):
        if not source.available or source.identity != identity:
            continue
        message = said[:start] + f"the {source.label}" + said[stop:]
        bindings, detail = observe_read_arguments(registration, message)
        if (not detail and bindings is not None and bindings.get(field) == topic.value
                and all(bindings.get(name) == value for name, value in (unaffected | dict(source.parameters)).items())):
            choices.append(BindingChoice("source", f"Use {source.label}", message))
    if not choices:
        return None
    return BindingClarification("registered_source", "Which registered source should Aura search?", tuple(choices), name)


def _display_clarification(said: str, catalog: Mapping[str, Any]) -> BindingClarification | None:
    """Offer chat display only when the registered file reader can serve it."""
    from core.cognition.invoking_herself import form_of
    from core.cognition.what_each_input_is import display_restatement
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.structured_input import extract_supplied_material
    from core.skills.file_operation import FileOperationSkill

    if (markdown_fences(said) or extract_supplied_material(said).has_material
            or FileOperationSkill.name in NOT_OFFERED_TO_A_TURN):
        return None
    registration = catalog.get(FileOperationSkill.name)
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
        FileOperationSkill.name,
    )


def _replica_name_clarification(said: str, catalog: Mapping[str, Any]) -> BindingClarification | None:
    from core.cognition.invoking_herself import bind_scoped_operation_arguments
    from core.cognition.what_each_input_is import ambiguous_replica_addresses
    from core.runtime.argument_types import ArgumentType
    from core.skills.file_operation import FileOperationSkill

    registration = catalog.get(FileOperationSkill.name)
    if registration is None or FileOperationSkill.name in NOT_OFFERED_TO_A_TURN:
        return None
    addresses = ambiguous_replica_addresses(said, ArgumentType.FILESYSTEM_PATH)
    if addresses is None:
        return None
    source, destination = addresses
    quote = next((quote for quote in ("`", '"', "'") if all(quote not in path for path in addresses)), "")
    if not quote:
        return None
    message = f"Duplicate {quote}{source}{quote} as {quote}{destination}{quote}"
    args, gap = bind_scoped_operation_arguments(registration, message, scopes=frozenset({"state_mutation"}))
    wanted = {"action": "copy", "path": source, "destination": destination, "destination_mode": "exact"}
    if gap or args is None or any(args.get(name) != value for name, value in wanted.items()):
        return None
    return BindingClarification(
        "replica_name", f"Should the new copy be called {destination}?",
        (BindingChoice("destination", "Use this name for the copy", message),),
        FileOperationSkill.name,
    )


def build_binding_clarification(said: str) -> BindingClarification | None:
    readings = binding_clarifications(said, catalog=discoverable_skills())
    return readings[0] if len(readings) == 1 else None


def binding_clarifications(said: str, *, catalog: Mapping[str, Any]) -> list[BindingClarification]:
    if not _active_owner(said):
        return []
    return [one for read in (build_inquiry_clarification, _registered_source_clarification, _display_clarification,
                            _replica_name_clarification)
            if (one := read(said, catalog)) is not None]


async def serve_binding_clarification(clarification: BindingClarification, *, said: str) -> Any:
    """Deliver choices as a runtime notice rather than as generated speech."""
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.runtime.turn_outcome import current_turn
    from interface.routes import chat_no_reply

    outcome = current_turn()
    if outcome is not None:
        outcome.record_receipt("binding_clarification", {
            "kind": clarification.kind,
            "capability": clarification.capability,
            "request_digest": sha256(said.encode()).hexdigest(),
            "readings": [choice.role for choice in clarification.choices],
        }, once=True)
    return await chat_no_reply.no_reply_response(
        why=the_runtimes_notice(why=clarification.question),
        status="binding_clarification",
        user_message=said,
        awaiting_input=True,
        binding_capability=clarification.capability,
        binding_choices=[asdict(choice) for choice in clarification.choices],
    )


InquiryReading = tuple[str, Any, str, dict[str, Any] | None, str | InquiryScopeGap | PendingArguments]


def _bound_inquiries(
    said: str, *, catalog: Mapping[str, Any] | None = None, include_default_source: bool = True,
) -> list[InquiryReading]:
    """Hold competing source interpretations until there is exactly one owner."""
    registrations = tuple(
        entry for annotation in ("auraInquirySource", "auraOptionalInquirySource")
        for entry in _source_registrations(annotation, catalog=catalog)
    )
    for allow_default_source in (False, True) if include_default_source else (False,):
        interpretations = []
        for name, registration, _, identity in registrations:
            arguments, gap = observe_read_arguments(
                registration, said, include_inquiry_defaults=False, allow_default_source=allow_default_source,
            )
            if arguments is not None or gap:
                interpretations.append((name, registration, identity, arguments, gap))
        if interpretations:
            return interpretations
    return []


def _restore_inquiry(prior: Mapping[str, Any], session_id: str) -> list[InquiryReading]:
    """Recover a source binding from a principal-scoped conversation record."""
    from core.cognition.invoking_herself import _validate_bound_read
    from core.cognition.procedure import _same_constant
    from core.utils.injected_blocks import is_stamped_runtime_payload
    from interface.routes.chat_operation_continuation import inquiry_snapshot

    saved = prior.get("inquiry_binding")
    if saved is None:
        # Older exchanges retain only the original words.
        return _bound_inquiries(str(prior.get("user") or ""))
    if not isinstance(saved, dict) or prior.get("session_id") != session_id or not is_stamped_runtime_payload(prior):
        return []
    name, binding = saved.get("capability"), saved.get("binding")
    if not isinstance(name, str) or not isinstance(binding, dict):
        return []
    registration = discoverable_skills().get(name)
    if registration is None or not getattr(registration, "enabled", True):
        return []
    source, observed = binding.get("inquiry_source"), binding.get("observed")
    if not isinstance(source, str) or not isinstance(observed, dict):
        return []
    catalog = {name: registration}
    if not any(identity == source and field in observed for annotation in ("auraInquirySource", "auraOptionalInquirySource")
               for _, _, field, identity in _source_registrations(annotation, catalog=catalog)):
        return []
    if not _same_constant(inquiry_snapshot(registration, source, observed, session_id), binding):
        return []
    arguments, _ = _validate_bound_read(registration, observed, include_defaults=False)
    if arguments is None or not _same_constant(arguments, observed):
        return []
    return [(name, registration, source, arguments, "")]


def _resolve_inquiry_topic(
    requested: InquiryReading, prior: InquiryReading,
) -> InquiryReading | None:
    """Transfer a scoped topic while preserving the newly observed settings."""
    from core.cognition.invoking_herself import _validate_bound_read
    from core.skills.action_scope import resolve_skill_target

    name, registration, source, _, gap = requested
    prior_name, prior_registration, prior_source, prior_arguments, _ = prior
    if not isinstance(gap, ReferencedInquiry) or len(gap.missing) != 1 or prior_arguments is None:
        return None
    destination, = gap.missing
    if (name, source) != (prior_name, prior_source):
        # A public or unclassified destination needs the explicit topic from
        # this turn, rather than a reference to local conversational material.
        targets = [candidate for candidate in registered_inquiry_sources(resolve_skill_target(registration))
                   if candidate.identity == source and candidate.available
                   and all(gap.observed.get(key) == value for key, value in candidate.parameters)]
        if not targets or any(candidate.access != "offline" for candidate in targets):
            return None
    fields = {
        field for annotation in ("auraInquirySource", "auraOptionalInquirySource")
        if (query := _query_field(prior_registration, annotation)) is not None
        for field, identity in (query,) if identity == prior_source
    }
    if len(fields) != 1:
        return None
    value = prior_arguments.get(next(iter(fields)))
    if not isinstance(value, str) or not value:
        return None
    arguments, _ = _validate_bound_read(registration, dict(gap.observed) | {destination: value}, include_defaults=False)
    return (name, registration, source, arguments, "") if arguments is not None else None


def _observed_entries(
    result: Mapping[str, Any], identity: str, limit: int, collection: str, *, require_read_pages: bool = False,
) -> list[str]:
    """Present each observed document with its own provenance."""
    from urllib.parse import urlsplit

    rows = result.get("results")
    if require_read_pages:
        from core.search.page_text import observed_page_passages

        rows = observed_page_passages(result.get("observed_documents"))
    if not isinstance(rows, list):
        return []
    rendered: list[str] = []
    seen: set[tuple[object, ...]] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        title = " ".join(str(row.get("title") or "").split())[:180]
        snippet = " ".join(str(row.get("snippet") or row.get("text") or "").split())
        if len(snippet) > 220:
            snippet = snippet[:220].rsplit(" ", 1)[0] + "…"
        if identity == "public_web":
            url = row.get("url")
            if row.get("provenance") == "local_corpus" or not isinstance(url, str) or len(url) > 2048:
                continue
            try:
                parsed = urlsplit(url)
                if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
                    continue
            except ValueError:
                continue
            source = parsed.hostname.removeprefix("www.")
            key = (parsed._replace(fragment="").geturl(),)
            title = f"[{title}]({url})" if title else ""
        else:
            if row.get("provenance") != identity or (collection and row.get("source") != collection):
                continue
            source = " ".join(str(row.get("source") or "").split())[:180]
            doc_id = row.get("doc_id")
            key = (identity, doc_id) if type(doc_id) is int else (identity, source, title)
        if title and source and key not in seen:
            seen.add(key)
            rendered.append("\n".join(part for part in (f"**{title}** · {source}", snippet) if part))
        if len(rendered) >= limit:
            break
    return rendered


async def run_bound_inquiry(said: str, *, bound: list[InquiryReading] | None = None) -> JSONResponse | None:
    """Run a source-bound read before other interpreting or response paths."""
    from core.cognition.inquiry_sources import points_back_to_an_inquiry
    from core.conversation.runtime_notice import the_runtimes_notice
    from core.language.search_request import read_search_request
    from core.runtime.turn_outcome import current_turn
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_memory_state, chat_no_reply, chat_preflight
    from interface.routes.chat_http_shapes import observed_capability_response
    from interface.routes.chat_operation_continuation import inquiry_snapshot, pending_inquiry_receipt
    from interface.routes.chat_pending_arguments import serve_pending_arguments

    if not _active_owner(said):
        return None
    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    if scope is None or custody is None or turn is None:
        return None
    async def notice(why: str, status: str) -> JSONResponse:
        return await chat_no_reply.no_reply_response(
            why=the_runtimes_notice(why=why), status=status, user_message=said,
            awaiting_input=status == "inquiry_arguments_open",
        )

    async def ask(name: str, registration: Any, source: str, pending: PendingArguments) -> JSONResponse:
        continuation = await asyncio.to_thread(pending_inquiry_receipt, registration, source, pending, scope.session_id)
        return await serve_pending_arguments(
            name, pending, said=said, status="inquiry_arguments_open", continuation=continuation,
        )

    if bound is None:
        bound = await asyncio.to_thread(_bound_inquiries, said)
    reference_exchange = ""
    reference_span = None
    topic_needed = len(bound) == 1 and isinstance(bound[0][4], ReferencedInquiry)
    if not bound and not await asyncio.to_thread(points_back_to_an_inquiry, said):
        instruction = await asyncio.to_thread(read_search_request, said, grammar_only=True)
        if instruction.decided_by == "instruction" and not instruction.local_place:
            return await notice(
                "Aura could not establish the source, topic, or settings of this search from the request.",
                "inquiry_arguments_open",
            )
        return None
    if topic_needed or not bound:
        recent = await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message=said, session_id=scope.session_id, limit=1, allow_cross_session=False,
        )
        if recent and recent[-1].get("exchange_id"):
            prior = recent[-1]
            earlier = await asyncio.to_thread(_restore_inquiry, prior, scope.session_id)
            if len(earlier) == 1 and earlier[0][3] is not None:
                resolved = await asyncio.to_thread(_resolve_inquiry_topic, bound[0], earlier[0]) if topic_needed else earlier[0]
                if resolved is not None:
                    if topic_needed:
                        reference_span = bound[0][4].topic_span
                    bound = [resolved]
                    reference_exchange = str(prior["exchange_id"])
        if not bound:
            question = "What would you like Aura to search for?"
            sources = tuple(_source_registrations("auraOptionalInquirySource"))
            if len(sources) == 1:
                name, registration, query_name, source = sources[0]
                return await ask(name, registration, source, PendingArguments(
                    "search", {}, frozenset({query_name}), question,
                ))
            return await notice(question, "inquiry_arguments_open")

    if len(bound) != 1:
        return await notice("Which source should Aura search?", "inquiry_arguments_open")
    name, registration, identity, arguments, gap = bound[0]
    if arguments is None:
        if isinstance(gap, PendingArguments):
            return await ask(name, registration, identity, gap)
        detail = gap if isinstance(gap, str) else gap.question
        return await notice(detail, "inquiry_arguments_open")
    snapshot = await asyncio.to_thread(inquiry_snapshot, registration, identity, arguments, scope.session_id)
    if discoverable_skills().get(name) is not registration:
        return await notice("The source registration changed. Send your request again to retry.", "inquiry_registration_changed")
    if not custody.claim_capability_dispatch(name, f"{turn.turn_id}:bound-inquiry"):
        return await notice("This turn already has an inquiry attempt.", "inquiry_attempt_exists")

    output = await execute_bound_inquiry(
        said, name, identity, arguments, reference_exchange=reference_exchange, reference_span=reference_span,
    )
    if output.status not in {"bound_inquiry_observed", "bound_inquiry_partial"}:
        return await notice(output.text, output.status)
    record_response_path(output.status, model_generation=False)
    await chat_preflight._log_exchange(
        said, output.text, session_id=scope.session_id, record_experience=False,
        exchange_metadata={"inquiry_binding": {"capability": name, "binding": snapshot}} if snapshot else None,
    )
    return observed_capability_response(said, output.text, status=output.status, complete=output.complete)


async def execute_bound_inquiry(
    said: str, name: str, identity: str, arguments: dict[str, Any], *,
    reference_exchange: str = "", reference_span: tuple[int, int] | None = None, body_limit: int = 12_000,
) -> OperationOutput:
    """Run one admitted inquiry without settling its enclosing turn."""
    from core.cognition.a_decision_asked_of_her_mind import _publish as offer_activity
    from core.consciousness.broadcast_consumers import INQUIRY_OBSERVATION_SOURCE, InquiryObservation
    from core.runtime.turn_outcome import VerificationGrade, current_turn
    from interface.routes.chat_capability_inventory import _execute_governed_live_skill

    turn = current_turn()
    if turn is None:
        raise ValueError("the inquiry requires turn custody")
    utterance_digest = sha256(said.encode()).hexdigest()
    binding_digest = sha256(json.dumps(
        (utterance_digest, name, identity, arguments), sort_keys=True, allow_nan=False,
    ).encode()).hexdigest()
    turn.record_receipt("inquiry_arguments_bound", {
        "utterance_digest": utterance_digest, "binding_digest": binding_digest, "source": identity,
        "capability": name, "arguments": sorted(arguments),
        **({"query_from_exchange": reference_exchange} if reference_exchange else {}),
        **({"query_reference_span": reference_span} if reference_span else {}),
    }, once=True)
    route = "chat.required_search_evidence" if identity == "public_web" else "chat.bound_inquiry"
    requested = arguments.get("limit", arguments.get("num_results"))
    require_pages = identity == "public_web" and requested is not None
    result = await _execute_governed_live_skill(name, arguments, objective=said, extra_context={
        "route": route, "authorised_effect_scope": "read_only",
        "evidence_only": True, "supporting_evidence_read": True, "required_inquiry_source": identity,
        "a_person_is_waiting": True, "read_result_pages": require_pages,
    })
    if tool_requires_reconciliation(result):
        return OperationOutput("The requested source could not confirm its result.", status="delivery_ambiguous")
    if result.get("ok", result.get("success")) is not True:
        return OperationOutput(str(result.get("error") or result.get("message") or "The source could not be read."),
                               status=str(result.get("status") or "inquiry_unverified"))
    if identity == "public_web" and result.get("offline_fallback") is True:
        return OperationOutput("The web search did not return results from the requested source.",
                               status="inquiry_source_unverified")

    entries = _observed_entries(result, identity, requested or 5, arguments.get("collection", ""),
                                require_read_pages=require_pages)
    displayed = []
    for entry in entries:
        body_limit -= len(entry) + 2
        if body_limit < 0:
            break
        displayed.append(entry)
    truncated = len(displayed) < len(entries)
    observation = InquiryObservation(requested, len(entries))
    heading = "From the web" if identity == "public_web" else "From Aura’s local library"
    complete = observation.complete and not truncated
    if requested is not None and not observation.complete:
        heading = f"{heading} · {len(entries)} of {requested} requested entries found"
    text = "\n\n".join([heading, *displayed]) if entries or requested is not None else (
        "The requested source returned no usable entries."
    )
    if truncated:
        text += "\n\nSome observed entries exceed the display budget."
    status = "bound_inquiry_observed" if complete else "bound_inquiry_partial"
    turn.record_receipt("inquiry_result_observed", {
        "capability": name, "source": identity, "binding_digest": binding_digest,
        "requested_count": requested, "observed_count": len(entries), "displayed_count": len(displayed),
    }, once=True)
    retrieval = f"inquiry:{binding_digest}:source"
    delivery = f"inquiry:{binding_digest}:coverage"
    turn.declare_effect(retrieval, "Observe the requested source")
    turn.declare_effect(delivery, "Deliver the requested entries")
    turn.observe_effect(
        retrieval, f"Recorded {len(entries)} attributable entries from {identity}",
        verification=VerificationGrade.OBSERVED if entries else VerificationGrade.ASSERTED,
    )
    turn.observe_effect(
        delivery, f"Prepared {len(displayed)} entries for delivery",
        verification=VerificationGrade.OBSERVED if complete else VerificationGrade.ASSERTED,
    )
    if observation.observed_count:
        offer_activity(INQUIRY_OBSERVATION_SOURCE, observation.workspace_payload(),
                       "Observed entries from the requested source")
    return OperationOutput(text, complete, status=status)
