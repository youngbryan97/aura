"""Find the registered owner of the source specified in an inquiry."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from core.cognition.inquiry_sources import share_inquiry_sources
from core.cognition.invoking_herself import (
    form_of,
    observe_read_arguments,
    registered_argument_schema,
    share_registered_argument_schemas,
)
from core.cognition.what_each_input_is import InquiryScopeGap
from core.conversation.our_shared_past import SharedPastScope
from core.runtime.argument_types import InquiryResultCount
from core.runtime.pending_arguments import PendingArguments
from core.skills.action_scope import resolve_skill_target
from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN


InquiryReading = tuple[str, Any, str, dict[str, Any] | None, str | InquiryScopeGap | PendingArguments]


def inquiry_requested_count(registration: Any, arguments: Mapping[str, Any]) -> int | None:
    form = form_of(registration)
    if form is None:
        return None
    counts = [arguments[name] for name, field in form.model_fields.items() if name in arguments
              and any(isinstance(declaration, InquiryResultCount) for declaration in field.metadata)]
    return counts[0] if len(counts) == 1 and type(counts[0]) is int and counts[0] > 0 else None


def inquiry_query_field(registration: Any, annotation: str) -> tuple[str, str] | None:
    schema = registered_argument_schema(registration)
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    if not isinstance(properties, Mapping):
        return None
    fields = [
        (field, contract[annotation]) for field, contract in properties.items()
        if isinstance(contract, Mapping) and isinstance(contract.get(annotation), str) and contract[annotation]
    ]
    return fields[0] if len(fields) == 1 else None


def inquiry_publication_days(registration: Any, identity: str, arguments: Mapping[str, Any]) -> int:
    from core.language.stated_window import DEFAULT_RECENT_WINDOW_DAYS, public_edition, requests_recent_subject

    if identity != "public_web":
        return 0
    for annotation in ("auraInquirySource", "auraOptionalInquirySource"):
        query = inquiry_query_field(registration, annotation)
        if query is None or query[1] != identity:
            continue
        topic = arguments.get(query[0], "")
        if edition := public_edition(topic, question=False):
            return edition[1]
        if requests_recent_subject(topic):
            return DEFAULT_RECENT_WINDOW_DAYS
    return 0


def inquiry_registrations(
    catalog: Mapping[str, Any], annotation: str,
) -> Iterator[tuple[str, Any, str, str]]:
    for name, registration in catalog.items():
        if name not in NOT_OFFERED_TO_A_TURN and (query := inquiry_query_field(registration, annotation)):
            owner = getattr(resolve_skill_target(registration), "inquiry_registration", name)
            if owner == name:
                yield name, registration, *query


def read_registered_inquiries(
    said: str, catalog: Mapping[str, Any], *, include_default_source: bool = True,
    scope: SharedPastScope | None = None,
) -> list[InquiryReading]:
    """Compare current source contracts and preserve competing readings."""
    with share_registered_argument_schemas(), share_inquiry_sources():
        registrations = tuple(
            entry for annotation in ("auraInquirySource", "auraOptionalInquirySource")
            for entry in inquiry_registrations(catalog, annotation)
        )
        for allow_default in (False, True) if include_default_source else (False,):
            interpretations = []
            for name, registration, _, identity in registrations:
                arguments, gap = observe_read_arguments(
                    registration, said, include_inquiry_defaults=False, allow_default_source=allow_default,
                    inquiry_scope=scope,
                )
                if arguments is not None or gap:
                    interpretations.append((name, registration, identity, arguments, gap))
            if interpretations:
                return interpretations
    return []
