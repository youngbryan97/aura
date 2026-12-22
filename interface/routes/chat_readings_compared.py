"""Whether one reading of a request agrees with another, finishes it, or leaves less of it open.

The binder reads a request in more than one way (chat_registered_binding.py). What is here puts those readings in one form and
sets them side by side. It reads no words and carries nothing out."""
from __future__ import annotations

from core.runtime.pending_arguments import PendingArguments
from core.skills.file_operation import FileOperationSkill
from core.skills.http_request import HttpRequestSkill
from interface.routes.chat_bound_operation import _OperationReading
from interface.routes.chat_file_binding import FileReading
from interface.routes.chat_floor_analysis import SourceComputationRequest
from interface.routes.chat_inquiry_clarification import BindingClarification, InquiryReading

Readings = tuple[list[_OperationReading], FileReading | None, list[InquiryReading], list[BindingClarification]]
GroupMember = tuple[str, _OperationReading | SourceComputationRequest]
Group = tuple[bool, tuple[GroupMember, ...]] | SourceComputationRequest | str



def single_argument_reading(readings: Readings) -> _OperationReading | None:
    """Put one unambiguous reading in the common form used by operation groups."""
    from core.skills.action_scope import declared_action_scopes, resolve_skill_target

    operations, file, inquiries, clarifications = readings
    if len(operations) + int(file is not None) + len(inquiries) != 1 or clarifications:
        return None
    if operations:
        return operations[0]
    if file is not None:
        action = file.arguments.get("action", "") if file.arguments is not None else (
            file.pending.operation if file.pending is not None else ""
        )
        scope = declared_action_scopes(resolve_skill_target(file.registration)).get(action)
        return _OperationReading(FileOperationSkill.name, file.registration, action, scope, file.arguments, file.gap, file.pending)
    name, registration, source, arguments, gap = inquiries[0]
    pending = gap if isinstance(gap, PendingArguments) else None
    operation = getattr(resolve_skill_target(registration), "inquiry_object_operation", "")
    return _OperationReading(name, registration, operation,
                             "read_only", arguments, "", pending, inquiry_source=source)


def completes_arguments(original: _OperationReading, candidate: _OperationReading | None) -> bool:
    from core.cognition.procedure import _same_constant

    pending = original.pending
    if pending is None or candidate is None or candidate.arguments is None:
        return False
    if (original.registration is not candidate.registration
            or (original.name, original.inquiry_source) != (candidate.name, candidate.inquiry_source)):
        return False
    # A tool that does one thing has no name for it but its own, whatever verb the request was read by.
    if candidate.operation not in (pending.operation, candidate.name):
        return False
    arguments = candidate.arguments
    return pending.missing <= arguments.keys() and all(
        name in arguments and _same_constant(arguments[name], value)
        for name, value in pending.observed.items()
    )


def group_source(member: GroupMember) -> _OperationReading:
    operation = member[1]
    return operation.source if isinstance(operation, SourceComputationRequest) else operation


def source_computation(clause: str, source: _OperationReading, consumer: str) -> SourceComputationRequest | None:
    """The calculation ``consumer`` asks for, on what ``source`` reads; None where that reading supplies nothing to calculate on."""
    from core.agency.task_procedure_transforms import OBSERVED_PROCEDURE_TRANSFORMS

    identity = source.name, source.operation, source.effect_scope
    is_file_read = identity == (FileOperationSkill.name, "read", "read_only")
    is_http_read = identity == (HttpRequestSkill.name, "get", "read_only") and source.observation is None
    if not (is_file_read or is_http_read):
        return None
    if consumer == "solve":
        return SourceComputationRequest(clause, source)
    matching = [adapter for transform, adapter in OBSERVED_PROCEDURE_TRANSFORMS
                if is_file_read and transform.predicate == consumer]
    if len(matching) == 1:
        return SourceComputationRequest(clause, source, matching[0])
    return None
