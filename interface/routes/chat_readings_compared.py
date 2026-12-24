"""Whether one reading of a request agrees with another, finishes it, or leaves less of it open.

The binder reads a request in more than one way (chat_registered_binding.py). What is here puts those readings in one form and
sets them side by side. It reads no words and carries nothing out."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from core.cognition.what_each_input_is import InquiryScopeGap
from core.runtime.pending_arguments import PendingArguments
from core.skills.file_operation import FileOperationSkill
from core.skills.http_request import HttpRequestSkill
from interface.routes.chat_bound_operation import _OperationReading
from interface.routes.chat_file_binding import FileReading
from interface.routes.chat_floor_analysis import SourceComputationRequest
from interface.routes.chat_inquiry_clarification import BindingClarification, InquiryReading
from interface.routes.chat_request_reading import Asked

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from typing import Any

    from core.agency.task_result_bindings import ResultPort
    from core.cognition.operation_requests import ResultConsumer


@dataclass(frozen=True, slots=True)
class ResultComputation:
    reading: _OperationReading
    adapter: Callable[..., Awaitable[dict[str, Any]]]
    inputs: tuple[tuple[str, int, str], ...]
    intermediate: bool = False


Readings = tuple[list[_OperationReading], FileReading | None, list[InquiryReading], list[BindingClarification]]
GroupMember = tuple[str, _OperationReading | SourceComputationRequest | ResultComputation]
Group = tuple[bool, tuple[GroupMember, ...]] | SourceComputationRequest | str

NOTHING_NAMED: Readings = ([], None, [], [])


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
    if isinstance(operation, SourceComputationRequest):
        return operation.source
    return operation.reading if isinstance(operation, ResultComputation) else operation


def computation_from_prior_results(
    consumer: ResultConsumer, member_indices: list[int], members: list[GroupMember], prerequisites: tuple[int, ...],
    *, max_steps: int,
) -> tuple[ResultComputation, ...] | str | None:
    """Resolve explicit references through the registered input and output types."""
    from core.agency.result_planning import CalculationContract, plan_result_pair
    from core.agency.task_procedure_transforms import (
        OBSERVED_PROCEDURE_TRANSFORMS,
        OBSERVED_TEXT_TRANSFORMS,
        observed_procedure_result_ports,
    )
    from core.agency.task_result_bindings import ObservedFileText, ResultPort, observed_file_text
    from core.skills.http_request import ObservedHttpText, observed_http_text

    if consumer.result_number is None:
        return None
    indices = (consumer.result_number,) if consumer.peer_result_number is None else (
        consumer.result_number, consumer.peer_result_number,
    )
    compares_bodies = consumer.predicate == "compare" and consumer.projection == consumer.peer_projection == "text"
    declarations = OBSERVED_TEXT_TRANSFORMS if compares_bodies else OBSERVED_PROCEDURE_TRANSFORMS
    transforms = [(transform, adapter, input_types) for transform, adapter, input_types in declarations
                  if transform.predicate == consumer.predicate and len(transform.input_fields) == len(indices)]
    if not transforms:
        return None
    if min(indices) < 1 or max(indices) > len(member_indices):
        return "The calculation refers to a result that does not exist yet."
    sources = tuple(member_indices[number - 1] for number in indices)
    if len(set(sources)) != len(sources):
        return "Choose two distinct earlier results for this calculation."
    ports: list[dict[str, ResultPort]] = []
    for index in sources:
        source = members[index][1]
        if isinstance(source, ResultComputation):
            ports.append(observed_procedure_result_ports(source.adapter))
        else:
            if not isinstance(source, _OperationReading) or source.pending is not None or source.arguments is None:
                return "One of the requested operations supplies no usable observation."
            identity = (source.name, source.operation, source.effect_scope)
            if identity == (FileOperationSkill.name, "read", "read_only"):
                ports.append({"file_text": ResultPort(ObservedFileText, observed_file_text)})
            elif (compares_bodies and identity == (HttpRequestSkill.name, "get", "read_only")
                  and source.observation is None and not source.inquiry_source
                  and isinstance(url := source.arguments.get("url"), str)):
                ports.append({"http_text": ResultPort(ObservedHttpText, partial(observed_http_text, requested_url=url))})
            else:
                return "One of the requested operations supplies no usable observation."
    if len(sources) == 2:
        catalogue = {
            adapter.__name__: CalculationContract(op, types, observed_procedure_result_ports(adapter))
            for op, adapter, types in declarations
        }
        adapters = {adapter.__name__: adapter for _, adapter, _ in declarations}
        route = plan_result_pair(consumer.predicate, consumer.projection, ports[0], ports[1], catalogue, max_steps=max_steps,
                                 peer_projection=consumer.peer_projection)
        if not route:
            return "No unique checked calculation accepts the selected results."
        sequence = []
        current = list(sources)
        for calculation in route:
            transform = catalogue[calculation.tool].operation
            adapter = adapters[calculation.tool]
            inputs = [(transform.input_field, current[calculation.source_index], calculation.source_port)]
            if transform.peer_field:
                inputs.append((transform.peer_field, current[1], calculation.peer_port))
            required = set(prerequisites).union(index for _, index, _ in inputs)
            reading = _OperationReading(calculation.tool, adapter, transform.predicate, "pure_compute", {}, "",
                                        prerequisites=tuple(sorted(required)))
            current[calculation.source_index] = len(members) + len(sequence)
            sequence.append(ResultComputation(reading, adapter, tuple(inputs), intermediate=transform.peer_field is None))
        return tuple(sequence)

    matching = []
    for transform, adapter, input_types in transforms:
        outputs = [tuple(name for name, port in available.items() if port.annotation == input_types[field])
                   for field, available in zip(transform.input_fields, ports, strict=True)]
        if all(len(names) == 1 for names in outputs):
            matching.append((transform, adapter, tuple(names[0] for names in outputs)))
    if len(matching) != 1:
        return "No unique checked calculation accepts the selected results."
    (transform, adapter, outputs), = matching
    reading = _OperationReading(adapter.__name__, adapter, transform.predicate, "pure_compute", {}, "",
                                prerequisites=tuple(sorted(set(prerequisites + sources))))
    return (ResultComputation(reading, adapter, tuple(zip(transform.input_fields, sources, outputs, strict=True))),)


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
    matching = [adapter for transform, adapter, _ in OBSERVED_PROCEDURE_TRANSFORMS
                if is_file_read and transform.predicate == consumer and transform.peer_field is None]
    if len(matching) == 1:
        return SourceComputationRequest(clause, source, matching[0])
    return None


def changes_nothing(reading: _OperationReading) -> bool:
    return reading.effect_scope in {"pure_compute", "read_only"}


def acts_in_turn(members: tuple[GroupMember, ...]) -> tuple[GroupMember, ...]:
    """The members with each act waiting on all that was asked before it. A copy that failed is no reason to delete the original."""
    return tuple(
        (clause, replace(operation, prerequisites=tuple(range(index))))
        if isinstance(operation, _OperationReading) and not changes_nothing(operation) else (clause, operation)
        for index, (clause, operation) in enumerate(members)
    )


def each_by_itself(named: Readings) -> list[_OperationReading]:
    operations, file, inquiries, _ = named
    ones = (single_argument_reading(one) for one in (
        *(([one], None, [], []) for one in operations), ([], file, [], []), *(([], None, [one], []) for one in inquiries)))
    return [one for one in ones if one is not None]


def read_part_by_part(said: str, asked: tuple[Asked, ...], named: Readings) -> tuple[list[GroupMember], list[tuple[int, int]],
                                                                                     list[tuple[int, int]]] | None:
    """Each part of ``said`` that asks something of a tool, where it is, and where the parts are that ask nothing of one. None
    where what an exact reading settled has no one part it was read from."""
    settled = [one for one in each_by_itself(named) if one.arguments is not None]
    members: list[GroupMember] = []
    places, left = [], []
    for part in asked:
        reading = None if part.readings is None else single_argument_reading((*part.readings, []))
        if reading is None:
            left.append(part.at)
            continue
        members.append((said[slice(*part.at)], reading))
        places.append(part.at)
    for one in settled:
        # What the exact reader settled stands as it settled it, in the part it was read from. Where the same thing is asked for
        # twice, that is the part that was read the same way.
        alike = [index for index, (_, read) in enumerate(members)
                 if isinstance(read, _OperationReading) and (read.name, read.operation) == (one.name, one.operation)]
        alike = alike if len(alike) == 1 else [index for index in alike if group_source(members[index]).arguments == one.arguments]
        if not alike:
            return None
        members[alike[0]] = (members[alike[0]][0], one)
    return members, places, left


def is_fuller(said: str, asked: tuple[Asked, ...], group: Group) -> bool:
    """Whether what the reader of ordinary requests made of ``said`` leaves less open than ``group``, and gives a place to every
    word of the request that ``group`` had one for. In "mail Ada and tell her "it's done"" the exact reader took the telling for an
    act of its own, and asked what the mail was to say."""
    if not isinstance(group, tuple) or group[0]:
        return False
    before = [group_source(member) for member in group[1]]
    after = [None if part.readings is None else single_argument_reading((*part.readings, [])) for part in asked]
    if not after or any(one is None for one in after):
        return False

    def still_open(readings: Iterable[_OperationReading]) -> int:
        return sum(len(one.pending.missing) for one in readings if one.pending is not None)

    def held(readings: Iterable[_OperationReading]) -> set[str]:
        given = (one.arguments if one.arguments is not None else one.pending.observed if one.pending is not None else {} for one in readings)
        return {value for values in given for value in values.values() if isinstance(value, str) and value in said}

    return still_open(after) < still_open(before) and held(before) <= held(after)


def in_any_words(asked: tuple[Asked, ...], named: Readings) -> tuple[list[_OperationReading], FileReading | None, list[InquiryReading]] | None:
    """The one thing ``asked`` for: whatever it is where nothing was ``named``, and where what was named is open, only a reading
    that is about the same thing and leaves nothing open."""
    _, _, inquiries, clarifications = named
    ones = each_by_itself(named)
    read = asked[0].readings if len(asked) == 1 else None
    if any(one.arguments is not None for one in ones):
        return None
    if read is None or not any(named):
        return read
    whole = single_argument_reading((*read, []))
    if whole is None or whole.arguments is None:
        return None
    unsettled = {one.capability for one in clarifications} | {one[0] for one in inquiries if isinstance(one[4], InquiryScopeGap)}
    return read if whole.name in unsettled or any(completes_arguments(one, whole) for one in ones) else None
