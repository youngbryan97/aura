"""Connect requested pure computations through explicit, typed result references."""

from __future__ import annotations

import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from typing import Any

from core.agency.calculation_values import (
    CalculationOutput,
    calculation_input,
    calculation_output_names,
    calculation_port,
    calculation_type,
    checked_value,
)
from core.cognition.described_operation import _NEXT, _intent, _role_phrase, registered_description_contract
from core.cognition.invoking_herself import _the_class, _validated_skill_arguments, result_form_of
from core.cognition.operation_requests import (
    OperationClauses,
    OperationReading,
    read_operations,
    registered_operation_contract,
)
from core.cognition.procedure import _same_constant
from core.language.action_authority import action_source
from core.learning.paired_roles import unique_correspondence
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.tool_result_contracts import tool_execution_outcome
from core.voice.duplex.spoken_form import two_digit_ordinal

_REFERENCE = re.compile(
    r"\s+(?:using|with|and)\s+(?:the\s+(?P<prior>[\w-]+)\s+result|result\s+(?P<number>[1-9]\d?))"
    r"\b(?P<address>\s+as\s+)?", re.I,
)
_META = {"ok", "success", "status", "effect_verified", "verification", "message"}


@dataclass(frozen=True, slots=True, kw_only=True)
class LinkedReading(OperationReading):
    """The raw result of a step is never reparsed as a request."""

    inputs: tuple[tuple[str, int, str], ...]
    output: CalculationOutput
    identity: str
    resolved_identity: str = ""
    requested_ordinal: int | None = None


def _identity(name: str, registration: Any, arguments: dict[str, Any], words: str) -> str:
    description = registered_description_contract(registration, name)
    if description is None:
        raise ValueError("The documented role mapping is unavailable.")
    contract = registered_operation_contract(name, registration, arguments, words)
    if contract.effect_scope != "pure_compute":
        raise ValueError("Only pure computations may be linked.")
    # Discovery retains a module and class before the first governed call.
    # Require the actual implementation and the validated catalog to agree
    # both before and after the engine instantiates it.
    declared = (getattr(registration, "skill_class", None) or getattr(registration, "instance", None)
                or _the_class(registration))
    result = result_form_of(registration)
    published = getattr(registration, "output_model", None)
    if (getattr(declared, "name", None) != name or getattr(declared, "effect_scope", None) != contract.effect_scope
            or result is None or getattr(declared, "result_model", None) is not result
            or (getattr(registration, "schema_override", None) is not None
                and registration.schema_override != description[0].model_json_schema())
            or (published is not None and (not callable(getattr(published, "model_json_schema", None))
                                           or published.model_json_schema() != result.model_json_schema()))):
        raise ValueError("The implementation and published contract disagree.")
    return canonical_request_hash([contract.digest, getattr(registration, "description", ""),
                                   getattr(declared, "description", "")])


def _split(part: str, index: int, terminal: int) -> tuple[str, tuple[tuple[str | None, int], ...]] | None:
    """Take out only complete references, leaving all literal clauses for the ordinary reader."""
    scope = action_source(part)
    if not scope.allows(0, len(part)):
        raise ValueError("This clause does not direct a computation.")
    matches = [match for match in _REFERENCE.finditer(part)
               if all(match.end() <= a or b <= match.start() for a, b in scope.quoted)]
    if not matches:
        return None
    if len(matches) > 12:
        raise ValueError("A computation cannot have more links than documented inputs.")
    links = []
    named_roles = set()
    kept = []
    cursor = 0
    for i, match in enumerate(matches):
        prior = (match["prior"] or "").casefold()
        ordinal = (int(match["number"]) if match["number"] else
                   index if prior == "previous" else two_digit_ordinal(prior))
        limit = matches[i + 1].start() if i + 1 < len(matches) else len(part)
        separator = _NEXT.search(part, match.end(), limit)
        end = separator.start() if separator else limit
        label = part[match.end():end].strip()
        if end == len(part):
            label = label.removesuffix(".")
        if not ordinal or not 1 <= ordinal <= terminal or ordinal == index + 1:
            raise ValueError("A link must point to another supplied result.")
        role = None
        if match["address"]:
            role = _role_phrase(label)
            if not role or role in named_roles or not re.fullmatch(r"[\w ’'-]+", label):
                raise ValueError("An addressed link must name a distinct input role.")
            named_roles.add(role)
        elif label.strip():
            raise ValueError("The unaddressed result reference contains extra words.")
        links.append((role, ordinal - 1))
        kept.append(part[cursor:match.start()])
        cursor = end
    kept.append(part[cursor:])
    return "".join(kept).strip(), tuple(links)


def references_result(text: str) -> bool:
    """Preserve an explicit reference when a simpler reading could otherwise drop it."""
    if not _REFERENCE.search(text):
        return False
    scope = action_source(text)
    return scope.allows(0, len(text)) and any(
        all(m.end() <= a or b <= m.start() for a, b in scope.quoted) for m in _REFERENCE.finditer(text)
    )


def _documented_request(
    text: str, catalog: Mapping[str, Any], links: tuple[tuple[str | None, int], ...],
) -> tuple[str, dict[str, Any], dict[str, str]]:
    readings = read_operations(text, catalog)
    if readings:
        if len(readings) != 1:
            raise ValueError("More than one tool matches this request.")
        reading, = readings
        name = reading.name
        contract = registered_description_contract(reading.registration, name)
        if (contract is None or reading.effect_scope != "pure_compute" or reading.operation != name
                or reading.observation is not None or reading.inquiry_source):
            raise ValueError("Only documented computations can supply values.")
        args = dict(reading.pending.observed) if reading.pending else reading.arguments
        if args is None:
            raise ValueError("The template did not bind the supplied arguments.")
        return name, args, contract[2]
    # A clause whose every operand is a reference has no literal for
    # read_operations to bind. Require the entire remaining directive.
    target = _intent(text) if links else None
    if target is None:
        raise ValueError("The computation is incomplete.")
    named = {role for role, _ in links if role is not None}
    candidates = [(name, contract[2]) for name, reg in catalog.items()
                  if (contract := registered_description_contract(reg, name))
                  and _intent(contract[1].partition(".")[0]) == target
                  and len(contract[2]) == len(links) and named <= contract[2].keys()]
    if len(candidates) != 1:
        raise ValueError("A computation must select exactly one registered contract.")
    name, roles = candidates[0]
    return name, {}, roles


def _bind_links(
    registration: Any, roles: dict[str, str], args: dict[str, Any],
    links: tuple[tuple[str | None, int], ...], ports: list[dict[str, Any]],
) -> tuple[tuple[str, int, str], ...]:
    missing = set(roles.values()) - args.keys()
    if args.keys() - set(roles.values()) or len(missing) != len(links):
        raise ValueError("The supplied literals and result links must fill all declared roles.")
    if not links:
        return ()
    types = {field: calculation_input(registration, field) for field in missing}
    compatible = {}
    for index, (role, source) in enumerate(links):
        compatible[str(index)] = {
            field: tuple(name for name, annotation in ports[source].items() if kind == annotation)
            for field, kind in types.items() if role is None or roles.get(role) == field
        }
    eligible = {index: {field for field, outputs in choices.items() if outputs}
                for index, choices in compatible.items()}
    assignment = unique_correspondence(missing, eligible)
    if assignment is None:
        raise ValueError("The result references do not identify a unique set of receiving fields.")
    bindings = []
    for i, (_, source) in enumerate(links):
        field = assignment[str(i)]
        outputs = compatible[str(i)][field]
        if len(outputs) != 1:
            raise ValueError("More than one output can supply the referenced result.")
        bindings.append((field, source, outputs[0]))
    return tuple(bindings)


def _declared_output(registration: Any) -> CalculationOutput | None:
    form = result_form_of(registration)
    if form is None or not (outputs := sorted(form.model_fields.keys() - _META)) or len(outputs) > 8:
        return None
    for output in outputs:
        field = form.model_fields[output]
        if not field.is_required() or field.alias or field.validation_alias:
            return None
        try:
            calculation_type(field.annotation)
        except ValueError:
            return None
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


def checked_calculation(reading: OperationReading, words: str) -> LinkedReading | None:
    """Use the same value contract when a documented calculation stands alone."""
    if isinstance(reading, LinkedReading):
        return reading
    if (reading.effect_scope != "pure_compute" or reading.name != reading.operation
            or reading.observation is not None or reading.inquiry_source or reading.arguments is None
            or registered_description_contract(reading.registration, reading.name) is None
            or not (output := _declared_output(reading.registration))):
        return None
    identity = _identity(reading.name, reading.registration, reading.arguments, words)
    return LinkedReading(
        reading.name, reading.registration, reading.operation, reading.effect_scope, reading.arguments, reading.gap,
        prerequisites=reading.prerequisites, inputs=(), output=output, identity=identity, resolved_identity=identity,
    )


@dataclass(frozen=True, slots=True)
class _CalculationDeclaration:
    name: str
    arguments: dict[str, Any]
    roles: dict[str, str]
    links: tuple[tuple[str | None, int], ...]
    output: CalculationOutput


def _compile_linked_computations(
    clauses: OperationClauses, catalog: Mapping[str, Any], *, initial_type: Any = None, reorder: bool = False,
) -> tuple[tuple[str, LinkedReading], ...] | None:
    if clauses.denied or not 2 <= len(clauses.parts) <= 12 or not any(_REFERENCE.search(p) for p in clauses.parts):
        return None
    steps: list[tuple[str, LinkedReading]] = []
    ports: list[dict[str, Any]] = []
    declarations: dict[int, _CalculationDeclaration] = {}
    dependencies: dict[int, tuple[int, ...]] = {}
    size = len(clauses.parts)
    reorder = reorder and initial_type is None and not clauses.normalized
    try:
        if initial_type is not None:
            if clauses.dependencies(0):
                return None
            ports.append({"value": calculation_type(initial_type)})
            dependencies[0] = ()
        for i in range(len(ports), size):
            part = clauses.parts[i]
            request, links = _split(part, i, size if reorder else i) or (part, ())
            if initial_type is not None and not links:
                return None
            name, args, roles = _documented_request(request, catalog, links)
            registration = catalog[name]
            if not (output := _declared_output(registration)):
                return None
            ports.append({
                field: calculation_port(registration, field).annotation for field in calculation_output_names(output)
            })
            dependencies[i] = tuple(sorted(set(clauses.dependencies(i)) | {source for _, source in links}))
            if any(not 0 <= prior < size or prior == i for prior in dependencies[i]):
                return None
            declarations[i] = _CalculationDeclaration(name, args, roles, links, output)

        order = tuple(range(size))
        if any(prior > index for index, parents in dependencies.items() for prior in parents):
            if not reorder:
                return None
            order = tuple(TopologicalSorter(dependencies).static_order())
        positions = {source: index for index, source in enumerate(order)}
        for i in order:
            if i not in declarations:
                continue
            declaration = declarations[i]
            part = clauses.parts[i]
            name, args, output = declaration.name, declaration.arguments, declaration.output
            registration = catalog[name]
            bound = _bind_links(registration, declaration.roles, args, declaration.links, ports)
            inputs = tuple((key, positions[source], port) for key, source, port in bound)
            parents = tuple(sorted(positions[prior] for prior in dependencies[i]))
            step = LinkedReading(
                name, registration, name, "pure_compute", args, "", inputs=inputs, output=output,
                prerequisites=parents,
                identity=canonical_request_hash([_identity(name, registration, args, part), inputs, output, parents, i + 1]),
                requested_ordinal=i + 1,
            )
            steps.append((part, step))
    except (TypeError, ValueError):
        return None
    return tuple(steps) if any(step.inputs for _, step in steps) else None


def linked_computations(
    clauses: OperationClauses, catalog: Mapping[str, Any], *, initial_type: Any = None,
) -> tuple[LinkedReading, ...] | None:
    """Check consumers against the existing sequence and any replayed first value."""
    plan = _compile_linked_computations(clauses, catalog, initial_type=initial_type)
    return tuple(step for _, step in plan) if plan is not None else None


def linked_computation_plan(
    clauses: OperationClauses, catalog: Mapping[str, Any],
) -> tuple[tuple[str, LinkedReading], ...] | None:
    """Schedule the complete pure dataflow, keeping references to the stated clauses."""
    return _compile_linked_computations(clauses, catalog, reorder=True)


def resolve_computation(
    step: LinkedReading, part: str, prior: list[dict[str, Any] | None],
) -> LinkedReading:
    """Validate the observed values after substitution and before ordinary authorization."""
    if step.arguments is None or step.resolved_identity or step.identity != canonical_request_hash([
        _identity(step.name, step.registration, step.arguments, part), step.inputs, step.output, step.prerequisites,
        step.requested_ordinal,
    ]):
        raise ValueError("The admitted computation changed.")
    given = dict(step.arguments)
    for key, ordinal, output in step.inputs:
        if not 0 <= ordinal < len(prior):
            raise ValueError("A required operation was not observed.")
        values = prior[ordinal]
        if values is None or output not in values:
            raise ValueError("A required calculation result was unavailable.")
        given[key] = checked_value(calculation_input(step.registration, key), values[output])
    checked, _ = _validated_skill_arguments(step.registration, given=deepcopy(given), inquiry="")
    if checked is None or not _same_constant(checked, given):
        raise ValueError("The next computation cannot accept those exact values.")
    return replace(step, arguments=checked, resolved_identity=_identity(step.name, step.registration, checked, part))


def check_invocation(step: LinkedReading, part: str) -> None:
    from core.cognition.invoking_herself import discoverable_skills

    if (step.arguments is None or not step.resolved_identity or discoverable_skills().get(step.name) is not step.registration
            or step.resolved_identity != _identity(step.name, step.registration, step.arguments, part)):
        raise ValueError("The proposed invocation no longer matches its registration.")


def verified_calculation(
    registration: Any, output: CalculationOutput, result: Mapping[str, Any],
) -> dict[str, Any]:
    """Check the result against the producer's actual field and model constraints."""
    if (not isinstance(result, Mapping) or result.get("ok") is not True or result.get("effect_verified") is not True
            or result.get("truncated") or result.get("simulated") or result.get("success", True) is not True
            or tool_execution_outcome(result) != "ok"):
        raise ValueError("The calculation was not verified.")
    model = result_form_of(registration)
    if model is None or output != _declared_output(registration):
        raise ValueError("The output declaration changed.")
    values = {field: calculation_port(registration, field).capture(result, max_bytes=1024)
              for field in calculation_output_names(output)}
    checked = model.model_validate(deepcopy({k: result[k] for k in model.model_fields if k in result}), strict=True)
    if any(not _same_constant(getattr(checked, field), value) for field, value in values.items()):
        raise ValueError("The returned value failed the declared constraints.")
    return values


def capture_computation(step: LinkedReading, result: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """Take a typed observation directly from the governed execution."""
    values = verified_calculation(step.registration, step.output, result)
    ports = {field: calculation_port(step.registration, field).identity() for field in values}
    prefix = [step.identity, step.arguments, step.inputs]
    if isinstance(step.output, str):
        evidence = canonical_request_hash([*prefix, ports[step.output], values[step.output]])
    else:
        evidence = canonical_request_hash([*prefix, ports, values])
    return values, evidence
