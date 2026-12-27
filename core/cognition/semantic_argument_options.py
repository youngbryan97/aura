"""Bind a proposed operation and its arguments against declared requirements.

The caller supplies grounded candidates and linguistic evidence. The shared
solver binds each admissible operation under its own argument contract. The
comparison retains the best alternative across operations and within the
same operation. This offline seam grants no dispatch authority.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from core.cognition.floor_classes import (
    FloorClass,
    FloorPartition,
    IntegerChoices,
    OpenFloorProgram,
    bound_integer_floor_program,
    classify_floor_program,
    commutative_floor_key,
    integer_choices,
    prove_floor_constant,
)
from core.cognition.floor_polynomial import NamedFloorPolynomial, primitive_floor_form
from core.cognition.integer_possibilities import (
    IntegerPossibilities,
    RetainedWorldsKey,
    _intersect_axis,
    _intersection_work,
    choices_size,
)
from core.cognition.procedure import (
    Precondition,
    Signature,
    _kind_accepts_value,
    _same_constant,
    validate_structural_declaration,
)
from core.cognition.the_floor_she_stands_on import ENOUGH_STEPS, OutOfFuel, _Meter
from core.learning.semantic_argument_optimization import ArgumentOptimizationIncompleteError
from core.learning.semantic_context_binding import (
    BindingContext,
    BindingRelation,
    BindingRole,
    ContextReferent,
    GroundedBinding,
    SourceKey,
    bind_context_roles,
    candidate_cost,
)
from core.learning.semantic_program_floor import (
    DEFAULT_SEMANTIC_FLOOR_FUEL,
    compile_semantic_program_to_floor,
    execute_semantic_floor_program,
    semantic_primitive_type_signature,
)
from core.learning.semantic_program_ir import SemanticProgramIR, SemanticValue
from core.learning.semantic_public_inputs import semantic_public_token_inputs
from core.runtime.argument_types import OptionArguments


@dataclass(frozen=True, slots=True)
class ArgumentInterpretation:
    binding: GroundedBinding
    inactive_roles: frozenset[str] = frozenset()
    unobserved_effects: frozenset[str] = frozenset()
    inconsistent_inputs: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ComputedArgument:
    referent: ContextReferent
    value: SemanticValue
    floor_execution_digest: str
    request_digest: str
    character_span: tuple[int, int]
    interpretations: tuple[tuple[str, str], ...] = ()

    @property
    def interpretation_receipts(self) -> tuple[str, ...]:
        return tuple(sorted({receipt for _, receipt in self.interpretations}))

    @property
    def custody(self) -> tuple[object, ...]:
        owner = self.referent
        return (owner.namespace, owner.source, owner.scope, owner.available_from, owner.available_until,
                self.request_digest, self.character_span)


def evaluate_argument_expression(
    request: str,
    *,
    source_id: str,
    character_span: tuple[int, int],
    source_token_ids: Sequence[int],
    offset_mapping: Sequence[Sequence[int]],
    program: SemanticProgramIR,
    scope: tuple[str, ...],
    tick: int,
    fuel: int = DEFAULT_SEMANTIC_FLOOR_FUEL,
) -> ComputedArgument:
    """Offer the exact result of an independently grounded expression as a candidate.

    The caller supplies the request, its measured expression span and a semantic
    program. The floor validates and computes over the operands from that span.
    Which expression the request means, which argument needs the result and
    whether the capability may run are decided outside this function.
    """
    _check_argument_span(request, source_id, character_span, scope, tick)
    start, end = character_span
    if not isinstance(program, SemanticProgramIR):
        raise TypeError("computed argument requires a validated semantic program")
    tokens = tuple(source_token_ids)
    if (any(type(token) is not int for token in tokens)
            or tokens != program.source_token_ids or len(offset_mapping) != len(tokens)):
        raise ValueError("computed argument token observation differs from the program")

    observed = semantic_public_token_inputs(request[start:end], offset_mapping)
    if observed.source_text_sha256 != program.source_text_sha256:
        raise ValueError("computed argument source text differs from the program")
    by_span = dict(zip(observed.token_spans, observed.values, strict=True))
    if by_span.keys() != set(program.input_spans):
        raise ValueError("computed argument operands differ from their observed spans")

    inputs = tuple(by_span[span] for span in program.input_spans)
    compiled = compile_semantic_program_to_floor(program, inputs)
    execution = execute_semantic_floor_program(compiled, fuel=fuel)
    execution_digest = execution.receipt["receipt_sha256"]
    signature = semantic_primitive_type_signature(program.instructions[-1].op)
    assert signature is not None  # the floor compiler admitted every instruction

    request_digest = hashlib.sha256(request.encode("utf-8")).hexdigest()
    identity = hashlib.sha256(json.dumps([
        source_id, scope, tick, request_digest, [start, end],
        [list(offset) for offset in offset_mapping], observed.receipt()["receipt_sha256"], execution_digest,
    ], ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()
    referent = ContextReferent(
        "semantic_floor", identity, signature[1], source_id, scope=scope, available_from=tick,
        attributes={"floor_execution_digest": execution_digest},
    )
    return ComputedArgument(referent, execution.result, execution_digest, request_digest, (start, end))


def _check_argument_span(
    request: str, source_id: str, span: tuple[int, int], scope: tuple[str, ...], tick: int,
) -> None:
    start, end = span
    if (not isinstance(source_id, str) or not source_id or not scope
            or any(not isinstance(part, str) or not part for part in scope)
            or type(tick) is not int or tick < 0
            or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(request)):
        raise ValueError("computed argument requires an addressed request span")


def evaluate_written_argument(
    request: str, *, source_id: str, character_span: tuple[int, int], scope: tuple[str, ...], tick: int,
) -> ComputedArgument:
    """Compile a span already admitted as written arithmetic by the caller."""
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    _check_argument_span(request, source_id, character_span, scope, tick)
    expression = request[slice(*character_span)]
    program = compile_open_integer_expression(expression)
    if program is None:
        raise ValueError("the observed span is outside the written integer grammar")
    if program.scope:
        result = prove_floor_constant(program, fuel=10000)
        evidence = ("integer_identity", program.scope)
    else:
        proof = classify_floor_program(program, {}, fuel=10000)
        result = proof.classes[0].outcome
        evidence = ("concrete_execution", proof.steps)
    if result is None:
        raise ValueError("the written expression has no checked integer result")
    request_digest = hashlib.sha256(request.encode("utf-8")).hexdigest()
    execution_digest = _argument_digest("written_floor_integer.v1", expression, result, evidence)
    referent = ContextReferent(
        "semantic_floor", _argument_digest(source_id, scope, tick, request_digest, character_span, execution_digest),
        "integer", source_id, scope=scope, available_from=tick,
        attributes={"floor_execution_digest": execution_digest},
    )
    return ComputedArgument(referent, result, execution_digest, request_digest, character_span)


def evaluate_mathematical_argument(
    request: str, *, source_id: str, character_span: tuple[int, int], scope: tuple[str, ...], tick: int,
) -> ComputedArgument:
    """Bind a caller-addressed mathematical phrase through the exact semantic executor."""
    from core.cognition.number_argument_source import checked_number_phrase

    _check_argument_span(request, source_id, character_span, scope, tick)
    expression = request[slice(*character_span)]
    request_digest = hashlib.sha256(request.encode("utf-8")).hexdigest()
    candidates = []
    for result in checked_number_phrase(expression):
        receipt = result.execution_receipt
        referent = ContextReferent(
            "semantic_floor", _argument_digest(source_id, scope, tick, request_digest, character_span, receipt),
            "integer", source_id, scope=scope, available_from=tick,
            attributes={"floor_execution_digest": receipt},
        )
        candidates.append(ComputedArgument(referent, result.value, receipt, request_digest, character_span))
    return converge_computed_arguments(candidates)


def converge_computed_arguments(options: Sequence[ComputedArgument]) -> ComputedArgument:
    """Keep any shared value with receipts from every grounded interpretation."""
    if not options:
        raise ValueError("the argument has no grounded interpretations")
    first, *alternatives = options
    if any(alternative.custody != first.custody for alternative in alternatives):
        raise ValueError("the argument interpretations belong to different request spans or scopes")
    if any(
        not _same_constant(alternative.value, first.value) or alternative.referent.type_name != first.referent.type_name
        for alternative in alternatives
    ):
        raise ValueError("the grounded interpretations compute different argument values")
    members = tuple(sorted({
        pair for option in options for pair in (
            option.interpretations or ((option.referent.identity, option.floor_execution_digest),)
        )
    }))
    if len(members) == 1:
        return first
    identity = _argument_digest("converged_argument.v2", first.custody, members)
    referent = replace(first.referent, identity=identity, attributes={"interpretation_set_digest": identity})
    return replace(first, referent=referent, floor_execution_digest=members[0][1], interpretations=members)


def _argument_digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


type BoundRoles = tuple[tuple[str, SourceKey | None], ...]


@dataclass(frozen=True, slots=True)
class RequestedEffects:
    """Final-state requirements already grounded in the request."""

    required: tuple[Precondition, ...] = ()
    prohibited: tuple[Precondition, ...] = ()
    preserved: frozenset[str] = frozenset()

    @property
    def keys(self) -> frozenset[str]:
        return self.preserved | frozenset(item.key for item in (*self.required, *self.prohibited))

    def __post_init__(self) -> None:
        for assertion in (*self.required, *self.prohibited):
            validate_structural_declaration(assertion.kind, assertion.equals)
            if not assertion.key or (assertion.negated and assertion.equals is not None):
                raise ValueError("invalid grounded effect requirement")
        if any(not isinstance(key, str) or not key for key in self.preserved):
            raise ValueError("a preservation requirement needs a state key")


@dataclass(frozen=True, slots=True)
class EffectAssessment:
    unobserved: frozenset[str]
    contradicted: frozenset[str]
    input_consistent: bool = True
    jointly_incompatible: frozenset[str] = frozenset()
    inconsistent_inputs: frozenset[str] = frozenset()

    @property
    def satisfied(self) -> bool:
        return self.input_consistent and not (self.unobserved or self.contradicted or self.jointly_incompatible)

    @property
    def refuted(self) -> bool:
        """A refutation is applicable only inside the forecast's input domain."""
        return self.input_consistent and bool(self.contradicted or self.jointly_incompatible)


def _observed_constraint(assertion: Precondition, state: Mapping[str, Any]) -> bool | None:
    if assertion.key not in state:
        return None
    value = state[assertion.key]
    if value is None:
        return assertion.negated
    if not _kind_accepts_value(assertion.kind, value):
        return None
    return not assertion.negated and (assertion.equals is None or _same_constant(value, assertion.equals))


def _incompatible_shared_results(
    computed: Mapping[str, OpenFloorProgram], request: RequestedEffects, before: Mapping[str, Any], meter: _Meter,
) -> frozenset[str]:
    """Deduce contradictions where output requirements constrain the same quantity."""
    equalities = (
        (assertion.key, assertion.equals, required)
        for assertions, required in ((request.required, True), (request.prohibited, False))
        for assertion in assertions
        if not assertion.negated and type(assertion.equals) is int
        and _kind_accepts_value(assertion.kind, assertion.equals)
    )
    preservation = ((key, before[key], True) for key in sorted(request.preserved) if type(before.get(key)) is int)
    conditions = [(key, value, required) for key, value, required in (*equalities, *preservation) if key in computed]
    groups: dict[OpenFloorProgram | NamedFloorPolynomial, tuple[dict[int, str], dict[int, str]]] = {}

    def conflict(
        form: OpenFloorProgram | NamedFloorPolynomial, key: str, value: int, required: bool,
    ) -> frozenset[str]:
        needs, excludes = groups.setdefault(form, ({}, {}))
        if required:
            if needs and value not in needs:
                return frozenset((key, next(iter(needs.values()))))
            if value in excludes:
                return frozenset((key, excludes[value]))
            needs[value] = key
        else:
            if value in needs:
                return frozenset((key, needs[value]))
            excludes[value] = key
        return frozenset()

    for key, value, required in conditions:
        try:
            result = conflict(computed[key], key, value, required)
        except RecursionError:
            # Deep terms can be evaluated by Floor without recursive hashing.
            continue
        if result:
            return result

    if len({key for key, _, _ in conditions}) < 2:
        return frozenset()
    forms: dict[str, tuple[NamedFloorPolynomial, int, int] | None] = {}
    try:
        for key, value, required in conditions:
            if key not in forms:
                program = computed[key]
                forms[key] = primitive_floor_form(program.code, program.scope, meter=meter)
            form = forms[key]
            if form is None:
                continue
            terms, scale, offset = form
            meter.step(len(terms))
            target, remainder = divmod(value - offset, scale)
            if remainder == 0:
                result = conflict(terms, key, target, required)
                if result:
                    return result
    except OutOfFuel:
        # Fall through to the other checked reasoning paths with their remaining work.
        pass
    return frozenset()


@dataclass(frozen=True, slots=True)
class EffectForecast:
    """A procedure signature and its predicted observations after execution."""

    signature: Signature
    unchanged: frozenset[str] = frozenset()
    absent: frozenset[str] = frozenset()
    integer_outputs: tuple[tuple[str, OpenFloorProgram], ...] = ()
    input_domains: Mapping[str, Iterable[int]] = field(default_factory=dict)
    input_possibilities: IntegerPossibilities | None = None

    def __post_init__(self) -> None:
        self.signature.validate_structural_types()
        outputs = {effect.key for effect in self.signature.effects}
        integers = {effect.key for effect in self.signature.effects
                    if effect.kind == "integer" and effect.requires_observation}
        computed = {key for key, _ in self.integer_outputs}
        scope = {name for _, program in self.integer_outputs for name in program.scope}
        domains = {key: integer_choices(values) for key, values in self.input_domains.items()}
        if computed - integers or len(computed) != len(self.integer_outputs) or domains.keys() - scope:
            raise ValueError("computed effects require declared integer outputs and typed input domains")
        object.__setattr__(self, "input_domains", MappingProxyType(domains))
        if self.input_possibilities is not None:
            if domains or not scope.issubset(self.input_possibilities.unknowns):
                raise ValueError("retained possibilities must cover the computed inputs")
            object.__setattr__(self, "input_possibilities", self.input_possibilities.conditioned({}))
        if (any(not isinstance(key, str) or not key for key in (*outputs, *self.unchanged, *self.absent))
                or len(outputs) != len(self.signature.effects)
                or outputs & (self.unchanged | self.absent) or self.unchanged & self.absent):
            raise ValueError("the effect forecast has conflicting output declarations")

    def satisfies(self, request: RequestedEffects, before: Mapping[str, Any]) -> bool:
        return self.assess(request, before).satisfied

    def assess(self, request: RequestedEffects, before: Mapping[str, Any]) -> EffectAssessment:
        """Keep missing observations distinct from a disproved effect."""
        return self._assess(request, before, _EffectEvaluation())

    def _assess(
        self, request: RequestedEffects, before: Mapping[str, Any], evaluation: _EffectEvaluation,
    ) -> EffectAssessment:
        unobserved: set[str] = set()
        contradicted: set[str] = set()

        def record(key: str, holds: bool | None) -> None:
            if holds is None:
                unobserved.add(key)
            elif not holds:
                contradicted.add(key)

        possibilities = self.input_possibilities
        declared_domains = possibilities.unknowns if possibilities is not None else self.input_domains
        domains = dict(declared_domains)
        fixed: dict[str, int] = {}
        inconsistent: set[str] = set()
        for key, values in declared_domains.items():
            if key not in before:
                continue
            observed = before[key]
            if type(observed) is not int or observed not in values:
                inconsistent.add(key)
            else:
                fixed[key] = observed
                domains[key] = frozenset({observed})
        if inconsistent:
            return EffectAssessment(request.keys, frozenset(), False, inconsistent_inputs=frozenset(inconsistent))
        retained_worlds: int | None = None
        if possibilities is not None:
            if fixed:
                possibilities = evaluation.condition(possibilities, fixed)
                if possibilities is None:
                    return EffectAssessment(request.keys, frozenset())
            retained_worlds = evaluation.count(possibilities)
            if retained_worlds is None:
                return EffectAssessment(request.keys, frozenset())
            if retained_worlds == 0:
                return EffectAssessment(request.keys | frozenset(fixed), frozenset(), False,
                                        inconsistent_inputs=frozenset(fixed))
        for requirement in self.signature.preconditions:
            values = domains.get(requirement.key)
            if values is None:
                record(requirement.key, _observed_constraint(requirement, before))
            else:
                holds = requirement.over_integers(values)
                if (holds is None and possibilities is not None
                        and type(requirement.equals) is int and _kind_accepts_value(requirement.kind, 0)):
                    support = evaluation.count(possibilities, **{requirement.key: requirement.equals})
                    holds = True if support == retained_worlds else False if support == 0 else None
                record(requirement.key, holds)
        if unobserved or contradicted:
            return EffectAssessment(frozenset(unobserved), frozenset(contradicted))

        # Keep only observed preservation and explicit signature effects.
        # Applying a computed output removes any old value for that key.
        preserved = {key: before[key] for key in self.unchanged if key in before}
        after = self.signature.apply(preserved | dict.fromkeys(self.absent))
        computed = dict(self.integer_outputs)
        # Reserve the rest of the shared budget for the per-effect proof methods.
        normalization = _Meter(evaluation.remaining // 4, integer_bits=4096)
        shared_conflict = _incompatible_shared_results(computed, request, before, normalization)
        evaluation.remaining -= normalization.used
        if shared_conflict:
            return EffectAssessment(frozenset(), frozenset(), jointly_incompatible=shared_conflict)
        comparisons_with_refutations: list[tuple[str, bool, FloorPartition]] = []
        analyzed_axes = dict(domains)

        def across(
            key: str, check: Callable[[Mapping[str, Any]], bool | None], *, target: int | None = None,
            value_independent: bool = False, expected_outcome: bool = True,
        ) -> bool | None:
            program = computed.get(key)
            if program is None:
                return check(after)
            inputs = tuple(
                domains.get(name, frozenset({before[name]}) if type(before.get(name)) is int else frozenset())
                for name in program.scope
            )
            if (value_independent or target is not None) and all(inputs):
                envelope = evaluation.integer_envelope(program, inputs)
                if envelope is not None:
                    low, high = envelope
                    if target is not None and not low <= target <= high:
                        return False
                    if value_independent or low == high:
                        return check({key: low})
            query = program if target is None else program.matches_integer(target)
            if possibilities is not None:
                prediction = evaluation.evaluate(query, possibilities)
            elif all(inputs):
                prediction = evaluation.evaluate(query, inputs)
            else:
                prediction = evaluation.evaluate_partial(query, {
                    axis: values for axis, values in zip(program.scope, inputs, strict=True) if values
                })
            if prediction is None:
                return None
            outcomes = {bool(value) if target is not None else check({key: value}) for value, _ in prediction.counts}
            if prediction.complete and len(outcomes) == 1:
                return next(iter(outcomes))
            opposite = not expected_outcome
            if target is not None and opposite in outcomes:
                # A checked class can refute these worlds even when another
                # class hit a resource limit or has no defined result.
                comparisons_with_refutations.append((key, expected_outcome, prediction))
                analyzed_axes.update((axis, values) for axis, values in zip(program.scope, inputs, strict=True) if values)
            return None

        def observe(requirement: Precondition, *, expected_outcome: bool = True) -> bool | None:
            use_equality = (
                not requirement.negated and type(requirement.equals) is int
                and _kind_accepts_value(requirement.kind, requirement.equals)
            )
            return across(
                requirement.key, lambda state: _observed_constraint(requirement, state),
                target=requirement.equals if use_equality else None,
                value_independent=requirement.equals is None or requirement.negated,
                expected_outcome=expected_outcome,
            )

        for requirement in request.required:
            record(requirement.key, observe(requirement))
        for prohibition in request.prohibited:
            holds = observe(prohibition, expected_outcome=False)
            record(prohibition.key, None if holds is None else not holds)
        for key in sorted(request.preserved):
            record(key, across(
                key, lambda state: _same_constant(before[key], state[key]) if key in before and key in state else None,
                target=before[key] if type(before.get(key)) is int else None,
            ))
        joint = frozenset()
        if not contradicted and len(comparisons_with_refutations) > 1:
            if possibilities is None:
                retained = IntegerPossibilities(analyzed_axes)
                possible_count = evaluation.count(retained)
            else:
                retained = evaluation.condition(possibilities, {})
                possible_count = retained_worlds
            if retained is None or possible_count is None:
                return EffectAssessment(frozenset(unobserved), frozenset())
            excluded_by: set[str] = set()
            for key, expected, partition in comparisons_with_refutations:
                without_effect = (
                    cell for cell in partition.classes
                    if cell.status == "computed" and bool(cell.outcome) != expected and cell.size
                )
                # Bound symbolic intersection work across candidates as well
                # as the Floor evaluations producing the individual classes.
                for cell in without_effect:
                    cut = retained.exclude_product_within(cell.domain, key, max_work=evaluation.remaining)
                    evaluation.remaining -= cut.work
                    if cut.reason:
                        continue
                    if cut.removed:
                        excluded_by.add(key)
                        possible_count -= cut.removed
                    if possible_count == 0:
                        joint = frozenset(excluded_by)
                        break
                if joint:
                    break
        return EffectAssessment(frozenset(unobserved), frozenset(contradicted), jointly_incompatible=joint)


@dataclass(frozen=True, slots=True)
class OperationEffectEvidence:
    """An independently grounded final-state request in the binder's custody."""

    request_digest: str
    source: str
    selector: str
    requested: RequestedEffects
    before: Mapping[str, Any]
    forecasts: Mapping[str, EffectForecast]
    argument_inputs: Mapping[str, str] = field(default_factory=dict)
    required_arguments: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.source.strip() or not self.selector.strip() or not self.requested.keys:
            raise ValueError("operation effect evidence requires a source, selector and requested effect")
        argument_inputs, required = dict(self.argument_inputs), frozenset(self.required_arguments)
        if (any(type(name) is not str or not name.strip() for name in (*argument_inputs, *argument_inputs.values()))
                or len(set(argument_inputs.values())) != len(argument_inputs) or required - argument_inputs.keys()):
            raise ValueError("effect inputs must refer to distinct, named arguments and observations")
        object.__setattr__(self, "before", MappingProxyType(deepcopy(dict(self.before))))
        object.__setattr__(self, "forecasts", MappingProxyType(dict(self.forecasts)))
        object.__setattr__(self, "argument_inputs", MappingProxyType(argument_inputs))
        object.__setattr__(self, "required_arguments", required)

    def unique_option(self, possible: Iterable[str], *, bound_arguments: Mapping[str, Any] | None = None) -> str | None:
        """Bind only if one option is proved and every rival is refuted."""
        if self.required_arguments and (bound_arguments is None or self.required_arguments - bound_arguments.keys()):
            return None
        before = dict(self.before)
        if bound_arguments is not None:
            for argument, observation in self.argument_inputs.items():
                if argument not in bound_arguments:
                    continue
                value = bound_arguments[argument]
                if observation in before and not _same_constant(before[observation], value):
                    return None
                before[observation] = value
        evaluation = _EffectEvaluation()
        surviving: list[tuple[str, bool]] = []
        for option in possible:
            forecast = self.forecasts.get(option)
            if forecast is None:
                surviving.append((option, False))
                continue
            observed = forecast._assess(self.requested, before, evaluation)
            if not observed.refuted:
                surviving.append((option, observed.satisfied))
        if len(surviving) == 1 and surviving[0][1]:
            return surviving[0][0]
        return None


type _FloorEffectKey = OpenFloorProgram | tuple[tuple[str, ...], tuple]


class _EffectEvaluation:
    """Share actual floor executions within one call and charge them to one work budget."""

    def __init__(self) -> None:
        self.remaining = ENOUGH_STEPS
        self.proofs: dict[tuple[_FloorEffectKey, tuple[IntegerChoices, ...] | RetainedWorldsKey], FloorPartition] = {}
        self.constants: dict[_FloorEffectKey, list[tuple[tuple[IntegerChoices, ...], int]]] = {}
        self.correlated_constants: dict[_FloorEffectKey, list[tuple[IntegerPossibilities, int]]] = {}

    def count(self, worlds: IntegerPossibilities, /, **bindings: int) -> int | None:
        count, work = worlds.count_within(self.remaining, **bindings)
        self.remaining -= work
        return count

    def condition(
        self, worlds: IntegerPossibilities, bindings: Mapping[str, int],
    ) -> IntegerPossibilities | None:
        conditioned, work = worlds.conditioned_within(bindings, max_work=self.remaining)
        self.remaining -= work
        return conditioned

    def integer_envelope(
        self, program: OpenFloorProgram, inputs: tuple[IntegerChoices, ...],
    ) -> tuple[int, int] | None:
        # A product proof can also cover a correlated subset. Reserve fuel for
        # the exact correlated evaluation if the larger domain is inconclusive.
        meter = _Meter(self.remaining // 4, integer_bits=4096)
        bounds = bound_integer_floor_program(program, dict(zip(program.scope, inputs, strict=True)), meter=meter)
        self.remaining -= meter.used
        return bounds

    def _specialize(
        self, program: OpenFloorProgram, identity: _FloorEffectKey, current: tuple[IntegerChoices, ...],
    ) -> FloorPartition | None:
        """Reuse a constant proof only by exact inclusion on every axis."""
        started = self.remaining
        for domain, answer in self.constants.get(identity, ()):
            if not current:
                return FloorPartition((FloorClass((), answer, "computed"),), 0)
            for narrower, wider in zip(current, domain, strict=True):
                work = _intersection_work(narrower, wider)
                if self.remaining < work:
                    return None
                self.remaining -= work
                if choices_size(_intersect_axis(narrower, wider)) != choices_size(narrower):
                    break
            else:
                narrowed = tuple(zip(program.scope, current, strict=True))
                return FloorPartition((FloorClass(narrowed, answer, "computed"),), started - self.remaining)
        return None

    def _specialize_retained(
        self, program: OpenFloorProgram, identity: _FloorEffectKey, current: IntegerPossibilities,
    ) -> FloorPartition | None:
        priors = self.correlated_constants.get(identity, ())
        if not priors:
            return None
        started = self.remaining
        worlds = self.count(current)
        if not worlds:
            return None
        projection = None
        scope = frozenset(program.scope)
        for domain, answer in priors:
            if self.remaining <= 0:
                break
            self.remaining -= 1
            target, source, population = current, domain, worlds
            if current.unknowns.keys() != domain.unknowns.keys():
                if projection is None:
                    projection = current.project(scope, max_work=self.remaining)
                    self.remaining -= projection.work
                if projection.worlds is None:
                    continue
                old = domain.project(scope, max_work=self.remaining)
                self.remaining -= old.work
                if old.worlds is None:
                    continue
                target, source = projection.worlds, old.worlds
                population = self.count(target)
                if population is None:
                    continue
            included, work = target.intersection_count(source, max_work=self.remaining)
            self.remaining -= work
            if population and included == population:
                cell = FloorClass(tuple(current.unknowns.items()), answer, "computed", retained_size=worlds)
                return FloorPartition((cell,), started - self.remaining)
        return None

    def evaluate(
        self, program: OpenFloorProgram, inputs: tuple[Iterable[int], ...] | IntegerPossibilities,
    ) -> FloorPartition | None:
        key_domain: tuple[IntegerChoices, ...] | RetainedWorldsKey
        if isinstance(inputs, IntegerPossibilities):
            work = inputs.term_count * (1 + len(inputs.unknowns))
            if self.remaining < work:
                return None
            self.remaining -= work
            key_domain = inputs.retained_worlds_key()
            evidence = inputs
        else:
            choices = tuple(map(integer_choices, inputs))
            key_domain = choices
            evidence = dict(zip(program.scope, choices, strict=True))
        normalize = _Meter(self.remaining // 16, integer_bits=4096)
        structure = commutative_floor_key(program.code, meter=normalize)
        self.remaining -= normalize.used
        identity = (program.scope, structure) if structure is not None else program
        key = identity, key_domain
        try:
            cached = self.proofs.get(key)
        except RecursionError:
            # The floor executes deeper terms than Python's tuple hashing can walk.
            key = None
            cached = None
        if cached is not None:
            return cached
        if key is not None:
            if isinstance(inputs, IntegerPossibilities):
                narrowed = self._specialize_retained(program, identity, inputs)
            else:
                narrowed = self._specialize(program, identity, choices)
            if narrowed is not None:
                self.proofs[key] = narrowed
                return narrowed
        if self.remaining <= 0:
            return None
        prediction = classify_floor_program(program, evidence, fuel=self.remaining)
        self.remaining -= prediction.steps
        # A fuel refusal may leave unused fuel if a snapshot was unaffordable.
        # That work stays available for another, smaller proof.
        if prediction.complete and key is not None:
            self.proofs[key] = prediction
            counts = prediction.counts
            if len(counts) == 1:
                if isinstance(inputs, IntegerPossibilities):
                    snapshot = self.condition(inputs, {})
                    if snapshot is not None:
                        self.correlated_constants.setdefault(identity, []).append((snapshot, counts[0][0]))
                else:
                    self.constants.setdefault(identity, []).append((choices, counts[0][0]))
        return prediction

    def evaluate_partial(
        self, program: OpenFloorProgram, inputs: Mapping[str, IntegerChoices],
    ) -> FloorPartition | None:
        if self.remaining <= 0:
            return None
        prediction = classify_floor_program(program, inputs, fuel=self.remaining, allow_unobserved=True)
        self.remaining -= prediction.steps
        return prediction


def bind_argument_options(
    context: BindingContext,
    selector: BindingRole,
    arguments: Sequence[BindingRole],
    contracts: Mapping[SourceKey, OptionArguments],
    *,
    costs: Mapping[tuple[str, SourceKey], float],
    relations: Sequence[BindingRelation] = (),
    required_by_request: frozenset[str] = frozenset(),
    accepts: Callable[[BoundRoles], bool] | None = None,
    effects: RequestedEffects | None = None,
    before: Mapping[str, Any] | None = None,
    forecast: Callable[[BoundRoles], EffectForecast | None] | None = None,
    minimum_margin: float = 0.0,
    time_limit_s: float = 5.0,
) -> ArgumentInterpretation:
    """Compare every evidenced option over one shared time budget."""
    if (not math.isfinite(time_limit_s) or time_limit_s <= 0
            or not math.isfinite(minimum_margin) or minimum_margin < 0
            or (accepts is not None and not callable(accepts))):
        raise ValueError("invalid binding options budget, margin or acceptance check")
    if effects is not None and (before is None or not callable(forecast)):
        raise ValueError("grounded effects require observed state and a forecast")
    observations: dict[BoundRoles, EffectAssessment] = {}
    if effects is not None:
        observed = deepcopy(dict(before))
        evaluation = _EffectEvaluation()

        def admissible(bindings: BoundRoles) -> bool:
            if accepts is not None:
                accepted = accepts(bindings)
                if type(accepted) is not bool:
                    raise ValueError("whole-assignment admission must return an explicit bool")
                if not accepted:
                    return False
            predicted = forecast(bindings)
            assessment = (predicted._assess(effects, observed, evaluation) if predicted is not None
                          else EffectAssessment(effects.keys, frozenset()))
            if assessment.refuted:
                return False
            # A plausible interpretation with a missing observation still
            # competes. Removing it lets the observer choose the user's intent.
            observations[bindings] = assessment
            return True
    else:
        admissible = accepts
    argument_names = {role.identity for role in arguments}
    if selector.identity in argument_names or len(argument_names) != len(arguments):
        raise ValueError("operation and argument roles must be distinct")
    if required_by_request - argument_names:
        raise ValueError("the request requires an unknown argument role")
    sources = {item.key: item for item in context.referents}
    if (contracts.keys() - sources.keys()
            or any((option.required | option.inactive | option.optional) - argument_names for option in contracts.values())):
        raise ValueError("option contract references an unknown operation or argument")

    deadline = time.monotonic() + time_limit_s
    solutions: list[tuple[GroundedBinding, OptionArguments]] = []
    considered = False
    for option_key, option in contracts.items():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ArgumentOptimizationIncompleteError("operation_binding_budget_exhausted")
        choice_cost = candidate_cost(
            context, selector, sources[option_key], observed_cost=costs.get((selector.identity, option_key)),
        )
        if choice_cost is None:
            continue
        considered = True
        if not option.accepts_supplied(required_by_request):
            continue
        operation = replace(selector, referents=(option_key,), embedding=(), unbound_cost=None)
        conditioned = [operation]
        for role in arguments:
            if role.identity in option.inactive:
                role = replace(role, referents=(), unbound_cost=0.0)
            elif role.identity in option.required or role.identity in required_by_request:
                role = replace(role, unbound_cost=None)
            conditioned.append(role)
        found = bind_context_roles(
            context, conditioned, costs={**costs, (selector.identity, option_key): choice_cost},
            relations=relations, time_limit_s=remaining, assignment_filter=admissible,
        )
        if time.monotonic() > deadline:
            raise ArgumentOptimizationIncompleteError("operation_binding_budget_exhausted")
        if found.energy is not None:
            solutions.append((found, option))

    if not solutions:
        status = "infeasible" if considered else "unsupported"
        return ArgumentInterpretation(GroundedBinding((), None, (), None, status, ()))

    solutions.sort(key=lambda row: row[0].energy)
    best, option = solutions[0]
    rival, gap = best.alternatives, best.margin
    if len(solutions) > 1:
        across = solutions[1][0]
        across_gap = across.energy - best.energy
        if gap is None or across_gap < gap:
            rival, gap = across.bindings, across_gap

    tolerance = 1e-7 * (1.0 + abs(best.energy))
    missing = inconsistent = frozenset()
    selected_effects = observations.get(best.bindings)
    if selected_effects is not None and not selected_effects.satisfied:
        return ArgumentInterpretation(
            GroundedBinding((), best.energy, best.bindings, gap, "partial", best.candidate_counts),
            option.inactive, selected_effects.unobserved, selected_effects.inconsistent_inputs,
        )
    if best.status == "ambiguous" or (gap is not None and gap <= minimum_margin + tolerance):
        status = "ambiguous"
        rival_effects = observations.get(rival)
        if rival_effects is not None:
            missing = rival_effects.unobserved
            inconsistent = rival_effects.inconsistent_inputs
    elif any(source is None and role not in (option.inactive | option.optional) for role, source in best.bindings):
        status = "partial"
    else:
        status = "bound"
    return ArgumentInterpretation(
        replace(best, alternatives=rival, margin=gap, status=status), option.inactive, missing, inconsistent,
    )
