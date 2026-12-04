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
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from core.cognition.procedure import (
    Precondition,
    Signature,
    _kind_accepts_value,
    _same_constant,
    validate_structural_declaration,
)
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


@dataclass(frozen=True, slots=True)
class ComputedArgument:
    referent: ContextReferent
    value: SemanticValue
    floor_execution_digest: str
    request_digest: str
    character_span: tuple[int, int]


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
    start, end = character_span
    if (not isinstance(source_id, str) or not source_id or not scope
            or any(not isinstance(part, str) or not part for part in scope)
            or type(tick) is not int or tick < 0
            or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(request)):
        raise ValueError("computed argument requires an addressed request span")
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

    @property
    def satisfied(self) -> bool:
        return not (self.unobserved or self.contradicted)


def _observed_constraint(assertion: Precondition, state: Mapping[str, Any]) -> bool | None:
    if assertion.key not in state:
        return None
    value = state[assertion.key]
    if value is None:
        return assertion.negated
    if not _kind_accepts_value(assertion.kind, value):
        return None
    return not assertion.negated and (assertion.equals is None or _same_constant(value, assertion.equals))


@dataclass(frozen=True, slots=True)
class EffectForecast:
    """A procedure signature and its predicted observations after execution."""

    signature: Signature
    unchanged: frozenset[str] = frozenset()
    absent: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        self.signature.validate_structural_types()
        outputs = {effect.key for effect in self.signature.effects}
        if (any(not isinstance(key, str) or not key for key in (*outputs, *self.unchanged, *self.absent))
                or len(outputs) != len(self.signature.effects)
                or outputs & (self.unchanged | self.absent) or self.unchanged & self.absent):
            raise ValueError("the effect forecast has conflicting output declarations")

    def satisfies(self, request: RequestedEffects, before: Mapping[str, Any]) -> bool:
        return self.assess(request, before).satisfied

    def assess(self, request: RequestedEffects, before: Mapping[str, Any]) -> EffectAssessment:
        """Keep missing observations distinct from a disproved effect."""
        unobserved: set[str] = set()
        contradicted: set[str] = set()

        def record(key: str, holds: bool | None) -> None:
            if holds is None:
                unobserved.add(key)
            elif not holds:
                contradicted.add(key)

        for requirement in self.signature.preconditions:
            record(requirement.key, _observed_constraint(requirement, before))
        if unobserved or contradicted:
            return EffectAssessment(frozenset(unobserved), frozenset(contradicted))

        # A procedure can forecast the exact constants it produces and the
        # observations it declares unchanged. A computed output needs an
        # independent evaluation before it can settle a request constraint.
        after = {key: before[key] for key in self.unchanged if key in before}
        after.update(dict.fromkeys(self.absent))
        after.update((effect.key, effect.value) for effect in self.signature.effects if effect.value is not None)
        for requirement in request.required:
            record(requirement.key, _observed_constraint(requirement, after))
        for prohibition in request.prohibited:
            holds = _observed_constraint(prohibition, after)
            record(prohibition.key, None if holds is None else not holds)
        for key in request.preserved:
            record(key, _same_constant(before[key], after[key]) if key in before and key in after else None)
        return EffectAssessment(frozenset(unobserved), frozenset(contradicted))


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

        def admissible(bindings: BoundRoles) -> bool:
            if accepts is not None:
                accepted = accepts(bindings)
                if type(accepted) is not bool:
                    raise ValueError("whole-assignment admission must return an explicit bool")
                if not accepted:
                    return False
            predicted = forecast(bindings)
            assessment = (predicted.assess(effects, observed) if predicted is not None
                          else EffectAssessment(effects.keys, frozenset()))
            if assessment.contradicted:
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
    missing = frozenset()
    selected_effects = observations.get(best.bindings)
    if selected_effects is not None and selected_effects.unobserved:
        return ArgumentInterpretation(
            GroundedBinding((), best.energy, best.bindings, gap, "partial", best.candidate_counts),
            option.inactive, selected_effects.unobserved,
        )
    if best.status == "ambiguous" or (gap is not None and gap <= minimum_margin + tolerance):
        status = "ambiguous"
        rival_effects = observations.get(rival)
        if rival_effects is not None:
            missing = rival_effects.unobserved
    elif any(source is None and role not in (option.inactive | option.optional) for role, source in best.bindings):
        status = "partial"
    else:
        status = "bound"
    return ArgumentInterpretation(replace(best, alternatives=rival, margin=gap, status=status), option.inactive, missing)
