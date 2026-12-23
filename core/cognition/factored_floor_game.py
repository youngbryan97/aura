"""Exact variable elimination for additive integer payoffs on the Floor."""
from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from core.cognition.bounded_choice_search import search_choices
from core.cognition.floor_classes import (
    IntegerChoices,
    OpenFloorProgram,
    _choices_size,
    affine_extremizing_assignment,
    bound_integer_floor_program,
    classify_floor_program,
    commutative_floor_key,
    floor_input_dependencies,
    integer_choices,
    reorder_floor_inputs,
)
from core.cognition.floor_monotonicity import (
    monotone_extremizing_assignment,
    piecewise_integer_extremum,
    separable_polynomial_assignment,
)
from core.cognition.floor_symmetry import (
    PayoffRepresentatives,
    payoff_orbit,
    payoff_representatives,
    proved_payoff_symmetries,
)
from core.cognition.integer_possibilities import IntegerProgressions, _axis_work
from core.cognition.the_floor_she_stands_on import (
    ENOUGH_STEPS,
    Code,
    FloorResourceLimit,
    OutOfFuel,
    Stuck,
    _Meter,
    run,
)


@dataclass(frozen=True, slots=True)
class FloorDecision:
    name: str
    objective: Literal["max", "min"]
    choices: Iterable[int]

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name or self.objective not in ("max", "min"):
            raise ValueError("a decision requires a name and a min or max objective")
        object.__setattr__(self, "choices", integer_choices(self.choices))


@dataclass(frozen=True, slots=True)
class FloorDecisionRule:
    variable: str
    observes: tuple[str, ...]
    choices: Mapping[tuple[int, ...], int]

    def action(self, observed: Mapping[str, int]) -> int:
        state = tuple(observed[name] for name in self.observes)
        if any(type(value) is not int for value in state):
            raise ValueError("a policy requires observed integer choices")
        return self.choices[state]


@dataclass(frozen=True, slots=True)
class FloorGameResult:
    value: int | None
    policy: tuple[FloorDecisionRule, ...]
    possible_sequences: int
    payoff_evaluations: int
    abstract_factors: int
    reduction_rows: int
    work: int
    peak_table_entries: int
    largest_separator: int
    unresolved: str | None
    decisions: tuple[FloorDecision, ...]
    payoff: OpenFloorProgram
    observed_prefix: tuple[int, ...] = ()
    symmetry_reused_rows: int = 0
    component_reuses: int = 0
    conditional_reuses: int = 0

    def next_action(self, observed_prefix: Sequence[int]) -> tuple[str, int] | None:
        """Apply the proved policy after a sequence of actual legal choices."""
        observed = _observed_choices(self.decisions, observed_prefix)
        origin = len(self.observed_prefix)
        if tuple(observed_prefix[:origin]) != self.observed_prefix:
            raise ValueError("the history does not extend this proof's observed position")
        if self.unresolved is not None or len(observed_prefix) == len(self.decisions):
            return None
        rule = self.policy[len(observed_prefix) - origin]
        return rule.variable, rule.action(observed)


def _observed_choices(decisions: Sequence[FloorDecision], prefix: Sequence[int]) -> dict[str, int]:
    if len(prefix) > len(decisions):
        raise ValueError("the observed history extends past the game")
    bound = {}
    for decision, value in zip(decisions, prefix):
        if type(value) is not int or value not in decision.choices:
            raise ValueError(f"the observation is outside the decision domain for {decision.name}")
        bound[decision.name] = value
    return bound


type _FactorKey = tuple[int, ...] | tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(slots=True)
class _Factor:
    positions: tuple[int, ...]
    values: dict[_FactorKey, int]
    representatives: PayoffRepresentatives | None = None
    evaluate: Callable[[tuple[int, ...]], int] | None = None
    multiplicity: int = 1

    def read(self, row: tuple[int, ...], *, meter: _Meter) -> int:
        key = self.representatives.key(row, meter=meter) if self.representatives is not None else row
        if self.evaluate is not None and key not in self.values:
            self.values[key] = self.evaluate(row)
        return self.values[key]


def _ordered(choices: IntegerChoices) -> Iterable[int]:
    return choices if isinstance(choices, (range, IntegerProgressions)) else sorted(choices)


def _additive_terms(code: Code, meter: _Meter) -> Iterable[Code]:
    pending = [(code, 1)]
    while pending:
        meter.step()
        term, sign = pending.pop()
        if term.head in {"plus", "minus"} and len(term.parts) == 2:
            left, right = term.parts
            pending.append((right, -sign if term.head == "minus" else sign))
            pending.append((left, sign))
        else:
            yield term if sign > 0 else Code("minus", (Code("a number", value=0), term))


def _payoff_factors(
    payoff: OpenFloorProgram, fixed: frozenset[str], order: Mapping[str, int],
    sizes: tuple[int, ...], max_table_entries: int, meter: _Meter,
) -> list[tuple[Code, frozenset[str]]]:
    """Combine an oversized decision's payoffs when its exact conditional table can fit."""
    terms = []
    needs_reduction: set[str] = set()
    blocked: set[str] = set()
    separators: dict[str, set[str]] = {}
    for term in _additive_terms(payoff.code, meter):
        needed = floor_input_dependencies(term, payoff.scope, meter) - fixed
        latest = max(needed, key=order.__getitem__, default=None)
        if latest is not None:
            earlier = needed - {latest}
            blocked.update(earlier)
            separators.setdefault(latest, set()).update(earlier)
            meter.step(len(needed))
            if math.prod(sizes[order[name]] for name in needed) > max_table_entries:
                needs_reduction.add(latest)
        terms.append((term, needed, latest))

    reducible = set()
    for axis in needs_reduction - blocked:
        earlier = separators[axis]
        meter.step(len(earlier))
        # Each earlier assignment leaves one proved optimum and one policy action.
        if 2 * math.prod(sizes[order[name]] for name in earlier) <= max_table_entries:
            reducible.add(axis)

    joined: list[tuple[Code, frozenset[str]]] = []
    groups: dict[str, int] = {}
    for term, needed, latest in terms:
        if latest is not None and latest in reducible:
            index = groups.setdefault(latest, len(joined))
            if index < len(joined):
                meter.step()
                prior, inputs = joined[index]
                joined[index] = Code("plus", (prior, term)), inputs | needed
                continue
        joined.append((term, needed))
    return joined


def solve_factored_floor_game(
    decisions: Sequence[FloorDecision],
    payoff: OpenFloorProgram,
    *,
    observed_prefix: Sequence[int] = (),
    fuel: int = ENOUGH_STEPS,
    max_table_entries: int = 100_000,
    integer_bits: int = 4096,
) -> FloorGameResult:
    """Solve ordered perfect-information choices with fixed integer domains.

    The terminal payoff is a mathematical integer sum. Compilation reads its
    additive structure and free inputs. Elimination proceeds in reverse decision
    order, so max and min never commute across a shared dependency. A payoff
    table is materialized only when eliminating its latest remaining variable.
    Disjoint components can be eliminated separately. The returned policies
    only read variables already chosen. Observed choices are fixed
    before reducing the remaining game. Budgets apply to this evaluation
    and do not predict the cost of running the original expression in each state.
    """
    if any(type(value) is not int or value < 1 for value in (fuel, max_table_entries, integer_bits)):
        raise ValueError("factored game budgets must be positive integers")
    decisions = tuple(decisions)
    names = tuple(decision.name for decision in decisions)
    position_by_name = {name: index for index, name in enumerate(names)}
    if len(names) != len(position_by_name) or set(payoff.scope) != position_by_name.keys():
        raise ValueError("the declared decisions must cover the payoff scope exactly")
    observed_prefix = tuple(observed_prefix)
    origin = len(observed_prefix)
    observed = _observed_choices(decisions, observed_prefix)
    decisions = tuple(FloorDecision(decision.name, decision.objective, (observed[decision.name],))
                      if decision.name in observed else decision for decision in decisions)
    domains = tuple(integer_choices(decision.choices) for decision in decisions)
    fixed = {name: next(iter(domain)) for name, domain in zip(names, domains, strict=True)
             if _choices_size(domain) == 1}
    sizes = tuple(_choices_size(domain) for domain in domains)
    leaves = math.prod(sizes)
    meter = _Meter(fuel, integer_bits=integer_bits)
    buckets: list[list[_Factor]] = [[] for _ in decisions]
    rules: dict[int, FloorDecisionRule] = {}
    independent_choices: dict[int, int] = {}
    payoff_evaluations = abstract_factors = reduction_rows = symmetry_reused_rows = component_reuses = 0
    table_entries = peak_table_entries = largest_separator = total = conditional_reuses = 0

    def reserve(entries: int) -> None:
        nonlocal table_entries, peak_table_entries
        if table_entries + entries > max_table_entries:
            raise FloorResourceLimit("the factor and policy tables exceed their entry budget")
        table_entries += entries
        peak_table_entries = max(peak_table_entries, table_entries)

    def store(factor: _Factor) -> _Factor | int:
        nonlocal total, table_entries
        first = next(iter(factor.values.values()))
        if all(value == first for value in factor.values.values()):
            total = meter.check_value(total + first)
            table_entries -= len(factor.values)
            return first
        buckets[factor.positions[-1]].append(factor)
        return factor

    def rows(positions: tuple[int, ...]) -> Iterable[tuple[int, ...]]:
        return itertools.product(*(_ordered(domains[position]) for position in positions))

    can_store_policy = len(decisions) - origin <= max_table_entries
    affine_checked = False
    domain_by_name = dict(zip(names, domains, strict=True))
    objectives = {choice.name: choice.objective == "max" for choice in decisions}

    def whole_result(value: int, assignment: Mapping[str, int], witnessed: int) -> FloorGameResult:
        buckets.clear()
        rules.clear()
        policy = tuple(FloorDecisionRule(name, (), MappingProxyType({(): assignment[name]}))
                       for name in names[origin:])
        return FloorGameResult(value, policy, leaves, payoff_evaluations + witnessed, abstract_factors + 1,
                               reduction_rows, meter.used, max(peak_table_entries, len(policy)),
                               largest_separator, None, decisions, payoff, observed_prefix, symmetry_reused_rows)

    def reduce_last_axis(program: OpenFloorProgram, positions: tuple[int, ...]) -> bool:
        """Keep the conditional policy while eliminating its large final choice exactly."""
        nonlocal abstract_factors, payoff_evaluations, largest_separator, table_entries
        earlier, index = positions[:-1], positions[-1]
        decision, choices = decisions[index], domains[index]
        if uses[decision.name] != 1 or not isinstance(choices, (range, IntegerProgressions)):
            return False
        count = math.prod(sizes[position] for position in earlier)
        if table_entries + 2 * count > max_table_entries:
            return False
        observed = tuple(names[position] for position in earlier)
        base = {name: fixed.get(name, 0) for name in payoff.scope if name != decision.name}
        values, choices_by_row = {}, {}
        for row in rows(earlier):
            meter.step()
            settled = piecewise_integer_extremum(
                program, choices, name=decision.name, fixed=base | dict(zip(observed, row, strict=True)),
                maximize=decision.objective == "max", meter=meter,
            )
            if settled is None:
                return False
            value, assignment, witnessed = settled
            payoff_evaluations += witnessed
            values[row], choices_by_row[row] = value, assignment[decision.name]
        reserve(2 * count)
        store(_Factor(earlier, values))
        first = next(iter(choices_by_row.values()))
        if all(choice == first for choice in choices_by_row.values()):
            table_entries -= count - 1
            observed, choices_by_row = (), {(): first}
        rules[index] = FloorDecisionRule(decision.name, observed, MappingProxyType(choices_by_row))
        abstract_factors += 1
        largest_separator = max(largest_separator, len(earlier))
        return True

    def materialize(
        term: Code, needed: frozenset[str], positions: tuple[int, ...],
    ) -> FloorGameResult | None:
        nonlocal total, abstract_factors, payoff_evaluations, affine_checked, symmetry_reused_rows
        if term.head == "a number" and not term.parts and type(term.value) is int:
            meter.step()
            total = meter.check_value(total + meter.check_value(term.value))
            return None
        count = math.prod(sizes[position] for position in positions)
        compact = table_entries + count > max_table_entries
        program = OpenFloorProgram(term, payoff.scope)
        if compact:
            partition = classify_floor_program(
                program,
                {name: domains[position_by_name[name]] if name in needed else (fixed.get(name, 0),)
                 for name in payoff.scope},
                fuel=max(1, meter.limit - meter.used), max_cells=1, integer_bits=integer_bits,
            )
            meter.step(partition.steps)
            if partition.complete and len(partition.counts) == 1:
                total = meter.check_value(total + partition.counts[0][0])
                abstract_factors += 1
                return None
            if can_store_policy and not affine_checked:
                affine_checked = True
                affine = affine_extremizing_assignment(payoff, domain_by_name, objectives, meter=meter)
                if affine is not None:
                    return whole_result(*affine, witnessed=1)
            # A variable that appears in just this factor can be eliminated
            # without analyzing the rest of the payoff or its turn order.
            if len(decisions) > 1 and len(positions) == 1:
                index, = positions
                decision = decisions[index]
                choices = domains[index]
                if uses[decision.name] == 1 and isinstance(choices, (range, IntegerProgressions)):
                    settled = piecewise_integer_extremum(
                        OpenFloorProgram(term, payoff.scope), choices,
                        name=decision.name,
                        fixed={name: fixed.get(name, 0) for name in payoff.scope if name != decision.name},
                        maximize=decision.objective == "max", meter=meter,
                    )
                    if settled is not None:
                        value, assignment, witnessed = settled
                        total = meter.check_value(total + value)
                        independent_choices[index] = assignment[decision.name]
                        payoff_evaluations += witnessed
                        abstract_factors += 1
                        return None
            if can_store_policy:
                extreme = monotone_extremizing_assignment(payoff, domain_by_name, objectives, meter=meter)
                if extreme is None and len(decisions) > 1:
                    extreme = separable_polynomial_assignment(payoff, domain_by_name, objectives, meter=meter)
                if extreme is None and len(positions) > 1:
                    extreme = monotone_extremizing_assignment(
                        payoff, domain_by_name, objectives, meter=meter, normalise=True,
                    )
                if extreme is not None:
                    return whole_result(*extreme, witnessed=1)
                if len(decisions) == 1 and isinstance(domains[0], (range, IntegerProgressions)):
                    piecewise = piecewise_integer_extremum(
                        payoff, domains[0], maximize=objectives[names[0]], meter=meter,
                    )
                    if piecewise is not None:
                        return whole_result(*piecewise)
            if len(positions) > 1 and reduce_last_axis(program, positions):
                return None
            if len(positions) <= 1 or count > meter.limit - meter.used:
                raise FloorResourceLimit("the payoff factor could not be reduced and exceeds its entry budget")
        table: dict[_FactorKey, int] = {}
        input_names = tuple(names[index] for index in positions)
        rotations, reflections = proved_payoff_symmetries(
            program,
            {name: domain_by_name[name] if name in needed else frozenset({fixed.get(name, 0)})
             for name in payoff.scope},
            input_names, meter=meter,
        )

        def evaluate(row: tuple[int, ...]) -> int:
            nonlocal payoff_evaluations
            assignment = fixed | dict(zip(input_names, row, strict=True))
            outcome = run(term, tuple(assignment.get(name, 0) for name in reversed(payoff.scope)), meter=meter)
            payoff_evaluations += 1
            if type(outcome) is not int:
                raise Stuck("the payoff factor does not have an integer value")
            return outcome

        if compact or reflections:
            representatives = payoff_representatives(rotations, len(positions), reflections=reflections, meter=meter)
            if not representatives.has_reuse:
                raise FloorResourceLimit("no proved symmetry compresses the payoff factor within its entry budget")

            def evaluate_once(row: tuple[int, ...]) -> int:
                reserve(1)
                return evaluate(row)

            # Variable elimination must visit these rows to produce a policy.
            # Compute each orbit when first needed and keep just one payoff.
            buckets[positions[-1]].append(_Factor(positions, table, representatives, evaluate_once))
            return None

        reserve(count)
        for row in rows(positions):
            meter.step()
            if row in table:
                symmetry_reused_rows += 1
                continue
            outcome = evaluate(row)
            for image in payoff_orbit(row, rotations, meter=meter):
                table[image] = outcome
        store(_Factor(positions, table))
        return None

    parents = list(range(len(decisions)))

    def component(position: int) -> int:
        while (parent := parents[position]) != position:
            meter.step()
            parents[position] = parents[parent]
            position = parents[position]
        return position

    phase = "compiling the payoff"
    try:
        terms = _payoff_factors(payoff, frozenset(fixed), position_by_name, sizes, max_table_entries, meter)
        uses = Counter(name for _, needed in terms for name in needed)
        scheduled: dict[int | None, list[tuple[Code, frozenset[str], tuple[int, ...]]]] = {}
        for term, needed in terms:
            meter.step(len(needed))
            positions = tuple(sorted(position_by_name[name] for name in needed))
            last = positions[-1] if positions else None
            scheduled.setdefault(last, []).append((term, needed, positions))
            if last is not None:
                root = component(last)
                for position in positions[:-1]:
                    parents[component(position)] = root

        for term, needed, positions in scheduled.pop(None, ()):
            result = materialize(term, needed, positions)
            if result is not None:
                return result

        components: dict[int, list[int]] = {}
        for index in range(len(decisions) - 1, origin - 1, -1):
            components.setdefault(component(index), []).append(index)
        # A factor can move between decisions in its own component only.
        # Independent extrema add even when the corresponding turns interleave.
        # Match inexpensive shapes first, so a unique component incurs no
        # extra program transport or domain comparison.
        def shape(indices: Sequence[int]) -> tuple:
            return tuple((decisions[index].objective, sizes[index], len(scheduled.get(index, ()))) for index in indices)

        shapes = Counter(shape(indices) for indices in components.values())
        certified: dict[tuple, tuple[tuple[int, ...], int]] = {}

        def literal_profile(indices: Sequence[int]) -> frozenset | None:
            # A cheap necessary condition for the exact normalized identity:
            # renamed free reads can change their indices, but node kinds and
            # literal multiplicities cannot. Avoid transporting unlike terms.
            profile: Counter[tuple[str, int | None]] = Counter()
            terms = [term for index in indices for term, _, _ in scheduled.get(index, ())]
            while terms:
                meter.step()
                term = terms.pop()
                if term.value is not None and type(term.value) is not int:
                    return None
                literal = None if term.head == "the one it was given" else term.value
                profile[term.head, literal] += 1
                terms.extend(term.parts)
            return frozenset(profile.items()) if profile else None

        candidates = {}
        for indices in components.values():
            kind = shape(indices)
            if shapes[kind] > 1 and (profile := literal_profile(indices)) is not None:
                candidates[indices[0]] = (kind, profile)
        repeated = Counter(candidates.values())

        def component_identity(indices: Sequence[int], *, leaf: bool = False) -> tuple | None:
            axes = tuple(reversed(indices))
            variable_scope = tuple(names[index] for index in axes)
            owners = indices[:1] if leaf else indices
            terms = [term for index in owners for term, _, _ in scheduled.get(index, ())]
            if not terms:
                return None
            # Include fixed observations that the component actually reads
            # in the normalized scope. Their identities can change; their
            # exact values and relative positions must agree.
            used = frozenset(name for term in terms for name in floor_input_dependencies(term, payoff.scope, meter))
            held = tuple(name for name in payoff.scope if name in used and name in fixed)
            scope = (*variable_scope, *held)
            term_keys = []
            for term in terms:
                normalized = reorder_floor_inputs(OpenFloorProgram(term, payoff.scope), scope,
                                                  meter=meter, omit_unused=True)
                key = commutative_floor_key(normalized.code, meter=meter)
                if key is None:
                    return None
                term_keys.append(key)
            meter.step(sum(_axis_work(domains[index]) for index in axes) + len(held))
            return (tuple((decisions[index].objective, domains[index]) for index in axes),
                    tuple(fixed[name] for name in held), tuple(term_keys))

        for indices in components.values():
            phase = "checking an independent component"
            candidate = candidates.get(indices[0])
            key = component_identity(indices) if candidate is not None and repeated[candidate] > 1 else None
            if key is not None and (known := certified.get(key)) is not None:
                prior, value = known
                names_here = {names[old]: names[new] for old, new in zip(prior, indices, strict=True)}
                for old, new in zip(prior, indices, strict=True):
                    rule = rules[old]
                    meter.step(1 + len(rule.observes))
                    reserve(len(rule.choices))
                    rules[new] = FloorDecisionRule(names[new], tuple(names_here[name] for name in rule.observes), rule.choices)
                    scheduled.pop(new, None)
                total = meter.check_value(total + value)
                component_reuses += 1
                continue
            before = total
            # A decision made last in every term where it occurs
            # can be eliminated conditional on *every* earlier input. If
            # another leaf has the very same boundary and computation, reuse
            # this conditional table and policy. The boundary is eliminated
            # later, exactly once, after summing all its contributions.
            leaf_shapes = {}
            for index in indices:
                owned = scheduled.get(index)
                if owned and uses[names[index]] == len(owned):
                    boundary = tuple(sorted({p for _, _, positions in owned for p in positions if p != index}))
                    if boundary:
                        leaf_shapes[index] = boundary, decisions[index].objective, sizes[index], len(owned)
            occurrences = Counter(leaf_shapes.values())
            reduced: dict[tuple, tuple[int, _Factor | int]] = {}
            for index in indices:
                phase = f"reading payoffs for {names[index]}"
                leaf_key = None
                kind = leaf_shapes.get(index)
                if kind and occurrences[kind] > 1 and not buckets[index]:
                    identity = component_identity((index, *reversed(kind[0])), leaf=True)
                    if identity is not None:
                        leaf_key = kind[0], identity
                if leaf_key is not None and (prior_leaf := reduced.get(leaf_key)) is not None:
                    prior_index, contribution = prior_leaf
                    prior_rule = rules[prior_index]
                    meter.step(1 + len(prior_rule.observes))
                    reserve(len(prior_rule.choices))
                    rules[index] = FloorDecisionRule(names[index], prior_rule.observes, prior_rule.choices)
                    if isinstance(contribution, _Factor):
                        contribution.multiplicity += 1
                    else:
                        total = meter.check_value(total + contribution)
                    conditional_reuses += 1
                    scheduled.pop(index)
                    continue
                before_materializing = total
                for term, needed, positions in scheduled.pop(index, ()):
                    result = materialize(term, needed, positions)
                    if result is not None:
                        return result
                decision = decisions[index]
                phase = f"eliminating {decision.name}"
                meter.step()
                bucket = buckets[index]
                if not bucket:
                    if index in rules:
                        continue
                    reserve(1)
                    selected = independent_choices.get(index)
                    if selected is None:
                        selected = next(iter(_ordered(domains[index])))
                    rules[index] = FloorDecisionRule(decision.name, (), MappingProxyType({(): selected}))
                    continue
                earlier = tuple(sorted({position for factor in bucket for position in factor.positions if position != index}))
                largest_separator = max(largest_separator, len(earlier))
                count = math.prod(sizes[position] for position in earlier)
                reserve(2 * count)
                values = {}
                picked = {}
                choose = max if decision.objective == "max" else min
                for row in rows(earlier):
                    assignment = dict(zip(earlier, row, strict=True))
                    options = _ordered(domains[index])

                    def scored(options: Iterable[int] = options, assignment: dict[int, int] = assignment,
                               bucket: list[_Factor] = bucket, index: int = index) -> Iterable[tuple[int, int]]:
                        nonlocal reduction_rows
                        for action in options:
                            meter.step(len(bucket))
                            assignment[index] = action
                            amount = sum(
                                factor.multiplicity * factor.read(tuple(assignment[p] for p in factor.positions), meter=meter)
                                for factor in bucket
                            )
                            reduction_rows += 1
                            yield meter.check_value(amount), action

                    values[row], picked[row] = choose(scored(), key=lambda pair: pair[0])
                for factor in bucket:
                    table_entries -= len(factor.values)
                    if factor.representatives is not None:
                        symmetry_reused_rows += math.prod(sizes[position] for position in factor.positions) - len(factor.values)
                bucket.clear()
                total_before_reduction = total
                # If materialization sent a constant straight to total,
                # this table alone would not represent the full contribution.
                contribution = store(_Factor(earlier, values))
                if leaf_key is not None and total_before_reduction == before_materializing:
                    reduced[leaf_key] = (index, contribution)
                observes = tuple(names[position] for position in earlier)
                first = next(iter(picked.values()))
                if all(value == first for value in picked.values()):
                    table_entries -= len(picked) - 1
                    observes, picked = (), {(): first}
                rules[index] = FloorDecisionRule(decision.name, observes, MappingProxyType(picked))
                del values, picked
            value = total - before
            if key is not None and value.bit_length() <= integer_bits:
                # The solved component's immutable policy already belongs
                # to the current proof. Keep only its local identity and value.
                certified[key] = (tuple(indices), value)

    except (FloorResourceLimit, OutOfFuel, Stuck) as exc:
        return FloorGameResult(None, (), leaves, payoff_evaluations, abstract_factors, reduction_rows, meter.used,
                               peak_table_entries, largest_separator, f"{phase}: {exc}", decisions, payoff, observed_prefix,
                               symmetry_reused_rows, component_reuses, conditional_reuses)
    policy = tuple(rules[index] for index in range(origin, len(decisions)))
    return FloorGameResult(total, policy, leaves, payoff_evaluations, abstract_factors, reduction_rows, meter.used,
                           peak_table_entries, largest_separator, None, decisions, payoff, observed_prefix,
                           symmetry_reused_rows, component_reuses, conditional_reuses)



@dataclass(frozen=True, slots=True)
class FloorTurnProof:
    """An exact value and first decision for the declared, observed position."""

    value: int | None
    next_action: tuple[str, int] | None
    work: int
    evaluated: int
    visited: int
    reason: str | None = None
    symbolic_coverage: bool = False
    equivalent_positions_reused: int = 0


def prove_floor_turn(
    game: FloorGameResult, *, fuel: int, integer_bits: int = 4096, max_cache_entries: int = 1024,
) -> FloorTurnProof:
    """Search only the remaining turn when the full policy exceeds memory.

    Alpha-beta can skip branches only after proving the payoff defined for
    every admitted continuation. If an abstract branch remains open, prove
    definedness by evaluating every continuation that survives observation.
    The same meter governs both forms of evidence.
    """
    meter = _Meter(fuel, integer_bits=integer_bits)
    origin = len(game.observed_prefix)
    depth = len(game.decisions) - origin
    domains = {decision.name: integer_choices(decision.choices) for decision in game.decisions}
    indices = {decision.name: position for position, decision in enumerate(game.decisions)}
    outcome_order = tuple(indices[name] for name in reversed(game.payoff.scope))
    evaluated = visited = 0

    def follow(prefix: tuple[int, ...], action: int) -> tuple[int, ...]:
        nonlocal visited
        meter.step()
        visited += 1
        return (*prefix, action)

    def payoff(prefix: tuple[int, ...], remaining: int) -> int | None:
        nonlocal evaluated
        if remaining:
            return None
        value = run(game.payoff.code, tuple(prefix[index] for index in outcome_order), meter=meter)
        evaluated += 1
        if type(value) is not int:
            raise Stuck("the payoff is not an integer")
        return value

    try:
        if depth == 0:
            value = payoff(game.observed_prefix, 0)
            return FloorTurnProof(value, None, meter.used, evaluated, visited)
        bounds = bound_integer_floor_program(game.payoff, domains, meter=meter)
        symbolic_coverage = bounds is not None
        if not symbolic_coverage and game.possible_sequences > meter.limit - meter.used:
            return FloorTurnProof(None, None, meter.used, evaluated, visited,
                                  "definedness needs more continuation checks than the remaining fuel allows")
        root_bound = None
        if bounds is not None:
            lower, upper = bounds
            root_bound = upper if game.decisions[len(game.observed_prefix)].objective == "max" else lower
        representatives = None

        def discover_reuse() -> None:
            nonlocal representatives
            free = tuple(decision.name for decision in game.decisions[origin:])
            generators, reflections = proved_payoff_symmetries(game.payoff, domains, free, meter=meter)
            representatives = payoff_representatives(generators, len(free), reflections=reflections, meter=meter)

        first_action: int | None = None
        attempted = False

        def key_for(prefix: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
            nonlocal first_action, attempted
            # An attained root bound can settle the turn on its very first
            # action. Let that branch finish without spending on a proof
            # of equivalent histories that the search may never need.
            if not attempted:
                action = prefix[origin]
                if first_action is None or action == first_action:
                    first_action = action
                    return None
                attempted = True
                discover_reuse()
            if representatives is None or not representatives.has_reuse:
                return None
            canonical, phases = representatives.key(prefix[origin:], meter=meter)
            return (*prefix[:origin], *canonical), phases

        reuse = symbolic_coverage and max_cache_entries > 0 and depth > 1
        found = search_choices(
            game.observed_prefix,
            legal=lambda prefix: _ordered(domains[game.decisions[len(prefix)].name]),
            follow=follow,
            maximizing=lambda prefix: game.decisions[len(prefix)].objective == "max",
            evaluate=payoff, maximum_depth=depth, initial_depth=depth,
            cache_entries=max_cache_entries if reuse else 0, value_key=key_for if reuse else None,
            allow_pruning=symbolic_coverage, root_value_bound=root_bound,
        )
    except (FloorResourceLimit, OutOfFuel, Stuck) as exc:
        return FloorTurnProof(None, None, meter.used, evaluated, visited, str(exc))
    if type(found.value) is not int or found.action is None or found.depth != depth:
        return FloorTurnProof(None, None, meter.used, evaluated, visited, "no complete search at the required depth")
    return FloorTurnProof(found.value, (game.decisions[len(game.observed_prefix)].name, found.action),
                          meter.used, evaluated, visited, symbolic_coverage=symbolic_coverage,
                          equivalent_positions_reused=found.reused)
