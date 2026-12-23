"""Discover and check behavior-preserving classes in a finite observed world."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.runtime.chat_delivery_journal import canonical_request_hash

if TYPE_CHECKING:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory

FINITE_STATE_LIMIT = 1024
_LEGACY_SCHEMA = "aura.finite_state_abstraction.v1"
_RECEIPT_SCHEMA = "aura.finite_state_abstraction.v2"
_RECEIPT_FIELDS = {
    "schema", "status", "world_sha256", "class_by_state", "classes", "states",
    "outcomes", "optimal_actions", "start_class",
}


class FiniteStateObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    observation: str = Field(max_length=256)
    owner: Literal["hers", "against"] = "hers"
    terminal: int | None = Field(default=None, ge=-1, le=1)
    transitions: dict[str, str] = Field(default_factory=dict, max_length=32)


class FiniteObservationWorld(BaseModel):
    """A complete deterministic observation for each listed state."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    states: dict[str, FiniteStateObservation] = Field(min_length=1, max_length=FINITE_STATE_LIMIT)
    start: str

    def checked(self) -> dict[str, FiniteStateObservation]:
        states = self.states
        if self.start not in states:
            raise ValueError("the starting state is absent from the observed world")
        for name, state in states.items():
            if not name or len(name) > 128:
                raise ValueError("each observed state needs a bounded persistent identity")
            if state.terminal is not None and state.transitions:
                raise ValueError("a terminal observation cannot have outgoing actions")
            if any(not action or len(action) > 128 or target not in states for action, target in state.transitions.items()):
                raise ValueError("every action needs an identity and an observed successor")
        return states


class FiniteActionProgram(BaseModel):
    """A word of declared operations, composed in order and repeated exactly."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    steps: list[str] = Field(max_length=64)
    repeat: int = Field(default=1, ge=0, lt=1 << 256)


class FiniteCompositionCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    source: FiniteActionProgram
    target: FiniteActionProgram
    comparison: Literal["final", "checkpoints"] = "final"


def _composed_effect(
    representatives: tuple[FiniteStateObservation, ...], partition: Mapping[str, int],
    program: FiniteActionProgram,
) -> dict[int, int]:
    declared = {action for state in representatives for action in state.transitions}
    unknown = set(program.steps) - declared
    if unknown:
        raise ValueError(f"the program uses undeclared operations: {sorted(unknown)!r}")

    identity = {index: index for index in range(len(representatives))}
    if not program.repeat or not program.steps:
        return identity

    def then(left: dict[int, int], right: dict[int, int]) -> dict[int, int]:
        return {start: right[middle] for start, middle in left.items() if middle in right}

    operations = {
        action: {index: partition[row.transitions[action]] for index, row in enumerate(representatives)
                 if action in row.transitions}
        for action in set(program.steps)
    }
    power = identity
    for action in program.steps:
        power = then(power, operations[action])
    # A missing entry is an unavailable composition and remains missing under squaring.
    result = identity
    repetitions = program.repeat
    while repetitions:
        if not power:
            return {}
        if repetitions & 1:
            result = then(result, power)
            if not result:
                return {}
        repetitions >>= 1
        if repetitions:
            power = then(power, power)
    return result


def _checkpoint_limits(
    source: Mapping[int, int], target: Mapping[int, int], target_to_source: tuple[int, ...],
) -> dict[int, tuple[int, int]]:
    """Find the first divergence or common stop from each class in one graph traversal."""
    predecessors: dict[int, list[int]] = defaultdict(list)
    limits = {}
    for origin, source_start in enumerate(target_to_source):
        target_end = target.get(origin)
        if target_end is None or source.get(source_start) != target_to_source[target_end]:
            limits[origin] = (1, origin)
        else:
            predecessors[target_end].append(origin)
    pending = deque(limits)
    while pending:
        origin = pending.popleft()
        steps, boundary = limits[origin]
        for prior in predecessors[origin]:
            limits[prior] = (steps + 1, boundary)
            pending.append(prior)
    return limits


def _check_composition(
    check: FiniteCompositionCheck,
    source_classes: Mapping[str, int], source_rows: tuple[FiniteStateObservation, ...],
    target_classes: Mapping[str, int], target_rows: tuple[FiniteStateObservation, ...],
    target_to_source: tuple[int, ...], transfer_sha256: str,
) -> dict[str, Any]:
    """Compare final effects, optionally at every corresponding block boundary."""
    checkpoints = check.comparison == "checkpoints"
    if checkpoints and check.source.repeat != check.target.repeat:
        raise ValueError("checkpoint comparison requires the same number of blocks in both programs")
    source_program = check.source.model_copy(update={"repeat": 1}) if checkpoints else check.source
    target_program = check.target.model_copy(update={"repeat": 1}) if checkpoints else check.target
    source_effect = _composed_effect(source_rows, source_classes, source_program)
    target_effect = _composed_effect(target_rows, target_classes, target_program)
    limits = _checkpoint_limits(source_effect, target_effect, target_to_source) if checkpoints else {}
    applicable, blocked = 0, 0
    counterexample = None
    for state, start in target_classes.items():
        before = target_to_source[start]
        boundary = start
        checkpoint = None
        if checkpoints:
            limit = limits.get(start)
            if limit is None or check.source.repeat < limit[0]:
                applicable += 1
                continue
            checkpoint, boundary = limit
        source_after = source_effect.get(target_to_source[boundary])
        end = target_effect.get(boundary)
        target_after = target_to_source[end] if end is not None else None
        if source_after != target_after:
            if counterexample is None or (checkpoint is not None and checkpoint < counterexample["checkpoint"]):
                counterexample = {"target_state": state, "source_start_class": before,
                                  "source_after_class": source_after, "target_after_class_in_source": target_after}
                if checkpoint is not None:
                    counterexample.update(checkpoint=checkpoint, source_class_before_checkpoint=target_to_source[boundary])
        elif source_after is None:
            blocked += 1
        else:
            applicable += 1
    result = {
        "schema": "aura.finite_composition.v1",
        "status": "refuted" if counterexample else "proved" if applicable else "unresolved",
        "programs": check.model_dump(mode="json", exclude=set() if checkpoints else {"comparison"}),
        "transfer_sha256": transfer_sha256,
        "states_checked": len(target_classes),
        "applicable_states": applicable,
        "blocked_states": blocked,
        "counterexample": counterexample,
    }
    return {**result, "receipt_sha256": canonical_request_hash(result)}


def _facts(state: FiniteStateObservation) -> tuple[str, str, int | None]:
    return state.observation, state.owner, state.terminal


def _signature(state: FiniteStateObservation, classes: Mapping[str, int]) -> tuple:
    choices = tuple((action, classes[target]) for action, target in sorted(state.transitions.items()))
    return _facts(state), choices


def _group(signatures: Mapping[str, tuple]) -> dict[str, int]:
    names: dict[tuple, int] = {}
    return {state: names.setdefault(signature, len(names)) for state, signature in signatures.items()}


def _stable_classes(
    states: Mapping[str, FiniteStateObservation], called: Callable[[str, str], str] | None = None,
) -> dict[str, int]:
    """Split by incoming actions to the current classes, visiting smaller parts next.

    ``called`` gives the name an action goes by in a state. Actions that go by one name there are told apart only by
    how many of them lead to each class, so what is found holds whatever each of them is really called.
    """
    partition = _group({name: _facts(states[name]) for name in sorted(states)})
    blocks: list[set[str]] = [set() for _ in set(partition.values())]
    incoming: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for name, row in states.items():
        blocks[partition[name]].add(name)
        for action, successor in row.transitions.items():
            incoming[successor].append((action if called is None else called(name, action), name))
    pending = deque(range(len(blocks)))
    while pending:
        predecessors: dict[str, Counter[str]] = defaultdict(Counter)
        for destination in blocks[pending.popleft()]:
            for action, source in incoming.get(destination, ()):
                predecessors[action][source] += 1
        for sources in predecessors.values():
            touched: dict[int, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
            for source, times in sources.items():
                touched[partition[source]][times].add(source)
            for group, by_times in touched.items():
                for smaller in _all_but_the_largest(blocks[group], list(by_times.values())):
                    blocks[group].difference_update(smaller)
                    new_group = len(blocks)
                    blocks.append(smaller)
                    for source in smaller:
                        partition[source] = new_group
                    # An already queued group keeps its place with the largest part.
                    # Once a previous splitter was processed, its smaller parts
                    # suffice to distinguish the new blocks.
                    pending.append(new_group)
    renumbered: dict[int, int] = {}
    return {name: renumbered.setdefault(group, len(renumbered)) for name, group in partition.items()}


def _all_but_the_largest(block: set[str], parts: list[set[str]]) -> list[set[str]]:
    """The parts to take out of a block: those given and whatever they leave, without the largest."""
    left = len(block) - sum(map(len, parts))
    parts.sort(key=len)
    if left >= len(parts[-1]):
        return parts
    return [*parts[:-1], *([block.difference(*parts)] if left else [])]


def _checked_representatives(
    states: Mapping[str, FiniteStateObservation], partition: Mapping[str, int],
) -> tuple[FiniteStateObservation, ...]:
    if set(partition) != set(states) or any(type(index) is not int for index in partition.values()):
        raise ValueError("the abstraction must cover every observed state")
    if set(partition.values()) != set(range(len(set(partition.values())))):
        raise ValueError("abstract class identities must be contiguous")
    by_class: dict[int, tuple[FiniteStateObservation, tuple]] = {}
    for name, group in partition.items():
        member = states[name]
        signature = _signature(member, partition)
        _, expected = by_class.setdefault(group, (member, signature))
        if signature != expected:
            raise ValueError("an abstract class changes an observation, action or successor")
    return tuple(by_class[index][0] for index in range(len(by_class)))


Outcome = tuple[int, int]


def _checked_policy(
    quotient: tuple[FiniteStateObservation, ...], partition: Mapping[str, int], outcomes: list[Outcome],
    *, row_classes: tuple[int, ...] | None = None,
) -> list[list[str]]:
    """Check outcome and distance obligations by inspecting each class's outgoing actions."""
    policy = []
    row_outcomes = outcomes if row_classes is None else [outcomes[index] for index in row_classes]
    for row, (score, distance) in zip(quotient, row_outcomes, strict=True):
        if row.terminal is not None:
            if (score, distance) != (row.terminal, 0):
                raise ValueError("a terminal class has the wrong outcome or distance")
            policy.append([])
            continue
        own = 1 if row.owner == "hers" else -1
        reachable = {action: outcomes[partition[target]] for action, target in row.transitions.items()}
        best_rank = max((own * value for value, _ in reachable.values()), default=0)
        if own * score != best_rank:
            raise ValueError("an outcome disagrees with its successor outcomes")
        if not score:
            if distance != -1:
                raise ValueError("a nonterminal draw has no certified terminal distance")
            policy.append(sorted(action for action, (value, _) in reachable.items() if not value))
            continue
        matching = {action: length for action, (value, length) in reachable.items() if value == score}
        end = min(matching.values()) if score == own else max(matching.values())
        # A claimed win or loss must have a strictly decreasing path to a
        # terminal. The time recurrence excludes circular outcome claims.
        if end < 0 or distance != end + 1:
            raise ValueError("a forced outcome has no matching verified distance")
        policy.append(sorted(action for action, length in matching.items() if length == end))
    return policy


def _receipt(
    world: FiniteObservationWorld, partition: dict[str, int], outcomes: list[Outcome], policy: list[list[str]],
    *, parent: str | None = None,
) -> dict[str, Any]:
    result = {
        "schema": _RECEIPT_SCHEMA, "status": "proved",
        "world_sha256": canonical_request_hash(world.model_dump(mode="json")),
        "class_by_state": partition, "classes": len(outcomes), "states": len(partition),
        "outcomes": outcomes, "optimal_actions": policy,
        "start_class": partition[world.start],
    }
    if parent is not None:
        result["reused_from"] = parent
    return {**result, "receipt_sha256": canonical_request_hash(result)}


def abstract_finite_world(
    world: FiniteObservationWorld, *, memory: FiniteOutcomeMemory | None = None, retain_outcomes: bool = True,
) -> dict[str, Any]:
    """Refine a partition, independently check its transitions, and solve its quotient."""
    from core.cognition.what_a_small_world_comes_to import worked_out_by_number

    snapshot = FiniteObservationWorld.model_validate(world.model_dump(mode="json"))
    states = snapshot.checked()
    partition = _stable_classes(states)
    quotient = _checked_representatives(states, partition)
    boundary = memory.boundary(snapshot, partition) if memory is not None else {}
    if len(boundary) == len(quotient):
        outcomes = [boundary[i] for i in range(len(quotient))]
    else:
        solved = worked_out_by_number(
            len(quotient), quotient.__getitem__, lambda row: (partition[target] for target in row.transitions.values()),
            lambda row: row.terminal, lambda row: row.owner, checked_boundary=boundary,
        )
        if not solved.complete:
            raise ValueError("the quotient did not settle on the declared transition model")
        outcomes = list(zip(map(int, solved.forced), map(int, solved.turns), strict=True))
    receipt = _receipt(snapshot, partition, outcomes, _checked_policy(quotient, partition, outcomes))
    if memory is not None and retain_outcomes:
        memory.keep(snapshot, receipt)
    return receipt


def _outcome_signature(row: FiniteStateObservation, groups: Mapping[str, int]) -> tuple:
    return row.owner, row.terminal, tuple(sorted({groups[target] for target in row.transitions.values()}))


def _outcome_partition(states: dict[str, FiniteStateObservation]) -> dict[str, int]:
    """Refine only the states whose option sets can have changed after a split."""
    groups = _group({name: (row.owner, row.terminal) for name, row in states.items()})
    incoming: dict[str, list[str]] = defaultdict(list)
    population = [0] * len(set(groups.values()))
    signatures: list[tuple | None] = [None] * len(population)
    for name, row in states.items():
        population[groups[name]] += 1
        for target in set(row.transitions.values()):
            incoming[target].append(name)

    dirty = set(states)
    while dirty:
        # Read all dirty signatures in the same partition before creating
        # new classes. An unchanged member still has its previous signature.
        touched: dict[int, dict[tuple, list[str]]] = defaultdict(dict)
        for name in dirty:
            options = _outcome_signature(states[name], groups)
            touched[groups[name]].setdefault(options, []).append(name)
        dirty.clear()
        for group, buckets in touched.items():
            keep = signatures[group]
            if sum(map(len, buckets.values())) == population[group]:
                keep = max(buckets, key=lambda key: len(buckets[key]))
                signatures[group] = keep
            buckets.pop(keep, None)
            for signature, moved in buckets.items():
                new_group = len(population)
                population.append(len(moved))
                population[group] -= len(moved)
                signatures.append(signature)
                for name in moved:
                    groups[name] = new_group
                    dirty.update(incoming.get(name, ()))
    stable: dict[int, int] = {}
    return {name: stable.setdefault(group, len(stable)) for name, group in groups.items()}


def _check_outcome_partition(
    states: dict[str, FiniteStateObservation], groups: dict[str, int],
) -> tuple[FiniteStateObservation, ...]:
    if (states.keys() != groups.keys()
            or any(type(group) is not int for group in groups.values())
            or set(groups.values()) != set(range(len(set(groups.values()))))):
        raise ValueError("each observed state needs one bounded, contiguous outcome class")
    witnesses: dict[int, tuple[FiniteStateObservation, tuple]] = {}
    for name, row in states.items():
        signature = _outcome_signature(row, groups)
        _, expected = witnesses.setdefault(groups[name], (row, signature))
        if expected != signature:
            raise ValueError("a class changes an owner, terminal value or available successor class")
    return tuple(witnesses[index][0] for index in range(len(witnesses)))


def _outcome_certificate(
    world: FiniteObservationWorld, groups: dict[str, int], outcomes: list[Outcome], *, parent: str | None = None,
) -> dict[str, Any]:
    states = world.checked()
    actions = _checked_policy(tuple(states.values()), groups, outcomes, row_classes=tuple(groups[name] for name in states))
    body = {
        "schema": "aura.finite_outcome_abstraction.v1", "status": "proved",
        "world_sha256": canonical_request_hash(world.model_dump(mode="json")),
        "classes": len(outcomes), "states": len(states), "class_by_state": groups,
        "outcomes": [list(outcome) for outcome in outcomes],
        "start_class": groups[world.start], "optimal_actions_by_state": dict(zip(states, actions, strict=True)),
    }
    if parent is not None:
        body["reused_from"] = parent
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def abstract_finite_outcomes(
    world: FiniteObservationWorld, *, memory: FiniteOutcomeMemory | None = None,
) -> dict[str, Any]:
    """Solve a behavioral quotient while recovering legal choices in every original state."""
    snapshot = FiniteObservationWorld.model_validate(world.model_dump(mode="json"))
    states = dict(sorted(snapshot.checked().items()))
    groups = _outcome_partition(states)
    return _solve_outcome_partition(snapshot, states, groups, memory=memory)


def _solve_outcome_partition(
    world: FiniteObservationWorld, states: dict[str, FiniteStateObservation], groups: dict[str, int],
    *, memory: FiniteOutcomeMemory | None = None,
) -> dict[str, Any]:
    from core.cognition.what_a_small_world_comes_to import worked_out_by_number

    quotient = _check_outcome_partition(states, groups)
    boundary = memory.boundary(world, groups) if memory is not None else {}
    if len(boundary) == len(quotient):
        outcomes = [boundary[i] for i in range(len(quotient))]
    else:
        solved = worked_out_by_number(
            len(quotient), quotient.__getitem__, lambda row: _outcome_signature(row, groups)[-1],
            lambda row: row.terminal, lambda row: row.owner, checked_boundary=boundary,
        )
        if not solved.complete:
            raise ValueError("the outcome quotient is incomplete")
        outcomes = list(zip(map(int, solved.forced), map(int, solved.turns), strict=True))
    receipt = _outcome_certificate(world, groups, outcomes)
    if memory is not None:
        memory.keep(world, receipt)
    return receipt


type _FeatureRows = Annotated[
    dict[str, Annotated[dict[str, Annotated[str, Field(max_length=128)]], Field(max_length=12)]],
    Field(max_length=FINITE_STATE_LIMIT),
]


class FiniteOutcomeRefinement(BaseModel):
    """Ask which observed differences a proposed state abstraction must retain."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    candidate_classes: dict[str, str] = Field(default_factory=dict, max_length=FINITE_STATE_LIMIT)
    max_rounds: int = Field(default=FINITE_STATE_LIMIT, ge=0, le=FINITE_STATE_LIMIT)
    features: _FeatureRows | None = None
    feature_costs: dict[str, Annotated[int, Field(ge=1, le=1_000_000_000)]] | None = Field(default=None, max_length=12)
    max_feature_trials: int = Field(default=128, ge=1, le=256)
    preserve: Literal["transitions", "value", "value and distance"] = "transitions"


def _first_disagreement(observed: dict[str, tuple], classes: dict[str, int]) -> tuple[str, str] | None:
    prior = {}
    for name, signature in observed.items():
        anchor = prior.setdefault(classes[name], name)
        if observed[anchor] != signature:
            return anchor, name
    return None


def _outcome_disagreement(observed: dict[str, tuple], classes: dict[str, int]) -> dict[str, Any] | None:
    pair = _first_disagreement(observed, classes)
    if pair is None:
        return None
    anchor, name = pair
    reason = next(field for field, old, new in zip(
        ("owner", "terminal", "successors"), observed[anchor], observed[name], strict=True,
    ) if old != new)
    owner, terminal, successors = observed[anchor]
    other_owner, other_terminal, other_successors = observed[name]
    return {"class": classes[name], "first": anchor, "second": name, "difference": reason,
            "first_observation": [owner, terminal, list(successors)],
            "second_observation": [other_owner, other_terminal, list(other_successors)]}


def _outcome_split(
    states: dict[str, FiniteStateObservation], classes: dict[str, int],
) -> tuple[dict[str, int], dict[str, Any] | None]:
    observed = {name: _outcome_signature(row, classes) for name, row in states.items()}
    refined = _group({name: (classes[name], *seen) for name, seen in observed.items()})
    return refined, _outcome_disagreement(observed, classes)


def _feature_names(world: FiniteObservationWorld, features: Mapping[str, Mapping[str, str]]) -> list[str]:
    if features.keys() != world.states.keys():
        raise ValueError("feature observations must cover the whole supplied world")
    names = sorted(features[world.start])
    if any(not name or len(name) > 128 for name in names) or any(sorted(row) != names for row in features.values()):
        raise ValueError("each state must supply the same bounded feature names")
    return names


def _consequences(certificate: Mapping[str, Any], preserve: str) -> dict[str, tuple[int, ...]]:
    width = 1 if preserve == "value" else 2
    return {name: tuple(certificate["outcomes"][group][:width]) for name, group in certificate["class_by_state"].items()}


def _ablate_finite_outcomes(
    world: FiniteObservationWorld, states: dict[str, FiniteStateObservation], features: dict[str, dict[str, str]],
    *, max_trials: int, preserve: str, feature_costs: Mapping[str, int] | None,
) -> dict[str, Any]:
    """Find a sufficient representation in order of count or declared cost."""
    names = _feature_names(world, features)
    witnesses: list[dict[str, Any]] = []
    body = {"schema": "aura.finite_outcome_ablation.v1", "feature_names": names,
            "world_sha256": canonical_request_hash(world.model_dump(mode="json")),
            "feature_sha256": canonical_request_hash(features), "counterexamples": witnesses}
    baseline = None
    consequences = {}
    if preserve != "transitions":
        baseline = _solve_outcome_partition(world, states, _outcome_partition(states))
        consequences = _consequences(baseline, preserve)
        body.update(schema="aura.finite_consequence_ablation.v1", preserves=preserve)
    subsets = (subset for size in range(len(names) + 1) for subset in combinations(names, size))
    cheaper_witnesses: list[frozenset[str]] = []
    excluded_by_witness = 0
    if feature_costs is not None:
        if feature_costs.keys() != set(names) or baseline is None:
            raise ValueError("every feature in a consequence readout needs one positive observation cost")
        subsets = iter(sorted(subsets, key=lambda subset: (sum(feature_costs[key] for key in subset), len(subset), subset)))
        body["feature_costs"] = dict(feature_costs)
    for subset in subsets:
        cost = sum(feature_costs[key] for key in subset) if feature_costs is not None else None
        if any(discriminators.isdisjoint(subset) for discriminators in cheaper_witnesses):
            excluded_by_witness += 1
            continue
        if len(witnesses) >= max_trials:
            if cost is not None:
                body.update(cost_lower_bound=cost, subsets_excluded_by_retained_counterexample=excluded_by_witness)
            return {**body, "status": "unresolved", "reason": "feature trial budget exhausted",
                    "next_subset": list(subset)}
        signatures = {name: tuple(features[name][key] for key in subset) for name in states}
        if baseline is None:
            classes = _group({name: (row.owner, row.terminal, *signatures[name]) for name, row in states.items()})
            observed = {name: _outcome_signature(row, classes) for name, row in states.items()}
            witness = _outcome_disagreement(observed, classes)
        else:
            classes = _group(signatures)
            pair = _first_disagreement(consequences, classes)
            witness = None
            if pair is not None:
                first, second = pair
                witness = {"first": first, "second": second, "same_features": list(signatures[first]),
                           "first_consequence": list(consequences[first]), "second_consequence": list(consequences[second])}
                if cost is not None:
                    discriminators = frozenset(key for key in names if features[first][key] != features[second][key])
                    cheaper_witnesses.append(discriminators)
                    witness["distinguishing_features"] = sorted(discriminators)
        if witness is not None:
            witnesses.append({"kept_features": list(subset), **witness})
            continue
        certificate = baseline if baseline is not None else _solve_outcome_partition(world, states, classes)
        if baseline is not None:
            readout = {signatures[name]: value for name, value in consequences.items()}
            body["readout"] = [{"features": list(signature), "consequence": list(value)}
                               for signature, value in sorted(readout.items())]
        if cost is not None:
            body.update(cost_lower_bound=cost, realized_cost=cost,
                        subsets_excluded_by_retained_counterexample=excluded_by_witness)
        body.update(status="proved", kept_features=list(subset), certificate=certificate)
        return {**body, "receipt_sha256": canonical_request_hash(body)}
    missing = "the outcome transitions" if preserve == "transitions" else preserve
    return {**body, "status": "unresolved", "reason": f"no tested feature subset preserved {missing}"}


def recheck_finite_feature_cost(spec: FiniteOutcomeRefinement, receipt: Mapping[str, Any]) -> bool:
    """Replay sufficiency and the lower bound without searching for counterexamples."""
    costs, features = spec.feature_costs, spec.features
    if costs is None or features is None or spec.preserve == "transitions":
        return False
    names = _feature_names(spec.world, features)
    body = dict(receipt)
    digest = body.pop("receipt_sha256", None)
    kept = body.get("kept_features")
    certificate = body.get("certificate")
    if (body.get("schema") != "aura.finite_consequence_ablation.v1" or body.get("status") != "proved"
            or body.get("preserves") != spec.preserve or costs.keys() != set(names) or body.get("feature_costs") != costs
            or body.get("feature_sha256") != canonical_request_hash(features)
            or body.get("world_sha256") != canonical_request_hash(spec.world.model_dump(mode="json"))
            or digest != canonical_request_hash(body)
            or not isinstance(kept, list) or any(type(key) is not str or key not in costs for key in kept)
            or kept != sorted(set(kept)) or not isinstance(certificate, dict)
            or not recheck_finite_outcomes(spec.world, certificate)):
        return False
    cost = sum(costs[key] for key in kept)
    if cost != body.get("cost_lower_bound") or cost != body.get("realized_cost"):
        return False
    consequences = _consequences(certificate, spec.preserve)
    readout: dict[tuple[str, ...], tuple[int, ...]] = {}
    for name, value in consequences.items():
        signature = tuple(features[name][key] for key in kept)
        if readout.setdefault(signature, value) != value:
            return False
    if body.get("readout") != [{"features": list(signature), "consequence": list(value)}
                               for signature, value in sorted(readout.items())]:
        return False
    rows = body.get("counterexamples")
    if not isinstance(rows, list) or len(rows) > 256:
        return False
    discriminators = []
    for row in rows:
        if not isinstance(row, dict):
            return False
        first, second = row.get("first"), row.get("second")
        if (type(first) is not str or type(second) is not str or first not in consequences or second not in consequences
                or consequences[first] == consequences[second]):
            return False
        separates = {key for key in names if features[first][key] != features[second][key]}
        if row.get("distinguishing_features") != sorted(separates):
            return False
        discriminators.append(separates)
    return all(any(pair.isdisjoint(subset) for pair in discriminators)
               for size in range(len(names) + 1) for subset in combinations(names, size)
               if sum(costs[key] for key in subset) < cost)


class FiniteConsequenceQuery(BaseModel):
    """Reuse a checked readout and ask only for observations that can change the answer."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    source: FiniteOutcomeRefinement
    receipt: dict[str, Any]
    observed: dict[str, Annotated[str, Field(max_length=128)]] = Field(default_factory=dict, max_length=12)
    max_analysis_states: int = Field(default=256, ge=1, le=4096)


def query_finite_consequence(spec: FiniteConsequenceQuery) -> dict[str, Any]:
    """Minimize worst-case observation cost within the certified source family."""
    if not recheck_finite_feature_cost(spec.source, spec.receipt):
        raise ValueError("the observation query needs a checked consequence readout with explicit costs")
    features = spec.source.features
    costs = spec.source.feature_costs
    assert features is not None and costs is not None
    if spec.observed.keys() - costs.keys():
        raise ValueError("the observed features must belong to the checked source family")
    consequences = _consequences(spec.receipt["certificate"], spec.source.preserve)
    members = tuple(sorted(name for name, row in features.items()
                           if all(row[key] == value for key, value in spec.observed.items())))
    alternatives = sorted({consequences[name] for name in members})
    body: dict[str, Any] = {
        "schema": "aura.finite_consequence_query.v1",
        "status": "unresolved", "source_receipt_sha256": spec.receipt["receipt_sha256"],
        "request_sha256": canonical_request_hash(spec.model_dump(mode="json")),
        "observed": dict(spec.observed), "possible_consequences": [list(value) for value in alternatives],
        "compatible_states": len(members),
    }
    if not alternatives:
        body["reason"] = "the readings match no state in the checked family"
    elif len(alternatives) == 1:
        body.update(status="proved", consequence=list(alternatives[0]), remaining_worst_case_cost=0)
    else:
        cache: dict[tuple[str, ...], tuple[int, str]] = {}

        def minimum(remaining: tuple[str, ...]) -> tuple[int, str]:
            if remaining in cache:
                return cache[remaining]
            if len({consequences[name] for name in remaining}) == 1:
                return 0, ""
            if len(cache) >= spec.max_analysis_states:
                raise TimeoutError("the observation analysis budget was exhausted")
            # Recursive calls strictly shrink the member set. Count the entry
            # now so branching and active recursive frames share the same cap.
            cache[remaining] = (0, "")
            eligible = []
            for key, price in sorted(costs.items()):
                groups: dict[str, list[str]] = defaultdict(list)
                for name in remaining:
                    groups[features[name][key]].append(name)
                if len(groups) > 1:
                    worst = max(minimum(tuple(group))[0] for group in groups.values())
                    eligible.append((price + worst, price, key))
            best, _, key = min(eligible)
            cache[remaining] = best, key
            return best, key

        try:
            cost, key = minimum(members)
        except TimeoutError as exc:
            body["reason"] = str(exc)
        else:
            body.update(
                reason="the checked consequences disagree under the current readings",
                next_observation={"kind": "measure_feature", "feature": key, "cost": costs[key]},
                remaining_worst_case_cost=cost,
            )
        body["analyzed_partitions"] = len(cache)
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def refine_finite_outcomes(spec: FiniteOutcomeRefinement) -> dict[str, Any]:
    """Check or split a coarse proposal and keep counterexamples to earlier versions."""
    world = FiniteObservationWorld.model_validate(spec.world.model_dump(mode="json"))
    states = dict(sorted(world.checked().items()))
    if spec.features is not None:
        if spec.candidate_classes:
            raise ValueError("supply either observed features or candidate classes")
        result = _ablate_finite_outcomes(world, states, spec.features,
                                        max_trials=spec.max_feature_trials, preserve=spec.preserve,
                                        feature_costs=spec.feature_costs)
        if spec.feature_costs is not None and result["status"] == "proved" and not recheck_finite_feature_cost(spec, result):
            raise ValueError("the minimum observation cost did not pass replay")
        return result
    if spec.preserve != "transitions" or spec.feature_costs is not None:
        raise ValueError("a consequence readout requires observed features")
    if spec.candidate_classes and spec.candidate_classes.keys() != states.keys():
        raise ValueError("a proposed class must cover each observed state")
    if any(not label or len(label) > 128 for label in spec.candidate_classes.values()):
        raise ValueError("every proposed class needs a bounded identity")
    classes = _group({name: (spec.candidate_classes.get(name, ""),) for name in states})
    witnesses = []
    for round_index in range(spec.max_rounds + 1):
        refined, witness = _outcome_split(states, classes)
        if witness is None:
            certificate = _solve_outcome_partition(world, states, classes)
            body = {"schema": "aura.finite_outcome_refinement.v1", "status": "proved",
                    "rounds": round_index, "counterexamples": witnesses, "certificate": certificate}
            return {**body, "receipt_sha256": canonical_request_hash(body)}
        witnesses.append(witness)
        if round_index == spec.max_rounds:
            return {"schema": "aura.finite_outcome_refinement.v1", "status": "unresolved",
                    "rounds": round_index, "counterexamples": witnesses, "class_by_state": classes}
        classes = refined
    raise AssertionError("each refinement must either settle or reach its round limit")


def recheck_finite_outcomes(world: FiniteObservationWorld, certificate: Mapping[str, Any]) -> bool:
    """Verify every local optimality and distance obligation without a game search."""
    try:
        groups = certificate["class_by_state"]
        if not isinstance(groups, dict):
            return False
        quotient = _check_outcome_partition(world.checked(), groups)
        rows = certificate["outcomes"]
        if not isinstance(rows, list) or len(rows) != len(quotient):
            return False
        if any(not isinstance(row, list) or len(row) != 2 or any(type(x) is not int for x in row)
               or row[0] not in (-1, 0, 1) or not -1 <= row[1] < len(quotient) for row in rows):
            return False
        parent = certificate.get("reused_from")
        if parent is not None and (not isinstance(parent, str) or len(parent) != 64
                                   or any(char not in "0123456789abcdef" for char in parent)):
            return False
        return certificate == _outcome_certificate(world, groups, [tuple(row) for row in rows], parent=parent)
    except (KeyError, TypeError, ValueError):
        return False


def transfer_finite_outcomes(
    source: FiniteObservationWorld, receipt: Mapping[str, Any], target: FiniteObservationWorld,
) -> dict[str, Any]:
    """Transfer a checked outcome policy without assuming any shared names or actions."""
    target = FiniteObservationWorld.model_validate(target.model_dump(mode="json"))
    states = dict(sorted(target.checked().items()))
    matched = _outcome_source_boundaries(states, (FiniteOutcomeSource(world=source, receipt=dict(receipt)),))
    groups, boundary = matched.target_classes, matched.checked_outcomes
    for name, group in groups.items():
        if group not in boundary:
            raise ValueError(f"no equivalent source outcome class was established for {name!r}")
    _check_outcome_partition(states, groups)
    outcomes = [boundary[group] for group in range(len(boundary))]
    return _outcome_certificate(target, groups, outcomes, parent=receipt["receipt_sha256"])


def _retained_outcome_states(
    source: FiniteObservationWorld, receipt: Mapping[str, Any], states: dict[str, FiniteStateObservation],
    incoming: Mapping[str, list[str]],
) -> tuple[set[str], set[str]]:
    source = FiniteObservationWorld.model_validate(source.model_dump(mode="json"))
    if not recheck_finite_outcomes(source, receipt):
        raise ValueError("the retained outcome certificate does not verify against its source world")
    prior = receipt["class_by_state"]
    changed = set()
    seeds = set()
    for name, row in states.items():
        before = source.states.get(name)
        next_names = set(row.transitions.values())
        old_names = set(before.transitions.values()) if before is not None else set()
        if before is None or (row.owner, row.terminal, next_names) != (before.owner, before.terminal, old_names):
            changed.add(name)
            # Replacing an edge with another member of its already checked
            # class keeps the same obligations unless a successor itself
            # has to be repaired. The target predecessor closure handles that.
            if (before is None or (row.owner, row.terminal) != (before.owner, before.terminal)
                    or next_names - prior.keys()
                    or {prior[child] for child in next_names} != {prior[child] for child in old_names}):
                seeds.add(name)
    affected = set(seeds)
    pending = deque(sorted(seeds))
    while pending:
        for parent in incoming.get(pending.popleft(), ()):
            if parent not in affected:
                affected.add(parent)
                pending.append(parent)
    return changed, affected


def _settle_outcome_boundary(
    target: FiniteObservationWorld, states: dict[str, FiniteStateObservation], groups: dict[str, int],
    boundary: dict[int, Outcome], parent: str,
) -> dict[str, Any]:
    from core.cognition.what_a_small_world_comes_to import worked_out_by_number

    quotient = _check_outcome_partition(states, groups)
    solved = worked_out_by_number(
        len(quotient), quotient.__getitem__, lambda row: _outcome_signature(row, groups)[-1],
        lambda row: row.terminal, lambda row: row.owner, checked_boundary=boundary,
    )
    if not solved.complete:
        raise ValueError("the changed dependency region did not settle on the declared world")
    outcomes = list(zip(map(int, solved.forced), map(int, solved.turns), strict=True))
    return _outcome_certificate(target, groups, outcomes, parent=parent)


def _outcome_predecessors(states: Mapping[str, FiniteStateObservation]) -> dict[str, list[str]]:
    incoming: dict[str, list[str]] = defaultdict(list)
    for name, row in states.items():
        for successor in set(row.transitions.values()):
            incoming[successor].append(name)
    return incoming


def repair_finite_outcomes(
    source: FiniteObservationWorld, receipt: Mapping[str, Any], target: FiniteObservationWorld,
) -> dict[str, Any]:
    """Reuse checked outcomes outside the predecessor closure of changed rules."""
    target = FiniteObservationWorld.model_validate(target.model_dump(mode="json"))
    states = dict(sorted(target.checked().items()))
    changed, affected = _retained_outcome_states(source, receipt, states, _outcome_predecessors(states))
    prior = receipt["class_by_state"]
    groups = _group({name: ("affected", name) if name in affected else ("retained", prior[name]) for name in states})
    boundary = {groups[name]: tuple(receipt["outcomes"][prior[name]]) for name in states if name not in affected}
    certificate = _settle_outcome_boundary(target, states, groups, boundary, receipt["receipt_sha256"])
    body = {
        "schema": "aura.finite_outcome_repair.v1", "status": "proved", "certificate": certificate,
        "changed_states": sorted(changed), "affected_states": sorted(affected),
        "reused_classes": len(boundary), "resolved_classes": certificate["classes"] - len(boundary),
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}


class FiniteOutcomeSource(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    receipt: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _OutcomeBoundaries:
    target_classes: dict[str, int]
    checked_outcomes: dict[int, Outcome]
    source_coverage: dict[str, int]
    exclusive_source_coverage: dict[str, int]
    source_states_checked: int
    representatives_compared: int


def _outcome_source_boundaries(
    states: dict[str, FiniteStateObservation], sources: Sequence[FiniteOutcomeSource],
) -> _OutcomeBoundaries:
    """Find checked source classes in the target's outcome partition."""
    # Group the checked source worlds and the target together. Distinct
    # labels (including labels that happen to coincide) carry no implication
    # of equality. The joint quotient must preserve each owner's full set
    # of successor classes before an outcome can cross the boundary.
    joined = {
        "target:" + name: row.model_copy(update={"transitions": {
            action: "target:" + successor for action, successor in row.transitions.items()
        }})
        for name, row in states.items()
    }
    source_states_checked = 0
    checked_sources: dict[str, FiniteOutcomeSource] = {}
    for source in sources:
        digest = source.receipt.get("receipt_sha256")
        if isinstance(digest, str) and digest in checked_sources:
            prior_source = checked_sources[digest]
            if canonical_request_hash(prior_source.model_dump(mode="json")) != canonical_request_hash(source.model_dump(mode="json")):
                raise ValueError("the retained outcome certificate does not verify against its source world")
            continue
        snapshot = FiniteObservationWorld.model_validate(source.world.model_dump(mode="json"))
        if not recheck_finite_outcomes(snapshot, source.receipt):
            raise ValueError("the retained outcome certificate does not verify against its source world")
        prefix = f"source{len(checked_sources)}:"
        checked_sources[source.receipt["receipt_sha256"]] = source
        prior = source.receipt["class_by_state"]
        # The source partition already establishes behavioral equivalence.
        # Admit one representative per checked class into the joint search.
        representatives: dict[int, FiniteStateObservation] = {}
        for name, row in sorted(snapshot.states.items()):
            representatives.setdefault(prior[name], row)
        source_states_checked += len(snapshot.states)
        for group, row in sorted(representatives.items()):
            joined[prefix + str(group)] = row.model_copy(update={"transitions": {
                action: prefix + str(prior[successor]) for action, successor in row.transitions.items()
            }})
    shared = _outcome_partition(joined)
    _check_outcome_partition(joined, shared)
    renumbered: dict[int, int] = {}
    groups = {name: renumbered.setdefault(shared["target:" + name], len(renumbered)) for name in states}
    boundary: dict[int, Outcome] = {}
    matched_sources: dict[str, set[int]] = {}
    class_support: Counter[int] = Counter()
    for number, (digest, source) in enumerate(checked_sources.items()):
        receipt = source.receipt
        admitted = set()
        for prior_group, row in enumerate(receipt["outcomes"]):
            group = renumbered.get(shared[f"source{number}:{prior_group}"])
            if group is None:
                continue
            admitted.add(group)
            outcome = tuple(row)
            if boundary.setdefault(group, outcome) != outcome:
                raise ValueError("the verified source outcomes disagree in the target class")
        matched_sources[digest] = admitted
        class_support.update(admitted)
    return _OutcomeBoundaries(
        groups, boundary,
        {digest: len(admitted) for digest, admitted in matched_sources.items()},
        {digest: sum(class_support[group] == 1 for group in admitted) for digest, admitted in matched_sources.items()},
        source_states_checked, len(joined) - len(states),
    )


def _composition_receipt(matched: _OutcomeBoundaries, certificate: dict[str, Any]) -> dict[str, Any]:
    boundary = matched.checked_outcomes
    body = {
        "schema": "aura.finite_outcome_composition.v1", "status": "proved", "certificate": certificate,
        "source_coverage": matched.source_coverage,
        "exclusive_source_coverage": matched.exclusive_source_coverage,
        "source_states_checked": matched.source_states_checked,
        "source_representatives_compared": matched.representatives_compared,
        "reused_states": sum(group in boundary for group in matched.target_classes.values()),
        "reused_classes": len(boundary), "resolved_classes": certificate["classes"] - len(boundary),
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def compose_finite_outcomes(
    sources: Sequence[FiniteOutcomeSource], target: FiniteObservationWorld,
) -> dict[str, Any]:
    """Solve a larger observed world using several verified regions as boundaries."""
    if not 2 <= len(sources) <= 8:
        raise ValueError("supply between two and eight source proofs")
    target = FiniteObservationWorld.model_validate(target.model_dump(mode="json"))
    states = dict(sorted(target.checked().items()))
    matched = _outcome_source_boundaries(states, sources)
    parent = canonical_request_hash(matched.source_coverage)
    certificate = _settle_outcome_boundary(target, states, matched.target_classes, matched.checked_outcomes, parent)
    return _composition_receipt(matched, certificate)


def recheck_finite_outcome_composition(
    sources: Sequence[FiniteOutcomeSource], target: FiniteObservationWorld, receipt: Mapping[str, Any],
) -> bool:
    """Replay source correspondence, coverage and output obligations without searching for a policy."""
    if not 2 <= len(sources) <= 8:
        return False
    try:
        certificate = receipt["certificate"]
        if not isinstance(certificate, dict) or not recheck_finite_outcomes(target, certificate):
            return False
        matched = _outcome_source_boundaries(dict(sorted(target.checked().items())), sources)
        if (certificate["class_by_state"] != matched.target_classes
                or certificate.get("reused_from") != canonical_request_hash(matched.source_coverage)):
            return False
        if any(tuple(certificate["outcomes"][group]) != outcome for group, outcome in matched.checked_outcomes.items()):
            return False
        expected = _composition_receipt(matched, certificate)
        return canonical_request_hash(dict(receipt)) == canonical_request_hash(expected)
    except (KeyError, TypeError, ValueError):
        return False


class FiniteConsequenceTransfer(BaseModel):
    """Check an existing feature readout after the declared dynamics or observations change."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    source: FiniteObservationWorld
    source_features: _FeatureRows
    receipt: dict[str, Any]
    target: FiniteObservationWorld
    target_features: _FeatureRows


def transfer_finite_consequences(spec: FiniteConsequenceTransfer) -> dict[str, Any]:
    source, target = spec.source, spec.target
    source.checked()
    target.checked()
    names = _feature_names(source, spec.source_features)
    target_names = _feature_names(target, spec.target_features)
    receipt = dict(spec.receipt)
    digest = receipt.pop("receipt_sha256", None)
    kept = receipt.get("kept_features")
    matches = receipt.get("preserves")
    if (receipt.get("schema") != "aura.finite_consequence_ablation.v1" or receipt.get("status") != "proved"
            or digest != canonical_request_hash(receipt) or matches not in ("value", "value and distance")
            or receipt.get("world_sha256") != canonical_request_hash(source.model_dump(mode="json"))
            or receipt.get("feature_sha256") != canonical_request_hash(spec.source_features)
            or not isinstance(kept, list) or not all(isinstance(name, str) and name in names for name in kept)
            or kept != sorted(set(kept)) or set(kept) - set(target_names)
            or not isinstance(receipt.get("certificate"), dict)):
        raise ValueError("a retained consequence readout needs its exact source and observed feature names")

    certificate = receipt["certificate"]
    repaired = repair_finite_outcomes(source, certificate, target)
    readout = {}
    for name, result in _consequences(certificate, matches).items():
        signature = tuple(spec.source_features[name][key] for key in kept)
        if readout.setdefault(signature, result) != result:
            raise ValueError("the retained feature readout gives conflicting source consequences")
    if receipt.get("readout") != [{"features": list(signature), "consequence": list(value)}
                                  for signature, value in sorted(readout.items())]:
        raise ValueError("the retained feature readout does not agree with the checked source consequences")

    counts = {"preserved": 0, "changed": 0, "uncovered": 0}
    witnesses = {}
    for name, actual in _consequences(repaired["certificate"], matches).items():
        signature = tuple(spec.target_features[name][key] for key in kept)
        expected = readout.get(signature)
        if expected == actual:
            counts["preserved"] += 1
            continue
        status = "uncovered" if expected is None else "changed"
        counts[status] += 1
        witnesses.setdefault(status, {"state": name, "features": list(signature), "observed": list(actual),
                                      "expected": list(expected) if expected is not None else None})
    outcome = "changed" if counts["changed"] else "uncovered" if counts["uncovered"] else "preserved"
    body = {"schema": "aura.finite_consequence_transfer.v1", "status": "proved", "transfer": outcome,
            "preserves": matches, "kept_features": kept, "source_receipt_sha256": digest,
            "target_features_sha256": canonical_request_hash(spec.target_features),
            "states_by_result": counts, "witnesses": witnesses, "outcome_repair": repaired}
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def _read_certificate(
    world: FiniteObservationWorld, receipt: Mapping[str, Any],
) -> tuple[dict[str, int], list[Outcome], tuple[FiniteStateObservation, ...]]:
    supplied = dict(receipt)
    digest = supplied.pop("receipt_sha256", None)
    fields = supplied.keys() - {"reused_from"}
    if (fields != _RECEIPT_FIELDS or supplied["schema"] not in (_RECEIPT_SCHEMA, _LEGACY_SCHEMA)
            or supplied["status"] != "proved" or digest != canonical_request_hash(supplied)
            or supplied["world_sha256"] != canonical_request_hash(world.model_dump(mode="json"))):
        raise ValueError("the retained proof does not match the supplied world")
    states = world.checked()
    partition = supplied["class_by_state"]
    if not isinstance(partition, dict):
        raise ValueError("the retained proof has no state partition")
    quotient = _checked_representatives(states, partition)
    if any(type(supplied[key]) is not int or supplied[key] != expected for key, expected in (
        ("classes", len(quotient)), ("states", len(states)), ("start_class", partition[world.start]),
    )):
        raise ValueError("the retained proof has inconsistent state counts")
    raw = supplied["outcomes"]
    if not isinstance(raw, list) or len(raw) != len(quotient):
        raise ValueError("each retained class needs an outcome")
    outcomes = []
    for row in raw:
        if (not isinstance(row, (tuple, list)) or len(row) != 2 or any(type(value) is not int for value in row)
                or row[0] not in (-1, 0, 1) or not -1 <= row[1] < len(quotient)):
            raise ValueError("the proof contains an invalid outcome or distance")
        outcomes.append((row[0], row[1]))
    policy = _checked_policy(quotient, partition, outcomes)
    if supplied["schema"] == _LEGACY_SCHEMA:
        policy = [actions if score else [] for actions, (score, _) in zip(policy, outcomes, strict=True)]
    if supplied["optimal_actions"] != policy:
        raise ValueError("the proof's actions do not match its outcome certificate")
    return partition, outcomes, quotient


def recheck_finite_abstraction(world: FiniteObservationWorld, receipt: Mapping[str, Any]) -> bool:
    """Recheck a retained certificate without refinement or another game search."""
    try:
        snapshot = FiniteObservationWorld.model_validate(world.model_dump(mode="json"))
        _read_certificate(snapshot, receipt)
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def transfer_finite_abstraction(
    source: FiniteObservationWorld, receipt: Mapping[str, Any], target: FiniteObservationWorld,
    state_correspondence: Mapping[str, str] | None, action_correspondence: Mapping[str, str],
    *, observation_correspondence: Mapping[str, str] | None = None,
    composition: FiniteCompositionCheck | None = None,
) -> dict[str, Any]:
    """Reuse classes under a checked correspondence and optionally compare composed operations."""
    source_snapshot = FiniteObservationWorld.model_validate(source.model_dump(mode="json"))
    target_snapshot = FiniteObservationWorld.model_validate(target.model_dump(mode="json"))
    prior, prior_outcomes, representatives = _read_certificate(source_snapshot, receipt)
    states = target_snapshot.checked()
    source_actions = {action for row in source_snapshot.states.values() for action in row.transitions}
    target_actions = {action for row in states.values() for action in row.transitions}
    if action_correspondence.keys() - target_actions or set(action_correspondence.values()) - source_actions:
        raise ValueError("action correspondence refers to an action absent from its world")
    compared = _in_observation_frame(source_snapshot.states, states, observation_correspondence)
    if state_correspondence is None:
        state_correspondence = _derive_correspondence(source_snapshot.states, compared, action_correspondence)
    if (state_correspondence.keys() != states.keys()
            or any(state not in prior for state in state_correspondence.values())):
        raise ValueError("each target state needs a known source state")
    inherited = {name: prior[state_correspondence[name]] for name in sorted(states)}
    for name, row in compared.items():
        previous = representatives[inherited[name]]
        reflected = {
            action_correspondence.get(action, action): inherited[successor]
            for action, successor in row.transitions.items()
        }
        expected = {action: prior[successor] for action, successor in previous.transitions.items()}
        if _facts(row) != _facts(previous) or len(reflected) != len(row.transitions) or reflected != expected:
            raise ValueError(f"the correspondence changes the observed behavior of {name!r}")
    renumbered: dict[int, int] = {}
    partition = {name: renumbered.setdefault(group, len(renumbered)) for name, group in inherited.items()}
    outcomes = [prior_outcomes[group] for group in renumbered]
    quotient = _checked_representatives(states, partition)
    transfer = _receipt(
        target_snapshot, partition, outcomes, _checked_policy(quotient, partition, outcomes),
        parent=receipt["receipt_sha256"],
    )
    if composition is None:
        return transfer
    effect = _check_composition(
        composition, prior, representatives, partition, quotient, tuple(renumbered),
        transfer["receipt_sha256"],
    )
    return {"certificate": transfer, "composition": effect}


def _in_observation_frame(
    source: Mapping[str, FiniteStateObservation], target: Mapping[str, FiniteStateObservation],
    coordinates: Mapping[str, str] | None,
) -> Mapping[str, FiniteStateObservation]:
    """Apply declared observation correspondences without merging distinct readings."""
    if not coordinates:
        return target
    source_labels = {row.observation for row in source.values()}
    target_labels = {row.observation for row in target.values()}
    if coordinates.keys() - target_labels or set(coordinates.values()) - source_labels:
        raise ValueError("observation correspondence refers to a label absent from its world")
    compared = {label: coordinates.get(label, label) for label in target_labels}
    if len(set(compared.values())) != len(compared):
        raise ValueError("observation correspondence merges distinct readings")
    return {name: row.model_copy(update={"observation": compared[row.observation]}) for name, row in target.items()}


def _derive_correspondence(
    source: Mapping[str, FiniteStateObservation], target: Mapping[str, FiniteStateObservation],
    action_correspondence: Mapping[str, str],
) -> dict[str, str]:
    """Find equivalent states by refining the two models together."""
    joined = {}
    for prefix, states in (("source:", source), ("target:", target)):
        for name, row in states.items():
            transitions = {
                (action_correspondence.get(action, action) if prefix == "target:" else action): prefix + following
                for action, following in row.transitions.items()
            }
            if len(transitions) != len(row.transitions):
                raise ValueError("the action correspondence merges distinct legal choices")
            joined[prefix + name] = row.model_copy(update={"transitions": transitions})
    classes = _stable_classes(joined)
    known: dict[int, str] = {}
    for name in sorted(source):
        known.setdefault(classes["source:" + name], name)
    correspondence = {}
    for name in target:
        original = known.get(classes["target:" + name])
        if original is None:
            raise ValueError(f"no equivalent source state was established for {name!r}")
        correspondence[name] = original
    return correspondence


def _action_profiles(states: Mapping[str, FiniteStateObservation], kinds: Mapping[str, Any]) -> dict[str, set[tuple]]:
    """Record the kind of state each action was seen in and the kind it led to."""
    profiles: dict[str, set[tuple]] = defaultdict(set)
    for name, row in states.items():
        for action, following in row.transitions.items():
            profiles[action].add((kinds[name], kinds[following]))
    return profiles


def _at_a_glance(states: Mapping[str, FiniteStateObservation]) -> dict[str, tuple]:
    return {name: (_facts(row), len(row.transitions)) for name, row in states.items()}


def _kinds_in_both(
    source: Mapping[str, FiniteStateObservation], target: Mapping[str, FiniteStateObservation], settled: Mapping[str, str],
) -> tuple[dict[str, int], dict[str, int]]:
    """Kinds of state across two worlds, by all that can follow from each, with only the ``settled`` actions named."""
    known = {"target:" + action: original for action, original in settled.items()}
    known.update({"source:" + original: original for original in settled.values()})
    joined = {prefix + name: row.model_copy(update={"transitions": {a: prefix + to for a, to in row.transitions.items()}})
              for prefix, states in (("source:", source), ("target:", target)) for name, row in states.items()}
    unnamed = "\0"
    kinds = _stable_classes(joined, lambda state, action: known.get(state[:7] + action, unnamed))
    return {name: kinds["source:" + name] for name in source}, {name: kinds["target:" + name] for name in target}


class AmbiguousActionCorrespondence(ValueError):
    """Two verified renamings disagree on the identity of an observed symbol."""

    def __init__(self, target: str, candidates: tuple[str, ...], *, kind: str = "action") -> None:
        super().__init__(f"more than one {kind} correspondence fits the observed behavior")
        self.target_action = target
        self.source_candidates = candidates
        self.kind = kind


def discover_finite_action_correspondence(
    source: FiniteObservationWorld, target: FiniteObservationWorld, anchors: Mapping[str, str],
    *, observation_correspondence: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Bind action identities only when one renaming preserves observed transitions."""
    source_states, target_states = source.checked(), target.checked()
    target_states = _in_observation_frame(source_states, target_states, observation_correspondence)
    return _discover_renaming(source_states, target_states, anchors)


def _discovery_graph(states: Mapping[str, FiniteStateObservation]) -> dict[str, FiniteStateObservation]:
    """Give each state an observation edge, separate from its actual transitions."""
    graph = {"observation": FiniteStateObservation(observation="observed symbol")}
    for name, row in states.items():
        actions = {f"action:{action}": f"state:{following}" for action, following in row.transitions.items()}
        actions[f"observation:{row.observation}"] = "observation"
        graph[f"state:{name}"] = row.model_copy(update={"observation": "", "transitions": actions})
    return graph


def discover_finite_correspondences(
    source: FiniteObservationWorld, target: FiniteObservationWorld,
    action_anchors: Mapping[str, str], observation_anchors: Mapping[str, str],
    *, discover_actions: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    """Check action and observation names together, using optional independently supplied anchors."""
    source_graph, target_graph = _discovery_graph(source.checked()), _discovery_graph(target.checked())
    anchors = {f"action:{name}": f"action:{prior}" for name, prior in action_anchors.items()}
    if not discover_actions:
        for row in target.states.values():
            for action in row.transitions:
                anchors.setdefault(f"action:{action}", f"action:{action}")
    anchors.update({f"observation:{name}": f"observation:{prior}" for name, prior in observation_anchors.items()})
    try:
        correspondences = _discover_renaming(source_graph, target_graph, anchors)
    except AmbiguousActionCorrespondence as exc:
        kind, _, name = exc.target_action.partition(":")
        candidates = tuple(option.partition(":")[2] for option in exc.source_candidates)
        raise AmbiguousActionCorrespondence(name, candidates, kind=kind) from exc
    actions, observations = {}, {}
    for target_name, source_name in correspondences.items():
        kind, _, name = target_name.partition(":")
        mapping = actions if kind == "action" else observations
        mapping[name] = source_name.partition(":")[2]
    return actions, observations


def _could_be(
    source: Mapping[str, set[tuple]], target: Mapping[str, set[tuple]], settled: Mapping[str, str],
) -> dict[str, tuple[str, ...]]:
    """For each action not settled yet, the ones that were seen doing everything it was seen doing."""
    taken = set(settled.values())
    # One observed edge suffices to rule out a name that never exhibited it.
    # Verify the rest of each profile after this inexpensive lookup.
    required = {name: next(iter(profile)) for name, profile in target.items() if name not in settled}
    by_fact: dict[tuple, set[str]] = {fact: set() for fact in required.values()}
    indexed = set(by_fact)
    for action, profile in source.items():
        for fact in indexed.intersection(profile):
            by_fact[fact].add(action)
    return {action: tuple(original for original in sorted(by_fact[fact] - taken) if target[action] <= source[original])
            for action, fact in required.items()}


def _discover_renaming(
    source_states: Mapping[str, FiniteStateObservation], target_states: Mapping[str, FiniteStateObservation],
    anchors: Mapping[str, str],
) -> dict[str, str]:
    source_profiles = _action_profiles(source_states, _at_a_glance(source_states))
    target_profiles = _action_profiles(target_states, _at_a_glance(target_states))
    if len(source_profiles) > 128 or len(target_profiles) > 128:
        raise ValueError("action correspondence exceeded the symbol budget")
    if (anchors.keys() - target_profiles.keys() or set(anchors.values()) - source_profiles.keys()
            or len(set(anchors.values())) != len(anchors)):
        raise ValueError("each action anchor needs distinct observed actions from both worlds")
    remaining_branches = 1024
    remaining_checks = 32
    verified: dict[str, str] | None = None

    def check(assigned: dict[str, str]) -> None:
        nonlocal remaining_checks, verified
        if remaining_checks <= 0:
            raise ValueError("action correspondence exceeded the verification budget")
        remaining_checks -= 1
        try:
            _derive_correspondence(source_states, target_states, assigned)
        except ValueError:
            return
        if verified is not None:
            different = min(name for name in verified if verified[name] != assigned[name])
            raise AmbiguousActionCorrespondence(different, tuple(sorted((verified[different], assigned[different]))))
        verified = assigned

    def search(settled: dict[str, str], options: dict[str, tuple[str, ...]]) -> None:
        """Settle what has one option, look again by all that can follow, and try the options only of what is still open."""
        nonlocal remaining_branches
        if any(len(could) > 1 for could in options.values()):
            here, there = _kinds_in_both(source_states, target_states, settled)
            source, target = _action_profiles(source_states, here), _action_profiles(target_states, there)
            if any(not target[action] <= source[original] for action, original in settled.items()):
                return
            options = _could_be(source, target, settled)
        if not all(options.values()):
            return
        only = {action: could[0] for action, could in options.items() if len(could) == 1}
        if len(set(only.values())) != len(only):
            return
        if len(only) == len(options):
            check({**settled, **only})
            return
        action = min((name for name in options if name not in only), key=lambda name: (len(options[name]), name))
        for original in options[action]:
            if original in only.values():
                continue
            if remaining_branches <= 0:
                raise ValueError("action correspondence exceeded the search budget")
            remaining_branches -= 1
            search({**settled, **only, action: original}, {name: could for name, could in options.items()
                                                          if name not in only and name != action})

    if all(target_profiles[action] <= source_profiles[original] for action, original in anchors.items()):
        search(dict(anchors), _could_be(source_profiles, target_profiles, anchors))
    if verified is None:
        raise ValueError("no action correspondence fits the observed behavior")
    return verified
