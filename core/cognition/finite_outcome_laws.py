"""Check outcome claims that need neither a trajectory nor an optimal distance."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_nonloss import Side, outcome_attractor
from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteObservationWorld,
    FiniteStateObservation,
)
from core.runtime.chat_delivery_journal import canonical_request_hash

_StateNames = Annotated[list[str], Field(min_length=1, max_length=FINITE_STATE_LIMIT)]
_SCHEMA = "aura.finite_outcome_law.v1"
type _Choice = Literal["any", "all", "hers", "against"]


class OutcomeFamily(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    members: _StateNames | None = None
    parents: list[str] = Field(default_factory=list, max_length=16)


class FiniteOutcomeQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    targets: list[str] = Field(max_length=FINITE_STATE_LIMIT)
    question: Literal["possible", "inevitable", "force", "avoid"]
    side: Side = "hers"
    families: dict[str, OutcomeFamily] = Field(default_factory=dict, max_length=32)


class FiniteOutcomeLaw(FiniteOutcomeQuestion):
    world: FiniteObservationWorld


def _threatening(side: Side) -> Side:
    return "against" if side == "hers" else "hers"


def _choice(spec: FiniteOutcomeLaw) -> _Choice:
    if spec.question == "possible":
        return "any"
    if spec.question == "inevitable":
        return "all"
    return _threatening(spec.side) if spec.question == "avoid" else spec.side


def _family_coverage(spec: FiniteOutcomeLaw, passing: set[str]) -> dict[str, Any]:
    universe = spec.world.states.keys()
    completed: dict[str, set[str]] = {}
    reports = {}
    remaining = dict(sorted(spec.families.items()))
    while remaining:
        name = next((key for key, family in remaining.items() if set(family.parents) <= completed.keys()), None)
        if name is None:
            raise ValueError("family inheritance has a cycle or an undeclared parent")
        family = remaining.pop(name)
        if family.members is None and not family.parents:
            raise ValueError("a family needs members or at least one parent")
        allowed = set(universe).intersection(*(completed[parent] for parent in family.parents))
        members = set(family.members) if family.members is not None else allowed
        if not members or members - allowed:
            raise ValueError("a family must be nonempty and lie within every declared parent")
        completed[name] = members
        inherited = sorted(parent for parent in set(family.parents) if reports[parent]["status"] == "proved")
        missing = members - passing if not inherited else set()
        reports[name] = {"size": len(members), "covered": len(members) - len(missing),
                         "status": "proved" if not missing else "refuted" if missing == members else "mixed",
                         "counterexample": min(missing) if missing else None, "inherited_from": inherited}
    return reports


def _defense(states: dict[str, FiniteStateObservation], safe: set[str], side: Side) -> dict[str, str]:
    return {name: min(action for action, target in states[name].transitions.items() if target in safe)
            for name in sorted(safe) if states[name].owner == side and states[name].transitions}


def prove_finite_outcome_law(spec: FiniteOutcomeLaw) -> dict[str, Any]:
    states = spec.world.checked()
    goals = set(spec.targets)
    if goals - states.keys():
        raise ValueError("the outcome must identify declared states")
    reached, choices = outcome_attractor(states, goals, choice=_choice(spec))
    avoids = spec.question == "avoid"
    passing = states.keys() - reached.keys() if avoids else set(reached)
    body = {
        "schema": _SCHEMA, "status": "proved" if spec.world.start in passing else "refuted",
        "request_sha256": canonical_request_hash(spec.model_dump(mode="json")),
        "world_sha256": canonical_request_hash(spec.world.model_dump(mode="json")),
        "question": spec.question, "passing_states": sorted(passing), "attractor_order": reached,
        "attractor_choices": choices, "defense": _defense(states, passing, spec.side) if avoids else {},
        "families": _family_coverage(spec, passing),
    }
    certificate = {**body, "receipt_sha256": canonical_request_hash(body)}
    if not recheck_finite_outcome_law(spec, certificate):
        raise ValueError("the outcome certificate failed replay")
    return certificate


def recheck_finite_outcome_law(spec: FiniteOutcomeLaw, certificate: Mapping[str, Any]) -> bool:
    """Verify local descent and closure on both sides of the claimed partition."""
    states = spec.world.checked()
    body = dict(certificate)
    digest = body.pop("receipt_sha256", None)
    rank, policy = (body.get(key) for key in ("attractor_order", "attractor_choices"))
    goals = set(spec.targets)
    choice = _choice(spec)
    if (body.get("schema") != _SCHEMA or body.get("question") != spec.question
            or body.get("request_sha256") != canonical_request_hash(spec.model_dump(mode="json"))
            or body.get("world_sha256") != canonical_request_hash(spec.world.model_dump(mode="json"))
            or not isinstance(rank, dict) or not isinstance(policy, dict) or rank.keys() - states.keys()
            or any(type(value) is not int or not 0 <= value < len(states) for value in rank.values())
            or goals != {name for name, value in rank.items() if value == 0}
            or any(not isinstance(action, str) for action in policy.values())
            or digest != canonical_request_hash(body)):
        return False
    requires = {name for name in rank.keys() - goals if choice in ("any", states[name].owner)}
    if policy.keys() != requires:
        return False
    for name, row in states.items():
        if name in goals:
            continue
        successors = row.transitions
        selects = choice in ("any", row.owner)
        if name not in rank:
            admitted = [target in rank for target in successors.values()]
            if admitted and (any(admitted) if selects else all(admitted)):
                return False
            continue
        following = [successors.get(policy[name])] if selects else list(successors.values())
        if not following or any(target not in rank or rank[target] >= rank[name] for target in following):
            return False
    avoids = spec.question == "avoid"
    passing = states.keys() - rank.keys() if avoids else set(rank)
    return (body.get("passing_states") == sorted(passing)
            and body.get("status") == ("proved" if spec.world.start in passing else "refuted")
            and body.get("defense") == (_defense(states, passing, spec.side) if avoids else {})
            and body.get("families") == _family_coverage(spec, passing))


class RelaxedMove(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    source: str
    action: str = Field(min_length=1, max_length=128)
    successor: str


class FiniteImpossibility(BaseModel):
    """Named relaxations add choices to a declared transition world."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    targets: _StateNames
    relaxations: dict[str, Annotated[list[RelaxedMove], Field(min_length=1, max_length=FINITE_STATE_LIMIT)]] = Field(
        default_factory=dict, max_length=16,
    )


def _possible_path(
    world: FiniteObservationWorld, targets: set[str], *,
    admits_edge: Callable[[str, str], bool] | None = None,
) -> list[dict[str, str]] | None:
    seen: dict[str, tuple[str, str] | None] = {world.start: None}
    pending = [world.start]
    for name in pending:
        if name in targets:
            reverse = []
            while (earlier := seen[name]) is not None:
                source, action = earlier
                reverse.append({"source": source, "action": action, "successor": name})
                name = source
            return list(reversed(reverse))
        for action, target in sorted(world.states[name].transitions.items()):
            if target not in seen and (admits_edge is None or admits_edge(name, target)):
                seen[target] = name, action
                pending.append(target)
    return None


class FiniteStrategyRepair(BaseModel):
    """Test a partial defensive policy against all adverse replies, then repair it."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    targets: _StateNames
    side: Side = "hers"
    preferred: dict[str, str] = Field(default_factory=dict, max_length=FINITE_STATE_LIMIT)


def _with_choices(world: FiniteObservationWorld, choices: Mapping[str, str]) -> FiniteObservationWorld:
    states = dict(world.states)
    for name, action in choices.items():
        state = states[name]
        states[name] = state.model_copy(update={"transitions": {action: state.transitions[action]}})
    return world.model_copy(update={"states": states})


def _safe_choice_classes(
    claim: FiniteOutcomeLaw, proof: Mapping[str, Any],
) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Group choices by resulting state and prove any combination stays safe."""
    safe = set(proof["passing_states"])
    if safe.intersection(claim.targets):
        raise ValueError("the adaptive strategy includes a forbidden state")
    classes: dict[str, dict[str, list[str]]] = {}
    for name in sorted(safe):
        row = claim.world.states[name]
        grouped: dict[str, list[str]] = {}
        for action, successor in sorted(row.transitions.items()):
            if successor not in safe:
                if row.owner != claim.side:
                    raise ValueError("an opposing response can escape the adaptive strategy")
                continue
            grouped.setdefault(successor, []).append(action)
        if grouped:
            classes[name] = grouped
        elif row.transitions:
            raise ValueError("the adaptive strategy leaves a nonterminal state without a choice")
    # The unrestricted certificate checks the maximal viable region. The
    # literal grouping is enough to replay closure for any future selection.
    return classes, {
        "law_receipt_sha256": proof["receipt_sha256"],
        "state_count": len(safe),
        "action_count": sum(len(actions) for groups in classes.values() for actions in groups.values()),
        "distinct_successors": sum(len(groups) for groups in classes.values()),
    }


def repair_finite_strategy(spec: FiniteStrategyRepair) -> dict[str, Any]:
    """Retain each preference that stays inside the proved safety invariant."""
    states = spec.world.checked()
    if any(name not in states or states[name].owner != spec.side or action not in states[name].transitions
           for name, action in spec.preferred.items()):
        raise ValueError("each preferred action must be legal and belong to the defended side")

    claim = FiniteOutcomeLaw(world=spec.world, targets=spec.targets, question="avoid", side=spec.side)
    candidate = _with_choices(spec.world, spec.preferred)
    assessment = prove_finite_outcome_law(claim.model_copy(update={"world": candidate}))
    body: dict[str, Any] = {
        "schema": "aura.finite_strategy_repair.v1", "status": "proved",
        "request_sha256": canonical_request_hash(spec.model_dump(mode="json")),
        "original": assessment, "changes": {},
    }
    if assessment["status"] == "proved":
        classes, coverage = _safe_choice_classes(claim.model_copy(update={"world": candidate}), assessment)
        body.update(guaranteed=True, policy=assessment["defense"], response_classes=classes, coverage=coverage)
        return {**body, "receipt_sha256": canonical_request_hash(body)}

    # Fix the opposing choices to the certified counterstrategy. All remaining
    # defended responses are allowed, so this example belongs to a forcing plan.
    adversary = _with_choices(candidate, assessment["attractor_choices"])
    body["counterexample"] = _possible_path(adversary, set(spec.targets))
    unrestricted = prove_finite_outcome_law(claim)
    if unrestricted["status"] == "refuted":
        body.update(guaranteed=False, unrestricted=unrestricted)
        return {**body, "receipt_sha256": canonical_request_hash(body)}

    safe = set(unrestricted["passing_states"])
    policy = dict(unrestricted["defense"])
    policy.update({name: action for name, action in spec.preferred.items()
                   if name in policy and states[name].transitions[action] in safe})
    repaired_world = _with_choices(spec.world, policy)
    repaired = prove_finite_outcome_law(claim.model_copy(update={"world": repaired_world}))
    if repaired["status"] != "proved":
        raise ValueError("the repaired strategy did not pass replay")
    classes, coverage = _safe_choice_classes(claim, unrestricted)
    body.update(guaranteed=True, policy=policy, repaired=repaired, unrestricted=unrestricted,
                response_classes=classes, coverage=coverage, changes={
        name: {"before": before, "after": policy[name]}
        for name, before in spec.preferred.items() if name in policy and before != policy[name]
    })
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def prove_finite_impossibility(spec: FiniteImpossibility) -> dict[str, Any]:
    base = spec.world.checked()
    targets = set(spec.targets)
    if targets - base.keys() or any(not name or len(name) > 128 for name in spec.relaxations):
        raise ValueError("relaxations need bounded identities and a declared target")
    names = set(spec.relaxations)

    def expanded(enabled: set[str]) -> FiniteObservationWorld:
        changed: dict[str, dict[str, str]] = {}
        for family in sorted(enabled):
            for move in spec.relaxations[family]:
                row = base.get(move.source)
                if row is None or row.terminal is not None or move.successor not in base:
                    raise ValueError("a relaxation must add a transition between declared states and preserve terminal rules")
                transitions = changed.setdefault(move.source, row.transitions.copy())
                if transitions.setdefault(move.action, move.successor) != move.successor:
                    raise ValueError("a relaxation cannot change an existing transition")
        return FiniteObservationWorld(start=spec.world.start, states={
            name: row.model_copy(update={"transitions": changed[name]}) if name in changed else row
            for name, row in base.items()
        })

    ideal = expanded(names)
    if any(len(row.transitions) > 32 for row in ideal.states.values()):
        raise ValueError("the relaxed world exceeds the transition budget")
    enabled: set[str] = set()
    possible = _possible_path(spec.world, targets)
    body: dict[str, Any] = {"schema": "aura.finite_impossibility.v1",
                            "request_sha256": canonical_request_hash(spec.model_dump(mode="json"))}
    if possible is not None:
        body.update(status="refuted", path=possible)
    else:
        for name in sorted(names):
            candidate = enabled | {name}
            if _possible_path(expanded(candidate), targets) is None:
                enabled = candidate
        retained = names - enabled
        checked = prove_finite_outcome_law(FiniteOutcomeLaw(world=expanded(enabled), targets=spec.targets, question="possible"))
        witnesses = {name: _possible_path(expanded(enabled | {name}), targets) for name in sorted(retained)}
        if checked["status"] != "refuted" or any(path is None for path in witnesses.values()):
            raise ValueError("the blocking assumptions failed replay")
        body.update(status="proved", waived_assumptions=sorted(enabled), required_assumptions=sorted(retained),
                    relaxed_world=expanded(enabled).model_dump(mode="json"), impossibility=checked,
                    paths_if_waived=witnesses)
    return {**body, "receipt_sha256": canonical_request_hash(body)}


class FiniteOutcomeTransfer(BaseModel):
    """Lift a checked conclusion through an observed mapping of two rule sets."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    concrete: FiniteObservationWorld
    target_states: list[str] = Field(max_length=FINITE_STATE_LIMIT)
    abstraction: FiniteOutcomeLaw
    state_map: dict[str, str] = Field(min_length=1, max_length=FINITE_STATE_LIMIT)
    certificate: dict[str, Any] | None = None


def _verify_concrete_path(
    spec: FiniteOutcomeTransfer, path: list[dict[str, str]],
) -> bool:
    """Replay the witness in the two declared rule sets from their starts."""
    state = spec.concrete.start
    for step in path:
        if step["source"] != state:
            return False
        successor = spec.concrete.states[state].transitions.get(step["action"])
        if successor is None or step["successor"] != successor:
            return False
        parent = spec.abstraction.world.states[spec.state_map[state]]
        if spec.state_map[successor] not in parent.transitions.values():
            return False
        state = successor
    return state in spec.target_states and spec.state_map[state] in spec.abstraction.targets


def _lift_exclusion(
    spec: FiniteOutcomeTransfer, passing: set[str], body: dict[str, Any],
) -> dict[str, Any]:
    """Check the concrete region that can stay outside the abstract attractor."""
    state_map = spec.state_map
    goals = set(spec.target_states)
    start = spec.concrete.start
    reached, remaining = {start}, [start]
    counterpolicy = {}
    while remaining:
        name = remaining.pop()
        if name in goals:
            return {**body, "status": "unresolved", "witness": {"state": name, "reason": "target membership changed"}}
        row = spec.concrete.states[name]
        mapped_successors = set(spec.abstraction.world.states[state_map[name]].transitions.values())
        safe = {action: target for action, target in row.transitions.items()
                if state_map[target] not in passing and state_map[target] in mapped_successors}
        selectable = spec.abstraction.question == "inevitable" or (
            spec.abstraction.question == "force" and row.owner != spec.abstraction.side
        )
        if selectable and safe:
            action = min(safe)
            counterpolicy[name] = action
            following = {safe[action]}
        elif len(safe) == len(row.transitions):
            following = set(safe.values())
        else:
            return {**body, "status": "unresolved", "witness": {
                "state": name, "reason": "the mapped counterstrategy leaves its verified region",
            }}
        remaining.extend(sorted(following - reached))
        reached.update(following)
    body.update(status="refuted", counterpolicy=counterpolicy, checked_states=len(reached), checked_region=sorted(reached))
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def transfer_finite_outcome_law(spec: FiniteOutcomeTransfer) -> dict[str, Any]:
    concrete = spec.concrete.checked()
    abstract = spec.abstraction.world.checked()
    state_map = spec.state_map
    goals = set(spec.target_states)
    abstract_goals = set(spec.abstraction.targets)
    if (state_map.keys() != concrete.keys() or set(state_map.values()) - abstract.keys() or goals - concrete.keys()
            or state_map[spec.concrete.start] != spec.abstraction.world.start):
        raise ValueError("outcome transfer needs a total state mapping and corresponding initial states")
    certificate = spec.certificate
    if certificate is None:
        certificate = prove_finite_outcome_law(spec.abstraction)
    elif not recheck_finite_outcome_law(spec.abstraction, certificate):
        raise ValueError("the supplied outcome law failed replay in its original scope")

    question = spec.abstraction.question
    refuted = certificate["status"] == "refuted"
    counter_to_avoidance = question == "avoid" and refuted
    body: dict[str, Any] = {"schema": "aura.finite_outcome_transfer.v1",
                            "concrete_sha256": canonical_request_hash(spec.concrete.model_dump(mode="json")),
                            "target_states": sorted(goals),
                            "state_map_sha256": canonical_request_hash(state_map), "source_law": certificate,
                            "question": question}
    passing = set(certificate["attractor_order"] if counter_to_avoidance else certificate["passing_states"])
    if question == "possible" and not refuted:
        # Search only for a concrete witness whose entire image is an
        # admitted abstract path. Deciding a possible path needs one witness.
        targets = {name for name in goals if state_map[name] in abstract_goals}

        def admits_edge(source: str, target: str) -> bool:
            mapped_target = state_map[target]
            return mapped_target in passing and mapped_target in abstract[state_map[source]].transitions.values()

        path = _possible_path(spec.concrete, targets, admits_edge=admits_edge)
        if path is None:
            return {**body, "status": "unresolved", "reason": "no concrete witness lifted from the checked abstract world"}
        if not _verify_concrete_path(spec, path):
            raise ValueError("the lifted outcome witness failed replay")
        body.update(status="proved", path=path, checked_states=len(path) + 1)
        return {**body, "receipt_sha256": canonical_request_hash(body)}

    if refuted and not counter_to_avoidance:
        return _lift_exclusion(spec, passing, body)

    checks_descent = question in ("force", "inevitable") or counter_to_avoidance
    policy = certificate["attractor_choices"] if checks_descent else certificate["defense"]
    rank = certificate["attractor_order"]
    concrete_policy = {}
    start = spec.concrete.start
    reached, pending = {start}, [start]
    for name in pending:
        row = concrete[name]
        representative = state_map[name]
        if representative not in passing:
            return {**body, "status": "unresolved", "witness": {
                "state": name, "reason": "the reachable state falls outside the verified region",
            }}
        reduced = abstract[representative]
        if checks_descent:
            terminal_matches = representative not in abstract_goals or name in goals
        else:
            terminal_matches = name not in goals or representative in abstract_goals
        if not terminal_matches:
            return {**body, "status": "unresolved", "witness": {"state": name, "reason": "target membership changed"}}
        if checks_descent and name in goals:
            continue
        children: dict[str, list[str]] = {}
        for action, target in sorted(row.transitions.items()):
            children.setdefault(state_map[target], []).append(action)
        if representative in policy:
            preferred = reduced.transitions[policy[representative]]
            choices = children.get(preferred)
            if choices is None:
                # The certificate proves a rank or a safe region, so a
                # missing preferred action can use another checked edge.
                allowed_targets = set(reduced.transitions.values()) & passing
                choices = [
                    actions[0] for target, actions in children.items()
                    if target in allowed_targets
                    and (not checks_descent or rank[target] < rank[representative])
                ]
            if row.owner != reduced.owner or not choices:
                return {**body, "status": "unresolved", "witness": {"state": name, "reason": "a checked choice cannot be lifted"}}
            concrete_policy[name] = choices[0]
        elif not checks_descent and row.owner == spec.abstraction.side:
            if row.transitions:
                safe = [action for action, target in sorted(row.transitions.items()) if state_map[target] in passing]
                if not safe:
                    return {**body, "status": "unresolved", "witness": {"state": name, "reason": "the new choices cannot stay safe"}}
                concrete_policy[name] = safe[0]
        elif children.keys() - set(reduced.transitions.values()) or (checks_descent and not children):
            return {**body, "status": "unresolved", "witness": {"state": name, "reason": "a response falls outside the verified transition scope"}}
        following = {row.transitions[concrete_policy[name]]} if name in concrete_policy else set(row.transitions.values())
        pending.extend(sorted(following - reached))
        reached.update(following)
    body.update(status=certificate["status"], policy=concrete_policy,
                checked_states=len(reached), checked_region=sorted(reached))
    return {**body, "receipt_sha256": canonical_request_hash(body)}


class FiniteOutcomeBounds(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    check: Literal["lower", "upper", "both"] = "both"


def prove_finite_outcome_bounds(spec: FiniteOutcomeBounds) -> dict[str, Any]:
    states = spec.world.checked()
    lower, upper = -1, 1
    proofs = {}
    for direction, side, terminal in (("lower", "hers", -1), ("upper", "against", 1)):
        if spec.check not in (direction, "both"):
            continue
        targets = sorted(name for name, row in states.items() if row.terminal == terminal)
        claim = FiniteOutcomeLaw(world=spec.world, targets=targets, question="avoid", side=side)
        proof = prove_finite_outcome_law(claim)
        proofs[direction] = proof
        if proof["status"] == "refuted":
            lower = upper = terminal
            break
        if direction == "lower":
            lower = 0
        else:
            upper = 0
    body = {"schema": "aura.finite_outcome_bounds.v1", "status": "proved", "value_bounds": [lower, upper],
            "request_sha256": canonical_request_hash(spec.model_dump(mode="json")), "proofs": proofs}
    return {**body, "receipt_sha256": canonical_request_hash(body)}
