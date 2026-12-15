"""Discover and check behavior-preserving classes in a finite observed world."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.runtime.chat_delivery_journal import canonical_request_hash


class FiniteStateObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    observation: str = Field(max_length=256)
    owner: Literal["hers", "against"] = "hers"
    terminal: int | None = Field(default=None, ge=-1, le=1)
    transitions: dict[str, str] = Field(default_factory=dict, max_length=32)


class FiniteObservationWorld(BaseModel):
    """A complete deterministic observation for each listed state."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    states: dict[str, FiniteStateObservation] = Field(min_length=1, max_length=128)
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


def _facts(state: FiniteStateObservation) -> tuple[str, str, int | None]:
    return state.observation, state.owner, state.terminal


def _signature(state: FiniteStateObservation, classes: Mapping[str, int]) -> tuple:
    choices = tuple((action, classes[target]) for action, target in sorted(state.transitions.items()))
    return _facts(state), choices


def _group(signatures: Mapping[str, tuple]) -> dict[str, int]:
    names: dict[tuple, int] = {}
    return {state: names.setdefault(signature, len(names)) for state, signature in signatures.items()}


def _stable_classes(states: Mapping[str, FiniteStateObservation]) -> dict[str, int]:
    partition = _group({name: _facts(states[name]) for name in sorted(states)})
    while True:
        refined = _group({name: (group, _signature(states[name], partition)) for name, group in partition.items()})
        if partition == refined:
            return partition
        partition = refined


def _checked_representatives(
    states: Mapping[str, FiniteStateObservation], partition: Mapping[str, int],
) -> tuple[FiniteStateObservation, ...]:
    if set(partition) != set(states) or any(type(index) is not int for index in partition.values()):
        raise ValueError("the abstraction must cover every observed state")
    if set(partition.values()) != set(range(len(set(partition.values())))):
        raise ValueError("abstract class identities must be contiguous")
    by_class: dict[int, FiniteStateObservation] = {}
    for name, group in partition.items():
        member = states[name]
        first = by_class.setdefault(group, member)
        if _signature(member, partition) != _signature(first, partition):
            raise ValueError("an abstract class changes an observation, action or successor")
    return tuple(by_class[index] for index in range(len(by_class)))


def abstract_finite_world(world: FiniteObservationWorld) -> dict[str, Any]:
    """Refine a partition, independently check its transitions, and solve its quotient."""
    from core.cognition.what_a_small_world_comes_to import worked_out_by_number

    observed = world.model_dump(mode="json")
    snapshot = FiniteObservationWorld.model_validate(observed)
    states = snapshot.checked()
    partition = _stable_classes(states)
    quotient = _checked_representatives(states, partition)
    solved = worked_out_by_number(
        len(quotient), quotient.__getitem__, lambda row: (partition[target] for target in row.transitions.values()),
        lambda row: row.terminal, lambda row: row.owner,
    )
    if not solved.complete:
        raise ValueError("the quotient did not settle on the declared transition model")
    outcomes = [solved.what_it_comes_to(index) for index in range(len(quotient))]
    policy = [
        sorted(action for action, target in row.transitions.items()
               if outcomes[partition[target]] == (outcome, turns - 1))
        if turns > 0 else []
        for row, (outcome, turns) in zip(quotient, outcomes, strict=True)
    ]
    result = {
        "schema": "aura.finite_state_abstraction.v1", "status": "proved",
        "world_sha256": canonical_request_hash(observed),
        "class_by_state": partition, "classes": len(quotient), "states": len(states),
        "outcomes": outcomes, "optimal_actions": policy,
        "start_class": partition[snapshot.start],
    }
    return {**result, "receipt_sha256": canonical_request_hash(result)}


def recheck_finite_abstraction(world: FiniteObservationWorld, receipt: Mapping[str, Any]) -> bool:
    """Verify a retained result against a supplied world, including its outcome claims."""
    verified = abstract_finite_world(world)
    supplied = dict(receipt)
    digest = supplied.pop("receipt_sha256", None)
    return digest == canonical_request_hash(supplied) == verified["receipt_sha256"]
