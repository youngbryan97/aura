"""Discover and check a potential that decreases under adversarial play."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import combinations, product
from math import gcd
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_nonloss import Side
from core.cognition.finite_state_abstraction import FINITE_STATE_LIMIT, FiniteObservationWorld, FiniteStateObservation
from core.runtime.chat_delivery_journal import canonical_request_hash

_Signals = Annotated[dict[str, Annotated[int, Field(ge=-(1 << 64), lt=1 << 64)]],
                     Field(min_length=1, max_length=8)]


class FiniteProgress(BaseModel):
    """Try sparse signed linear ranks over supplied state measurements."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    signals: dict[str, _Signals] = Field(min_length=1, max_length=FINITE_STATE_LIMIT)
    side: Side = "hers"
    max_terms: int = Field(default=3, ge=1, le=4)
    max_coefficient: int = Field(default=2, ge=1, le=4)
    max_trials: int = Field(default=128, ge=1, le=512)
    proposed_rank: dict[str, Annotated[int, Field(ge=-4, le=4)]] | None = Field(default=None, min_length=1, max_length=4)


def _potential(row: dict[str, int], coefficients: dict[str, int]) -> int:
    return sum(row[key] * weight for key, weight in coefficients.items())


def _check_candidate(
    states: dict[str, FiniteStateObservation], order: dict[str, int], side: Side,
) -> tuple[dict[str, str], dict[str, int]]:
    """Build an inductive region using only strict descent to an admitted goal."""
    goal = 1 if side == "hers" else -1
    policy: dict[str, str] = {}
    bounds: dict[str, int] = {}
    for name in sorted(states, key=lambda name: (order[name], name)):
        row = states[name]
        if row.terminal == goal:
            bounds[name] = 0
            continue
        choices = {action: bounds[target] for action, target in row.transitions.items()
                   if target in bounds and order[target] < order[name]}
        if row.owner == side and choices:
            distance, move = min((distance, action) for action, distance in choices.items())
            bounds[name] = distance + 1
            policy[name] = move
        elif choices and len(choices) == len(row.transitions):
            bounds[name] = max(choices.values()) + 1
    return policy, bounds


def _check_signals(spec: FiniteProgress) -> tuple[dict[str, FiniteStateObservation], list[str]]:
    states = spec.world.checked()
    if spec.signals.keys() != states.keys():
        raise ValueError("rank measurements must cover every observed state")
    names = sorted(spec.signals[spec.world.start])
    if any(not name or len(name) > 128 for name in names) or any(sorted(row) != names for row in spec.signals.values()):
        raise ValueError("each state must supply the same bounded measurement names")
    return states, names


def _candidate_ranks(names: list[str], terms: int, maximum: int) -> Iterator[dict[str, int]]:
    weights = tuple(value for size in range(1, maximum + 1) for value in (size, -size))
    for size in range(1, min(terms, len(names)) + 1):
        for subset in combinations(names, size):
            for coefficients in product(weights, repeat=size):
                # A positive scale preserves every strict comparison. Explore
                # each primitive direction once, including the reversed direction.
                if gcd(*coefficients) == 1:
                    yield dict(zip(subset, coefficients, strict=True))


def _admitted_rank(spec: FiniteProgress, names: list[str], coefficients: Mapping[str, int]) -> bool:
    return (1 <= len(coefficients) <= spec.max_terms and not coefficients.keys() - set(names)
            and all(type(value) is int and 0 < abs(value) <= spec.max_coefficient for value in coefficients.values()))


def _digest(spec: FiniteProgress) -> str:
    return canonical_request_hash(spec.model_dump(mode="json", exclude={"proposed_rank"} if spec.proposed_rank is None else set()))


def discover_finite_progress(spec: FiniteProgress) -> dict[str, Any]:
    states, names = _check_signals(spec)
    request_sha256 = _digest(spec)
    body: dict[str, Any] = {"schema": "aura.finite_progress.v1", "request_sha256": request_sha256}
    rankings = _candidate_ranks(names, spec.max_terms, spec.max_coefficient)
    if spec.proposed_rank is not None:
        if not _admitted_rank(spec, names, spec.proposed_rank):
            raise ValueError("the proposed rank needs bounded nonzero weights on the supplied measurements")
        rankings = iter((spec.proposed_rank,))
    checked = 0
    for coefficients in rankings:
        if checked == spec.max_trials:
            return {**body, "status": "unresolved", "reason": "rank discovery exhausted its trial budget", "trials": checked}
        checked += 1
        order = {name: _potential(row, coefficients) for name, row in spec.signals.items()}
        policy, bounds = _check_candidate(states, order, spec.side)
        if spec.world.start not in bounds:
            continue
        body.update(status="proved", trials=checked, coefficients=coefficients, upper_bound=bounds[spec.world.start],
                    proved_region=sorted(bounds), policy={name: policy[name] for name in sorted(policy)},
                    bounds={name: bounds[name] for name in sorted(bounds)})
        certificate = {**body, "receipt_sha256": canonical_request_hash(body)}
        if not recheck_finite_progress(spec, certificate):
            raise ValueError("the discovered progress certificate did not pass replay")
        return certificate
    reason = ("the proposed rank does not establish the objective in this scope" if spec.proposed_rank is not None
              else "no tested rank establishes the objective")
    return {**body, "status": "unresolved", "reason": reason, "trials": checked}


def recheck_finite_progress(spec: FiniteProgress, certificate: Mapping[str, Any]) -> bool:
    """Replay the local policy and rank obligations without the coefficient search."""
    states, names = _check_signals(spec)
    body = dict(certificate)
    digest = body.pop("receipt_sha256", None)
    coefficients, policy, bounds = (body.get(key) for key in ("coefficients", "policy", "bounds"))
    if (body.get("schema") != "aura.finite_progress.v1" or body.get("status") != "proved"
            or body.get("request_sha256") != _digest(spec)
            or not isinstance(coefficients, dict) or not _admitted_rank(spec, names, coefficients)
            or (spec.proposed_rank is not None and coefficients != spec.proposed_rank)
            or not isinstance(policy, dict) or not isinstance(bounds, dict) or bounds.keys() - states.keys()
            or spec.world.start not in bounds or body.get("upper_bound") != bounds[spec.world.start]
            or body.get("proved_region") != sorted(bounds)
            or any(type(value) is not int or not 0 <= value < len(bounds) for value in bounds.values())
            or any(not isinstance(action, str) for action in policy.values())
            or digest != canonical_request_hash(body)):
        return False

    goal = 1 if spec.side == "hers" else -1
    needed = {name for name in bounds if states[name].terminal is None and states[name].owner == spec.side}
    if policy.keys() != needed:
        return False
    order = {name: _potential(spec.signals[name], coefficients) for name in bounds}
    for name, length in bounds.items():
        row = states[name]
        if row.terminal is not None:
            if row.terminal != goal or length != 0:
                return False
            continue
        following = [row.transitions.get(policy[name])] if name in needed else list(row.transitions.values())
        if not following or any(target not in bounds or order[target] >= order[name] for target in following):
            return False
        if length != 1 + max(bounds[target] for target in following):
            return False
    return True
