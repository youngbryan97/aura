"""Solve homogeneous alternating shifts by projecting onto their stopping condition."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.runtime.chat_delivery_journal import canonical_request_hash

_Integer = Annotated[int, Field(gt=-(1 << 256), lt=1 << 256)]
_Vector = Annotated[dict[str, _Integer], Field(max_length=16)]
_Actions = Annotated[dict[str, _Vector], Field(min_length=1, max_length=32)]


class RankedThresholdGame(BaseModel):
    """Both actors can always apply any of their shifts until the linear threshold is reached."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    start: Annotated[dict[str, _Integer], Field(min_length=1, max_length=16)]
    coefficients: _Vector
    threshold: _Integer = 0
    hers: _Actions
    against: _Actions
    first: Literal["hers", "against"] = "hers"


def _friendly_bounds(distance: int, down: int, progress: int) -> tuple[int | None, int | None]:
    """Find the first possible terminal in each half of a round."""
    if progress <= 0:
        return (1 if distance <= down else None), None
    complete_before_friendly = max(0, -((down - distance) // progress))
    complete_through_opposing = -(-distance // progress)
    return 2 * complete_before_friendly + 1, 2 * complete_through_opposing


def _distance(distance: int, down: int, up: int, first: str) -> int | None:
    if distance <= 0:
        return 0
    prefix = int(first == "against")
    remaining = distance + prefix * up
    if remaining <= 0:
        return prefix
    odds, evens = _friendly_bounds(remaining, down, down - up)
    candidates = [length for length in (odds, evens) if length is not None]
    return prefix + min(candidates) if candidates else None


def solve_ranked_threshold_game(spec: RankedThresholdGame) -> dict[str, Any]:
    """Derive extremal policies from monotonicity and jump to their first terminal."""
    axes = spec.start.keys()
    if any(not axis or len(axis) > 128 for axis in axes) or spec.coefficients.keys() - axes:
        raise ValueError("the linear objective must use the declared coordinates")

    def projection(point: dict[str, int]) -> int:
        return sum(coefficient * point.get(axis, 0) for axis, coefficient in spec.coefficients.items())

    effects = {}
    for side, actions in (("hers", spec.hers), ("against", spec.against)):
        if any(not name or len(name) > 128 or shift.keys() - axes for name, shift in actions.items()):
            raise ValueError("each shift needs an identity and declared coordinates")
        effects[side] = {name: projection(shift) for name, shift in sorted(actions.items())}
    friendly = min(effects["hers"].values())
    opposing = max(effects["against"].values())
    initial = projection(spec.start) - spec.threshold
    distance = _distance(initial, -friendly, opposing, spec.first)
    # Extremal shifts dominate at every positive rank because the goal is
    # a lower half-space and the same shifts are legal at every rank.
    other = "hers" if spec.first == "against" else "against"
    optimal = []
    if initial > 0:
        for name, delta in effects[spec.first].items():
            following = _distance(initial + delta, -friendly, opposing, other)
            if (None if following is None else following + 1) == distance:
                optimal.append(name)
    body = {
        "schema": "aura.ranked_threshold_game.v1",
        "status": "proved",
        "request_sha256": canonical_request_hash(spec.model_dump(mode="json")),
        "initial_rank": str(initial),
        "game_value": 0 if distance is None else 1,
        "distance": None if distance is None else str(distance),
        "projected_shifts": {side: {name: str(delta) for name, delta in moves.items()} for side, moves in effects.items()},
        "extremal_actions": {
            "hers": [name for name, delta in effects["hers"].items() if delta == friendly],
            "against": [name for name, delta in effects["against"].items() if delta == opposing],
        },
        "rank_decrease_per_round": str(-friendly - opposing),
        "optimal_actions": optimal,
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}
