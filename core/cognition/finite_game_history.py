"""Work out a finite transition game with exact clock and repetition rules."""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteObservationWorld,
    FiniteOutcomeRefinement,
    FiniteStateObservation,
    abstract_finite_outcomes,
    recheck_finite_outcomes,
    refine_finite_outcomes,
)
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.utils.directed_graph import reachable_masks

if TYPE_CHECKING:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory

_CLAIM = "claim draw"
_DRAW = "draw"
type _State = tuple[str, int, tuple[tuple[str, int], ...]]


class FiniteHistoryGame(BaseModel):
    """Add optional draw claims and automatic draws to a declared transition game."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    claim_clock: int | None = Field(default=None, ge=1, le=65535)
    automatic_clock: int | None = Field(default=None, ge=1, le=65535)
    claim_repetitions: int | None = Field(default=None, ge=2, le=65535)
    automatic_repetitions: int | None = Field(default=None, ge=2, le=65535)
    clock_resets: dict[str, list[str]] = Field(default_factory=dict, max_length=FINITE_STATE_LIMIT)
    repetition_resets: dict[str, list[str]] = Field(default_factory=dict, max_length=FINITE_STATE_LIMIT)
    initial_clock: int = Field(default=0, ge=0, le=65535)
    history: list[str] = Field(default_factory=list, max_length=FINITE_STATE_LIMIT)
    claim_by_declaring_move: bool = False
    max_states: int = Field(default=FINITE_STATE_LIMIT, ge=2, le=FINITE_STATE_LIMIT)
    certificate: dict[str, Any] | None = None
    candidate_classes: dict[str, str] = Field(default_factory=dict, max_length=FINITE_STATE_LIMIT)
    base_features: dict[str, Annotated[dict[str, Annotated[str, Field(max_length=128)]], Field(max_length=6)]] = Field(
        default_factory=dict, max_length=FINITE_STATE_LIMIT,
    )


def _history_features(
    spec: FiniteHistoryGame, names: dict[_State, str], *, with_claim: bool,
) -> dict[str, dict[str, str]]:
    occurrence_classes: dict[tuple[tuple[str, int], ...], str] = {}
    features = {
        index: {
            **spec.base_features[state],
            "elapsed clock": str(clock),
            "prior occurrences": occurrence_classes.setdefault(seen, str(len(occurrence_classes))),
        }
        for (state, clock, seen), index in names.items()
    }
    if with_claim:
        features[_DRAW] = dict.fromkeys(features["0"], "")
    return features


def solve_finite_history(spec: FiniteHistoryGame, *, memory: FiniteOutcomeMemory | None = None) -> dict[str, Any]:
    base = spec.world.checked()
    for gates in (spec.clock_resets, spec.repetition_resets):
        if any(name not in base or set(actions) - base[name].transitions.keys() for name, actions in gates.items()):
            raise ValueError("each history reset must refer to a declared transition")
    if set(spec.history) - base.keys() or any(_CLAIM in row.transitions for row in base.values()):
        raise ValueError("history must refer to declared states and leave the draw-claim action available")

    if spec.candidate_classes and spec.candidate_classes.keys() != base.keys():
        raise ValueError("a proposed abstraction must name every base state")
    if spec.base_features:
        chosen = set(spec.base_features.get(spec.world.start, {}))
        if (spec.candidate_classes or spec.base_features.keys() != base.keys()
                or chosen & {"elapsed clock", "prior occurrences"}
                or any(not key or len(key) > 128 for key in chosen)
                or any(row.keys() != chosen for row in spec.base_features.values())):
            raise ValueError("observed features must cover all base states and use consistent non-history names")

    clock_limit = max(spec.claim_clock or 0, spec.automatic_clock or 0)
    repeat_limit = max(spec.claim_repetitions or 0, spec.automatic_repetitions or 0)

    bits, reachable = reachable_masks({
        name: {following for action, following in row.transitions.items()
               if action not in spec.repetition_resets.get(name, ())}
        for name, row in base.items()
    }) if repeat_limit else ({}, {})

    seen = Counter((*spec.history, spec.world.start)) if repeat_limit else {}
    available = reachable.get(spec.world.start, 0)
    prior = tuple(sorted((name, min(count, repeat_limit)) for name, count in seen.items()
                         if bits[name] & available))
    start: _State = (spec.world.start, min(spec.initial_clock, clock_limit), prior)
    names = {start: "0"}
    frontier = [start]
    states: dict[str, FiniteStateObservation] = {}
    claims: dict[str, dict[str, Any]] = {}

    def settles(state: _State, clock: int | None, repetitions: int | None) -> bool:
        name, elapsed, seen = state
        return ((clock is not None and elapsed >= clock)
                or (repetitions is not None and dict(seen)[name] >= repetitions))

    for current in frontier:
        name, elapsed, seen = current
        index = names[current]
        row = base[name]
        terminal = row.terminal
        if terminal is None and settles(current, spec.automatic_clock, spec.automatic_repetitions):
            terminal = 0
        transitions = {}
        if terminal is None:
            moves_for_claim = []
            for action, target in sorted(row.transitions.items()):
                clock = 0 if action in spec.clock_resets.get(name, ()) else min(elapsed + 1, clock_limit)
                # A count survives only while the position could occur again
                # on a path that does not itself clear repetition evidence.
                available = reachable.get(target, 0)
                history = ({} if action in spec.repetition_resets.get(name, ()) else
                           {key: count for key, count in seen if bits[key] & available})
                if repeat_limit:
                    history[target] = min(history.get(target, 0) + 1, repeat_limit)
                following = (target, clock, tuple(sorted(history.items())))
                if following not in names:
                    if len(names) + (_DRAW in states) >= spec.max_states:
                        return {"status": "unresolved", "reason": "state budget exhausted", "known_states": len(names),
                                "open_transition": {"state": name, "action": action, "successor": target}}
                    names[following] = str(len(names))
                    frontier.append(following)
                transitions[action] = names[following]
                if spec.claim_by_declaring_move and settles(following, spec.claim_clock, spec.claim_repetitions):
                    moves_for_claim.append(action)
            now = settles(current, spec.claim_clock, spec.claim_repetitions)
            if now or moves_for_claim:
                if len(transitions) == 32 or (len(names) == spec.max_states and _DRAW not in states):
                    return {"status": "unresolved", "reason": "no room to represent the draw claim", "state": name}
                states[_DRAW] = FiniteStateObservation(observation="draw claimed", terminal=0)
                transitions[_CLAIM] = _DRAW
                claims[index] = {"current": now, "by_move": moves_for_claim}
        states[index] = row.model_copy(update={"terminal": terminal, "transitions": transitions})

    world = FiniteObservationWorld(states=states, start="0")
    certificate = spec.certificate
    refinement = None
    ablation = None
    if certificate is not None:
        if not recheck_finite_outcomes(world, certificate):
            raise ValueError("the retained certificate disagrees with the history-aware transition game")
    elif spec.base_features:
        features = _history_features(spec, names, with_claim=_DRAW in states)
        ablation = refine_finite_outcomes(FiniteOutcomeRefinement(world=world, features=features))
        certificate = ablation.get("certificate")
        if certificate is None:
            certificate = abstract_finite_outcomes(world, memory=memory)
    elif spec.candidate_classes:
        candidates = {index: spec.candidate_classes[state] for (state, _, _), index in names.items()}
        if _DRAW in states:
            candidates[_DRAW] = "terminal draw claim"
        refined = refine_finite_outcomes(FiniteOutcomeRefinement(world=world, candidate_classes=candidates))
        certificate = refined["certificate"]
        refinement = {key: refined[key] for key in ("rounds", "counterexamples")}
    else:
        certificate = abstract_finite_outcomes(world, memory=memory)
    excluded = {"certificate"}
    if not spec.candidate_classes:
        excluded.add("candidate_classes")
    if not spec.base_features:
        excluded.add("base_features")
    result = {
        "schema": "aura.finite_history_game.v1",
        "status": "proved",
        "request_sha256": canonical_request_hash(spec.model_dump(mode="json", exclude=excluded)),
        "world": world.model_dump(mode="json"),
        "history_by_state": {index: {"state": state, "clock": clock, "occurrences": dict(seen)}
                             for (state, clock, seen), index in names.items()},
        "claims": claims,
        "certificate": certificate,
        "certificate_rechecked": spec.certificate is not None,
    }
    if refinement is not None:
        result["refinement"] = refinement
    if ablation is not None:
        result["feature_ablation"] = {key: value for key, value in ablation.items() if key != "certificate"}
    return {**result, "receipt_sha256": canonical_request_hash(result)}
