"""Close a bounded board world and prove its history-aware policy."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from typing import Any

from core.agency.pieces_by_their_kind import FIRST, Family, Move, Position, after, moves, outcome
from core.cognition.finite_game_history import FiniteHistoryGame, solve_finite_history
from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteObservationWorld,
    FiniteStateObservation,
)
from core.runtime.chat_delivery_journal import canonical_request_hash

_SCHEMA = "aura.finite_board_proof.v1"
_RETAINED = "checked-board-policies"
_RETAINED_BYTES = 512 * 1024
_RETAINED_SCOPES = 8


def _board_graph(
    family: Family, start: Position, *, most: int,
) -> tuple[FiniteObservationWorld, dict[str, dict[str, Move]], dict[tuple, str], dict[str, list[str]],
           dict[str, list[str]]] | dict[str, Any]:
    bare = replace(family, count_to_draw=0, repeats_to_draw=0)
    first = replace(start, cells=dict(start.cells), count=0, seen=())
    identity = {first.key(): "0"}
    pending = [first]
    states: dict[str, FiniteStateObservation] = {}
    actions: dict[str, dict[str, Move]] = {}
    clock_resets: dict[str, list[str]] = {}
    repetition_resets: dict[str, list[str]] = {}

    for position in pending:
        name = identity[position.key()]
        legal = moves(bare, position)
        terminal = outcome(bare, position, legal)
        score = (1 if terminal == f"won:{FIRST}" else -1 if terminal.startswith("won:") else 0) if terminal else None
        successors = {}
        for index, move in enumerate(legal if score is None else ()):
            label = str(index)
            following = after(bare, position, move)
            # Some boards have a larger legal move set than the projected
            # solver can carry, including room for a possible draw claim.
            if index >= 32:
                return {"status": "unresolved", "known_states": len(identity),
                        "reason": "a board state exceeds the finite action budget", "state": name}
            key = following.key()
            if key not in identity:
                if len(identity) >= most:
                    return {"status": "unresolved", "known_states": len(identity),
                            "reason": "the board closure exhausted its state budget", "state": name,
                            "open_move": asdict(move)}
                identity[key] = str(len(identity))
                pending.append(replace(following, count=0, seen=()))
            successors[label] = identity[key]
            actions.setdefault(name, {})[label] = move
            if following.count == 0:
                clock_resets.setdefault(name, []).append(label)
            # Occupancy only ever decreases on captures. Cleared original
            # move rights can also never return under the admitted board rules.
            if len(following.cells) < len(position.cells) or following.unmoved != position.unmoved:
                repetition_resets.setdefault(name, []).append(label)
        states[name] = FiniteStateObservation(observation="board situation", terminal=score,
                                              owner="hers" if position.turn == FIRST else "against",
                                              transitions=successors)
    return FiniteObservationWorld(start="0", states=states), actions, identity, clock_resets, repetition_resets


def _policy_catalogue(data: bytes | None) -> dict[str, Any]:
    if not data or len(data) > _RETAINED_BYTES:
        return {}
    try:
        kept = json.loads(data)
    except (ValueError, RecursionError):
        return {}
    return kept if isinstance(kept, dict) else {}


def _retained_policies(record: str) -> dict[str, Any]:
    from core.runtime.what_she_learned import recall_beside

    return _policy_catalogue(recall_beside(record, _RETAINED))


def _keep_policy(record: str, scope: str, witness: dict[str, Any]) -> None:
    from core.runtime.what_she_learned import update_beside

    def revise(data: bytes | None) -> bytes | None:
        kept = _policy_catalogue(data)
        if kept.pop(scope, None) == witness:
            return None
        kept[scope] = witness
        while kept:
            bounded = dict(list(kept.items())[-_RETAINED_SCOPES:])
            body = json.dumps(bounded, separators=(",", ":")).encode()
            if len(body) <= _RETAINED_BYTES:
                return body
            kept.pop(next(iter(kept)))
        return None

    update_beside(record, _RETAINED, revise)


def _position_features(identity: dict[tuple, str], world: FiniteObservationWorld) -> dict[str, dict[str, str]]:
    classes: dict[str, dict[Any, str]] = {}
    features = {}
    for (cells, _, unmoved, passable), name in identity.items():
        anchor_row, anchor_col = cells[0][0] if cells else (0, 0)
        observed = {
            "material": tuple(sorted(piece for _, piece in cells)),
            "mobility": len(world.states[name].transitions),
            "move rights": (unmoved, passable),
            "placement": cells,
            "relative placement": tuple((row - anchor_row, col - anchor_col, piece) for (row, col), piece in cells),
        }
        features[name] = {}
        for feature, value in observed.items():
            known = classes.setdefault(feature, {})
            features[name][feature] = known.setdefault(value, str(len(known)))
    return features


def prove_finite_board(
    family: Family, start: Position, *, max_positions: int = FINITE_STATE_LIMIT, max_histories: int = FINITE_STATE_LIMIT,
    claim_clock: int | None = None, claim_repetitions: int | None = None, claim_by_declaring_move: bool = False,
    certificate: dict[str, Any] | None = None, record: str = "", refine_material: bool = False,
    replay_only: bool = False, ablate_features: bool = False,
) -> dict[str, Any]:
    """Solve the reachable rule-complete board fragment or return its open boundary."""
    if type(max_positions) is not int or not 1 <= max_positions <= FINITE_STATE_LIMIT:
        raise ValueError("a board proof requires a finite position budget")
    if start.turn not in (0, 1) or start.count < 0 or any(
        side not in (0, 1) or kind not in family.kinds or not (0 <= row < family.rows and 0 <= col < family.columns)
        for (row, col), (side, kind) in start.cells.items()
    ) or start.unmoved - start.cells.keys():
        raise ValueError("the starting position does not belong to the board")
    from core.agency.searching_by_kind import described

    scope = canonical_request_hash({
        "rules": described(family), "start": start.key(), "clock": start.count, "history": start.seen,
        "claim_clock": claim_clock, "claim_repetitions": claim_repetitions,
        "claim_by_declaring_move": claim_by_declaring_move,
    })
    retained = _retained_policies(record).get(scope) if record and certificate is None else None
    if replay_only and not isinstance(retained, dict):
        return {"schema": _SCHEMA, "status": "unresolved", "reason": "no retained proof for the current rules and history"}
    graph = _board_graph(family, start, most=max_positions)
    if isinstance(graph, dict):
        return {"schema": _SCHEMA, **graph}
    world, actions, identity, clock_resets, repetition_resets = graph
    candidate = {}
    if refine_material and not ablate_features:
        candidate = {name: canonical_request_hash((key[1], sorted(piece for _, piece in key[0])))
                     for key, name in identity.items()}
    request = FiniteHistoryGame(
        world=world, automatic_clock=family.count_to_draw or None, automatic_repetitions=family.repeats_to_draw or None,
        claim_clock=claim_clock, claim_repetitions=claim_repetitions, claim_by_declaring_move=claim_by_declaring_move,
        initial_clock=start.count, history=[identity[key] for key in start.seen if key in identity],
        clock_resets=clock_resets, repetition_resets=repetition_resets,
        max_states=max_histories, certificate=certificate, candidate_classes=candidate,
        base_features=_position_features(identity, world) if ablate_features else {},
    )
    if isinstance(retained, dict):
        try:
            history = solve_finite_history(request.model_copy(update={"certificate": retained}))
        except (ValueError, TypeError):
            if replay_only:
                return {"schema": _SCHEMA, "status": "unresolved", "reason": "the retained proof failed replay"}
            history = solve_finite_history(request)
    else:
        history = solve_finite_history(request)
    if history["status"] != "proved":
        return {"schema": _SCHEMA, "status": "unresolved", "positions": len(identity), "history": history}
    result = history["certificate"]
    if record and result != retained:
        _keep_policy(record, scope, result)
    policy = {}
    for index, available in result["optimal_actions_by_state"].items():
        if index in history["history_by_state"]:
            position = history["history_by_state"][index]["state"]
            policy[index] = [asdict(actions[position][action]) if action in actions.get(position, {})
                             else {"declared": action} for action in available]
    body = {
        "schema": _SCHEMA, "status": "proved", "positions": len(identity),
        "scope_sha256": scope,
        "history": history, "root_outcome": result["outcomes"][result["start_class"]], "policy": policy,
    }
    if "refinement" in history:
        places = {name: key for key, name in identity.items()}
        by_history = history["history_by_state"]
        body["refinement_positions"] = {
            index: places[by_history[index]["state"]]
            for witness in history["refinement"]["counterexamples"]
            for index in (witness["first"], witness["second"]) if index in by_history
        }
    return {**body, "receipt_sha256": canonical_request_hash(body)}
