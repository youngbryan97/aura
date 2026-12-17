"""Close a bounded board world and prove its history-aware policy."""

from __future__ import annotations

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


def prove_finite_board(
    family: Family, start: Position, *, max_positions: int = FINITE_STATE_LIMIT, max_histories: int = FINITE_STATE_LIMIT,
    claim_clock: int | None = None, claim_repetitions: int | None = None, claim_by_declaring_move: bool = False,
    certificate: dict[str, Any] | None = None,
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

    graph = _board_graph(family, start, most=max_positions)
    if isinstance(graph, dict):
        return {"schema": _SCHEMA, **graph}
    world, actions, identity, clock_resets, repetition_resets = graph
    history = solve_finite_history(FiniteHistoryGame(
        world=world, automatic_clock=family.count_to_draw or None, automatic_repetitions=family.repeats_to_draw or None,
        claim_clock=claim_clock, claim_repetitions=claim_repetitions, claim_by_declaring_move=claim_by_declaring_move,
        initial_clock=start.count, history=[identity[key] for key in start.seen if key in identity],
        clock_resets=clock_resets, repetition_resets=repetition_resets,
        max_states=max_histories, certificate=certificate,
    ))
    if history["status"] != "proved":
        return {"schema": _SCHEMA, "status": "unresolved", "positions": len(identity), "history": history}
    result = history["certificate"]
    policy = {}
    for index, available in result["optimal_actions_by_state"].items():
        if index in history["history_by_state"]:
            position = history["history_by_state"][index]["state"]
            policy[index] = [asdict(actions[position][action]) if action in actions.get(position, {})
                             else {"declared": action} for action in available]
    body = {
        "schema": _SCHEMA, "status": "proved", "positions": len(identity),
        "scope_sha256": canonical_request_hash({
            "rules": described(family), "start": start.key(), "clock": start.count, "history": start.seen,
            "claim_clock": claim_clock, "claim_repetitions": claim_repetitions,
            "claim_by_declaring_move": claim_by_declaring_move,
        }),
        "history": history, "root_outcome": result["outcomes"][result["start_class"]], "policy": policy,
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}
