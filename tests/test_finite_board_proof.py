from __future__ import annotations

from dataclasses import replace

import pytest

from core.agency.finite_board_proof import prove_board_win_by_deadline, prove_finite_board
from core.agency.pieces_by_their_kind import (
    FIRST,
    SECOND,
    Family,
    Kind,
    Move,
    Position,
    Step,
    moves,
)
from tests.fixtures.a_game_of_pieces_to_learn import CHESS


def test_history_aware_board_proof_covers_reachable_play_and_rechecks_its_policy():
    start = Position({(0, 0): (FIRST, "K"), (2, 2): (SECOND, "K")}, FIRST)
    family = replace(CHESS, rows=3, columns=3, start={}, count_to_draw=4, repeats_to_draw=0)
    proof = prove_finite_board(family, start)
    assert proof["status"] == "proved" and proof["root_outcome"][0] == 0
    assert proof["positions"] > 1
    legal = set(moves(family, start))
    assert {Move(**move) for move in proof["policy"]["0"]} == legal
    certified = proof["history"]["certificate"]
    replay = prove_finite_board(family, start, certificate=certified)
    assert replay["history"]["certificate_rechecked"] and replay["policy"] == proof["policy"]

    differently_timed = replace(start, count=3)
    changed = prove_finite_board(family, differently_timed)
    assert changed["scope_sha256"] != proof["scope_sha256"]
    with pytest.raises(ValueError, match="disagrees with the history-aware transition game"):
        prove_finite_board(family, differently_timed, certificate=certified)
    short = prove_finite_board(family, start, max_positions=1)
    assert short["status"] == "unresolved" and short["open_move"] and "policy" not in short


def test_board_proof_lifts_an_unmoved_piece_right_and_preserves_end_precedence():
    runner = Kind("runner", steps=(Step(((1, 0),), may="moves"),
                                   Step(((1, 0),), rides=2, may="moves", only_unmoved=True)),
                  cannot_go_back=True, wins_arriving=True)
    start_cells = {(0, 0): (FIRST, "runner"), (2, 2): (SECOND, "runner")}
    family = Family("arrival race", 3, 3, {"runner": runner}, start=start_cells)
    start = family.the_start()
    proof = prove_finite_board(family, start)
    assert proof["status"] == "proved" and proof["root_outcome"] == [1, 1]
    assert [Move(**move) for move in proof["policy"]["0"]] == [Move((0, 0), (2, 0))]
    released = prove_finite_board(family, replace(start, unmoved=frozenset({(2, 2)})))
    assert released["root_outcome"] == [-1, 2]
    ablated = prove_finite_board(family, start, ablate_features=True)
    evidence = ablated["history"]["feature_ablation"]
    assert evidence["status"] == "proved"
    assert evidence["kept_features"] == ["mobility"]
    assert ablated["policy"] == proof["policy"]


def test_board_policy_reopens_from_durable_cache_and_replaces_a_forged_witness(monkeypatch):
    import json

    from core.cognition import finite_game_history
    from core.runtime.what_she_learned import recall_beside, remember_beside

    start = Position({(0, 0): (FIRST, "K"), (2, 2): (SECOND, "K")}, FIRST)
    family = replace(CHESS, rows=3, columns=3, start={}, count_to_draw=4, repeats_to_draw=0)
    world = "A proof record"
    proof = prove_finite_board(family, start, record=world)
    assert proof["status"] == "proved"
    calls = []
    solve = finite_game_history.abstract_finite_outcomes

    def solved(world, **more):
        calls.append(world.start)
        return solve(world, **more)

    monkeypatch.setattr(finite_game_history, "abstract_finite_outcomes", solved)
    replay = prove_finite_board(family, start, record=world)
    assert calls == [] and replay["history"]["certificate_rechecked"]
    assert replay["policy"] == proof["policy"]
    meta = json.loads(recall_beside(world, "checked-board-policies"))
    meta[proof["scope_sha256"]]["optimal_actions_by_state"]["0"] = ["forged"]
    assert remember_beside(world, "checked-board-policies", json.dumps(meta).encode())
    replaced = prove_finite_board(family, start, record=world)
    assert calls == ["0"] and replaced["policy"] == replay["policy"]
    assert prove_finite_board(family, start, record=world)["history"]["certificate_rechecked"]


def test_concurrent_proofs_for_one_board_retain_each_checked_scope():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    start = Position({(0, 0): (FIRST, "K"), (2, 2): (SECOND, "K")}, FIRST)
    family = replace(CHESS, rows=3, columns=3, start={}, count_to_draw=7, repeats_to_draw=0)
    record = "One board with several rule histories"
    ready = Barrier(4)

    def solve(clock):
        ready.wait(timeout=5)
        return prove_finite_board(family, replace(start, count=clock), record=record)

    with ThreadPoolExecutor(max_workers=4) as workers:
        proofs = list(workers.map(solve, range(4, 8)))
    for clock, proof in zip(range(4, 8), proofs, strict=True):
        replay = prove_finite_board(family, replace(start, count=clock), record=record, replay_only=True)
        assert replay["status"] == "proved" and replay["history"]["certificate_rechecked"]
        assert replay["scope_sha256"] == proof["scope_sha256"]
        assert replay["policy"] == proof["policy"]


def test_actual_board_positions_refine_a_material_abstraction_using_history():
    start = Position({(0, 0): (FIRST, "K"), (2, 2): (SECOND, "K")}, FIRST)
    family = replace(CHESS, rows=3, columns=3, start={}, count_to_draw=4, repeats_to_draw=0)
    settled = prove_finite_board(family, start, refine_material=True)
    direct = prove_finite_board(family, start)
    assert settled["root_outcome"] == direct["root_outcome"]
    assert settled["policy"]["0"] == direct["policy"]["0"]
    witnesses = settled["history"]["refinement"]["counterexamples"]
    assert witnesses
    for gap in witnesses:
        first, second = gap["first"], gap["second"]
        earlier, later = settled["refinement_positions"][first], settled["refinement_positions"][second]
        assert earlier[1] == later[1]
        assert sorted(held for _, held in earlier[0]) == sorted(held for _, held in later[0])
        if gap["difference"] == "terminal":
            event = settled["history"]["history_by_state"]
            assert event[first]["clock"] != event[second]["clock"]


def test_reachable_board_drops_coordinates_only_after_proving_the_remaining_features():
    start = Position({(0, 0): (FIRST, "K"), (2, 2): (SECOND, "K")}, FIRST)
    family = replace(CHESS, rows=3, columns=3, start={}, count_to_draw=4, repeats_to_draw=0)
    direct = prove_finite_board(family, start)
    ablated = prove_finite_board(family, start, ablate_features=True)
    result = ablated["history"]
    evidence = result["feature_ablation"]
    assert ablated["root_outcome"] == direct["root_outcome"]
    assert ablated["policy"] == direct["policy"]
    assert evidence["kept_features"] == ["elapsed clock"]
    assert result["certificate"]["classes"] < result["certificate"]["states"]
    assert evidence["counterexamples"][0]["kept_features"] == []
    replay = prove_finite_board(family, start, certificate=result["certificate"])
    assert replay["history"]["certificate_rechecked"]
    assert replay["policy"] == direct["policy"]


def test_gameplay_replays_a_verified_move_only_at_the_retained_history(monkeypatch):
    from core.agency.playing_pieces_by_kind import _move_from_retained_policy
    from core.cognition import finite_game_history

    runner = Kind("runner", steps=(Step(((1, 0),), may="moves"),
                                   Step(((1, 0),), rides=2, may="moves", only_unmoved=True)),
                  cannot_go_back=True, wins_arriving=True)
    family = Family("arrival race", 3, 3, {"runner": runner},
                    start={(0, 0): (FIRST, "runner"), (2, 2): (SECOND, "runner")}, count_to_draw=6)
    start = family.the_start()
    legal = moves(family, start)
    record = "Arrival race policy"
    assert _move_from_retained_policy(record, family, start, legal) is None
    receipt = prove_finite_board(family, start, record=record)

    def must_replay(_world):
        pytest.fail("a move cannot commission a fresh solve through the replay path")

    monkeypatch.setattr(finite_game_history, "abstract_finite_outcomes", must_replay)
    found = _move_from_retained_policy(record, family, start, legal)
    assert found.move == Move((0, 0), (2, 0))
    assert found.by == "replayed board policy" and found.accounting["receipt_sha256"]
    assert _move_from_retained_policy(record, family, replace(start, count=1), legal) is None
    assert _move_from_retained_policy(record, family, start, [move for move in legal if move != found.move]) is None
    assert receipt["root_outcome"] == [1, 1]


def test_exact_deadline_proof_uses_actual_standard_board_moves_and_terminals():
    from core.agency.pieces_by_their_kind import after, outcome

    start = Position({(5, 5): (FIRST, "K"), (5, 6): (FIRST, "Q"), (7, 7): (SECOND, "K")}, FIRST)
    proof = prove_board_win_by_deadline(CHESS, start, plies=1)
    assert proof["status"] == "proved" and proof["can_force_win"] and proof["win_in_plies"] == 1
    winning = {move for move in moves(CHESS, start) if outcome(CHESS, after(CHESS, start, move)) == f"won:{FIRST}"}
    assert winning == {Move((5, 6), (6, 6))}
    assert {Move(**record) for record in proof["optimal_moves"]} == winning
    assert prove_board_win_by_deadline(CHESS, start, plies=0)["can_force_win"] is False
    assert prove_board_win_by_deadline(CHESS, start, plies=1, max_positions=2)["status"] == "unresolved"

    rook = Position({(6, 5): (FIRST, "K"), (6, 3): (FIRST, "R"), (7, 7): (SECOND, "K")}, FIRST)
    assert prove_board_win_by_deadline(CHESS, rook, plies=2)["can_force_win"] is False
    proof = prove_board_win_by_deadline(CHESS, rook, plies=3, max_positions=512)
    assert proof["can_force_win"] and proof["win_in_plies"] == 3
    assert len(proof["optimal_moves"]) == 6
    assert Move((6, 5), (5, 6)) in {Move(**record) for record in proof["optimal_moves"]}
    outcome_only = prove_board_win_by_deadline(CHESS, rook, plies=3, max_positions=512, include_distance=False)
    assert outcome_only["can_force_win"] and "win_in_plies" not in outcome_only
    assert {Move(**row) for row in outcome_only["forcing_moves"]} == {Move(**row) for row in proof["optimal_moves"]}


def test_winning_subgame_boundary_settles_a_parent_before_the_terminal_deadline():
    from core.agency.what_a_small_ending_comes_to import an_ending_worked_out

    family = replace(CHESS, rows=4, columns=4, start={}, count_to_draw=0, repeats_to_draw=0)
    lower = ((FIRST, "K"), (FIRST, "Q"), (SECOND, "K"))
    held = {}
    an_ending_worked_out(family, lower, held=held)
    start = Position({(0, 0): (FIRST, "K"), (0, 1): (FIRST, "Q"), (1, 3): (SECOND, "K"), (1, 0): (SECOND, "R")}, FIRST)
    direct = prove_board_win_by_deadline(family, start, plies=1, include_distance=False)
    certified = prove_board_win_by_deadline(family, start, plies=1, include_distance=False, boundaries=held)
    assert not direct["can_force_win"] and certified["can_force_win"]
    assert certified["scope_sha256"] != direct["scope_sha256"]
    assert {Move(**row) for row in certified["forcing_moves"]} == {
        Move((0, 0), (1, 0), taken_at=(1, 0)), Move((0, 1), (1, 0), taken_at=(1, 0)),
    }
    assert {row["table_value"] for row in certified["checked_boundaries"].values()} == {7, 9}
    assert "win_in_plies" not in certified
    changed = replace(family, no_move_unattacked="loses")
    under_changed_rules = prove_board_win_by_deadline(changed, start, plies=1, include_distance=False, boundaries=held)
    assert not under_changed_rules["checked_boundaries"]
