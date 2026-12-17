"""A finite game is enumerated, not reasoned about.

LIVE, 2026-08-22. Given the rules of an invented game — two pieces on a row of
nine squares, move 1, 2 or 3 toward the other, whoever cannot move loses — she
answered "move your piece one square on every turn", at high confidence, and
called it a variant of Nim that the first player always wins. The conclusion
was right by luck and the strategy loses: after moving one the gap is six, the
opponent moves two, and the position is lost.

There are eight positions. Enumerating them is not an opinion.
"""

from __future__ import annotations

import random
from functools import lru_cache

import pytest

from core.reasoning.finite_game import (
    GameSpec,
    Move,
    Variable,
    describe_solution,
    solve_game,
)
from core.reasoning.game_planner import spec_from_plan


def row_game(squares: int, reach: int) -> GameSpec:
    return GameSpec(
        title=f"row of {squares}",
        variables=(Variable("the gap", initial=squares - 2, low=0, high=squares - 2),),
        moves=(Move("move toward", {"the gap": -1}, steps=(1, reach)),),
    )


@lru_cache(None)
def truth(gap: int, reach: int) -> bool:
    """Independent brute force: the player to move wins from this gap."""
    if gap == 0:
        return False
    return any(not truth(gap - step, reach) for step in range(1, reach + 1) if step <= gap)


def test_the_invented_game_is_solved_exactly():
    spec = row_game(9, 3)
    solution = solve_game(spec)
    assert solution is not None
    assert solution.first_player_wins is truth(7, 3)
    assert ("move toward", 3) in solution.winning_moves
    # The answer she gave: moving one square loses.
    assert ("move toward", 1) not in solution.winning_moves


def test_it_agrees_with_brute_force_across_many_shapes():
    for squares in range(3, 24):
        for reach in range(1, 6):
            spec = row_game(squares, reach)
            solution = solve_game(spec)
            assert solution is not None, (squares, reach)
            assert solution.first_player_wins is truth(squares - 2, reach), (squares, reach)


def test_the_general_rule_is_derived_and_holds():
    """Not assumed to be modular: proposed from the losing positions, then
    checked against every position enumerated."""
    for reach in (2, 3, 4):
        spec = row_game(20, reach)
        solution = solve_game(spec)
        assert solution is not None
        assert f"multiple of {reach + 1}" in solution.invariant, solution.invariant


def test_a_rule_is_not_reported_when_the_positions_do_not_line_up():
    """Silence beats a pattern that only fits the sample."""
    spec = GameSpec(
        title="two counters",
        variables=(Variable("a", 3, 0, 3), Variable("b", 3, 0, 3)),
        moves=(Move("take a", {"a": -1}, steps=(1, 2)), Move("take b", {"b": -1}, steps=(1, 3))),
    )
    solution = solve_game(spec)
    assert solution is not None
    if solution.invariant:
        period = int(solution.invariant.rsplit(" ", 1)[-1])
        for state, _ in zip(solution.losing_positions, range(50)):
            assert any(value % period == 0 for value in state)


def test_stuck_can_mean_winning_instead():
    """The misere rule is a flag, not a different solver.

    It shifts which positions are lost — 0 and 4 become 1 and 5 — rather than
    flipping every verdict, so the losing set is what this checks.
    """
    normal = solve_game(row_game(9, 3))
    misere = solve_game(
        GameSpec(
            title="misere",
            variables=(Variable("the gap", 7, 0, 7),),
            moves=(Move("move toward", {"the gap": -1}, steps=(1, 3)),),
            stuck_loses=False,
        )
    )
    assert normal is not None and misere is not None
    assert [state[0] for state in normal.losing_positions] == [0, 4]
    assert [state[0] for state in misere.losing_positions] == [1, 5]
    # The empty position is the one whose meaning the flag reverses.
    assert (0,) in normal.losing_positions
    assert (0,) not in misere.losing_positions


def test_a_game_too_big_to_enumerate_is_refused_where_no_theorem_decides_it():
    six = tuple(Variable(f"v{i}", 50, 0, 50) for i in range(6))
    # Each move changes two of them, so they are not games of their own.
    huge = GameSpec("too big", six, tuple(Move(f"m{i}", {f"v{i}": -1, f"v{i + 1}": -1}) for i in range(5)))
    assert huge.is_too_large() and not huge.problems()
    assert solve_game(huge) is None
    apart = GameSpec("six piles", six, tuple(Move(f"take {i}", {f"v{i}": -1}, (1, 3)) for i in range(6)))
    assert apart.is_too_large()
    solution = solve_game(apart)
    # Each is worth 2, and six of those cancel.
    assert solution is not None and not solution.first_player_wins and not solution.positions_examined
    assert "Sprague and Grundy" in describe_solution(apart, solution)


def test_relative_lattice_removes_unreachable_dimensions_and_keeps_opening_actions():
    wide = 10**30
    spec = GameSpec(
        "coupled travel",
        (Variable("a", 12, 0, 12), Variable("b", -18, -18, 0), Variable("clock", 83, 0, wide)),
        (Move("slide", {"a": -2, "b": 3}, (1, 3)),
         Move("different leap", {"a": -1, "b": 1}, (3, 3)),
         Move("same displacement", {"a": -4, "b": 6})),
    )
    assert spec.is_too_large() is False
    expected = by_hand(spec)
    solution = solve_game(spec)
    assert solution is not None and solution.positions_examined == len(expected)
    assert set(solution.losing_positions) == {state for state, value in expected.items() if value == "lost"}


def test_proportional_signed_moves_share_one_axis_and_keep_aliases():
    wide, unit = 10**40, 10**13
    spec = GameSpec(
        "composed motion",
        (Variable("a", 7 * unit, 0, wide), Variable("b", -14 * unit, -wide, 0), Variable("fixed", 2, 0, wide)),
        (Move("slide", {"a": -unit, "b": 2 * unit}, (1, 3)),
         Move("jump", {"a": -3 * unit, "b": 6 * unit})),
    )
    assert spec.size() > 10**120 and not spec.is_too_large()
    solution = solve_game(spec)
    assert solution is not None and solution.positions_examined == 8
    assert solution.winning_moves == (("slide", 3), ("jump", 1))
    assert solution.losing_positions == ((0, 0, 2), (4 * unit, -8 * unit, 2))


def test_the_description_states_the_move_and_the_rule():
    spec = row_game(9, 3)
    described = describe_solution(spec, solve_game(spec))
    assert "moves first wins" in described
    assert "by 3" in described
    assert "multiple of 4" in described


def test_the_rule_names_the_positions_it_means():
    """The pattern is stated in whatever the spec called the quantity, and
    "leaves 1 on division by 4" is unreadable without knowing what the
    quantity counts. The positions are checkable against the rules as
    written."""
    spec = row_game(9, 3)
    described = describe_solution(spec, solve_game(spec))
    assert "that is 0, 4" in described

    # The same game counted from one instead of zero: a different residue,
    # the same positions to hand over.
    shifted = GameSpec(
        title="counted from one",
        variables=(Variable("gap", 8, 1, 8),),
        moves=(Move("move", {"gap": -1}, steps=(1, 3)),),
    )
    other = describe_solution(shifted, solve_game(shifted))
    assert "that is 1, 5" in other


def loop(start: int = 1) -> GameSpec:
    return GameSpec("up and down", (Variable("x", start, 0, 3),), (Move("up", {"x": 1}), Move("down", {"x": -1})))


def test_a_game_nobody_can_win_is_called_so():
    # Until 29 November 2026 a position met again on the way to itself was taken for lost, and this said that the
    # player who moves second wins.
    solution = solve_game(loop())
    assert solution is not None and solution.drawn
    assert not solution.first_player_wins and not solution.winning_moves and not solution.losing_positions
    assert not solution.invariant
    said = describe_solution(loop(), solution)
    assert "Neither player can force a win" in said and "moves first" not in said and "moves second" not in said


def test_a_pass_that_can_be_taken_for_ever_wins_nobody_anything():
    stay = GameSpec("stay", (Variable("x", 2, 0, 2),), (Move("stay", {"x": 0}),))
    solution = solve_game(stay)
    assert solution is not None and solution.drawn


def test_a_long_game_is_solved_and_does_not_run_out_of_stack():
    for start, first in ((3000, False), (3001, True)):
        solution = solve_game(GameSpec("long", (Variable("pile", start, 0, start),), (Move("take", {"pile": -1}),)))
        assert solution is not None and not solution.drawn and solution.first_player_wins is first
        assert solution.positions_examined == start + 1


def test_one_that_would_take_hours_is_not_gone_through_whichever_way_it_is_large():
    def wide(*more: Move) -> GameSpec:
        return GameSpec("wide", (Variable("pile", 1_999_999, 0, 1_999_999),), (Move("take", {"pile": -1}, steps=(1, 1000)), *more))

    assert wide().size() == 2_000_000 and wide().is_too_large()
    # A theorem decides it as it is, and none does where the pile can go back up.
    solution = solve_game(wide())
    assert solution is not None and solution.winning_moves == (("take", 1_999_999 % 1001),) and not solution.positions_examined
    assert f"by {1_999_999 % 1001}" in describe_solution(wide(), solution)
    assert solve_game(wide(Move("put back", {"pile": 1}))) is None
    # A size no pile could lose is never counted, however large it is written.
    small = GameSpec("small", (Variable("pile", 21, 0, 21),), (Move("take", {"pile": -1}, steps=(1, 10 ** 12)),))
    solution = solve_game(small)
    assert solution is not None and solution.winning_moves == (("take", 21),)


def test_where_theory_and_going_through_it_disagree_nothing_is_said(monkeypatch):
    from core.reasoning import finite_game
    from core.reasoning.pile_games import ByTheory

    spec = row_game(9, 3)
    assert solve_game(spec).by_theory == ByTheory(True, (("move toward", 3, 3),), solve_game(spec).by_theory.why)
    for wrong in (ByTheory(False, (), ""), ByTheory(True, (("move toward", 1, 3),), ""), ByTheory(True, (), "")):
        monkeypatch.setattr(finite_game, "decided_by_theory", lambda *_piles, wrong=wrong, **_how: wrong)
        assert solve_game(spec) is None


def test_a_number_that_goes_up_to_where_it_ends_is_a_pile_as_well():
    up = GameSpec("count to a million million", (Variable("said", 0, 0, 10 ** 12),), (Move("add", {"said": 1}, steps=(1, 9)),))
    solution = solve_game(up)
    assert solution is not None and not solution.first_player_wins and "(1000000000000 - said)" in solution.by_theory.why
    small = GameSpec("count to 21", (Variable("said", 0, 0, 21),), (Move("add", {"said": 1}, steps=(1, 3)),))
    assert solve_game(small).winning_moves == (("add", 1),)


def by_hand(spec: GameSpec) -> dict[tuple[int, ...], str]:
    """Independent of the solver: every position that can be reached, called again and again until nothing changes."""
    names = [item.name for item in spec.variables]

    def after(state: tuple[int, ...]) -> list[tuple[int, ...]]:
        out = []
        for move in spec.moves:
            for step in range(move.steps[0], move.steps[1] + 1):
                new = tuple(value + move.deltas.get(name, 0) * step for name, value in zip(names, state, strict=True))
                if all(item.low <= value <= item.high for item, value in zip(spec.variables, new, strict=True)):
                    out.append(new)
        return out

    seen, waiting = {spec.start()}, [spec.start()]
    while waiting:
        for new in after(waiting.pop()):
            if new not in seen:
                seen.add(new)
                waiting.append(new)
    called: dict[tuple[int, ...], str] = {}
    changed = True
    while changed:
        changed = False
        for state in seen - called.keys():
            following = after(state)
            if not following:
                called[state] = "lost" if spec.stuck_loses else "won"
            elif any(called.get(new) == "lost" for new in following):
                called[state] = "won"
            elif all(called.get(new) == "won" for new in following):
                called[state] = "lost"
            else:
                continue
            changed = True
    return {state: called.get(state, "neither") for state in seen}


@pytest.mark.parametrize("block", range(6))
def test_it_agrees_with_one_worked_out_another_way_where_a_game_can_go_round(block):
    for seed in range(block * 50, block * 50 + 50):
        agrees(seed)


def agrees(seed: int) -> None:
    pick = random.Random(seed)
    names = ["a", "b"][: pick.randint(1, 2)]
    variables = []
    for name in names:
        low = pick.randint(-2, 1)
        high = low + pick.randint(0, 5)
        variables.append(Variable(name, pick.randint(low, high), low, high))
    moves = []
    for index in range(pick.randint(1, 3)):
        fewest = pick.randint(1, 2)
        moves.append(Move(f"m{index}", {name: pick.randint(-2, 2) for name in names}, (fewest, fewest + pick.randint(0, 2))))
    spec = GameSpec(f"game {seed}", tuple(variables), tuple(moves), stuck_loses=pick.random() < 0.5)
    expected, solution = by_hand(spec), solve_game(spec)
    assert solution is not None
    standing = "neither" if solution.drawn else "won" if solution.first_player_wins else "lost"
    assert standing == expected[spec.start()], seed
    assert set(solution.losing_positions) == {state for state, called in expected.items() if called == "lost"}
    assert solution.positions_examined == len(expected)
    if solution.invariant:
        assert "neither" not in expected.values()


def test_the_games_gone_through_at_random_have_every_outcome():
    """The test above says nothing of a kind of game it never meets."""
    met = set()
    for seed in range(300):
        pick = random.Random(seed)
        start = pick.randint(0, 5)
        spec = GameSpec("one", (Variable("x", start, 0, 5),),
                        tuple(Move(f"m{i}", {"x": pick.choice([-2, -1, 1])}) for i in range(pick.randint(1, 2))))
        solution = solve_game(spec)
        assert solution is not None
        met.add("neither" if solution.drawn else solution.first_player_wins)
    assert met == {"neither", True, False}


def plan(**changed) -> dict:
    return {"title": "a pile", "variables": [{"name": "pile", "initial": 21, "low": 0, "high": 21}],
            "moves": [{"name": "take", "deltas": {"pile": -1}, "min_step": 1, "max_step": 3}], "stuck_loses": True, **changed}


def test_a_game_is_taken_as_it_was_written():
    spec = spec_from_plan(plan())
    assert spec is not None and spec.start() == (21,) and spec.moves[0].steps == (1, 3)
    assert solve_game(spec).winning_moves == (("take", 1),)


@pytest.mark.parametrize("changed", [
    {"variables": [{"name": "pile", "initial": 30, "low": 0, "high": 21}]},
    {"variables": [{"name": "pile", "initial": 21, "low": 21, "high": 0}]},
    {"variables": [{"name": "pile", "initial": 21.5, "low": 0, "high": 30}]},
    {"variables": [{"name": "pile", "initial": 21, "low": 0}]},
    {"variables": [{"name": "pile", "initial": 2, "low": 0, "high": 3}, {"name": "Pile", "initial": 1, "low": 0, "high": 3}]},
    {"moves": [{"name": "take", "deltas": {"pile": -1}}, {"name": "pay", "deltas": {"coins": -1}}]},
    {"moves": [{"name": "take", "deltas": {"pile": -1}, "min_step": 3, "max_step": 1}]},
    {"moves": [{"name": "take", "deltas": {"pile": -1}, "min_step": 0, "max_step": 3}]},
    {"moves": [{"name": "take", "deltas": {"pile": "some"}}]},
    {"moves": []},
])
def test_a_game_that_makes_no_sense_is_refused_and_never_put_right(changed):
    assert spec_from_plan(plan(**changed)) is None
