"""A world small enough to list is worked out to the end, whoever acts in it.

The same working-out answers a world she acts in alone, one where another side answers her in turn, and one that
deals something of its own between her acts; nothing in it knows which (core/cognition/what_a_small_world_comes_to.py).
"""
from __future__ import annotations

from core.cognition.what_a_small_world_comes_to import AGAINST, CHANCE, HERS, worked_out, worked_out_by_number


def test_a_world_she_acts_in_alone_is_worked_out_to_the_fewest_acts() -> None:
    # Steps along a line toward its far end, one or two at a time.
    worked = worked_out([0], lambda at: [(f"+{n}", at + n) for n in (1, 2) if at + n <= 6],
                        lambda at: 1.0 if at == 6 else None, lambda at: HERS)
    assert worked.complete and worked.what_it_comes_to(0) == (1, 3)
    assert worked.best(0) == "+2" and worked.best(5) == "+1"


def test_a_world_where_another_side_answers_her_is_worked_out_under_best_play_on_both_sides() -> None:
    # Stones in a pile, each side in turn taking one or two; whoever takes the last wins.
    def next_of(state):
        stones, mover = state
        return [(f"take {n}", (stones - n, 1 - mover)) for n in (1, 2) if n <= stones]

    def end_of(state):
        stones, mover = state
        return None if stones else (-1.0 if mover == 0 else 1.0)

    worked = worked_out([(n, m) for n in range(11) for m in (0, 1)], next_of, end_of,
                        lambda state: HERS if state[1] == 0 else AGAINST)
    for stones in range(1, 11):
        forced, _turns = worked.what_it_comes_to((stones, 0))
        assert forced == (-1 if stones % 3 == 0 else 1), stones
    assert worked.best((4, 0)) == "take 1" and worked.best((5, 0)) == "take 2"
    # A loss is put off as long as it can be: from three, either take leaves her a win to lose, two turns on.
    assert worked.what_it_comes_to((3, 0)) == (-1, 2)


def test_a_world_that_deals_between_her_acts_is_worked_out_as_her_chance() -> None:
    shares = {"sure": [("good", 0.9), ("bad", 0.1)], "even": [("good", 0.5), ("bad", 0.5)]}

    def next_of(state):
        if state == "start":
            return [("the sure way", "sure"), ("the even way", "even")]
        return [(f"dealt {end}", end, share) for end, share in shares[state]]

    worked = worked_out(["start"], next_of, lambda s: {"good": 1.0, "bad": -1.0}.get(s),
                        lambda s: HERS if s == "start" else CHANCE)
    assert worked.what_it_comes_to("start") == (0, -1), "the world can deal her the bad end either way"
    assert abs(worked.chance[worked.at("start")] - 0.9) < 1e-12 and worked.best("start") == "the sure way"


def test_a_world_larger_than_it_may_list_is_worked_out_as_far_as_it_was_listed() -> None:
    worked = worked_out([0], lambda at: [("+1", at + 1)], lambda at: 1.0 if at == 50 else None, lambda at: HERS,
                        most=10)
    assert not worked.complete and len(worked) == 10
    assert worked.what_it_comes_to(0) == (0, -1) and worked.best(9) == "+1"


def test_unprocessed_successor_keeps_a_chance_upper_bound_after_deadline(monkeypatch):
    from types import SimpleNamespace

    from core.cognition import what_a_small_world_comes_to as world

    now = 0.0
    monkeypatch.setattr(world, "time", SimpleNamespace(monotonic=lambda: now))

    def next_of(state):
        nonlocal now
        if state == "dealing":
            yield "awaiting", "unprocessed", 1.0
            now = 2.0

    worked = worked_out(
        ["dealing"], next_of, lambda state: None, lambda state: CHANCE, seconds=1.0,
    )
    at = worked.at("dealing")
    assert not worked.complete and not worked.chance_settled
    assert worked.chance[at] == 0.0
    assert worked.chance_upper[at] == 1.0
    assert worked.proved_outcome("dealing").forced is None


def test_her_look_ahead_works_a_world_small_enough_to_list_out_to_the_end() -> None:
    from dataclasses import dataclass

    from core.agency import looking_ahead

    @dataclass(frozen=True)
    class _APlace:
        at: int

        def as_text(self) -> str:
            return str(self.at)

        def numbers(self) -> tuple[float, ...]:
            return (2.0 ** self.at,)

        def newness(self) -> float:
            return 1.0

        def empty(self) -> int:
            return 2

        def places(self) -> int:
            return 4

    class _ALine:
        """Nine places along a line, a step either way; the far end reads 256."""

        def expect(self, state, act):
            there = state.at + {"on": 1, "back": -1}.get(act, 0)
            return _APlace(there) if 0 <= there <= 8 and act in ("on", "back") else None

        def confidence(self) -> float:
            return 1.0

    looking_ahead._TOO_BIG.clear()
    ranked = looking_ahead.look_ahead(_ALine(), _APlace(4), ["on", "back"], toward="256", budget_s=0.5)
    assert ranked["on"][0] > ranked["back"][0]
    assert ranked["on"][1] == "it reaches 256 for certain in 4 acts", ranked["on"][1]


def test_a_cap_on_situations_holds_where_none_are_kept() -> None:
    # Asked to stop at ten, with nothing kept: suggestions of 23 November 2026 found it listed 51.
    worked = worked_out([0], lambda at: [("+1", at + 1), ("+2", at + 2)], lambda at: None, lambda at: HERS,
                        most=10, keep=False)
    assert len(worked) == 10 and not worked.complete


def test_a_world_that_deals_the_same_situation_again_and_again_is_worked_out_to_its_true_chance() -> None:
    # Half the time the good end, half the time back where she was: in the end, certain. A cap of as many passes as
    # there are situations stopped it at three in four.
    def next_of(state):
        return [("try", "dealing")] if state == "start" else [("good", "good", 0.5), ("again", "start", 0.5)]

    worked = worked_out(["start"], next_of, lambda s: 1.0 if s == "good" else None,
                        lambda s: CHANCE if s == "dealing" else HERS)
    assert worked.chance_settled and abs(worked.chance[worked.at("start")] - 1.0) < 1e-9
    # Where the world deals the same situation back nearly every time, the chance settles only after millions of
    # passes: out of time, it says so, and what it says is a bound from below.
    def slow(state):
        return [("try", "dealing")] if state == "start" else [("good", "good", 1e-6), ("again", "start", 1 - 1e-6)]

    rushed = worked_out(["start"], slow, lambda s: 1.0 if s == "good" else None,
                        lambda s: CHANCE if s == "dealing" else HERS, seconds=0.05)
    assert rushed.complete and not rushed.chance_settled and 0.0 < rushed.chance[rushed.at("start")] < 1.0


def test_a_supply_of_situations_to_start_from_is_not_read_past_the_cap() -> None:
    # Suggestions of 23 November 2026: past its cap it declined to list each start, and went on reading them all.
    def without_end():
        n = 0
        while True:
            yield n
            n += 1

    worked = worked_out(without_end(), lambda at: [], lambda at: 0.0, lambda at: HERS, most=10)
    assert len(worked) == 10 and not worked.complete


def test_her_chance_is_held_between_two_bounds_however_the_working_out_stopped() -> None:
    def slow(state):
        return [("try", "dealing")] if state == "start" else [("good", "good", 1e-6), ("again", "start", 1 - 1e-6)]

    rushed = worked_out(["start"], slow, lambda s: 1.0 if s == "good" else None,
                        lambda s: CHANCE if s == "dealing" else HERS, seconds=0.05)
    at = rushed.at("start")
    assert not rushed.chance_settled and rushed.chance[at] < 1.0 <= rushed.chance_upper[at]
    # From where no good end can be reached at all, the bound from above is nothing.
    def doomed(state):
        return {"start": [("try", "dealing")], "dealing": [("bad", "bad", 0.5), ("again", "start", 0.5)]}.get(state, [])

    lost = worked_out(["start"], doomed, lambda s: -1.0 if s == "bad" else None,
                      lambda s: CHANCE if s == "dealing" else HERS)
    assert lost.chance_settled and lost.chance_upper[lost.at("start")] == 0.0


def test_where_she_may_go_round_by_choice_beside_a_gamble_the_bounds_stand_apart_and_it_ends() -> None:
    # She may wait for ever, which never ends well, or take an even chance: no time limit is given, and it still
    # stops, saying the chance did not settle, with the true half between its bounds.
    def next_of(state):
        return {"start": [("wait", "start"), ("gamble", "dealing")],
                "dealing": [("good", "good", 0.5), ("bad", "bad", 0.5)]}.get(state, [])

    worked = worked_out(["start"], next_of, lambda s: {"good": 1.0, "bad": -1.0}.get(s),
                        lambda s: CHANCE if s == "dealing" else HERS)
    at = worked.at("start")
    assert not worked.chance_settled and worked.chance[at] <= 0.5 <= worked.chance_upper[at]


def test_numbered_frontier_preserves_forced_distances_and_unknown_successors() -> None:
    transitions = {
        0: [1, 7],  # a known winning child is sufficient
        2: [1, 1, 3],  # the reply can delay, including duplicate legal paths
        3: [1],
        4: [1, 7],  # while a missing reply prevents a forced win
        5: [5],
        8: [2, 3],
        9: [10, 11],
        11: [10],
    }
    terminals = {1: 1.0, 6: 0.0, 10: -1.0}
    owners = {2: AGAINST, 4: AGAINST}
    result = worked_out_by_number(
        12, lambda state: None if state == 7 else state,
        lambda state: transitions.get(state, ()), terminals.get,
        lambda state: owners.get(state, HERS),
    )
    assert not result.complete
    assert [result.what_it_comes_to(state) for state in range(12)] == [
        (1, 1), (1, 0), (1, 2), (1, 1), (0, -1), (0, -1), (0, 0), None,
        (1, 2), (-1, 2), (-1, 0), (-1, 1),
    ]

    named = worked_out(
        (state for state in range(12) if state != 7),
        lambda state: ((f"path-{i}", child) for i, child in enumerate(transitions.get(state, ()))),
        terminals.get, lambda state: owners.get(state, HERS), most=11,
    )
    assert not named.complete
    assert [named.what_it_comes_to(state) for state in range(12)] == [
        result.what_it_comes_to(state) for state in range(12)
    ]
