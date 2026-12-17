"""She plays whole games in her head against the program her world runs, at the strongest the world has run it, and
looks back at where they showed her wrong (core/agency/a_game_she_plays_unseen.py).

Bryan, 15 December 2026: "imagine if she could run a bunch of games with Stockfish at full depth and her at full
strategic cognitive capacity ... each mentally and pick up what there was to learn. THAT would be useful".
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

import core.agency.a_game_she_plays_unseen as unseen
import core.agency.endings_on_their_time as endings_on_their_time
import core.agency.playing_pieces_by_kind as pieces
import core.agency.practising_between_games as practice
from core.agency.pieces_by_their_kind import FIRST, SECOND, moves
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit

#: The steps of her turn, in the order her turn at a board takes them (playing_pieces_by_kind._play).
STEPS = ("_worked_out_ahead", "_decided_with_no_look", "_the_areas", "_expected_with_the_areas", "search", "_checked",
         "_held_to_what_can_change", "_held_to_the_areas")
#: And where they stand in each turn as written, with the step taken only on a board of few pieces she has proofs for.
WRITTEN = (*STEPS[:2], "_move_from_retained_policy", *STEPS[2:])


def _rules() -> SimpleNamespace:
    return SimpleNamespace(start=dict(CHESS.the_start().cells))


class _Rehearsing:
    def __init__(self) -> None:
        self.played_on = 0

    def plays_on(self, _game) -> None:
        self.played_on += 1

    def weights_to_play(self, _family):
        return None


def _found(move, by: str = "a look", score: int = 10) -> SimpleNamespace:
    return SimpleNamespace(move=move, by=by, score=score, mate=False)


class _NoEndings:
    """Endings worked out on the other side's time, with none to work out."""

    def __init__(self, kept) -> None:
        self.kept = dict(kept)

    def start(self, family_of, position, seconds) -> None:
        pass

    def stop(self) -> None:
        pass

    def into(self, endings):
        return endings

    def close(self) -> dict:
        return {}


def test_her_turn_in_her_head_takes_the_steps_of_her_turn_at_a_board_in_their_order(monkeypatch) -> None:
    """Her turn in her head is her turn at a board with the screen taken away, step for step."""
    import core.agency.searching_by_kind as searching

    taken: list[str] = []
    legal = moves(CHESS, CHESS.the_start())

    def step(name, value):
        def took(*_args, **_kwargs):
            taken.append(name)
            return value(*_args) if callable(value) else value
        return took

    monkeypatch.setattr(pieces, "_worked_out_ahead", step("_worked_out_ahead", "ready"))
    monkeypatch.setattr(pieces, "_decided_with_no_look", step("_decided_with_no_look", (None, "ready")))
    monkeypatch.setattr(pieces, "_the_areas", step("_the_areas", "areas"))
    monkeypatch.setattr(pieces, "_expected_with_the_areas", step("_expected_with_the_areas", None))
    monkeypatch.setattr(searching, "search", step("search", _found(legal[0])))
    monkeypatch.setattr(pieces, "_checked", step("_checked", lambda ready, found, *_: found))
    monkeypatch.setattr(pieces, "_held_to_what_can_change", step("_held_to_what_can_change",
                                                                 lambda *args: args[4]))
    monkeypatch.setattr(pieces, "_held_to_the_areas", step("_held_to_the_areas", lambda *args: args[2]))
    game = pieces._Game(learned=_rules(), believed=CHESS.the_start())
    found = unseen.her_turn_with_nothing_to_see(game, CHESS, _Rehearsing(), thinks=1.0, threads=1, prepared="kept")
    assert taken == list(STEPS) and found.move == legal[0]


def test_the_steps_stand_in_the_same_order_in_both_turns() -> None:
    """Held to her turn at a board as it is written: a step added there, moved, or taken out shows here."""
    import re

    for turn in (pieces._play, unseen.her_turn_with_nothing_to_see):
        code = "\n".join(line.split("#")[0] for line in inspect.getsource(turn).splitlines())
        # From where her turn begins: what comes before it is how the function is set up, not a step.
        code = code[code.index("rehearsing.plays_on(game)"):]
        at = [re.search(r"\bsearch\s*[(,]\s*family" if name == "search" else rf"\b{name}\s*[(,]", code).start()
              for name in WRITTEN]
        assert at == sorted(at), turn.__name__


def test_a_move_decided_with_no_look_is_played_with_none(monkeypatch) -> None:
    import core.agency.searching_by_kind as searching

    legal = moves(CHESS, CHESS.the_start())
    monkeypatch.setattr(pieces, "_decided_with_no_look", lambda *args: (_found(legal[3], by="the only move"), None))
    monkeypatch.setattr(searching, "search", lambda *args, **kwargs: pytest.fail("searched a decided move"))
    game = pieces._Game(learned=_rules(), believed=CHESS.the_start())
    found = unseen.her_turn_with_nothing_to_see(game, CHESS, _Rehearsing(), thinks=1.0, threads=1)
    assert found.move == legal[3]


def _a_game(monkeypatch, *, called_away=lambda: False, by: str = "a look", first: int = FIRST):
    """A whole game in her head, her turn her first legal move judged as ``by`` and theirs their first legal move."""
    paces: list[float] = []

    def her_turn(game, family, rehearsing, *, thinks, threads, prepared=None, endings=None, proof_record=""):
        paces.append(thinks)
        return _found(moves(family, game.believed)[0], by=by, score=len(game.judged))

    monkeypatch.setattr(unseen, "her_turn_with_nothing_to_see", her_turn)
    # What she does on their time is held to its own tests below; here it does nothing.
    monkeypatch.setattr(pieces, "_think_on_their_time", lambda *args: None)
    monkeypatch.setattr(endings_on_their_time, "EndingsOnTheirTime", _NoEndings)
    asked: list[int] = []

    def answering(position, earlier, legal):
        asked.append(len(earlier))
        return legal[0]

    came = unseen.a_game_unseen({"rules": _rules()}, None, family=CHESS, first=first, answering=answering,
                                against="a program", threads=1, called_away=called_away)
    return came, paces, asked


def test_a_game_in_her_head_is_played_to_its_end_and_paced_by_theirs(monkeypatch) -> None:
    came, paces, asked = _a_game(monkeypatch)
    assert came is not None and came.points is not None and came.against == "a program"
    assert came.plies >= 2 and asked and len(paces) >= len(asked)
    # Her first turn is given a turn's share; each after it, as long as they take and never less.
    assert paces[0] == pieces.THINKS_S and min(paces) >= pieces.THINKS_S
    # The positions before theirs are those met before it, as the program is asked in the world.
    assert asked[0] == 1


def test_she_may_be_the_side_that_moves_second(monkeypatch) -> None:
    came, _paces, asked = _a_game(monkeypatch, first=SECOND)
    assert came is not None and asked[0] == 0


def test_a_game_broken_off_comes_to_nothing(monkeypatch) -> None:
    calls = iter(range(10_000))
    came, _paces, _asked = _a_game(monkeypatch, called_away=lambda: next(calls) >= 6)
    assert came is None


def test_a_move_she_did_not_judge_shows_her_nothing(monkeypatch) -> None:
    """A move that was the only one, or worked out to the end, is not a judgement of hers, as at a board."""
    monkeypatch.setattr(pieces, "_judged", lambda *args: pytest.fail("kept as a judgement"))
    came, _paces, _asked = _a_game(monkeypatch, by="worked out to the end")
    assert came is not None and came.shown_wrong == ()


def test_games_in_her_head_are_kept_apart_by_whom_they_were_against() -> None:
    games = unseen.UnseenGames()
    games.came(unseen.Unseen("a program", 0.5, 80, ("a",), 300.0))
    games.came(unseen.Unseen("a program", 1.0, 60, (), 200.0))
    games.came(unseen.Unseen("a program", None, 10, (), 20.0))
    assert games.played == {"a program": 2} and games.points == {"a program": 1.5}
    assert unseen.UnseenGames.from_memory(games.as_memory()) == games
    assert unseen.UnseenGames.from_memory({"played": {"x": "not a count"}}) == unseen.UnseenGames()


def test_the_program_is_run_as_the_world_ran_it_at_its_strongest() -> None:
    way = SimpleNamespace
    ways = [(way(took_at_most_s=2.0, seen_at=5.0), 9), (way(took_at_most_s=60.0, seen_at=1.0), 1),
            (way(took_at_most_s=60.0, seen_at=3.0), 2)]
    assert unseen.the_strongest_way(ways) is ways[2][0]


@pytest.fixture
def a_board_she_keeps(monkeypatch):
    from core.agency.where_she_was_shown_wrong import ShownWrong

    rehearsal = SimpleNamespace(shown_wrong=ShownWrong())
    held = SimpleNamespace(came_to=lambda *_: pytest.fail("a game in her head changed what her judgements hold"))
    kept = {"rules": SimpleNamespace(start=_rules().start, first_was_hers=True, family=lambda **_: CHESS),
            "looks": "looks", "app": "an app", "held": held}
    # A holder of its own, put back after: what practice holds outlives a test that writes into it.
    monkeypatch.setattr(practice, "_HELD", {})
    monkeypatch.setattr(practice, "_held", lambda name, written: practice._HELD.update(
        kept=kept, rehearsal=rehearsal) or kept)
    monkeypatch.setattr(practice, "_PLAYING", 0)
    monkeypatch.setattr(practice, "_cores_to_practise_with", lambda: 1)
    monkeypatch.setattr(practice, "_the_board_she_last_played", lambda: None)
    beside: dict = {}
    import core.runtime.what_she_learned as learned
    import core.skills.screen_pursuit_board_of_pieces as board

    monkeypatch.setattr(learned, "recall_beside", lambda name, part: beside.get((name, part)))
    monkeypatch.setattr(learned, "remember_beside", lambda name, part, data: beside.__setitem__((name, part), data))
    kept_again: list = []
    monkeypatch.setattr(board, "_keep_what_she_learned", lambda *args: kept_again.append(args))
    return rehearsal, beside, kept_again


def test_a_round_of_it_leaves_where_it_showed_her_wrong_to_look_back_at(a_board_she_keeps, monkeypatch) -> None:
    import json

    rehearsal, beside, kept_again = a_board_she_keeps
    asked: list = []
    monkeypatch.setattr(practice, "_the_other_side_as_the_world_runs_it",
                        lambda kept, name, family, first, way=None: (asked.append(way) or (lambda *a: None),
                                                                     "a program", lambda: None))
    monkeypatch.setattr(unseen, "a_game_unseen",
                        lambda *args, **kwargs: unseen.Unseen("a program", 0.5, 90, ("p1", "p2"), 300.0))
    done, paid = practice._plays_a_game_unseen("a-board", (1, 1))
    assert asked == [unseen.the_strongest_way]
    assert done["played unseen"]["shown wrong"] == 2 and paid is None
    assert rehearsal.shown_wrong.waiting == ["p1", "p2"] and kept_again
    assert json.loads(beside[("a-board", practice._UNSEEN)]) == {"played": {"a program": 1},
                                                                  "points": {"a program": 0.5}}
    # A game that showed her nothing pays nothing, and keeps nothing of hers.
    monkeypatch.setattr(unseen, "a_game_unseen",
                        lambda *args, **kwargs: unseen.Unseen("a program", 1.0, 70, (), 250.0))
    kept_again.clear()
    assert practice._plays_a_game_unseen("a-board", (1, 1))[1] == 0.0 and not kept_again


def test_with_no_program_the_world_runs_there_is_no_round(a_board_she_keeps, monkeypatch) -> None:
    monkeypatch.setattr(practice, "_the_other_side_as_the_world_runs_it",
                        lambda *args, **kwargs: (None, "", lambda: None))
    assert practice._plays_a_game_unseen("a-board", (1, 1)) is None


def test_it_is_a_round_of_practice_that_gathers_for_looking_back() -> None:
    assert "plays a game unseen" in practice._ROUNDS
    assert practice._A_ROUND_OF["plays a game unseen"] is practice._plays_a_game_unseen
    assert "plays a game unseen" in practice._GATHER_FOR_A_REHEARSAL


def test_while_the_program_thinks_she_does_what_she_does_on_their_time_at_a_board(monkeypatch) -> None:
    """As at a board: on their time she looks at what she expects to face and works out an ending the game can come to;
    her turn stops the ending, and what it finished is hers to search with and is given back when the game ends."""
    happened: list[str] = []
    finished = {("an", "ending"): "worked out"}

    class Endings(_NoEndings):
        def start(self, family_of, position, seconds) -> None:
            assert family_of() is CHESS and seconds >= pieces.THINKS_S
            happened.append("endings begun")

        def stop(self) -> None:
            happened.append("endings stopped")

        def into(self, endings):
            return {**(endings or {}), **finished}

        def close(self) -> dict:
            return dict(finished)

    searched_with: list = []

    def her_turn(game, family, rehearsing, *, thinks, threads, prepared=None, endings=None, proof_record=""):
        happened.append("her turn")
        searched_with.append(endings)
        return _found(moves(family, game.believed)[0])

    def answering(position, earlier, legal):
        happened.append("their answer")
        return legal[0] if len(happened) < 40 else None

    monkeypatch.setattr(unseen, "her_turn_with_nothing_to_see", her_turn)
    monkeypatch.setattr(pieces, "_think_on_their_time",
                        lambda game, rehearsing, pool, thinks: happened.append("looks ahead"))
    monkeypatch.setattr(endings_on_their_time, "EndingsOnTheirTime", Endings)
    came = unseen.a_game_unseen({"rules": _rules()}, None, family=CHESS, first=FIRST, answering=answering,
                                against="a program", threads=1, called_away=lambda: False)
    assert happened[:4] == ["endings stopped", "her turn", "looks ahead", "endings begun"]
    assert happened[4:8] == ["their answer", "endings stopped", "her turn", "looks ahead"]
    assert all(found == finished for found in searched_with)
    assert came is not None and came.endings_finished == finished


def test_a_board_of_few_pieces_is_played_by_a_policy_she_proved(monkeypatch) -> None:
    """In her head as at a board, a position of no more than eight pieces with a policy her record keeps proved is
    played by it, without a look; with no record of hers to keep one, it is not asked."""
    import core.agency.searching_by_kind as searching

    few = {square: piece for square, piece in CHESS.the_start().cells.items() if piece[1] == "K"}
    few.update(dict([kv for kv in CHESS.the_start().cells.items() if kv[1][1] == "P"][:2]))
    few.update(dict([kv for kv in CHESS.the_start().cells.items() if kv[1][1] == "P"][-2:]))
    position = pieces.Position(cells=few, turn=FIRST, unmoved=frozenset())
    legal = moves(CHESS, position)
    assert legal and len(few) <= 8
    monkeypatch.setattr(pieces, "_decided_with_no_look", lambda *args: (None, None))
    asked: list = []
    monkeypatch.setattr(pieces, "_move_from_retained_policy", lambda record, family, at, moves_left: asked.append(
        record) or _found(moves_left[1], by="replayed board policy"))
    monkeypatch.setattr(searching, "search", lambda *args, **kwargs: pytest.fail("looked at a proved position"))
    game = pieces._Game(learned=_rules(), believed=position)
    found = unseen.her_turn_with_nothing_to_see(game, CHESS, _Rehearsing(), thinks=1.0, threads=1,
                                                proof_record="a board of pieces")
    assert found.move == legal[1] and asked == ["a board of pieces"]
    monkeypatch.setattr(pieces, "_move_from_retained_policy", lambda *args: pytest.fail("asked with no record"))
    monkeypatch.setattr(searching, "search", lambda *args, **kwargs: _found(legal[0]))
    monkeypatch.setattr(pieces, "_held_to_what_can_change", lambda *args: args[4])
    monkeypatch.setattr(pieces, "_held_to_the_areas", lambda *args: args[2])
    assert unseen.her_turn_with_nothing_to_see(game, CHESS, _Rehearsing(), thinks=1.0, threads=1).move == legal[0]


def test_both_turns_open_an_ending_proof_kept_for_the_board_only_where_one_can_serve(monkeypatch) -> None:
    import core.agency.retained_ending_proofs as retained
    import core.agency.what_a_small_ending_comes_to as small

    opened: list = []
    monkeypatch.setattr(retained, "retained_endings",
                        lambda family, pieces=None: opened.append(pieces) or {pieces: "a proof"})
    monkeypatch.setattr(small, "_stands", lambda ending, family: ending if ending == "standing" else None)
    start = CHESS.the_start()
    few = pieces.Position(cells={s: p for s, p in start.cells.items() if p[1] == "K"}, turn=FIRST, unmoved=frozenset())
    material = tuple(sorted(few.cells.values()))
    assert pieces._reopened_for_the_board(CHESS, few, None, "") == {}
    assert pieces._reopened_for_the_board(CHESS, start, None, "a record") == {}
    assert pieces._reopened_for_the_board(CHESS, few, {material: "standing"}, "a record") == {}
    assert not opened
    assert pieces._reopened_for_the_board(CHESS, few, {}, "a record") == {material: "a proof"}
    assert opened == [material]


def test_a_round_keeps_the_endings_a_game_in_her_head_worked_out(a_board_she_keeps, monkeypatch) -> None:
    import core.agency.what_a_small_ending_comes_to as small
    import core.skills.screen_pursuit_board_of_pieces as board

    _rehearsal, beside, _kept_again = a_board_she_keeps
    monkeypatch.setattr(practice, "_the_other_side_as_the_world_runs_it",
                        lambda kept, name, family, first, way=None: (lambda *a: None, "a program", lambda: None))
    given: dict = {}

    def a_game(*args, **kwargs):
        given.update(kwargs)
        return unseen.Unseen("a program", 0.5, 90, (), 300.0, endings_finished={("an", "ending"): "worked out"})

    monkeypatch.setattr(unseen, "a_game_unseen", a_game)
    monkeypatch.setattr(small, "endings_as_bytes", lambda endings: repr(sorted(endings)).encode())
    practice._plays_a_game_unseen("a-board", (1, 1))
    assert given["proof_record"] == board._her_record("an app")
    kept = practice._HELD["kept"]
    assert kept["endings"] == {("an", "ending"): "worked out"}
    assert beside[("a-board", board._ENDINGS)] == repr([("an", "ending")]).encode()
