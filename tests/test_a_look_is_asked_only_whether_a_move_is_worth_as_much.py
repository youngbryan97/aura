"""A look asked only whether a score reaches a mark (core/agency/searching_by_kind.py ``at_least``). LIVE 19 December
2026, against Stockfish, checking a suggestion against her own move by working out what it was worth took 29 of her 148
minutes. Whether it is worth as much is all the check asks."""
from __future__ import annotations

import pytest

from core.agency import searching_by_kind
from core.agency.pieces_by_their_kind import after, moves
from core.agency.playing_pieces_by_kind import _checked
from core.agency.searching_by_kind import Found, _can_be_asked, _compiled, first_weights, search
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, NOBODYS_GAME

GAMES = [CHESS, NOBODYS_GAME, DRAUGHTS]
DEEP = 7

needs_the_build = pytest.mark.skipif(
    _compiled() is None or not _can_be_asked(_compiled()), reason="this build of the compiled search cannot be asked")


def _a_few_moves_in(family, made=6):
    """A position a few moves into the game, each move picked by its place in the list, so no game is known here."""
    position, earlier = family.the_start(), []
    for turn in range(made):
        offered = sorted(moves(family, position), key=lambda m: (m.start, m.end, m.becomes or ""))
        if not offered:
            break
        earlier.append(position)
        position = after(family, position, offered[(7 * turn + 3) % len(offered)])
    return position, earlier


def _alone(family, position, earlier, move, at_least=None):
    others = [m for m in moves(family, position) if m != move]
    return search(family, position, seconds=60.0, nodes=3_000_000, weights=first_weights(family), earlier=earlier,
                  set_aside=others, deepest=DEEP, at_least=at_least)


@needs_the_build
@pytest.mark.parametrize("family", GAMES, ids=lambda family: family.name)
def test_asked_whether_a_move_is_worth_as_much_she_answers_as_its_worth_does(family) -> None:
    position, earlier = _a_few_moves_in(family)
    worked_out = asked = 0
    offered = moves(family, position)
    assert len(offered) > 1
    for move in offered[:6]:
        whole = _alone(family, position, earlier, move)
        if whole.depth != DEEP:
            continue
        worked_out += whole.nodes
        apart = max(60, whole.accounting.get("margin", 0))
        for mark, reaches in ((whole.score - apart, True), (whole.score + apart, False)):
            told = _alone(family, position, earlier, move, at_least=mark)
            assert told.move == move and told.depth == DEEP
            assert (told.score >= mark) is reaches, (move, whole.score, mark, told.score)
            asked += told.nodes / 2
    assert worked_out and asked < worked_out


def test_the_check_names_the_mark_and_the_position_keeps_the_worth_the_look_found() -> None:
    legal = moves(CHESS, CHESS.the_start())
    now = Found(legal[0], 80, 12, 1000, [legal[0]], unsteady=30)
    hint = Found(legal[1], 0, 2, 0, [legal[1]], by="worked out ahead, to check")
    marks = []

    def answering(score):
        def search_only(aside, deepest=0, at_least=None):
            marks.append((deepest, at_least))
            return Found(legal[1], score, 12, 100, [legal[1]])
        return search_only

    kept = _checked(hint, now, legal, answering(50))
    assert kept.move == legal[1] and kept.score == 80 and kept.unsteady == 30
    assert _checked(hint, now, legal, answering(49)).move == legal[0]
    assert marks == [(12, 50), (12, 50)]


@needs_the_build
def test_a_bound_teaches_nothing_of_how_a_score_moves_as_a_look_goes_deeper(monkeypatch) -> None:
    from core.cognition import when_more_thought_changes_the_answer as thought

    noted = []
    monkeypatch.setattr(thought, "noted", lambda *args, **kwargs: noted.append(args))
    start = CHESS.the_start()
    search(CHESS, start, seconds=5.0, nodes=20_000, weights=first_weights(CHESS), at_least=10)
    assert not noted
    search(CHESS, start, seconds=5.0, nodes=20_000, weights=first_weights(CHESS))
    assert len(noted) == 1


def test_a_build_that_cannot_be_asked_works_the_worth_out(monkeypatch) -> None:
    seen = []

    class Before:
        @staticmethod
        def search(*_asked, **how):
            seen.append(how)
            return {"move": None, "nodes": 1}

    monkeypatch.setattr(searching_by_kind, "_compiled", lambda: Before)
    monkeypatch.setattr(searching_by_kind, "_endings_held", lambda *_args: "")
    search(CHESS, CHESS.the_start(), seconds=0.1, nodes=100, weights=first_weights(CHESS), at_least=10, deepest=3)
    assert seen and "asks" not in seen[0] and seen[0]["deepest"] == 3
