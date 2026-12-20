"""A game against a program her world runs, played whole in her head: each of her turns the steps of her turn at a
board, and each of theirs a copy of the program run as the world ran it at its strongest.

Bryan, 15 December 2026: "imagine if she could run a bunch of games with Stockfish at full depth and her at full
strategic cognitive capacity ... each mentally and pick up what there was to learn. THAT would be useful". A game on
screen waits on the screen, needs the machine to herself, and is one of the two dozen a day a standing grant allows.
Here her turn takes the steps of a turn at a board in their order (her_turn_with_nothing_to_see, below),
with what she has worked out ahead and the endings she has solved, on the cores practice may use; and the program
answers as the world ran it giving it the longest to think (core/skills/a_judge_her_world_keeps.py). A game takes as
long as both sides think, which is no shorter than the same game on a board, less what the screen costs.

What it leaves is what a game in the world leaves for practice: the places where her judgement fell out of line with
the rest of the game, to be looked at again for longer (core/agency/where_she_was_shown_wrong.py), from which a
rehearsal learns only what its own match keeps. Its points are kept apart from games in the world and change nothing
she plays by. Her record of how her judgements turn out prices a draw in her play, and a game against a copy, by her
model of the rules, is not the test a game in the world is.

Nothing here knows a game: a board is any record she keeps of one, and the other side any program her world runs.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("Aura.AGameShePlaysUnseen")

__all__ = ["Unseen", "UnseenGames", "a_game_unseen", "her_turn_with_nothing_to_see", "the_strongest_way"]


def the_strongest_way(ways: list[tuple[Any, int]]) -> Any:
    """Of the ways the world has run a program (each with how many answers the world had of it run so), the one it gave
    the longest to answer: the most the world has asked of it. The latest of those given as long."""
    return max(ways, key=lambda one: (one[0].took_at_most_s, one[0].seen_at))[0]


@dataclass(frozen=True)
class Unseen:
    """What one game in her head came to: whom it was against, her points (None where it was broken off, or went
    further than she has seen a game in the world go), how many moves were made, the places it showed her wrong, how
    long it took, the moves (as her logs name them), and whether it went further than she has seen a game go."""

    against: str
    points: float | None
    plies: int
    shown_wrong: tuple[str, ...]
    seconds: float
    moves: tuple[str, ...] = ()
    past_what_she_has_seen: bool = False
    endings_finished: dict = field(default_factory=dict, compare=False, repr=False)


@dataclass
class UnseenGames:
    """Her games in her head at one board, by whom they were against: how many were played to an end, and her points
    in them. Kept apart from games in the world."""

    played: dict[str, int] = field(default_factory=dict)
    points: dict[str, float] = field(default_factory=dict)

    def came(self, game: Unseen) -> None:
        if game.points is None:
            return
        self.played[game.against] = self.played.get(game.against, 0) + 1
        self.points[game.against] = self.points.get(game.against, 0.0) + float(game.points)

    def as_memory(self) -> dict[str, Any]:
        return {"played": dict(self.played), "points": dict(self.points)}

    @classmethod
    def from_memory(cls, held: Any) -> UnseenGames:
        held = held if isinstance(held, dict) else {}
        try:
            return cls(played={str(k): int(v) for k, v in dict(held.get("played") or {}).items()},
                       points={str(k): float(v) for k, v in dict(held.get("points") or {}).items()})
        except (TypeError, ValueError):
            return cls()


def her_turn_with_nothing_to_see(game: Any, family: Any, rehearsing: Any, *, thinks: float, threads: int,
                                 prepared: Any = None, endings: Any = None, proof_record: str = "") -> Any:
    """Her move at ``game.believed`` with no board to look at nor clock to keep: the steps of her turn at a board
    (playing_pieces_by_kind._play), in their order, each as it is there. Nothing is picked up to learn from and nothing
    refused, for her rules are the game; and she does not stop to look longer, for that pause is spent from the time of
    what somebody asked of her. Blocks; run it in a thread.

    Where ``proof_record`` names her record, a position of no more than eight pieces with a policy her record keeps
    proved is played by it, as at a board."""
    from core.agency.pieces_by_their_kind import FIRST, moves
    from core.agency.playing_pieces_by_kind import (
        _a_place,
        _checked,
        _decided_with_no_look,
        _expected_with_the_areas,
        _held_to_the_areas,
        _held_to_what_can_change,
        _move_from_retained_policy,
        _named,
        _the_areas,
        _the_most_a_look_may_take,
        _worked_out_ahead,
    )
    from core.agency.searching_by_kind import Found, search

    rehearsing.plays_on(game)
    weights = rehearsing.weights_to_play(family)
    legal = moves(family, game.believed)
    if not legal:
        return Found(None, 0, 0, 0, [])
    set_aside: list[Any] = []
    failed_here = game.went_wrong.already_failed_at(_a_place(game.believed, game.learned.start, family))
    if failed_here:
        again = [one for one in legal if _named(one) in failed_here]
        if again and len(again) < len(legal):
            set_aside = list(again)
    ready = _worked_out_ahead(prepared, game, family, weights, legal) if prepared is not None and not set_aside else None
    decided, ready = _decided_with_no_look(game, family, legal, set_aside, ready, endings)
    if decided is None and proof_record and not set_aside and 0 < len(game.believed.cells) <= 8:
        decided = _move_from_retained_policy(proof_record, family, game.believed, legal)
    if decided is not None:
        return decided
    areas = _the_areas(game, family, weights)
    game.weights_seen = dict(weights.worth) if weights else {}
    expected = _expected_with_the_areas(game, areas)
    most = _the_most_a_look_may_take(thinks, False, None)
    found = search(family, game.believed, seconds=most, weights=weights, earlier=game.earlier, set_aside=set_aside,
                   threads=threads, wary=FIRST, soft=thinks if most > thinks else None, expected=expected,
                   endings=endings, unhurried=True)

    def search_only(aside: list[Any], deepest: int = 0, at_least: int | None = None) -> Any:
        return search(family, game.believed, seconds=max(0.2, thinks / 2), weights=weights, earlier=game.earlier,
                      set_aside=list(dict.fromkeys([*set_aside, *aside])), threads=threads, wary=FIRST,
                      expected=expected, endings=endings, deepest=deepest, at_least=at_least)

    if ready is not None:
        found = _checked(ready, found, legal, search_only)
    found = _held_to_what_can_change(game, family, legal, set_aside, found, search_only)
    return _held_to_the_areas(game, areas, found, [m for m in legal if m not in set_aside], search_only)


def a_game_unseen(kept: dict[str, Any], rehearsal: Any, *, family: Any, first: int, answering: Callable[..., Any],
                  against: str, threads: int, called_away: Callable[[], bool], proof_record: str = "") -> Unseen | None:
    """One game from the start of the board kept as ``kept``, she the first side of her model and ``first`` the side
    that moves first, against ``answering`` (from a position, the positions before it and the moves her rules allow,
    the move it answers), named ``against``. Her turns are paced by theirs, as at a board with no clock: as long as
    they take, and never less than a turn of hers is given. None where it was broken off for ``called_away`` or a side
    played no move her rules allow. Blocks; run it in a thread.

    Where her rules give no count of moves after which a game is drawn, a game that goes more moves since the last
    that cannot be undone than any game in the world was seen to go on at has gone where she does not know how the
    world scores it. It stops there with no points, and what it showed her before is kept. LIVE 15 December 2026 she
    won a game in her head against the program at its strongest: past fifty moves of an even ending with nothing
    taken, the program held the game drawn, as the world's rules make it, and gave its rook away; her rules, which
    had not learned that draw, played on and took it. Rebuilt from her log, the program's move cost it a rook with the
    count at nought and nothing with the count run out.

    While the program thinks she does what she does on their time at a board: looks at the position she expects to
    face, and works out the endings the game can still come down to (core/agency/endings_on_their_time.py). Her turns
    in her head were measured without them, and a change to her play that shows only on their time showed nowhere. The
    endings finished are given back on what the game came to (``endings_finished``)."""
    from concurrent.futures import ThreadPoolExecutor

    from core.agency.endings_on_their_time import EndingsOnTheirTime
    from core.agency.games_against_another_player import a_game
    from core.agency.pieces_by_their_kind import FIRST, Position
    from core.agency.playing_pieces_by_kind import (
        THINKS_S,
        _a_place,
        _expect_back,
        _Game,
        _judged,
        _named,
        _Rehearsing,
        _reopened_for_the_board,
        _their_pace,
        _think_on_their_time,
    )
    from core.agency.where_she_was_shown_wrong import places_shown_wrong

    rules = kept["rules"]
    start = Position(cells=dict(rules.start), turn=first, unmoved=frozenset(rules.start))
    game = _Game(learned=rules, believed=start)
    game.first_is_hers = first == FIRST
    rehearsing = _Rehearsing(rehearsal)
    # As she faces a program at a board where she is not practising: she plays to win, and a draw is what her record
    # of games in the world prices it at.
    rehearsing.faces(game, kept.get("held"), None, False)
    prepared, endings = kept.get("prepared"), kept.get("endings")
    ponder_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pondering")
    on_their_time = EndingsOnTheirTime(endings if endings is not None else {})
    met: list[Position] = []
    made: list[str] = []
    began = time.monotonic()
    broken_off = past = False
    seen_going_on = None if getattr(family, "count_to_draw", 0) else getattr(rules, "went_on_count", None)

    def gone_past(position: Position) -> bool:
        nonlocal past
        past = past or (seen_going_on is not None and position.count > int(seen_going_on))
        return past

    def hers(position: Position, earlier: list[Position]) -> Any:
        nonlocal broken_off, endings
        # Their time is over: what her look on it found is in her search's table, and the ending being worked out
        # stops, what it finished hers to use.
        game.pondering.settle()
        on_their_time.stop()
        endings = on_their_time.into(endings)
        if called_away():
            broken_off = True
            return None
        if gone_past(position):
            return None
        game.believed, game.earlier = position, list(earlier)
        reopened = _reopened_for_the_board(family, position, endings, proof_record)
        endings = {**(endings or {}), **reopened} if reopened else endings
        thinks = _their_pace(game, THINKS_S)
        found = her_turn_with_nothing_to_see(game, family, rehearsing, thinks=thinks, threads=threads,
                                             prepared=prepared, endings=endings, proof_record=proof_record)
        if found is None or found.move is None:
            return None
        game.last_share = thinks
        _expect_back(game, family, found.move, found, prepared)
        # Kept as a judgement where it was one, as at a board: not the only move, nor one worked out to the end.
        if found.by not in ("the only move", "worked out to the end", "nothing can change after it"):
            _judged(game, _a_place(position, rules.start, family), found.move, found)
        game.made += 1
        made.append(_named(found.move))
        return found.move

    def theirs(position: Position, legal: list[Any]) -> Any:
        nonlocal broken_off
        if called_away():
            broken_off = True
            return None
        if gone_past(position):
            return None
        game.believed, game.earlier = position, list(met[:-1])
        thinks = _their_pace(game, THINKS_S)
        _think_on_their_time(game, rehearsing, ponder_pool, thinks)
        # The game has no end of its own to bound the ending by: it may run as long as they have taken at most to
        # answer, and her turn stops it sooner.
        on_their_time.start(lambda: family, position, max([*game.answers_s, thinks]))
        asked = time.monotonic()
        move = answering(position, met[:-1], legal)
        game.answers_s.append(time.monotonic() - asked)
        if move is not None:
            game.they_went[(move.start, move.end)] = game.they_went.get((move.start, move.end), 0) + 1
            game.theirs += 1
            made.append(_named(move))
        return move

    try:
        points = a_game(family, start, [], hers=FIRST, her_way=hers, their_way=theirs, met=met,
                        unfinished_points=None)
    finally:
        ponder_pool.shutdown(wait=False, cancel_futures=True)
        finished = on_their_time.close()
    if broken_off:
        return None
    return Unseen(against=against, points=None if past else points, plies=len(met),
                  seconds=time.monotonic() - began, moves=tuple(made), past_what_she_has_seen=past,
                  shown_wrong=tuple(places_shown_wrong(game.judged)) if points is not None or past else (),
                  endings_finished=finished)
