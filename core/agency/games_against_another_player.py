"""Games against another player in her model of the world: openings, each played to its end once for each way of
hers to play, and her points from each.

Whether one way of hers to play is better than another is shown best by games. Two ways are compared on the same
openings, against the same player at the same strength, so that the way she played is all that differs between a pair
of games. Each opening is a few plies chosen at random from the start, as her practice games begin, and she plays it
from one side or the other in turn. Her searches look at a count of positions, which begins from nothing each time,
and the player forgets every game before each one, so that an opening played the same way twice is the same game.

Her own rules referee every game. The other player chooses among the moves her rules allow, and her rules say when a
game has ended and how. A game in which the other player chooses none of them is not counted, nor are the other games
of its opening. A game that runs past the plies her practice games are given has been ended by neither side, and its
points are counted half to each.

The same player can be asked what it would answer in a game she has not played yet, given the game so far: from
the place it began at and the moves made since, as a player outside her follows a game.

Nothing here knows a game or who the other player is: a player is a way to choose among moves, and her points are a
share of a game.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from core.agency.pieces_by_their_kind import (
    FIRST,
    SECOND,
    Family,
    Move,
    Position,
    after,
    moves,
    outcome,
)
from core.agency.searching_by_kind import allowed
from core.agency.what_a_kind_is_worth import GAME_PLIES_AT_MOST, RANDOM_PLIES

__all__ = ["a_game", "an_opening", "answering_as", "moves_between", "paired_games", "place_of", "position_of",
           "still_plays"]

#: A way of hers to play: the move she makes in a position, given the positions of the game before it.
HerWay = Callable[[Position, list[Position]], Move | None]


def position_of(place: Any) -> Position:
    """A position from a place: its cells as (row, column, side, kind), turn, unmoved squares, passable, count."""
    cells, turn, unmoved, passable, count = place
    return Position(cells={(int(r), int(c)): (int(side), str(kind)) for r, c, side, kind in cells}, turn=int(turn),
                    unmoved=frozenset((int(r), int(c)) for r, c in unmoved),
                    passable=None if not passable else (tuple(passable[0]), tuple(passable[1])), count=int(count))


def place_of(position: Position) -> Any:
    """A position as a place, as a player outside her reads one."""
    return ([(r, c, side, kind) for (r, c), (side, kind) in position.cells.items()], position.turn,
            sorted(position.unmoved), position.passable, position.count)


def an_opening(family: Family, seed: int, plies: int = RANDOM_PLIES) -> tuple[Position, list[Position]] | None:
    """The position ``plies`` moves chosen at random from the start come to, by ``seed``, with the positions before it.
    None where the game ends before then."""
    rng = random.Random(int(seed))
    position, earlier = family.the_start(), []
    for _ in range(int(plies)):
        legal = allowed(family, position)
        if outcome(family, position, legal):
            return None
        earlier.append(position)
        position = after(family, position, rng.choice(legal))
    return position, earlier


def _points(ended: str, hers: int) -> float:
    if ended.startswith("won:"):
        return 1.0 if ended == f"won:{hers}" else 0.0
    return 0.5


def a_game(family: Family, position: Position, earlier: Sequence[Position], *, hers: int, her_way: HerWay,
           their_way: Callable[[Position, list[Move]], Move | None],
           plies_at_most: int = GAME_PLIES_AT_MOST, met: list[Position] | None = None,
           unfinished_points: float | None = 0.5) -> float | None:
    """One game from ``position``, she playing side ``hers`` by ``her_way`` and the other player the other side by
    ``their_way``, which is given the moves her rules allow; her points, by her rules. None where either plays no move
    her rules allow. Each position a move was asked for is added to ``met``, where given. An ongoing game at the cap
    receives the caller’s ``unfinished_points`` (None when measuring only actual endings)."""
    earlier = list(earlier)
    for _ in range(int(plies_at_most)):
        legal = allowed(family, position)
        ended = outcome(family, position, legal)
        if ended:
            return _points(ended, hers)
        if met is not None:
            met.append(position)
        chosen = her_way(position, earlier) if position.turn == hers else their_way(position, legal)
        by_squares = {(m.start, m.end, m.becomes): m for m in legal}
        move = None if chosen is None else by_squares.get((chosen.start, chosen.end, chosen.becomes))
        if move is None:
            return None
        earlier.append(position)
        position = after(family, position, move)
    ended = outcome(family, position)
    return _points(ended, hers) if ended else unfinished_points


def paired_games(family: Family, openings: Sequence[int], ways: Mapping[str, HerWay], player: Callable[[], Any],
                 setting: float, *, threads: int = 1, plies_at_most: int = GAME_PLIES_AT_MOST,
                 met: dict[tuple[int, str], list[Position]] | None = None) -> list[tuple[int, dict[str, float]]]:
    """Each opening, by its seed, played once with each of her ``ways`` against ``player`` at ``setting``, she the
    first side in openings of an even seed and the second in odd ones, from as many threads as ``threads``. For each
    opening whose every game was played, its seed and her points with each way. ``player`` gives, for each game, a
    hold on one copy of the player and with it its way of choosing: from a place, the moves offered as (start, end,
    becomes) and the setting, the place in the list of the move it plays. Where ``met`` is given, each game played
    adds there, under its opening's seed and its way's name, every position a move was asked for in it, whether or
    not its opening is counted."""
    begun = {seed: an_opening(family, seed) for seed in openings}
    games = [(seed, name) for seed in openings if begun[seed] is not None for name in ways]
    seen: dict[tuple[int, str], list[Position]] = {game: [] for game in games}

    def played(game: tuple[int, str]) -> float | None:
        seed, name = game
        position, earlier = begun[seed]
        with player() as choose:

            def theirs(where: Position, legal: list[Move]) -> Move | None:
                chosen = choose(place_of(where), [(m.start, m.end, m.becomes) for m in legal], setting)
                return None if chosen is None else legal[chosen]

            return a_game(family, position, earlier, hers=FIRST if int(seed) % 2 == 0 else SECOND,
                          her_way=ways[name], their_way=theirs, plies_at_most=plies_at_most,
                          met=seen[game] if met is not None else None)

    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as pool:
        points = dict(zip(games, pool.map(played, games), strict=True))
    if met is not None:
        met.update({game: positions for game, positions in seen.items() if positions})
    paired = []
    for seed in openings:
        if begun[seed] is None:
            continue
        each = {name: points[(seed, name)] for name in ways}
        if all(value is not None for value in each.values()):
            paired.append((seed, each))
    return paired


def still_plays(family: Family, player: Callable[[], Any], setting: float) -> bool:
    """Whether ``player`` answers at all: asked for a move where every game begins."""
    begins = family.the_start()
    with player() as choose:
        return choose(place_of(begins), [(m.start, m.end, m.becomes) for m in allowed(family, begins)],
                      setting) is not None


def moves_between(family: Family, positions: Sequence[Position]) -> list[Move] | None:
    """The moves that take each position to the next, by her rules; None where one follows from none."""
    made = []
    for before, then in zip(positions, positions[1:], strict=False):
        move = next((m for m in moves(family, before) if after(family, before, m).key() == then.key()), None)
        if move is None:
            return None
        made.append(move)
    return made


def answering_as(answer: Callable[[Any, list[tuple[Any, Any, Any]], list[tuple[Any, Any, Any]]], int | None],
                 family: Family) -> Callable[[Position, list[Position], list[Move]], Move | None]:
    """A player outside her as a way to foretell its answer in a position of a game, given the positions before it
    from the game's start: ``answer`` is asked with the place the game began at, the moves made since and the moves her
    rules allow, as (start, end, becomes), and gives the place in that list of the move it answers."""

    def answering(position: Position, earlier: list[Position], legal: list[Move]) -> Move | None:
        made = moves_between(family, [*earlier, position])
        if made is None:
            return None
        chosen = answer(place_of(earlier[0] if earlier else position),
                        [(m.start, m.end, m.becomes) for m in made], [(m.start, m.end, m.becomes) for m in legal])
        return None if chosen is None else legal[chosen]

    return answering
