"""A game she made, played by her own player: whether it ends, whether it is won, and whether playing well wins it.

The page a game is tried in plays it with a rival that looks a few steps ahead, and gives that a few seconds in all
(core/making/frame.js). On a board of any size the rival gets through a few moves in that time, and a game that is won only
by playing well can look like one that cannot be won. Where her board player can hold the game as it was made
(core/agency/a_game_made_and_played.py), she plays it herself, as she practises a game she has played: each move searched
to the positions a practice move is searched to, a game cut off where a practice game is
(core/agency/what_a_kind_is_worth.py). She plays it against herself from openings chosen at random, and against a side
that moves at random. Where her player cannot hold all of it, nothing is played, and what it cannot hold is said:
a game played by other rules than the ones made would tell her nothing about the game she made.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any

from core.agency.a_game_made_and_played import ends_written_as_terms, family_of, reading
from core.agency.pieces_by_their_kind import FIRST, Family, Position, after, moves, outcome
from core.agency.searching_by_kind import search
from core.agency.what_a_kind_is_worth import GAME_PLIES_AT_MOST, NODES_A_MOVE

__all__ = ["HER", "AT_RANDOM", "Played", "PlayTest", "played_by_her"]

HER = "her own player"
AT_RANDOM = "a side moving at random"


@dataclass(frozen=True)
class Played:
    """One game: who played each side, how it ended (as her player says it: "won:0", "won:1", "drawn: ...", or "" for a
    game still going when it was cut off), which of the course's ends it came to, and after how many moves."""

    players: tuple[str, str]
    ended: str
    end: dict[str, Any] | None
    moves: int
    opening: int = 0

    def points(self, player: str) -> float:
        """What the game came to for ``player``: 1 for each side of it that won, a half for each that drew."""
        got = 0.0
        for side, who in enumerate(self.players):
            if who == player:
                got += 1.0 if self.ended == f"won:{side}" else 0.5 if self.ended.startswith("drawn") else 0.0
        return got


@dataclass
class PlayTest:
    games: list[Played] = field(default_factory=list)
    #: What of the game her player has no way to hold; where there is any, nothing was played.
    gaps: list[str] = field(default_factory=list)
    nodes: int = NODES_A_MOVE
    #: The most moves a game was played to; one still going there was cut off, not drawn.
    most: int = GAME_PLIES_AT_MOST
    #: Ends written as floor terms, as each is said: her games end where one holds, as the page's do, but her search does
    #: not look ahead for them, and plays as though they were not there.
    unforeseen: list[str] = field(default_factory=list)
    seconds: float = 0.0


def _floor_value(x: Any) -> Any:
    """Plain data on the floor, as floor.value has it in the page: a number as it is, a list a list."""
    from core.cognition.the_floor_she_stands_on import NOTHING, from_list

    if x is None:
        return NOTHING
    if isinstance(x, (list, tuple)):
        return from_list([_floor_value(v) for v in x])
    return int(x)


def _held_by_term(course: dict[str, Any], family: Family, position: Position) -> tuple[str, dict[str, Any]] | None:
    """How the game ends where an end of it written as a floor term holds, for either side, as the page tells it: given the
    board as the side sees it now and as it began. A term that cannot be run is passed over, as the page passes over it."""
    from core.cognition.the_floor_she_stands_on import (
        NOTHING,
        FloorResourceLimit,
        OutOfFuel,
        Stuck,
        read_back,
        run,
    )

    start = family.the_start().cells
    for e in ends_written_as_terms(course):
        term = read_back(e["term"])
        for side in (FIRST, 1 - FIRST):
            given = [_floor_value(reading(family, position.cells, side)), _floor_value(reading(family, start, side))]
            try:
                said = run(term, given, fuel=int(e.get("fuel") or 100_000))
            except (OutOfFuel, Stuck, FloorResourceLimit, RecursionError):
                continue
            if said is NOTHING or said == 0:
                continue
            then = e.get("then") or "wins"
            if then == "most":
                counts = [sum(1 for s, _ in position.cells.values() if s == one) for one in (FIRST, 1 - FIRST)]
                return ("drawn: as many each" if counts[0] == counts[1] else f"won:{0 if counts[0] > counts[1] else 1}"), e
            return {"wins": f"won:{side}", "loses": f"won:{1 - side}"}.get(then, "drawn: it holds"), e
    return None


def _end_of(course: dict[str, Any], family: Family, position: Position, ended: str) -> dict[str, Any] | None:
    """Which of the course's ends a finished game came to."""
    ends = course.get("ends") or []
    if ended.startswith("won:"):
        winner = int(ended[4:])
        far = family.rows - 1 if winner == FIRST else 0
        arrived = any(side == winner and square[0] == far and family.kind(letter).wins_arriving
                      for square, (side, letter) in position.cells.items())
        if arrived:
            return next((e for e in ends if e.get("when") == "reach"), None)
    if not moves(family, position):
        left = not any(side == position.turn for side, _ in position.cells.values())
        if left:
            found = next((e for e in ends if e.get("when") == "left"), None)
            if found is not None:
                return found
        return next((e for e in ends if e.get("when") == "no moves"), None)
    return None


def _game(course: dict[str, Any], family: Family, players: tuple[str, str], *, nodes: int, chance: random.Random,
          opening: int = 0) -> Played:
    position = family.the_start()

    def how_it_stands() -> tuple[str, dict[str, Any] | None]:
        by_term = _held_by_term(course, family, position)
        if by_term is not None:
            return by_term
        ended = outcome(family, position)
        return ended, (_end_of(course, family, position, ended) if ended else None)

    ended, end = how_it_stands()
    plies = 0
    while not ended and plies < GAME_PLIES_AT_MOST:
        legal = moves(family, position)
        if plies < opening or players[position.turn] == AT_RANDOM:
            move = chance.choice(legal)
        else:
            move = search(family, position, seconds=3600.0, nodes=nodes).move or legal[0]
        position = after(family, position, move)
        plies += 1
        ended, end = how_it_stands()
    return Played(players=players, ended=ended, end=end, moves=plies, opening=opening)


def played_by_her(course: dict[str, Any], *, seconds: float, nodes: int = NODES_A_MOVE, rounds: int = 0) -> PlayTest:
    """Her own player's games of ``course``, for about ``seconds``: rounds of three games, her against a side moving at
    random with each side once, and her against herself after an opening of one random move each. At least one round is
    played; another is begun while there is time, up to ``rounds`` where that is given."""
    family, gaps = family_of(course, apart=True)
    test = PlayTest(gaps=list(gaps), nodes=nodes,
                    unforeseen=[str(e.get("said") or "an end written as a term") for e in ends_written_as_terms(course)])
    if family is None or gaps or not moves(family, family.the_start()):
        if family is not None and not gaps:
            test.gaps.append("no side can move as it begins")
        return test
    began = time.monotonic()
    played = 0
    while played == 0 or (time.monotonic() - began < seconds and (not rounds or played < rounds)):
        chance = random.Random(played + 1)
        test.games.append(_game(course, family, (HER, AT_RANDOM), nodes=nodes, chance=chance))
        test.games.append(_game(course, family, (AT_RANDOM, HER), nodes=nodes, chance=chance))
        test.games.append(_game(course, family, (HER, HER), nodes=nodes, chance=chance, opening=2))
        played += 1
    test.seconds = time.monotonic() - began
    return test
