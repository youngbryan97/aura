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

from core.agency.a_game_made_and_played import ends_held_apart, family_of, reading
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
    #: Ends her player's rules do not hold, which her games are held to after each move as the page's are
    #: (``ends_held_apart``): her search does not look ahead for them, and plays as though they were not there.
    unforeseen: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0


def _floor_value(x: Any) -> Any:
    """Plain data on the floor, as floor.value has it in the page: a number as it is, a list a list."""
    from core.cognition.the_floor_she_stands_on import NOTHING, from_list

    if x is None:
        return NOTHING
    if isinstance(x, (list, tuple)):
        return from_list([_floor_value(v) for v in x])
    return int(x)


def _held_apart(course: dict[str, Any], family: Family, position: Position, peak: list[int]) -> tuple[str, dict[str, Any]] | None:
    """How the game ends where one of the course's ends her player's rules do not hold holds now, read as the board engine
    reads it (game.holds in core/making/pieces/game.js), its ends in their order: so many or fewer left of a side that had
    more (``peak``), a kind a side began with taken, so many of a side's in a row, every square filled, or a floor term given
    the board as a side sees it now and as it began. A term that cannot be run is passed over, as the page passes it over."""
    from core.cognition.the_floor_she_stands_on import (
        NOTHING,
        FloorResourceLimit,
        OutOfFuel,
        Stuck,
        read_back,
        run,
    )

    apart = ends_held_apart(course)
    if not apart:
        return None
    cells, sides = position.cells, (FIRST, 1 - FIRST)
    n = [sum(1 for s, _ in cells.values() if s == side) for side in sides]
    names = {name.lower(): name for name in family.kinds}

    def of(e: dict[str, Any], side: int | None, say: str) -> tuple[str, dict[str, Any]]:
        then = e.get("then") or "wins"
        if then == "most":
            return ("drawn: as many each" if n[0] == n[1] else f"won:{0 if n[0] > n[1] else 1}"), e
        if then == "draws" or side is None:
            return f"drawn: {say}", e
        return (f"won:{1 - side}" if then == "loses" else f"won:{side}"), e

    started = family.the_start().cells
    for e in course.get("ends") or []:
        when = e.get("when")
        if e not in apart:
            if when == "reach":
                for side in sides:
                    far = family.rows - 1 if side == FIRST else 0
                    if any(s == side and square[0] == far and family.kind(letter).wins_arriving for square, (s, letter) in cells.items()):
                        return of(e, side, "the far side reached")
            continue
        if when == "left":
            least = int(e.get("n") or 0)
            for side in sides:
                if n[side] <= least and max(peak[side], n[side]) > least:
                    return of(e, side, f"{n[side]} left")
        elif when == "taken":
            kind = names.get(str(e.get("kind") or "").lower())
            for side in sides:
                had = any(s == side and letter == kind for s, letter in started.values())
                if kind is not None and had and not any(s == side and letter == kind for s, letter in cells.values()):
                    return of(e, side, f"the {kind} taken")
        elif when == "line":
            many = int(e.get("n") or 3)
            for r in range(family.rows - 1, -1, -1):
                for c in range(family.columns):
                    here = cells.get((r, c))
                    if here is None:
                        continue
                    for dc, dr in ((1, 0), (0, -1), (1, -1), (1, 1)):
                        k = 1
                        while k < many and (cells.get((r + dr * k, c + dc * k)) or (None,))[0] == here[0]:
                            k += 1
                        if k >= many:
                            return of(e, here[0], f"{many} in a row")
        elif when == "full":
            if len(cells) == family.rows * family.columns:
                return of(e, None, "no square left")
        elif when == "holds":
            term = read_back(e["term"])
            for side in sides:
                given = [_floor_value(reading(family, cells, side)), _floor_value(reading(family, started, side))]
                try:
                    said = run(term, given, fuel=int(e.get("fuel") or 100_000))
                except (OutOfFuel, Stuck, FloorResourceLimit, RecursionError):
                    continue
                if said is not NOTHING and said != 0:
                    return of(e, side, str(e.get("said") or "it holds"))
    return None


def _end_of(course: dict[str, Any], family: Family, position: Position, ended: str) -> dict[str, Any] | None:
    """Which of the course's ends a finished game came to."""
    ends = course.get("ends") or []
    if ended in {"drawn: the count", "drawn: repeated"}:
        return next((e for e in ends if e.get("when") == ("count" if ended == "drawn: the count" else "repeats")), None)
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
    peak = [sum(1 for s, _ in position.cells.values() if s == side) for side in (FIRST, 1 - FIRST)]

    def how_it_stands() -> tuple[str, dict[str, Any] | None]:
        apart = _held_apart(course, family, position, peak)
        if apart is not None:
            return apart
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
        before = [sum(1 for s, _ in position.cells.values() if s == side) for side in (FIRST, 1 - FIRST)]
        peak = [max(a, b) for a, b in zip(peak, before, strict=True)]
        position = after(family, position, move)
        plies += 1
        ended, end = how_it_stands()
    return Played(players=players, ended=ended, end=end, moves=plies, opening=opening)


def played_by_her(course: dict[str, Any], *, seconds: float, nodes: int = NODES_A_MOVE, rounds: int = 0) -> PlayTest:
    """Her own player's games of ``course``, for about ``seconds``: rounds of three games, her against a side moving at
    random with each side once, and her against herself after an opening of one random move each. At least one round is
    played; another is begun while there is time, up to ``rounds`` where that is given."""
    family, gaps = family_of(course, apart=True)
    test = PlayTest(gaps=list(gaps), nodes=nodes, unforeseen=ends_held_apart(course))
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
