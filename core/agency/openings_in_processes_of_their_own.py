"""Openings played with several judgements against another player, in processes of their own: the test of what she learned
from a better one (core/agency/learning_from_a_better_one_at_a_board.py ``_test_by_games``).

Her searches hold no lock of Python's, but the rules that referee each game do, and her own mind runs under the same lock.
MEASURED 13 December 2026 on a copy of her record, at 30,000 positions a move, eight at a time either way and turn about:
on threads each second of the test took 3.4 seconds of her process's time, and one wait in a hundred there came 80 ms
late; in processes of their own it took 0.05, and 25 ms. They played 0.48 openings a second against 0.32.

Each process is given her rules, the weights and the count of positions of each way to play, and where the player is to be
found. It plays whole openings, each once with every way, until its time is up, and writes the points of one down as it
finishes it, so that one called away loses only the opening it was playing. The openings are numbered before they are
handed out, so no two processes play the same one.

Nothing here knows a game, or who the player is.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Mapping
from typing import IO, Any

from core.agency.lessons_in_processes_of_their_own import (
    LessonsApart,
    apart_until_done,
    judges_and_players_found,
    rules_from,
    rules_written,
)
from core.agency.pieces_by_their_kind import Family, Position
from core.agency.searching_by_kind import Weights, search

__all__ = ["openings_played"]


def openings_played(found: LessonsApart, family: Family, ways: Mapping[str, tuple[Weights, int]], player: str,
                    setting: float, openings: range, *, processes: int, seconds: float,
                    called_away: Callable[[], bool] | None = None) -> list[tuple[int, dict[str, float]]]:
    """Each opening whose every game was played, by its number, with her points by each of ``ways`` (the weights she plays
    by and the positions she looks at for a move) against ``player`` at ``setting``: as many of ``openings``, in order, as
    ``processes`` play in about ``seconds``. Ended early where ``called_away`` says she is wanted elsewhere, with those
    played by then. None of them where no process could be had."""
    asked = json.dumps({
        **found.written(), "rules": rules_written(family), "player": player, "setting": float(setting),
        "ways": {name: {"weights": json.loads(weights.as_json()), "nodes": int(nodes)}
                 for name, (weights, nodes) in ways.items()},
        "openings": [openings.start, openings.stop], "processes": int(processes), "seconds": float(seconds)}).encode()
    played = []
    for result in apart_until_done(__name__, asked, processes=processes, seconds=seconds, called_away=called_away):
        for line in result.read().split(b"\n")[:-1]:
            opening, points = json.loads(line)
            played.append((int(opening), {str(name): float(one) for name, one in points.items()}))
    return sorted(played, key=lambda one: one[0])


def a_share(asked: Mapping[str, Any], number: int, out: IO[bytes], *, wanted: Callable[[], bool] = lambda: True) -> int:
    """Process ``number``'s share of the openings, each written to ``out`` as it is played, until its time is up, its
    openings run out, the player answers nothing or it is ``wanted`` no longer. How many it played."""
    from core.agency.games_against_another_player import paired_games, still_plays

    began, played = time.monotonic(), 0
    family, setting = rules_from(asked["rules"]), float(asked["setting"])

    def her_way(weights: Weights, nodes: int) -> Callable[[Position, list[Position]], Any]:
        def move(position: Position, earlier: list[Position]) -> Any:
            # A search of a count of positions is never stopped by time before the test it is part of would be.
            return search(family, position, seconds=max(60.0, float(asked["seconds"])), nodes=nodes, weights=weights,
                          threads=1, wary=position.turn, earlier=earlier).move if wanted() else None
        return move

    ways = {name: her_way(Weights(**way["weights"]), int(way["nodes"])) for name, way in asked["ways"].items()}
    _judges, players, close = judges_and_players_found(asked)
    try:
        player = players.get(asked["player"])
        for opening in range(asked["openings"][0] + number, asked["openings"][1], int(asked["processes"])):
            if player is None or time.monotonic() - began >= float(asked["seconds"]) or not wanted():
                break
            for one, points in paired_games(family, [opening], ways, player, setting):
                out.write(json.dumps([one, points]).encode() + b"\n")
                out.flush()
                played += 1
                break
            else:
                # Broken off, or over before it began. A player that answers nothing breaks off every one.
                if not still_plays(family, player, setting):
                    break
    finally:
        close()
    return played


def _answer_one() -> int:
    """Read the request from the file given as this process's input, and write its share to its output."""
    if hasattr(os, "nice"):
        os.nice(10)
    asker = os.getppid()
    a_share(json.load(sys.stdin.buffer), int(sys.argv[1]), sys.stdout.buffer, wanted=lambda: os.getppid() == asker)
    return 0


if __name__ == "__main__":
    raise SystemExit(_answer_one())
