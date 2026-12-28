"""How well the rules of a game of pieces are worked out from watching random play.

Each learner watches random moves of a game whose rules it is never given. It then answers for positions from games it
has not seen: a position counts where the moves it allows are exactly the legal ones. The games are the three in
``tests/fixtures/a_game_of_pieces_to_learn.py``, and the figures are those of ``docs/BOARD_GAME_SEARCH.md``.

    python tools/check_rules_learned_by_watching.py --moves 1000 --learners 10
"""

from __future__ import annotations

import argparse
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, NOBODYS_GAME  # noqa: E402
from tests.test_she_learns_a_game_of_pieces import _agreement, _learned_by_playing  # noqa: E402

GAMES = {"chess": CHESS, "checkers": DRAUGHTS, "a made-up game": NOBODYS_GAME}


def one_learner(job: tuple[str, int, int, int]) -> tuple[str, float]:
    """The share of unseen positions in which a learner's moves are exactly the legal ones."""
    name, moves, positions, seed = job
    family = _learned_by_playing(GAMES[name], plies=moves, seed=seed).family()
    return name, _agreement(GAMES[name], family, positions=positions, seed=1000 + seed)


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ask.add_argument("--moves", type=int, default=1000, help="random moves each learner watches")
    ask.add_argument("--learners", type=int, default=10, help="learners for each game")
    ask.add_argument("--positions", type=int, default=200, help="unseen positions each one answers for")
    ask.add_argument("--processes", type=int, default=4)
    given = ask.parse_args()
    jobs = [(name, given.moves, given.positions, seed) for name in GAMES for seed in range(1, given.learners + 1)]
    with ProcessPoolExecutor(given.processes) as pool:
        found = list(pool.map(one_learner, jobs))
    for name in GAMES:
        shares = [share for game, share in found if game == name]
        print(f"{name}: middle learner {statistics.median(shares):.1%}, worst {min(shares):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
