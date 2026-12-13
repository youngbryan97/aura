"""How she looks, set by trying it in the world she is in.

Her compiled search's habits (how far a late move's look is shortened, how wide a margin lets a line go unlooked, how
far a passed turn's look is cut) were set by hand and measured in one world. A world of other pieces on another board
may want them elsewhere, and so may a judgement that has learned since. Here she moves them herself. Every habit a look
of a fixed length can feel is moved at once, each by a share of itself in a direction drawn at random, and the habits
moved one way play the same habits moved the other way, each opening from both sides. Each pair of games says which way
did better, and every habit moves toward its better side by as much as the pair says. This is simultaneous perturbation
stochastic approximation (Spall 1992): one pair of games informs every habit at once, where moving one at a time would
need a match for each.

A habit is moved in shares of itself, so it stays above nought and a small one moves as far, for its size, as a large
one. Which habits a fixed look can feel is measured, not listed: each is set a share higher and a share lower on
positions of the world, and a habit that changes no look's answer, nodes or score there is left where it is. A habit
that only a clock or a second thread can feel is left where it is.

One pair of games says very little. The two sides of a try are some ten Elo apart, and two games spread by about
150. So each pair moves a habit by a small part of the share it was tried by (STEP), and the pairs are
many, played in processes of their own (core/agency/lessons_in_processes_of_their_own.py). Until 12 December 2026 a
pair moved a habit by as much as the whole share and a run was 400 pairs. LIVE her habits wandered (margins looked
within from six plies to eleven and a half, the first window from 50 to 85) and no run was ever kept. SIMULATED that
day, sixteen habits each best some way off from where it stood, 60 Elo in all to be had: that rule left her 15 worse
than it found her, and 130 worse given 8,000 pairs. A tenth of the step finds 11 of the 60 in 400 pairs and 36 in 8,000.

What a run found then plays the habits she has, pair by pair, and is kept only where the sequential test
(core/cognition/whether_one_way_is_better.py) finds it better by what a test of that length can tell. Her games in the
world since are what can still put it back (core/agency/where_her_results_vary.py).

Where her world keeps another player her record shows to judge better than her first look, the pairs are played against
that player and not against each other: from each opening, the habits moved one way meet it and then the habits moved
the other way do, and the difference in her points is what the pair says. Her own search shares her judgement and her
blind spots, and a way of looking that beats it may only be beating those. MEASURED 12 December 2026, settings found
in games against herself won 0.618 +- 0.021 a game from the ones she had, 83 Elo. Against Stockfish looking at 1,500
positions to her 100,000, from 115 openings on both sides, they scored 0.463 a game where the ones she had scored
0.507: a difference of -0.044 +- 0.032, where the games against herself foretold +0.12. Nothing here knows a game.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.agency.lessons_in_processes_of_their_own import LessonsApart

__all__ = ["AnotherPlayer", "Trying", "a_round_of_trying", "felt_habits", "habits_as_set", "pairs_played"]

#: The share of itself a habit is moved by to try each side of it: small enough that both sides are habits near hers,
#: large enough that many pairs of games can feel the difference.
SHARE = math.log(1.1)
#: How much of that share the first pair of a run can move a habit by, won outright.
STEP = 0.1
#: Spall's exponents for how the step and the share shrink as pairs come in (Spall 1998, "Implementation of the
#: simultaneous perturbation algorithm for stochastic optimization"): the slowest that still settle.
STEP_FALLS = 0.602
SHARE_FALLS = 0.101
#: Pairs a run is given, and its test at most: at her longer look in her model of chess eight processes play some fifty
#: a minute, so a run is about three hours of her practice.
PAIRS_GIVEN = 8000


def _engine() -> Any | None:
    try:
        import aura_board_search

        return aura_board_search
    # not a failure: without the compiled search there is no look to set.
    except ImportError:
        return None


def habits_as_set() -> dict[str, float]:
    engine = _engine()
    if engine is None or not hasattr(engine, "habits_as_set"):
        return {}
    return {str(k): float(v) for k, v in json.loads(engine.habits_as_set()).items()}


def felt_habits(family: Any, positions: list[Any], weights: Any, nodes: int) -> list[str]:
    """The habits above nought that change some look's answer, nodes or score on ``positions``, set a share higher or a
    share lower than they stand, at ``nodes`` a look."""
    from core.agency.searching_by_kind import described, placed

    engine = _engine()
    if engine is None or not positions:
        return []
    description = described(family)
    standing = {**habits_as_set(), **dict(weights.habits or {})}

    def looks(habits: dict[str, float]) -> list[tuple]:
        w = replace(weights, habits=habits).as_json()
        found = []
        for position in positions:
            r = engine.search(description, placed(position), w, 60.0, nodes=nodes)
            found.append((tuple(r["move"]), int(r["score"]), int(r["nodes"])))
        return found

    plain = looks(standing)
    felt = []
    for name, value in sorted(standing.items()):
        if value <= 0:
            continue
        for share in (math.exp(SHARE), math.exp(-SHARE)):
            if looks({**standing, name: value * share}) != plain:
                felt.append(name)
                break
    return felt


#: Pairs numbered from one on, played for so many seconds: each pair's number and its score for the first of its two
#: ways of looking, nought to one, a half for level.
Playing = Callable[["Trying", int, float], dict[int, float]]


@dataclass(frozen=True)
class AnotherPlayer:
    """Another player a run's pairs are played against: its name among those her world keeps, the setting of its
    strength, and where a process of its own finds it."""

    name: str
    setting: float
    found: LessonsApart


@dataclass
class Trying:
    """A run of moving her habits: which, where each stands (as the log of its value), and the pairs played."""

    names: list[str]
    at: dict[str, float]
    pairs_given: int
    played: int = 0
    seed: int = 0
    scores: list[float] = field(default_factory=list)
    #: Once the pairs given are played: the habits found, the ones she has, and the pairs they have played since.
    found: dict[str, float] | None = None
    hers: dict[str, float] = field(default_factory=dict)
    tested: list[float] = field(default_factory=list)
    #: The number of the next pair to be played, of the run or of its test: a pair begun and not finished is passed over.
    next_pair: int = 0
    #: The player its pairs are played against, by name; None where they are played against each other.
    by: str | None = None

    @classmethod
    def begun(cls, names: list[str], standing: Mapping[str, float], pairs_given: int, seed: int = 0,
              by: str | None = None) -> Trying:
        return cls(names=list(names), at={n: math.log(standing[n]) for n in names}, pairs_given=pairs_given, seed=seed,
                   by=by)

    def habits(self) -> dict[str, float]:
        return {name: math.exp(u) for name, u in self.at.items()}

    def _share(self, pair: int) -> float:
        return SHARE / (pair + 1) ** SHARE_FALLS

    def _drawn(self, pair: int) -> tuple[dict[str, float], int]:
        """Which way ``pair`` moves each habit, and the opening it is played from."""
        rng = random.Random(self.seed * 1_000_003 + pair + (7_919 if self.found is not None else 0))
        return {name: rng.choice((-1.0, 1.0)) for name in self.names}, rng.randrange(1 << 30)

    def asked(self, pair: int) -> tuple[dict[str, float], dict[str, float], int]:
        """The two ways of looking ``pair`` plays against each other, and its opening: the habits moved one way and the
        other, or what the run found and the habits she has."""
        sign, opening = self._drawn(pair)
        if self.found is not None:
            return self.found, {name: self.hers[name] for name in self.found}, opening
        share = self._share(pair)
        return ({name: math.exp(u + share * sign[name]) for name, u in self.at.items()},
                {name: math.exp(u - share * sign[name]) for name, u in self.at.items()}, opening)

    def came(self, pair: int, score: float) -> None:
        """What ``pair`` of the run scored for the side moved up: every habit moved toward the better side."""
        sign, _opening = self._drawn(pair)
        held_back = self.pairs_given / 10
        step = STEP * SHARE * ((held_back + 1) / (self.played + 1 + held_back)) ** STEP_FALLS
        for name in self.names:
            self.at[name] += step * (2 * score - 1) * sign[name]
        self.played += 1
        self.scores.append(score)

    def done(self) -> bool:
        return self.played >= self.pairs_given

    def a_round(self, hers: Mapping[str, float], play: Playing, seconds: float,
                called_away: Callable[[], bool] | None = None) -> str | None:
        """Pairs played by ``play`` for about ``seconds``: the habits moved while the pairs given last, then what they
        found played against ``hers``. "better" or "no better" once the sequential test decides (undecided after as
        many pairs as the run was given is no better); None while it goes on, and where ``called_away`` says she is
        wanted elsewhere."""
        began = time.monotonic()
        while (left := seconds - (time.monotonic() - began)) > 0 and not (called_away is not None and called_away()):
            if self.found is None and self.done():
                self.found, self.hers, self.next_pair = self.habits(), {n: float(hers[n]) for n in self.names}, 0
            scored = play(self, self.next_pair, left)
            if not scored:
                return None
            self.next_pair = max(scored) + 1
            if self.found is None:
                for pair in sorted(scored):
                    self.came(pair, scored[pair])
            elif said := self._test([scored[pair] for pair in sorted(scored)]):
                return said
        return None

    def _test(self, scored: list[float]) -> str | None:
        import statistics

        from core.cognition.whether_one_way_is_better import Comparison

        # The margin is what a test of as many pairs as the run had can tell: two standard errors of pairs that
        # spread as the run's did.
        spread = statistics.pstdev(self.scores) if len(self.scores) > 1 else 0.25
        test = Comparison(better=0.5 + 2 * (spread or 0.25) / math.sqrt(max(1, self.pairs_given)), scores=self.tested)
        for score in scored:
            if said := test.add(score):
                return said
        return "no better" if len(self.tested) >= self.pairs_given else None

    def as_dict(self) -> dict[str, Any]:
        return {"names": self.names, "at": self.at, "pairs_given": self.pairs_given, "played": self.played,
                "seed": self.seed, "scores": self.scores, "found": self.found, "hers": self.hers,
                "tested": self.tested, "next_pair": self.next_pair, "by": self.by}

    @classmethod
    def from_dict(cls, held: Mapping[str, Any]) -> Trying | None:
        """The run written down; None where it was one of the few pairs each run had until 12 December 2026, whose
        steps were no guide to anything."""
        if "next_pair" not in held:
            return None
        return cls(names=[str(n) for n in held["names"]], at={str(k): float(v) for k, v in held["at"].items()},
                   pairs_given=int(held["pairs_given"]), played=int(held["played"]), seed=int(held["seed"]),
                   scores=[float(x) for x in held["scores"]],
                   found=({str(k): float(v) for k, v in held["found"].items()} if held["found"] else None),
                   hers={str(k): float(v) for k, v in held["hers"].items()},
                   tested=[float(x) for x in held["tested"]], next_pair=int(held["next_pair"]),
                   by=str(held["by"]) if held.get("by") else None)


def paired(engine: Any, description: str, begin: str, family: Any, weights: Any, these: Mapping[str, float],
           those: Mapping[str, float], nodes: int, *, seed: int) -> float:
    """One opening played twice, ``these`` habits on each side of it once against ``those``: their points over the
    two games, as a half of each."""
    from core.agency.what_a_kind_is_worth import GAME_PLIES_AT_MOST, RANDOM_PLIES, _match_scored

    held = dict(weights.habits or {})
    a = replace(weights, habits={**held, **these})
    b = replace(weights, habits={**held, **those})
    first = engine.self_play(description, begin, a.as_json(), b.as_json(), 1, nodes, random_plies=RANDOM_PLIES,
                             seed=seed, max_plies=GAME_PLIES_AT_MOST, nodes_per_move_b=nodes)
    second = engine.self_play(description, begin, b.as_json(), a.as_json(), 1, nodes, random_plies=RANDOM_PLIES,
                              seed=seed, max_plies=GAME_PLIES_AT_MOST, nodes_per_move_b=nodes)
    mine, _ = _match_scored(first, a, family)
    theirs, _ = _match_scored(second, b, family)
    return float((mine[0] + 1.0 - theirs[0]) / 2.0)


def paired_against(family: Any, weights: Any, these: Mapping[str, float], those: Mapping[str, float], nodes: int,
                   player: Callable[[], Any], setting: float, *, seed: int) -> float | None:
    """Two openings, she on one side of the first and the other side of the second, each played against ``player`` at
    ``setting`` with ``these`` habits and again with ``those``: a half and half the difference in her points. None
    where a game of every opening was broken off."""
    from core.agency.games_against_another_player import paired_games
    from core.agency.searching_by_kind import search

    held = dict(weights.habits or {})

    def her_way(habits: Mapping[str, float]) -> Callable[[Any, list[Any]], Any]:
        looking = replace(weights, habits={**held, **habits})
        return lambda position, earlier: search(family, position, seconds=60.0, nodes=nodes, weights=looking, threads=1,
                                                wary=position.turn, earlier=earlier).move

    came = paired_games(family, [2 * seed, 2 * seed + 1], {"these": her_way(these), "those": her_way(those)}, player,
                        setting)
    if not came:
        return None
    return sum(0.5 + (points["these"] - points["those"]) / 2 for _opening, points in came) / len(came)


def pairs_played(family: Any, weights: Any, nodes: int, *, processes: int, another: AnotherPlayer | None = None,
                 called_away: Callable[[], bool] | None = None) -> Playing:
    """The pairs of a run played in ``processes`` of their own, at ``nodes`` a look: against ``another`` player where
    given, and against each other where not."""
    from core.agency.lessons_in_processes_of_their_own import apart_until_done, rules_written

    def play(run: Trying, first: int, seconds: float) -> dict[int, float]:
        asked = json.dumps({
            "rules": rules_written(family), "weights": json.loads(weights.as_json()), "nodes": int(nodes),
            "run": {**run.as_dict(), "scores": [], "tested": []}, "first": int(first),
            # As many as it still has to play, whatever their numbers: one begun and not finished is passed over. LIVE 13
            # December 2026 a run had passed over all but 775 of its 8,000, and had no pair left to play.
            "until": int(first + run.pairs_given - (run.played if run.found is None else len(run.tested))),
            "processes": int(processes), "seconds": float(seconds),
            "another": None if another is None else {**another.found.written(), "name": another.name,
                                                     "setting": float(another.setting)}}).encode()
        scored: dict[int, float] = {}
        for result in apart_until_done(__name__, asked, processes=processes, seconds=seconds,
                                       called_away=called_away):
            for line in result.read().split(b"\n")[:-1]:
                pair, score = json.loads(line)
                scored[int(pair)] = float(score)
        return scored

    return play


def _positions_of(family: Any, seed: int, count: int = 12) -> list[Any]:
    """Positions of the world, each reached by moves drawn at random from its start: where a habit is felt or not."""
    from core.agency.pieces_by_their_kind import after, moves

    rng = random.Random(seed)
    found: list[Any] = []
    for _ in range(count * 4):
        if len(found) >= count:
            break
        position = family.the_start()
        for _ply in range(rng.randint(6, 40)):
            legal = moves(family, position)
            if not legal:
                break
            position = after(family, position, rng.choice(legal))
        if moves(family, position):
            found.append(position)
    return found


def wants_a_round(rehearsal: Any) -> bool:
    """Whether her compiled search can say how it is set, so that there is something to move."""
    return _engine() is not None and hasattr(_engine(), "habits_as_set") and getattr(rehearsal, "weights", None) is not None


def a_round_of_trying(rehearsal: Any, family: Any, seconds: float, *, processes: int = 1,
                      another: AnotherPlayer | None = None, called_away: Callable[[], bool] | None = None,
                      play: Playing | None = None) -> dict[str, Any]:
    """One round of setting how she looks: a run begun where none is under way, its pairs played for about
    ``seconds`` in ``processes`` of their own, against ``another`` player where given, and what it found kept in the
    weights she plays by where the test finds it better. A run whose pairs were played against someone else is let go:
    what they say of a habit is said of games with that player."""
    from core.agency.what_a_kind_is_worth import LONGER_LOOK_NODES

    weights = rehearsal.weights
    standing = {**habits_as_set(), **dict(weights.habits or {})}
    run = Trying.from_dict(rehearsal.trying_looks) if rehearsal.trying_looks else None
    by = None if another is None else another.name
    if run is not None and (run.by != by or any(name not in standing for name in run.names)):
        run = None
    if run is None:
        felt = felt_habits(family, _positions_of(family, int(rehearsal.rounds)), weights, LONGER_LOOK_NODES)
        if not felt:
            return {"tried": "how she looks", "felt": 0, "pairs": 0, "kept": False}
        run = Trying.begun(felt, standing, PAIRS_GIVEN, seed=int(rehearsal.rounds), by=by)
    play = play or pairs_played(family, weights, LONGER_LOOK_NODES, processes=processes, another=another,
                                called_away=called_away)
    before = run.played + len(run.tested)
    said = run.a_round(standing, play, seconds, called_away)
    last: dict[str, Any] = {"tried": "how she looks", "felt": len(run.names), "moving": run.played,
                            "tested": len(run.tested), "pairs": run.played + len(run.tested) - before}
    if another is not None:
        last["against"], last["setting"] = another.name, round(float(another.setting), 1)
    if run.tested:
        last["scored"] = round(sum(run.tested) / len(run.tested), 3)
    if said is not None:
        last["kept"] = said == "better"
    if said == "better" and run.found:
        from core.agency.where_her_results_vary import open_a_trial

        open_a_trial(rehearsal, weights)
        rehearsal.weights = replace(weights, habits={**dict(weights.habits or {}), **run.found})
        last["habits"] = {name: round(value, 3) for name, value in run.found.items()}
    rehearsal.trying_looks = None if said else run.as_dict()
    return last


def a_share(asked: Mapping[str, Any], number: int, out: IO[bytes], *, wanted: Callable[[], bool] = lambda: True) -> int:
    """Process ``number``'s share of a round's pairs, each one's number and score written to ``out`` as it is played,
    until its time is up, its pairs run out or it is ``wanted`` no longer. How many it played."""
    from core.agency.games_against_another_player import still_plays
    from core.agency.lessons_in_processes_of_their_own import judges_and_players_found, rules_from
    from core.agency.searching_by_kind import Weights, described, placed

    began = time.monotonic()
    engine, run = _engine(), Trying.from_dict(asked["run"])
    if engine is None or run is None:
        return 0
    family, weights = rules_from(asked["rules"]), Weights(**asked["weights"])
    description, begin, played = described(family), placed(family.the_start()), 0
    another, nodes, player, close = asked.get("another"), int(asked["nodes"]), None, None
    if another:
        _judges, players, close = judges_and_players_found(another)
        player = players.get(another["name"])
    try:
        for pair in range(asked["first"] + number, asked["until"], int(asked["processes"])):
            if (another and player is None) or time.monotonic() - began >= float(asked["seconds"]) or not wanted():
                break
            these, those, opening = run.asked(pair)
            score = (paired(engine, description, begin, family, weights, these, those, nodes, seed=opening)
                     if player is None else
                     paired_against(family, weights, these, those, nodes, player, float(another["setting"]),
                                    seed=opening))
            if score is None:
                # A pair broken off is passed over. A player that answers nothing has every pair broken off, and the
                # numbers it would run through are another process's to play.
                if player is not None and not still_plays(family, player, float(another["setting"])):
                    break
                continue
            out.write(json.dumps([pair, score]).encode() + b"\n")
            out.flush()
            played += 1
    finally:
        if close is not None:
            close()
    return played


def _answer_one() -> int:
    """Read one round's request from the file given as this process's input, and write its share to its output."""
    import os

    if hasattr(os, "nice"):
        os.nice(10)
    asker = os.getppid()
    a_share(json.load(sys.stdin.buffer), int(sys.argv[1]), sys.stdout.buffer, wanted=lambda: os.getppid() == asker)
    return 0


if __name__ == "__main__":
    raise SystemExit(_answer_one())
