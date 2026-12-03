"""Learning from a better one at a board: her practice games judged by every judge she can ask, her record of which
foretold them best, and her quick judgement taught by the best of them where that is not one of her own looks.

A round plays her practice games as her rehearsal does, her search against itself in her model of the game, with her
longer look taken at every position sampled, and asks each judge her world keeps about the same positions
(core/skills/a_judge_her_world_keeps.py). What every judge said, and what each game came to, go into her record of
judges (core/cognition/who_judges_better.py), and the teacher is the judge the record shows foretells her games best
of those better than her first look (core/cognition/learning_from_a_better_one.py). Where that is her own longer look,
her rehearsal learns from it already, and nothing more is done here.

Where it is a judge outside her, the quiet positions it judged are kept with what it said, in its own units, and her
own fitting learns her quick judgement from them each time what she has been told has doubled, with what it said put
on her scale as her record shows it then: the scale settles as the record grows, and every position is read at the
latest. What she learned is
tested on the next rounds' positions, which it was not fitted on: her search chooses a move with the judgement she has
and with the one learned, each in the time she gives a move, and the teacher judges where each move leads. Kept, it is
the judgement she plays by, and it goes on trial in her games against the world's other player
(core/agency/where_her_results_vary.py), to be put back where her games there were better before it.

Nothing here knows a game or what a judge is: a judge is a name and a way to ask it about a position, which says what
the position is worth to the side to move in units of its own.
"""
from __future__ import annotations

import io
import json
import logging
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from core.agency.pieces_by_their_kind import Family, Position, after
from core.agency.searching_by_kind import described, placed, search
from core.agency.what_a_kind_is_worth import (
    GAME_PLIES_AT_MOST,
    HER_LONGER_LOOK,
    LONGER_LOOK_NODES,
    NODES_A_MOVE,
    RANDOM_PLIES,
    LookedAtLonger,
    _engine,
    calibrated_scale,
)
from core.cognition.learning_from_a_better_one import LearningFromABetterOne

logger = logging.getLogger("Aura.LearningFromABetterOneAtABoard")

__all__ = ["A_FORCED_END", "ABetterOne", "HER_FIRST_LOOK", "a_round"]

#: Her quick judgement as her record of judges names it: her first look, before anything learned on top of it.
HER_FIRST_LOOK = "her first look"
#: What a judge says of a position whose end is forced: her own search says so with 999,999.
A_FORCED_END = 1_000_000.0
#: The positions a better one judged, kept at most, by size, as her practice's own positions are: a quarter of a
#: gigabyte. Measured 2 December 2026, what was learned from a stronger judge's scores went on improving to 698,071
#: positions, about this many.
TAUGHT_HELD_AT_MOST_BYTES = 256 * 2 ** 20
#: Positions told about before the first fit: the fewest at which what was learned from the outside judge's scores
#: foretold positions it had not seen better than her first look, measured 2 December 2026 (18,700).
FIT_AT_LEAST = 18_700
#: The widths of layer her fitting tries on what a better one judged: up to the widest her compiled search holds. On
#: 698,071 positions it chose 256 (2 December 2026).
WIDTHS_TAUGHT = (8, 16, 32, 64, 128, 256)
#: Her time for one move in the test of what she learned: half a second, the time the gain of 2 December 2026 was
#: measured at.
A_MOVE_S = 0.5
#: Practice games played in a round, a fifth of a rehearsal round's: each position sampled is also looked at longer
#: and asked of every judge.
GAMES_A_ROUND = 8
#: A judge's score where its own far-out fence would leave it, above which a position is not taught: what her store of
#: longer looks leaves out (|score| of 3000 or more).
SETTLED_AT = 3000.0


@dataclass
class ABetterOne:
    """Her learning from a better one at one board: her record and its test, the positions the teacher judged, and how
    many of her games the record holds."""

    learning: LearningFromABetterOne = field(default_factory=LearningFromABetterOne)
    taught: LookedAtLonger = field(default_factory=LookedAtLonger)
    games: int = 0
    rounds: int = 0

    def as_bytes(self) -> bytes:
        out = io.BytesIO()
        np.savez_compressed(out, learning=np.array(json.dumps(self.learning.as_dict())),
                            taught=np.frombuffer(self.taught.as_bytes(), dtype=np.uint8),
                            games=np.array(self.games), rounds=np.array(self.rounds))
        return out.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes | None) -> ABetterOne:
        if not data:
            return cls()
        held = np.load(io.BytesIO(data), allow_pickle=False)
        taught = held["taught"].tobytes()
        return cls(learning=LearningFromABetterOne.from_dict(json.loads(str(held["learning"]))),
                   taught=LookedAtLonger.from_bytes(taught) if taught else LookedAtLonger(),
                   games=int(held["games"]), rounds=int(held["rounds"]))


def _position(place: Any) -> Position:
    cells, turn, unmoved, passable, count = place
    return Position(cells={(int(r), int(c)): (int(side), str(kind)) for r, c, side, kind in cells}, turn=int(turn),
                    unmoved=frozenset((int(r), int(c)) for r, c in unmoved),
                    passable=None if not passable else (tuple(passable[0]), tuple(passable[1])), count=int(count))


def _place(position: Position) -> Any:
    return ([(r, c, side, kind) for (r, c), (side, kind) in position.cells.items()], position.turn,
            sorted(position.unmoved), position.passable, position.count)


def _first_sides(value: float | None, turn: int) -> float | None:
    """A judgement for the side to move, for the first side."""
    if value is None:
        return None
    return float(value) if int(turn) == 0 else -float(value)


def _kept_from(store: LookedAtLonger, played: dict, index: int, slow: float, game: int, round_: int,
               squares: int, columns: int) -> None:
    order = played["kind_order"]
    for letter in order:
        if letter not in store.kinds:
            store.kinds.append(letter)
    store.squares, store.columns = squares, columns
    slot = np.array([store.kinds.index(letter) for letter in order], dtype=np.int64)
    kind, rest = np.divmod(np.asarray(played["sample_cells"][index], dtype=np.int64), 2 * squares)
    store.parts.append(((slot[kind] * 2 * squares) + rest).astype(np.int16))
    store.glance.append(float(played["sample_static"][index]))
    store.slow.append(float(slow))
    store.game.append(int(game))
    store.labelled.append(int(round_))


def _held_within(store: LookedAtLonger) -> None:
    if not store.parts:
        return
    row_bytes = int(store.parts[-1].nbytes) + 128
    extra = len(store.parts) - max(1, TAUGHT_HELD_AT_MOST_BYTES // row_bytes)
    if extra > 0:
        del store.parts[:extra], store.glance[:extra], store.slow[:extra], store.game[:extra]
        del store.labelled[:extra]
    rounds = len({int(g) // 10_000 for g in store.game})
    del store.scales[:-max(1, rounds)]


def _test_some(better: ABetterOne, family: Family, weights: Any, places: list, ask: Callable[[Any], float | None],
               *, threads: int, seconds: float) -> str | None:
    """Positions of this round, not yet fitted on, as the test of the judgement on test: her move with the judgement she
    has and with the one learned, and the teacher's judgement of where each leads, for as many as ``seconds`` allows."""
    learning = better.learning
    candidate = replace(weights, learned=learning.candidate)
    began = time.monotonic()

    def both(place: Any) -> tuple[Position, Any, Any]:
        position = _position(place)
        mine = search(family, position, seconds=A_MOVE_S, weights=weights, threads=1, wary=position.turn)
        learned = search(family, position, seconds=A_MOVE_S, weights=candidate, threads=1, wary=position.turn)
        return position, mine.move, learned.move

    # Each judgement is read as the chance the teacher's judgements have turned out worth in her games, so that a choice
    # counts by how much it changed what the game came to: a blunder in a game already won counts for little, and no
    # bound of a judge's numbers is set by hand.
    chance = learning.record.chance(str(learning.teacher))
    if chance is None:
        return None
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for at in range(0, len(places), max(1, threads)):
            if time.monotonic() - began > seconds:
                break
            for position, mine, learned in pool.map(both, places[at:at + max(1, threads)]):
                if mine is None or learned is None:
                    continue
                if mine == learned:
                    said = learning.judged(0.0, 0.0)
                else:
                    worth = []
                    for move in (learned, mine):
                        then = after(family, position, move)
                        # What the teacher says is for the side to move then; the record reads it for the first side,
                        # and the chance of the side that moved is what is left of the first side's where it is not.
                        first = _first_sides(ask(_place(then)), then.turn)
                        if first is None:
                            worth.append(None)
                            continue
                        theirs = chance(first)
                        worth.append(theirs if int(position.turn) == 0 else 1.0 - theirs)
                    if None in worth:
                        continue
                    said = learning.judged(worth[0], worth[1])
                if said is not None:
                    return said
    return None


def a_round(family: Family, rehearsal: Any, better: ABetterOne, judges: Mapping[str, Callable[[Any], float | None]],
            *, seed: int = 1, threads: int = 1, seconds: float = 120.0, games: int = GAMES_A_ROUND) -> dict[str, Any]:
    """One round: her practice games with every sampled position judged by her first look, her longer look and each
    of ``judges``; her record of judges; and, where a judge outside her is the better one, what it judged taught to her
    quick judgement, fitted as it doubles and tested on the next rounds. What the round did, for the trace. Blocks; the
    compiled games and searches hold no lock of Python's, so it runs beside her in a thread."""
    engine = _engine()
    if engine is None:
        return {}
    weights = rehearsal.weights
    try:
        played = engine.self_play(described(family), placed(family.the_start()), weights.as_json(),
                                  weights.as_json(), games, NODES_A_MOVE, random_plies=RANDOM_PLIES, seed=seed,
                                  max_plies=GAME_PLIES_AT_MOST, deep_nodes=LONGER_LOOK_NODES)
    # not a failure: a build of the compiled search from before longer looks or whole positions has nothing to ask of.
    except TypeError:
        return {"why": "her compiled search gives no longer looks"}
    places = list(played.get("sample_places") or [])
    turns, glances = list(played.get("sample_turns") or []), list(played.get("sample_static") or [])
    longer, quiet = list(played.get("sample_scores") or []), list(played.get("sample_quiet") or [])
    games_of = list(played.get("sample_games") or [])
    results = [float(result) for _features, result in played.get("samples") or []]
    if not places or not (len(places) == len(turns) == len(glances) == len(longer) == len(results) == len(games_of)):
        return {"why": "her compiled search gives no whole positions"}
    learning = better.learning
    first_game = better.games
    said_by: dict[str, list[float | None]] = {}
    for name, ask in judges.items():
        said_by[name] = [ask(place) for place in places]
    for i in range(len(places)):
        key = first_game + int(games_of[i])
        heard = {HER_FIRST_LOOK: _first_sides(glances[i], turns[i]), HER_LONGER_LOOK: float(longer[i])}
        for name, said in said_by.items():
            heard[name] = _first_sides(said[i], turns[i])
        learning.record.heard(key, heard)
    for game, result in sorted({int(g): r for g, r in zip(games_of, results, strict=True)}.items()):
        learning.record.came_to(first_game + game, result)
    better.games += games
    before = learning.teacher
    teacher = learning.choose(HER_FIRST_LOOK, {HER_LONGER_LOOK, *judges})
    did: dict[str, Any] = {"games": games, "positions": len(places), "teacher": teacher,
                           "judges": sorted(judges), "teacher changed": teacher != before}
    if teacher is None or teacher == HER_LONGER_LOOK:
        better.rounds += 1
        return did
    ask = judges[teacher]
    if learning.testing is not None and learning.candidate is not None:
        verdict = _test_some(better, family, weights, places, ask, threads=threads, seconds=seconds)
        did["tested"] = verdict or len(learning.testing.differences)
        if verdict == "kept":
            from core.agency.where_her_results_vary import open_a_trial

            weights_before = rehearsal.weights
            rehearsal.weights = replace(weights_before, learned=learning.kept())
            did["kept"], did["on trial"] = True, open_a_trial(rehearsal, weights_before)
            logger.info("she keeps what she learned from %s: %s", teacher, learning.tried[-1])
        elif verdict == "not kept":
            did["kept"] = False
            logger.info("what she learned from %s is not kept: %s", teacher, learning.tried[-1])
    # The positions the teacher judged, quiet and not settled, kept with what it said in its own units, for the side to
    # move.
    store = better.taught
    squares, columns = family.rows * family.columns, family.columns
    told = 0
    for i, said in enumerate(said_by[teacher]):
        if said is None or i >= len(quiet) or not quiet[i] or abs(float(said) * float(learning.units)) >= SETTLED_AT:
            continue
        _kept_from(store, played, i, float(said), (better.rounds + 1) * 10_000 + int(games_of[i]), better.rounds,
                   squares, columns)
        told += 1
    if told:
        store.scales.append(calibrated_scale([float(x) for x in longer], results))
        _held_within(store)
        learning.told(told)
    did["told"] = told
    if learning.testing is None and learning.a_fit_is_due(FIT_AT_LEAST):
        units = float(learning.units)
        on_her_scale = [i for i, said in enumerate(store.slow) if abs(said * units) < SETTLED_AT]
        fitted = LookedAtLonger(kinds=list(store.kinds), squares=store.squares, columns=store.columns,
                                parts=[store.parts[i] for i in on_her_scale],
                                glance=[store.glance[i] for i in on_her_scale],
                                slow=[store.slow[i] * units for i in on_her_scale],
                                game=[store.game[i] for i in on_her_scale], scales=list(store.scales),
                                ).judgement(seed=seed, widths=WIDTHS_TAUGHT)
        if fitted is not None:
            learning.to_be_tested(fitted)
            did["fitted"] = {"positions": len(store.parts), "hidden": fitted.get("hidden"),
                             "held_out": fitted.get("held_out")}
        else:
            learning.fitted_at = learning.asked
            did["fitted"] = None
    better.rounds += 1
    return did

