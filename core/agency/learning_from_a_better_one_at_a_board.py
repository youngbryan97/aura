"""Learning from a better one at a board: her practice games judged by every judge she can ask, her record of which
foretold them best, and her quick judgement taught by each of them that is better than her first look.

A round plays her practice games as her rehearsal does, her search against itself in her model of the game, with her
longer look taken at every position sampled, and asks each judge her world keeps about the same positions
(core/skills/a_judge_her_world_keeps.py). What every judge said, and what each game came to, go into her record of
judges (core/cognition/who_judges_better.py), and every judge the record shows better than her first look teaches
(core/cognition/learning_from_a_better_one.py). Her own longer look is one of them where it is better, and teaches as
any other does.

The quiet positions sampled are kept with what every judge said of them, each in its own units, and her own fitting
learns one quick judgement from each teacher's judgements each time the positions she has been told about have
doubled, with what it said put on her scale as her record shows it then: the scale settles as the record grows, and
every position is read at the latest. The one that best foretells the judges goes on test, and its teacher gives the
lessons until the next fit (see _fitted). Her rehearsal also learns from her longer look, but from a hundred thousand
positions at most and four widths of layer; measured 2 December 2026, most of what a teacher gave her came from more
positions and a wider layer (see WIDTHS_TAUGHT).

What she learned is tested on what it was not fitted on. The examiner is the judge outside her that her record shows
best of those better than her first look. Where it can also be played, she plays it from the same openings with the
judgement she has and with each one learned, each looking at as many positions as the time she gives a move affords,
and her points are compared opening by opening (see _test_by_games). Where it cannot, her search chooses a move with
each in the next rounds' positions, and the examiner judges where each move leads. Where her world keeps no examiner,
nothing is fitted or tested, for nothing of her own tells a better judgement from a worse one (see _the_examiner). The
one kept is the judgement she plays by, and it goes on trial in her games against the world's other player
(core/agency/where_her_results_vary.py), to be put back where her games there were better before it.

Nothing here knows a game or what a judge is: a judge is a name and a way to ask it about a position, which says what
the position is worth to the side to move in units of its own.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from core.agency.games_against_another_player import a_game, an_opening, paired_games
from core.agency.games_against_another_player import place_of as _place
from core.agency.games_against_another_player import position_of as _position
from core.agency.pieces_by_their_kind import FIRST, SECOND, Family, Position, after
from core.agency.searching_by_kind import Weights, described, placed, search
from core.agency.what_a_better_one_told_her import (
    GAMES_NUMBERED_A_ROUND,
    ABetterOne,
    ALesson,
    held_within,
    kept_from,
    kept_together,
)
from core.agency.what_a_kind_is_worth import (
    GAME_PLIES_AT_MOST,
    HER_LONGER_LOOK,
    LONGER_LOOK_NODES,
    NODES_A_MOVE,
    RANDOM_PLIES,
    _engine,
    _pace,
    calibrated_scale,
    learned_together_from,
    side_by_side,
    zones_where_royal_pieces_stand,
)
from core.agency.what_pieces_say_alone import PiecesAlone, the_same_in_a_mirror
from core.agency.where_her_results_vary import LOWEST, Ladder
from core.cognition.a_quick_judgement_from_slow_ones import chance_of, held_back, how_it_fits
from core.cognition.learning_from_a_better_one import (
    CHOICES_LOOKED_AT,
    ChoicesJudged,
)
from core.cognition.who_judges_better import WhoJudgesBetter

if TYPE_CHECKING:
    from core.agency.lessons_in_processes_of_their_own import LessonsApart

logger = logging.getLogger("Aura.LearningFromABetterOneAtABoard")

__all__ = ["A_FORCED_END", "HER_FIRST_LOOK", "JUDGES_LOOK_AT", "a_lesson", "a_round"]

#: Her quick judgement as her record of judges names it: her first look, before anything learned on top of it.
HER_FIRST_LOOK = "her first look"
#: What a judge says of a position whose end is forced: her own search says so with 999,999.
A_FORCED_END = 1_000_000.0
#: Positions told about before the first fit: the fewest at which what was learned from the outside judge's scores
#: foretold positions it had not seen better than her first look, measured 2 December 2026 (18,700).
FIT_AT_LEAST = 18_700
#: The widths of layer her fitting tries on what a better one judged. MEASURED 12 December 2026 on 2.9 million
#: positions: a layer of 256 foretold them a thirtieth better than one of 128 and won no more of her matches at the same
#: number of positions (0.681 +- 0.020 and 0.674 +- 0.022 a game against the judgement she kept); at the same time a
#: move, where the wider one sees fewer, it gained no more against the examiner (0.113 +- 0.046 and 0.135 +- 0.048).
WIDTHS_TAUGHT = (8, 16, 32, 64, 128)
#: The sizes of a second hidden layer tried at each width, nought for none. MEASURED 15 December 2026 on 4.65 million of
#: her positions, three starts each, a layer 128 wide missed 0.009181 of what was held back alone, 0.008818 with a
#: second of 16 units (every start lower) and 0.008920 with one of 32. In her matches against the same layer without
#: it, the second of 16 won 0.533 +- 0.026 a game at the same number of positions, but read 12.5% more slowly, and at
#: as many fewer positions it won 0.462 +- 0.026 (288 games each). So none is tried.
SECONDS_TAUGHT = (0,)

#: Whether what she is taught is read in the zone each side's royal piece stands in as well. A fit keeps the zones where
#: they foretell her teachers better on positions held back, and they did; but with how many of each kind each side has
#: weighed too, they did not play better. MEASURED 16 December 2026 on 4.65 million of her positions, 384 games each,
#: the layer with zones against the same fit without them: 182/384 at equal positions searched (-18 Elo, -50 to +14),
#: 179/384 at equal time (-24 Elo, -55 to +7), though its error on positions held back was 0.008470 against 0.008603.
#: They are not read until a measure by play shows them better. Whether they are is part of how a fit is made
#: (``how_it_fits``), so a fit made with them is made again without.
ZONES_TAUGHT = False

#: How many held-back positions of each judge's the layers learned are held against, to say which of them foretells the
#: judges best: the mean of as many errors is known to about a hundredth of itself.
HELD_AGAINST_AT_MOST = 40_000
#: Her time for one move in the test of what she learned: half a second, the time the gain of 2 December 2026 was
#: measured at.
A_MOVE_S = 0.5
#: The positions she looks at for a move in a game of that test: as many as her longer look. A judgement's lead over
#: another showed as well in quick games as in slow ones: 0.674 +- 0.022 a game at 30,000 positions a move, 0.700 +-
#: 0.033 at 300,000 and 0.667 +- 0.060 at 3 million (12 December 2026, one taught 4.65 million positions against the
#: one she kept). Every test until 13 December gave her half a second a move, some 250,000 positions: an opening played
#: with two judgements took 18.2 seconds, and at 30,000 positions 2.3 (five threads).
LOOKS_OF_A_GAME = LONGER_LOOK_NODES
#: Practice games played in a round, a fifth of a rehearsal round's: each position sampled is also looked at longer
#: and asked of every judge.
GAMES_A_ROUND = 8
#: The most parts a round's games are shared among. A part's seed is the round's times this, and its own number: a seed
#: of seed times parts would give round 3 on four cores and round 4 on three the same first part, and the cores she
#: practises with change with the heat and the load. Two parts with one seed and one judgement play the same games.
PARTS_AT_MOST = 1 << 16
#: The numbers of openings at which a test of what she learned by games is looked at. MEASURED 3 December 2026 in
#: games against Stockfish, her points with two judgements from the same opening differed with a spread of 0.54, and a
#: judgement learned from Stockfish's scores won 0.090 a game more than the one she kept. Looked at after 60, 120, 240
#: and 480 openings, against the bound for two judgements on test (2.67 standard errors), a gain of that size is kept 85
#: times in a hundred and one of 0.12 99 times; with 240 openings at most, 52 and 81 times (simulated at that spread).
#:
#: At 4.6 million positions, a fit on twice as many was worth some 0.045 a game (12 December 2026). Looked at four times
#: to 480 openings, a judgement better by that much was let go 66 times in a hundred, and one better by 0.03, 83 times.
#: Looked at seven times to 3,840, they are let go 1 and 18 times, against a bound of 2.60 standard errors where it was
#: 2.41, and one no better is still kept less than 3 times in a hundred (simulated at that spread, one on test).
GAMES_LOOKED_AT = tuple(60 * 2 ** look for look in range(7))
#: How many of her latest games with the judgement she keeps say at which setting of the examiner her results vary: more
#: would hold the setting where it was when what she keeps has changed.
RESULTS_READ = 480
#: How many positions a round's test hands on to be taught: about as many as one came to at half a second a move (live, 13
#: December 2026: 9,263 to 22,972 quiet ones a round). They are held whole in her process until they are taught, 5.9 KB
#: each, so those of ten times the games would take 1.2 GB. Her lessons, in processes of their own, teach as many a second.
HANDED_ON_AT_MOST = 20_000
#: Why her lessons come also from her games against the examiner. MEASURED 4 December 2026 on 1,264 positions of 57 of
#: her games against Stockfish that no fit saw, each within three pawns as Stockfish judged it at depth 12: her
#: judgement did not follow Stockfish's there (correlation -0.13, slope of hers on its -0.19), so that she read a
#: position she was losing by two pawns as about even. A layer taught by Stockfish's scores on 20,000 positions of her
#: practice games against herself left that at -0.01 and -0.02, on 150,000 at 0.20 and 0.21; on 20,000 positions of
#: her games against Stockfish, at 0.40 and 0.43; on 10,000 of each, 0.29 and 0.37. Her practice games are hers on
#: both sides of the board, and teach her nothing of where another player leads her.
JUDGED_WHERE_SHE_PLAYS = "her games against the examiner, beside her practice games"
#: How her games in a test by games name the judgement she keeps, beside the judges that taught the ones on test.
_KEPT = "the judgement she keeps"
#: The looks a judge outside her is asked at: as many positions as she looks at for a move in her practice games, and
#: as many as her longer look takes, so that each is compared with her own at the same effort. Each look is a judge of
#: its own in her record, and each that teaches is given as long as the slowest judge of a round took (see _lessons).
#: MEASURED 4 December 2026, four threads: her practice games came to a position in 2.0 ms with no longer look and in
#: 16.5 ms with one; Stockfish answered in 0.22 ms looking at 1,000 positions and in 5.5 ms at 30,000. Its scores with
#: no search, on 1.64 million positions, taught a judgement that won 0.535 a game against Stockfish at depth 6 where
#: the one she kept won 0.404 (99 openings paired, 2.6 standard errors); its scores to depth 12 on 698k positions taught
#: one that won 0.494. On 3,540 positions its scores looking at 1,000 positions agreed with its depth-12 scores 0.988.
JUDGES_LOOK_AT = (NODES_A_MOVE, LONGER_LOOK_NODES)
#: How many positions are asked about at a time, for each thread, between looks at the time and at whether she is wanted
#: elsewhere: about a second of the slower judge's asking. MEASURED 8 December 2026, three threads, the positions of a
#: test's games and the lines of her searches in them: Stockfish answered in 1.3 ms looking at 1,500 positions and in 21 ms
#: looking at 30,000.
_ASKED_BETWEEN_LOOKS = 32


def _first_sides(value: float | None, turn: int) -> float | None:
    """A judgement for the side to move, for the first side."""
    if value is None:
        return None
    return float(value) if int(turn) == 0 else -float(value)


#: How what a test was judged by is written down where its examiner played games.
_IN_GAMES = ", in games"


def _the_examiner(record: WhoJudgesBetter, outside: Collection[str],
                  testing: Mapping[str, ChoicesJudged] | None = None) -> str | None:
    """Who judges her choices in the test of what she learned: of the judges ``outside`` her, the one her record shows
    foretells her games best of those better than her first look. None where none is: then nothing is tested.

    Her own search cannot examine. MEASURED 3 December 2026 on the same 1,699 positions of her games, the moves her
    search chose with the judgement she keeps and with two learned from teachers, which 240 games each against
    Stockfish showed better than hers (+0.150 and +0.085 a game, 4.2 and 2.4 standard errors), were examined as the
    test examines. Stockfish looking to depth 14 judged both better (4.1 and 2.75 standard errors). Every examiner made
    of her own search judged both worse: her longer look with the judgement she keeps (10.2 and 3.2 standard errors
    worse), with no learned layer (6.1 and 1.8), and the judgement she keeps looking ten times as long (8.0 and 1.9).
    With the learned judgement in it, her longer look judged that one better (8.3 and 2.0). Her search rates how far a
    choice agrees with the judgement it searches with, and an examiner made of it refuses every change. LIVE 26-27
    November 2026 the same held of her practice against herself, which preferred weights a stronger player beat more
    easily.

    A test under way (``testing``) is finished by the examiner it began with while that one is still among them, since
    what another examiner says cannot be added to it. Two judges as good as each other change places in her record with
    a few games' results: on a copy of it (12 December 2026) one round did that, and 65 openings were to be played
    again."""
    good = [judge for judge, _ in record.better_than(HER_FIRST_LOOK) if judge in outside]
    began_with = {(choices.by or "").removesuffix(_IN_GAMES) for choices in (testing or {}).values()}
    return next((judge for judge in good if judge in began_with), next(iter(good), None))


def _worth_to_the_mover(family: Family, ask: Callable[[Any], float | None], chance: Callable[[float], float | None],
                        position: Position, move: Any) -> float | None:
    """What the examiner makes of where ``move`` leads, as the chance the side that moved has, read off her record.
    What the examiner says is for the side to move then; the record reads it for the first side, and the chance of the
    side that moved is what is left of the first side's where it is not."""
    then = after(family, position, move)
    first = _first_sides(ask(_place(then)), then.turn)
    theirs = None if first is None else chance(first)
    return None if theirs is None else (theirs if int(position.turn) == 0 else 1.0 - theirs)


def _afforded_and_paces(family: Family, weights: Any, on_test: Mapping[str, Any],
                        first: Position) -> tuple[int, dict[str, float]]:
    """How many positions half a second affords her search now with the judgement she has, and for each judgement on
    test, how many more or fewer it looks at in the same time.

    Each judgement chooses from a table of its own, looking at a count of positions at its own pace. MEASURED 3 December
    2026: chosen by time one after another, each search began where the one before it left her kept table, and a
    judgement the same as hers was found better than hers by 0.00117 +- 0.00050 of a chance over 2,001 situations,
    about what the judgements learned from 76k and 152k positions were found better by. Searched by a count of
    positions, a search starts from nothing."""
    afforded = max(1, int(getattr(search(family, first, seconds=A_MOVE_S, weights=weights, threads=1,
                                         wary=first.turn), "nodes", 0) or 0))
    engine, description, begin = _engine(), described(family), placed(family.the_start())
    paces = {judge: 1.0 if engine is None else _pace(engine, description, begin, with_it.as_json(),
                                                      weights.as_json(), max(1, afforded // 10))
             for judge, with_it in on_test.items()}
    return afforded, paces


def _test_by_games(better: ABetterOne, family: Family, weights: Any, examiner: str, player: Callable[[], Any], *,
                   threads: int, seconds: float, seed: int, called_away: Callable[[], bool] | None = None,
                   met: list[tuple[int, Position]] | None = None, apart: LessonsApart | None = None) -> str | None:
    """Openings played against the examiner with the judgement she has and with each one on test, as the test of the
    judgements on test, for as many as ``seconds`` allows: her points with each, opening by opening.

    The examiner plays at the setting of its strength where her results against it vary
    (core/agency/where_her_results_vary.py), read off her latest games against it with the judgement she keeps: a
    pair of games at a setting she always wins or always loses tells nothing. Until her results have been seen on both
    sides of even, she plays it with the judgement she keeps alone, a step stronger or weaker after each batch, and no
    pair is counted. Each opening is new to the test: its seed is the round's times the most parts, and its own
    number. Where ``called_away`` says she is wanted elsewhere, every game stops at her next move and none of the
    batch is counted.

    Where ``apart`` says how, the openings that count are played in processes of their own
    (core/agency/openings_in_processes_of_their_own.py), no more of them at one setting than there are results to say
    which setting it is, and those finished when she is called away are counted. Their positions are not handed on. Where ``met`` is given, every position a move was asked for in its games is added there once,
    with the number of the first game of the test that came to it, and after each of hers the positions along the line
    her search believed the game goes (_where_she_believed_it_goes), until there are HANDED_ON_AT_MOST."""
    learning = better.learning
    if learning.testing is None:
        return None
    by = examiner + _IN_GAMES
    if any(choices.by not in (None, by) for choices in learning.testing.values()):
        # Judged another way or by another examiner, what was judged so far counts for nothing: the test begins again.
        learning.testing = {judge: ChoicesJudged() for judge in learning.testing}
    for choices in learning.testing.values():
        choices.by = by
    on_test = {judge: replace(weights, learned=learning.candidates[judge]) for judge in learning.testing}
    if better.looked not in (None, LOOKS_OF_A_GAME):
        # Found at another length of look, they say nothing of the setting her results vary at now.
        better.against = []
    better.looked = LOOKS_OF_A_GAME
    began = time.monotonic()
    _afforded, paces = _afforded_and_paces(family, weights, on_test, family.the_start())

    # Where each of her searches believed its game goes, by the position it moved from (_where_she_believed_it_goes).
    believed: dict[Any, list[Position]] = {}
    # What is still being gathered to be taught: nothing more once there is enough.
    gathering = {"met": met is not None}

    def her_way(with_it: Any, nodes: int) -> Callable[[Position, list[Position]], Any]:
        # A search of a count of positions is never stopped by time before the test it is part of would be.
        def move(position: Position, earlier: list[Position]) -> Any:
            if called_away is not None and called_away():
                return None
            found = search(family, position, seconds=seconds, nodes=nodes, weights=with_it, threads=1,
                           wary=position.turn, earlier=earlier)
            if gathering["met"]:
                believed[position.key()] = _where_she_believed_it_goes(family, position, found)
            return found.move
        return move

    plays_by = {_KEPT: (weights, LOOKS_OF_A_GAME)}
    for judge, with_it in on_test.items():
        plays_by[judge] = (with_it, max(1, round(LOOKS_OF_A_GAME * paces[judge])))
    every_way = {name: her_way(with_it, nodes) for name, (with_it, nodes) in plays_by.items()}
    played, games_met, keys_met = 0, 0, set()
    while time.monotonic() - began <= seconds and not (called_away is not None and called_away()):
        ladder = Ladder()
        for setting, points in better.against:
            ladder.came(setting, points)
        varied = ladder.varies()
        ways = every_way if varied else {_KEPT: every_way[_KEPT]}
        setting = ladder.next_setting(LOWEST)
        first = seed * PARTS_AT_MOST + played
        if varied and apart is not None:
            many = range(first, first + max(1, int(threads), len(better.against)))
            played += len(many)
            batch = apart.openings(family, plays_by, examiner, setting, many, processes=max(1, int(threads)),
                                   seconds=max(1.0, seconds - (time.monotonic() - began)), called_away=called_away)
            if not batch:
                # No process could be had, or she was called away before one opening was played.
                apart = None
                continue
            said = _counted(better, batch, setting)
            if said is not None:
                return said
            continue
        # As many openings as threads: each thread plays about one game with each way, and a batch waits for its
        # longest game, so a long game holds up fewer others than with one game to a thread.
        openings = [first + n for n in range(max(1, int(threads)))]
        played += len(openings)
        seen: dict[tuple[int, str], list[Position]] = {}
        gathering["met"] = met is not None and len(met) < HANDED_ON_AT_MOST
        batch = paired_games(family, openings, ways, player, setting, threads=threads,
                             **({"met": seen} if gathering["met"] else {}))
        for game in sorted(seen):
            for position in seen[game]:
                for one in (position, *believed.pop(position.key(), ())):
                    if one.key() not in keys_met:
                        keys_met.add(one.key())
                        met.append((games_met, one))
            games_met += 1
        if called_away is not None and called_away():
            break
        said = _counted(better, batch, setting, judging=varied)
        if said is not None:
            return said
    return None


def _counted(better: ABetterOne, batch: list[tuple[int, dict[str, float]]], setting: float, *,
             judging: bool = True) -> str | None:
    """Her points in the openings of ``batch``, played at ``setting``, counted one after another: with the judgement she
    keeps in her results against the examiner, and, where they are ``judging``, beside each one on test in its test.
    What the test says once it is decided; the openings after that are not counted."""
    said = None
    for _opening, points in batch:
        better.against.append((setting, points[_KEPT]))
        if judging:
            said = better.learning.judged({judge: (points[judge], points[_KEPT]) for judge in better.learning.testing},
                                          looks=GAMES_LOOKED_AT)
            if said is not None:
                break
    del better.against[:-RESULTS_READ]
    return said


def _test_some(better: ABetterOne, family: Family, weights: Any, places: list, examiner: str,
               ask: Callable[[Any], float | None], *, threads: int, seconds: float) -> str | None:
    """Positions of this round, not yet fitted on, as the test of the judgements on test: her move with the judgement
    she has and with each one learned, and the examiner's judgement of where each leads, for as many as ``seconds``
    allows."""
    learning = better.learning
    if learning.testing is None:
        return None
    if any(choices.by not in (None, examiner) for choices in learning.testing.values()):
        # Judged by another examiner, what was judged so far counts for nothing: the test begins again.
        learning.testing = {judge: ChoicesJudged() for judge in learning.testing}
    for choices in learning.testing.values():
        choices.by = examiner
    on_test = {judge: replace(weights, learned=learning.candidates[judge]) for judge in learning.testing}
    began = time.monotonic()
    if not places:
        return None
    afforded, paces = _afforded_and_paces(family, weights, on_test, _position(places[0]))

    def chosen(place: Any) -> tuple[Position, Any, dict[str, Any]]:
        # A search of a count of positions is never stopped by time before the test it is part of would be.
        position = _position(place)
        mine = search(family, position, seconds=seconds, nodes=afforded, weights=weights, threads=1,
                      wary=position.turn)
        learned = {judge: search(family, position, seconds=seconds, nodes=max(1, round(afforded * paces[judge])),
                                 weights=with_it, threads=1, wary=position.turn).move
                   for judge, with_it in on_test.items()}
        return position, mine.move, learned

    # Each judgement is read as the chance the examiner's judgements have turned out worth in her games, so that a
    # choice counts by how much it changed what the game came to: a blunder in a game already won counts for little,
    # and no bound of a judge's numbers is set by hand.
    chance = learning.record.chance(examiner)
    if chance is None:
        return None
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for at in range(0, len(places), max(1, threads)):
            if time.monotonic() - began > seconds:
                break
            batch = [(position, mine, learned) for position, mine, learned in
                     pool.map(chosen, places[at:at + max(1, threads)])
                     if mine is not None and all(move is not None for move in learned.values())]
            # The examiner is asked of every choice a situation of the batch tells apart, from as many threads as
            # there are copies of it to answer.
            wanted = list(dict.fromkeys((n, move) for n, (_where, mine, learned) in enumerate(batch)
                                        if any(move != mine for move in learned.values())
                                        for move in (mine, *learned.values())))

            def worth_of(one: tuple[int, Any], batch: list = batch) -> float | None:
                return _worth_to_the_mover(family, ask, chance, batch[one[0]][0], one[1])

            worth = dict(zip(wanted, pool.map(worth_of, wanted), strict=True))
            for n, (_where, mine, learned) in enumerate(batch):
                situation = {}
                for judge, move in learned.items():
                    if move == mine:
                        situation[judge] = (0.0, 0.0)
                        continue
                    with_learned, with_hers = worth[(n, move)], worth[(n, mine)]
                    if with_learned is None or with_hers is None:
                        break
                    situation[judge] = (with_learned, with_hers)
                else:
                    said = learning.judged(situation)
                    if said is not None:
                        return said
    return None


#: What her compiled games give once for each game, and once for each position sampled.
_EACH_GAME = ("results", "plies", "final_counts", "finished")
_EACH_SAMPLE = ("samples", "sample_scores", "sample_cells", "sample_static", "sample_quiet", "sample_turns",
                "sample_places")


def _parts(games: int, threads: int) -> int:
    """How many parts a round's games are shared among."""
    return max(1, min(int(threads), int(games), PARTS_AT_MOST))


def _played(engine: Any, family: Family, weights: Any, games: int, *, seed: int, threads: int,
            longer_look: bool = True, first_part: int = 0, sample_every: int = 2) -> dict[str, Any]:
    """A round's practice games, shared among ``threads`` and played at once, as one round's: the compiled games hold
    no lock of Python's. MEASURED 3 December 2026, a round's games took 9.4 seconds one after another and 3.9 shared
    among four threads. Each part has a seed of its own, which no part of a round with another seed has, whatever the
    threads of either (PARTS_AT_MOST), so that no two play the same games; its games are numbered after the parts before
    it. Parts are numbered from ``first_part``, so that a round's lessons play games its record did not. Without
    ``longer_look`` no position is looked at longer, and none has her longer look's score. A position is sampled every
    ``sample_every`` moves."""
    parts = _parts(games, threads)
    counts = [games // parts + (1 if n < games % parts else 0) for n in range(parts)]

    def part(n: int) -> dict[str, Any]:
        return engine.self_play(described(family), placed(family.the_start()), weights.as_json(), weights.as_json(),
                                counts[n], NODES_A_MOVE, random_plies=RANDOM_PLIES,
                                seed=seed * PARTS_AT_MOST + first_part + n, max_plies=GAME_PLIES_AT_MOST,
                                sample_every=sample_every,
                                deep_nodes=LONGER_LOOK_NODES if longer_look else 0)

    if parts == 1:
        return part(0)
    with ThreadPoolExecutor(max_workers=parts) as pool:
        played = list(pool.map(part, range(parts)))
    merged: dict[str, Any] = {"points": sum(float(p.get("points") or 0.0) for p in played),
                              "kind_order": played[0].get("kind_order"), "sample_games": []}
    before = 0
    for n, one in enumerate(played):
        for key in (*_EACH_GAME, *_EACH_SAMPLE):
            merged.setdefault(key, []).extend(one.get(key) or [])
        merged["sample_games"].extend(before + int(g) for g in one.get("sample_games") or [])
        before += counts[n]
    return merged


def _met_against(engine: Any, family: Family, weights: Any, player: Callable[[], Any], setting: float,
                 openings: list[int], *, threads: int, seconds: float,
                 called_away: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Her games against ``player`` at ``setting``, one from each of ``openings``, she playing as in her practice games
    (NODES_A_MOVE positions a move, by ``weights``), the first side in openings of an even seed and the second in odd
    ones; and every position a move was asked for in them, with the positions along the line each of her searches
    believed its game goes (_where_she_believed_it_goes), read as her practice reads the positions it keeps, under
    the same names as a round's practice games give them (see kept_from). Nothing where none was met."""

    def one(opening: int) -> list[Position]:
        begun = an_opening(family, opening)
        if begun is None:
            return []
        position, earlier = begun
        met: list[Position] = []
        believed: list[Position] = []

        def her_way(position: Position, earlier: list[Position]) -> Any:
            if called_away is not None and called_away():
                return None
            found = search(family, position, seconds=seconds, nodes=NODES_A_MOVE, weights=weights, threads=1,
                           wary=position.turn, earlier=earlier)
            believed.extend(_where_she_believed_it_goes(family, position, found))
            return found.move

        with player() as choose:

            def theirs(where: Position, legal: list[Any]) -> Any:
                chosen = choose(_place(where), [(m.start, m.end, m.becomes) for m in legal], setting)
                return None if chosen is None else legal[chosen]

            a_game(family, position, earlier, hers=FIRST if int(opening) % 2 == 0 else SECOND, her_way=her_way,
                   their_way=theirs, met=met)
        keys = {p.key() for p in met}
        for p in believed:
            if p.key() not in keys:
                keys.add(p.key())
                met.append(p)
        return met

    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as pool:
        games = list(pool.map(one, openings))
    return _as_practice_reads(engine, family, weights, [(game, position) for game, met in enumerate(games)
                                                        for position in met])


def _where_she_believed_it_goes(family: Family, position: Position, found: Any) -> list[Position]:
    """The positions along the line her search believed the game goes from ``position``, in order: where her judgement
    decided the move she chose. Taught there, it is taught where her search leans on it. MEASURED 8 December 2026,
    each judgement given to her search at 200,000 positions from 1,936 positions she keeps (none of them a start of the
    lines it was fitted on), each chosen move priced by Stockfish looking at 30,000 positions after every move: fitted
    on 50,711 positions along the lines her first look alone believed, from 6,000 others, her moves lost 0.030 of a
    pawn less than with her first look alone (2.1 standard errors), and on a second 50,619 from another 6,000, 0.045
    less (3.0); the judgement she keeps lost 0.026 more (1.7). In 138 openings against the examiner the first scored
    0.029 a game less than the judgement she keeps, at a standard error of 0.051, which measures no difference that
    size."""
    line, walk = [], position
    for move in getattr(found, "line", None) or []:
        walk = after(family, walk, move)
        line.append(walk)
    return line


def _as_practice_reads(engine: Any, family: Family, weights: Any, met: list[tuple[int, Position]]) -> dict[str, Any]:
    """Positions of games, each with its game's number, read as her practice reads the positions it keeps, under the
    same names as a round's practice games give them (see kept_from). Nothing where none was met."""
    if not met:
        return {}
    positions = [position for _game, position in met]
    order, rows = engine.seen_as_practice_sees(described(family), [placed(p) for p in positions], weights.as_json())
    return {"kind_order": list(order), "sample_cells": [list(row[0]) for row in rows],
            "sample_static": [int(row[1]) for row in rows], "sample_quiet": [bool(row[2]) for row in rows],
            "sample_places": [_place(p) for p in positions], "sample_games": [int(game) for game, _p in met]}


def _taught_by_the_test(engine: Any, family: Family, weights: Any, better: ABetterOne,
                        judges: Mapping[str, Callable[[Any], float | None]], teachers: Collection[str],
                        met: list[tuple[int, Position]], *, first_game: int, threads: int,
                        for_at_most: float | None = None,
                        called_away: Callable[[], bool] | None = None) -> tuple[int, dict[str, int]]:
    """The quiet positions of the test's games, each asked of every teacher outside her and kept with what each said,
    as a lesson's are. They are hers against the examiner, where her lessons teach her most (JUDGED_WHERE_SHE_PLAYS),
    and the test has played them already. They are asked about a few at a time (_ASKED_BETWEEN_LOOKS), the first few
    whatever the time and no more after ``for_at_most`` seconds where given, and none once ``called_away`` says she is
    wanted elsewhere. How many positions were kept, and how many each teacher was told about. MEASURED 8 December
    2026, three threads, a copy of her record: the test's games took 262 seconds, and teaching the 19,453 quiet
    positions they and her searches' lines came to took 150 more."""
    asking = [teacher for teacher in teachers if judges.get(teacher) is not None]
    if not met or not asking or not hasattr(engine, "seen_as_practice_sees"):
        return 0, {}
    began = time.monotonic()
    played = _as_practice_reads(engine, family, weights, met)
    places, quiet = list(played.get("sample_places") or []), list(played.get("sample_quiet") or [])
    games_of = list(played.get("sample_games") or [])
    asked = [i for i in range(len(places)) if i < len(quiet) and quiet[i]]
    squares, columns = family.rows * family.columns, family.columns
    kept, told = 0, dict.fromkeys(asking, 0)
    step = _ASKED_BETWEEN_LOOKS * max(1, threads)
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for at in range(0, len(asked), step):
            if called_away is not None and called_away():
                break
            if at and for_at_most is not None and time.monotonic() - began >= for_at_most:
                break
            some = asked[at:at + step]
            said = {teacher: list(pool.map(judges[teacher], [places[i] for i in some])) for teacher in asking}
            for n, i in enumerate(some):
                heard = {teacher: values[n] for teacher, values in said.items() if values[n] is not None}
                if not heard:
                    continue
                kept_from(better, played, i, heard, first_game + int(games_of[i]), better.rounds, squares, columns)
                kept += 1
                for teacher in heard:
                    told[teacher] += 1
    return kept, told


def a_lesson(engine: Any, family: Family, weights: Any, ask: Callable[[Any], float | None], *, batch: int, seed: int,
             threads: int, first_part: int, seconds: float, player: Callable[[], Any] | None = None,
             setting: float | None = None, called_away: Callable[[], bool] | None = None) -> ALesson:
    """One batch of a lesson: GAMES_A_ROUND games, hers against ``player`` at ``setting`` where given and her practice
    games against herself where not, and each quiet position of them asked of one judge, ``ask``."""
    if player is not None and setting is not None:
        played = _met_against(engine, family, weights, player, setting,
                              [seed * PARTS_AT_MOST + batch * GAMES_A_ROUND + n for n in range(GAMES_A_ROUND)],
                              threads=threads, seconds=seconds, called_away=called_away)
    else:
        played = _played(engine, family, weights, GAMES_A_ROUND, seed=seed, threads=threads, longer_look=False,
                         first_part=first_part, sample_every=1)
    places, quiet = list(played.get("sample_places") or []), list(played.get("sample_quiet") or [])
    asked = [i for i in range(len(places)) if i < len(quiet) and quiet[i]]
    if threads > 1:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            said = list(pool.map(ask, [places[i] for i in asked]))
    else:
        said = [ask(places[i]) for i in asked]
    spoke = [(i, value) for i, value in zip(asked, said, strict=True) if value is not None]
    cells, glances, games_of = played.get("sample_cells"), played.get("sample_static"), played.get("sample_games")
    return ALesson(
        batch=int(batch), order=[str(letter) for letter in played.get("kind_order") or []],
        pieces=side_by_side([np.asarray(cells[i], dtype=np.int32) for i, _value in spoke]),
        glance=np.array([float(glances[i]) for i, _value in spoke], dtype=np.float32),
        said=np.array([float(value) for _i, value in spoke], dtype=np.float32),
        games=np.array([int(games_of[i]) for i, _value in spoke], dtype=np.int64))


def _lessons(engine: Any, family: Family, weights: Any, better: ABetterOne,
             judges: Mapping[str, Callable[[Any], float | None]], teachers: Collection[str], took: Mapping[str, float],
             *, seed: int, threads: int, called_away: Callable[[], bool] | None = None,
             player: Callable[[], Any] | None = None, setting: float | None = None,
             first_batch: int = 1, at_least_s: float = 0.0, apart: LessonsApart | None = None,
             against: str | None = None) -> dict[str, int]:
    """Lessons from each teacher outside her: every judge of a round is given as long as the slowest of them took, her
    longer look's positions counted as its time, and a teacher that took less is asked about the positions of more
    games, played with no longer look, for the rest of that time. A judge that answers in a tenth of the time is told
    about ten times the positions. What each teacher was told about, by name.

    Where ``player`` is given, the games of every second batch are hers against it at ``setting``, the rest her
    practice games against herself. Her practice games teach her positions only her own way of playing leads to, on
    both sides of the board, and her judgement goes wrong where another player leads her (see JUDGED_WHERE_SHE_PLAYS).

    The positions it is told about are kept with what it said alone, so that each teacher is fitted on every position it
    judged; her record of judges is kept of the round's own positions only, where every judge was asked of the same
    ones. A lesson stops where ``called_away`` says she is wanted elsewhere, and before its seeds or the numbers of its
    games would run into another round's (PARTS_AT_MOST, GAMES_NUMBERED_A_ROUND). Its games are numbered from
    ``first_batch``, after those of the round that came before it.

    Where more time is given for lessons, ``at_least_s``, the teachers share it alike. What a round was told before was
    what its own few positions took the slowest judge, some seconds of it: MEASURED 9 to 12 December 2026 over
    fourteen of her rounds, 1,240 to 3,566 positions a round from the quick judge, where its teaching was still growing
    at 2.9 million. Every position of a lesson's practice games is asked about, one a move: most of what one costs is
    the game that led to it.

    Where ``apart`` is given, the batches are played and asked about in processes of their own, as many as
    ``threads``, ``against`` naming the player there (core/agency/lessons_in_processes_of_their_own.py); in this one
    where those gave none."""
    given = max(max(took.values(), default=0.0), at_least_s / max(1, sum(1 for t in teachers if judges.get(t))))
    squares, columns = family.rows * family.columns, family.columns
    parts = _parts(GAMES_A_ROUND, threads)
    batch, told = max(1, int(first_batch)), {}
    batches_at_most = min(PARTS_AT_MOST // parts, GAMES_NUMBERED_A_ROUND // GAMES_A_ROUND)
    for teacher in teachers:
        ask = judges.get(teacher)
        if ask is None:
            continue
        spent, told[teacher] = float(took.get(teacher, 0.0)), 0

        def keep(lesson: ALesson, teacher: str = teacher) -> None:
            games = (better.rounds + 1) * GAMES_NUMBERED_A_ROUND + lesson.batch * GAMES_A_ROUND + lesson.games
            kept_together(better, lesson, teacher, games, better.rounds, squares, columns)
            told[teacher] += len(lesson.said)

        can_meet = player is not None and setting is not None and hasattr(engine, "seen_as_practice_sees")
        if apart is not None and threads > 1 and spent < given:
            began = time.monotonic()
            for lesson in apart.lessons(family, weights, teacher, against=against if can_meet else None,
                                        setting=setting, seed=seed, batches=range(batch, batches_at_most),
                                        processes=threads, seconds=given - spent, called_away=called_away):
                keep(lesson)
                batch = max(batch, lesson.batch + 1)
            if told[teacher]:
                spent += time.monotonic() - began
        while spent < given and batch < batches_at_most and not (called_away is not None and called_away()):
            began = time.monotonic()
            meets = can_meet and batch % 2 == 1
            keep(a_lesson(engine, family, weights, ask, batch=batch, seed=seed, threads=max(1, threads),
                          first_part=batch * parts, seconds=max(1.0, given), player=player if meets else None,
                          setting=setting if meets else None, called_away=called_away))
            batch += 1
            spent += time.monotonic() - began
    return told


def _completed_practice(played: Mapping[str, Any], game: int, *, may_stop_as_draw: bool) -> bool:
    """Read completion explicitly, or conservatively from older engine lengths."""
    finished = played.get("finished") or ()
    if finished:
        return 0 <= game < len(finished) and finished[game] is True
    lengths = played.get("plies") or ()
    scores = played.get("results") or ()
    if may_stop_as_draw and (not 0 <= game < len(scores) or scores[game] == 0.5):
        return False
    # A legacy engine reports the final loop index. The artificial move limit
    # and a genuine finish at its last index are indistinguishable.
    return 0 <= game < len(lengths) and 0 <= lengths[game] < GAME_PLIES_AT_MOST - 1


def a_round(family: Family, rehearsal: Any, better: ABetterOne, judges: Mapping[str, Callable[[Any], float | None]],
            *, seed: int = 1, threads: int = 1, seconds: float = 120.0, games: int = GAMES_A_ROUND,
            players: Mapping[str, Callable[[], Any]] | None = None,
            called_away: Callable[[], bool] | None = None, lessons_s: float = 0.0,
            apart: LessonsApart | None = None) -> dict[str, Any]:
    """One round: her practice games with every sampled position judged by her first look, her longer look and each
    of ``judges``; her record of judges; and, from each of them better than her first look, what it judged taught to
    her quick judgement, fitted as it doubles and tested on the next rounds. ``players`` holds the judges that can also
    be played, by the same names: where the examiner is one, what she learned is tested by games against it, stopped
    where ``called_away`` says she is wanted elsewhere. Her lessons are given ``lessons_s`` seconds, or as long as the
    slowest judge took over the round's positions where that is more, in processes of their own where ``apart`` says how
    (_lessons). What the round did, for the trace. Blocks; the compiled games and searches hold no lock of Python's,
    so it runs beside her in a thread."""
    engine = _engine()
    if engine is None:
        return {}
    weights = rehearsal.weights
    began = time.monotonic()
    try:
        played = _played(engine, family, weights, games, seed=seed, threads=threads)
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
    # What each judge said, for the side to move. Her longer look is given for the first side, and turned.
    said_by: dict[str, list[float | None]] = {
        HER_LONGER_LOOK: [_first_sides(value, turn) for value, turn in zip(longer, turns, strict=True)]}
    # How long each judge took over the round's positions: her longer look took as long as the games that sampled them.
    took = {HER_LONGER_LOOK: time.monotonic() - began}
    # Asked from as many threads as she practises with: a judge started as many times answers that many at once.
    # MEASURED 3 December 2026 on the same rounds, four threads: a round took 8.0 seconds with one copy, 4.9 with four.
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for name, ask in judges.items():
            asked_from = time.monotonic()
            said_by[name] = list(pool.map(ask, places))
            took[name] = time.monotonic() - asked_from
    completed = {int(game) for game in games_of if _completed_practice(
        played, int(game), may_stop_as_draw=family.repeats_to_draw <= 1,
    )}
    for i in range(len(places)):
        game = int(games_of[i])
        if game not in completed:
            continue
        key = first_game + game
        heard = {HER_FIRST_LOOK: _first_sides(glances[i], turns[i])}
        for name, said in said_by.items():
            heard[name] = _first_sides(said[i], turns[i])
        learning.record.heard(key, heard)
    for game, result in sorted({int(g): r for g, r in zip(games_of, results, strict=True) if int(g) in completed}.items()):
        learning.record.came_to(first_game + game, result)
    better.games += games
    teachers = learning.choose(HER_FIRST_LOOK, {HER_LONGER_LOOK, *judges})
    examiner = _the_examiner(learning.record, judges, learning.testing)
    # Asked for lessons and about the positions of the test's games: whose teaching came to the most, where it can be.
    asking = [teacher for teacher in learning.lessons_from() if teacher in judges] or teachers
    did: dict[str, Any] = {"games": games, "positions": len(places), "teachers": teachers, "judges": sorted(judges),
                           "examiner": examiner, "games_with_checked_endings": len(completed)}
    # How long each part of the round took, in seconds, for whoever reads the trace to see where its time went.
    since = [began]

    def part_done(part: str) -> None:
        now = time.monotonic()
        did.setdefault("seconds", {})[part] = round(now - since[0], 1)
        since[0] = now

    part_done("her games and what each judge says")
    # What is on test was fitted on half of what she has been told or less: its test gives way, and this round's end
    # fits on all of it instead of playing the old ones' test.
    on_test_before = len(learning.testing or {})
    looks = GAMES_LOOKED_AT if examiner is not None and (players or {}).get(examiner) is not None else CHOICES_LOOKED_AT
    if examiner is not None and learning.a_test_given_way(FIT_AT_LEAST, looks):
        did["given way"] = [entry["teacher"] for entry in learning.tried[-on_test_before:]]
        logger.info("a test of what was learned from %d situations gives way to a fit on %d: %s",
                    learning.tried[-1]["situations"], learning.asked, learning.tried[-on_test_before:])
    met_in_the_test: list[tuple[int, Position]] = []
    test_took = 0.0
    if learning.testing is not None and examiner is not None:
        on_test = len(learning.testing)
        player = (players or {}).get(examiner)
        if player is not None:
            test_began = time.monotonic()
            verdict = _test_by_games(better, family, weights, examiner, player, threads=threads, seconds=seconds,
                                     seed=better.rounds + 1, called_away=called_away, met=met_in_the_test, apart=apart)
            test_took = time.monotonic() - test_began
            did["examined by"] = "games"
        else:
            verdict = _test_some(better, family, weights, places, examiner, judges[examiner], threads=threads,
                                 seconds=seconds)
        did["tested"] = verdict or len(next(iter(learning.testing.values())).differences)
        if verdict == "kept":
            from core.agency.where_her_results_vary import open_a_trial

            teacher, judgement = learning.kept()
            weights_before = rehearsal.weights
            rehearsal.weights = replace(weights_before, learned=judgement)
            did["kept"], did["on trial"] = teacher, open_a_trial(rehearsal, weights_before)
            logger.info("she keeps what she learned from %s: %s", teacher, learning.tried[-on_test:])
        elif verdict == "not kept":
            did["kept"] = None
            logger.info("what she learned is not kept: %s", learning.tried[-on_test:])
        part_done("the test")
    # The quiet positions, kept with what every judge said of them in its own units; each fit leaves out those its
    # teacher counts settled, on her scale as her record shows it then.
    squares, columns = family.rows * family.columns, family.columns
    told = 0
    for i in range(len(places)):
        if i >= len(quiet) or not quiet[i]:
            continue
        said = {name: values[i] for name, values in said_by.items()}
        if all(value is None for value in said.values()):
            continue
        kept_from(better, played, i, said, (better.rounds + 1) * GAMES_NUMBERED_A_ROUND + int(games_of[i]),
                   better.rounds, squares, columns)
        told += 1
    # The test's games, numbered after the round's practice games, and the lessons' after them.
    test_games = 1 + max((game for game, _position in met_in_the_test), default=-1)
    if met_in_the_test and not (called_away is not None and called_away()):
        # The positions her test games against the examiner came to are hers against it, as her lessons' games
        # against it are: each is taught too, where before only the games' points were kept, for no longer than the
        # test's games took.
        kept, by_the_test = _taught_by_the_test(
            engine, family, weights, better, judges, asking, met_in_the_test,
            first_game=(better.rounds + 1) * GAMES_NUMBERED_A_ROUND + GAMES_A_ROUND, threads=threads,
            for_at_most=test_took, called_away=called_away)
        if kept:
            did["taught by the test"] = by_the_test
            told += kept
        part_done("teaching by the test")
    if not (called_away is not None and called_away()):
        # Her lessons come also from her games against the examiner where it can be played, at the setting of its
        # strength where her results against it vary, as its test by games plays it.
        ladder = Ladder()
        for setting, points in better.against:
            ladder.came(setting, points)
        lessons = _lessons(engine, family, weights, better, judges, asking, took, seed=seed, threads=threads,
                           called_away=called_away, player=(players or {}).get(examiner) if examiner else None,
                           setting=ladder.next_setting(LOWEST), first_batch=1 + -(-test_games // GAMES_A_ROUND),
                           at_least_s=lessons_s, apart=apart, against=examiner)
        if lessons:
            did["lessons"] = lessons
            told += sum(lessons.values())
        part_done("lessons")
    store = better.taught
    if told:
        store.scales.append(calibrated_scale([float(x) for x in longer], results))
        held_within(better)
        learning.told(told)
    did["told"] = told
    # With no examiner what each teacher said is kept and her record goes on, and the fit waits for one.
    if learning.testing is None and examiner is not None and learning.a_fit_is_due(FIT_AT_LEAST,
                                                                                  how_it_fits(zones=ZONES_TAUGHT)):
        learning.to_be_tested(_fitted(better, family, rehearsal.weights, seed=seed, threads=threads, did=did),
                              how_it_fits(zones=ZONES_TAUGHT))
        part_done("the fit")
    better.rounds += 1
    return did


def _fitted(better: ABetterOne, family: Family, weights: Weights, *, seed: int, threads: int,
            did: dict[str, Any]) -> dict[str, Any]:
    """A judgement learned from what each teacher said, and of them the one to be tested: the one that best foretells
    what the judges outside her said of positions none of them was fitted on. Its teacher gives her lessons until the
    next fit (``LearningFromABetterOne.best_taught``).

    Every teacher is given as much of her time, so a quick one has judged many more positions than a slow one, and what
    each is worth to her is what came of its teaching, not how well it judges. Each layer is held against every judge's
    word in turn and the errors averaged, so that no teacher's is favoured for speaking as it was taught. MEASURED 12
    December 2026, the error on positions held back put five layers in the order their matches against the judgement
    she kept did, from 0.01298 and 0.549 a game to 0.00929 and 0.681. And a layer more on test makes the test longer:
    a game more with it from every opening, and a higher bound to pass.

    It is learned over what the pieces say alone, and from each position's image as well where her rules are the same in
    a mirror (core/agency/what_pieces_say_alone.py), with no layer narrower than the one she keeps: what she is taught
    by only grows, and the more of it, the wider the layer that foretold best (``WIDTHS_TAUGHT``). So too a second
    layer (``SECONDS_TAUGHT``): once she keeps one, none smaller is tried."""
    store, learning = better.taught, better.learning
    alone = PiecesAlone.of(weights, store.kinds, family)
    kept = min(int((weights.learned or {}).get("hidden") or 0), WIDTHS_TAUGHT[-1])
    widths = tuple(width for width in WIDTHS_TAUGHT if width >= kept)
    kept_above = min(len((weights.learned or {}).get("upper_bias") or ()), SECONDS_TAUGHT[-1])
    seconds = tuple(second for second in SECONDS_TAUGHT if second >= kept_above)
    royal = [k for k, letter in enumerate(store.kinds) if family.kind(letter).royal]
    scale = float(np.median(store.scales)) if store.scales else 0.0
    fitted, told, did["fitted"] = {}, {}, {}
    for teacher in learning.teachers:
        by = partial(better.told_by, teacher, float(learning.units[teacher]))
        games = [games for _pieces, _glance, _slow, games in by()]
        told[teacher] = by, np.concatenate(games) if games else np.zeros(0, dtype=np.int64)
        found = None
        if scale > 0.0 and games:
            zone_of = zones_where_royal_pieces_stand(by, squares=store.squares, columns=store.columns, royal=royal,
                                                     mirrored=the_same_in_a_mirror(family)) if ZONES_TAUGHT else None
            found = learned_together_from(by, kinds=store.kinds, squares=store.squares, columns=store.columns,
                                          scale=scale, seed=seed, widths=widths, threads=threads, alone=alone,
                                          mirrored=the_same_in_a_mirror(family), seconds=seconds,
                                          royal=[store.kinds[k] for k in royal], zone_of=zone_of, around=False)
        did["fitted"][teacher] = None if found is None else {
            "positions": len(told[teacher][1]), "hidden": int(found.layer.first.shape[1]),
            "held_out": [round(found.layer.held_out_before, 6), round(found.layer.held_out_after, 6)]}
        if found is not None:
            fitted[teacher] = found
    if not fitted:
        return {}
    misses: dict[str, list[float]] = {teacher: [] for teacher in fitted}
    for judge, (by, games) in told.items():
        if judge == HER_LONGER_LOOK and len(told) > 1:
            continue
        back = np.flatnonzero(held_back(games, seed))[:HELD_AGAINST_AT_MOST]
        missing: dict[str, list[np.ndarray]] = {teacher: [] for teacher in fitted}
        at = 0
        for pieces, _glance, slow, _games in by():
            here = back[(back >= at) & (back < at + len(pieces))] - at
            at += len(pieces)
            if len(here):
                said = chance_of(slow[here], scale)
                for teacher, found in fitted.items():
                    missing[teacher].append(chance_of(alone.look(pieces[here]) + found.added(pieces[here]), scale) - said)
            if not len(back) or at > back[-1]:
                break
        for teacher, each in missing.items():
            if each:
                misses[teacher].append(float(np.mean(np.concatenate(each) ** 2)))
    missed = {teacher: sum(each) / len(each) for teacher, each in misses.items() if each}
    best = min(missed, key=missed.__getitem__) if missed else next(iter(fitted))
    learning.best_taught = best
    did["foretells the judges"] = {teacher: round(error, 6) for teacher, error in missed.items()}
    did["to be tested"] = best
    return {best: fitted[best].as_weights()}
