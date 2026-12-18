"""A practice round of learning from a better one: her practice games judged by her own looks and by each judge she can
ask, her record of which foretold them best, and what a better one outside her said kept to teach her. Her compiled
practice is stood in for here, so that the round is tested wherever the compiled search is not built."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np
import pytest

import core.agency.learning_from_a_better_one_at_a_board as board
import core.agency.what_a_better_one_told_her as told_her
from core.agency.learning_from_a_better_one_at_a_board import HER_FIRST_LOOK, a_round
from core.agency.searching_by_kind import first_weights
from core.agency.what_a_better_one_told_her import ABetterOne
from core.agency.what_a_kind_is_worth import HER_LONGER_LOOK
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit

ORDER = list(CHESS.kinds)
SQUARES = CHESS.rows * CHESS.columns


def _cells(cells: dict, turn: int) -> list[int]:
    """A position's pieces as the side to move sees them, as her compiled practice gives them."""
    seen = []
    for (r, c), (side, kind) in cells.items():
        row = r if turn == 0 else CHESS.rows - 1 - r
        seen.append((ORDER.index(kind) * 2 + int(side != turn)) * SQUARES + row * CHESS.columns + c)
    return seen


@dataclass
class _Practice:
    """Her compiled practice stood in for: games whose sampled positions each carry a hidden standing for the first side,
    which her first look sees through much noise and her longer look through less; each game ends as its standing
    leans."""

    rng: random.Random = field(default_factory=lambda: random.Random(3))
    standing: dict = field(default_factory=dict)
    sampled: int = 0
    #: What her longer look said of each position sampled, for the side to move.
    longer_said: list = field(default_factory=list)

    def self_play(self, _description, _begin, _a, _b, games, _nodes, **_options):
        played = {key: [] for key in ("samples", "sample_games", "sample_scores", "sample_cells", "sample_static",
                                      "sample_quiet", "sample_turns", "sample_places")}
        played["kind_order"] = ORDER
        played["plies"] = [12] * games
        played["finished"] = [True] * games
        start = CHESS.the_start()
        for game in range(games):
            lean = self.rng.gauss(0.0, 1.0)
            result = 1.0 if self.rng.random() < 1.0 / (1.0 + 2.718 ** (-2.0 * lean)) else 0.0
            for n in range(12):
                turn = n % 2
                cells = dict(start.cells)
                # Each position its own: a piece of the first side's taken off, which one by the sample.
                del cells[sorted(cells)[n]]
                # The count tells every position sampled apart, so the judges can be asked of each game's own.
                self.sampled += 1
                place = ([(r, c, s, k) for (r, c), (s, k) in cells.items()], turn, [], None, self.sampled)
                self.standing[repr(place)] = lean
                first_side = 100.0 * lean
                played["samples"].append(([0.0], result))
                played["sample_games"].append(game)
                longer = first_side + self.rng.gauss(0.0, 80.0)
                played["sample_scores"].append(longer)
                self.longer_said.append(longer if turn == 0 else -longer)
                glance = first_side + self.rng.gauss(0.0, 150.0)
                played["sample_static"].append(glance if turn == 0 else -glance)
                played["sample_cells"].append(_cells(cells, turn))
                played["sample_quiet"].append(True)
                played["sample_turns"].append(turn)
                played["sample_places"].append(place)
        return played


@dataclass
class _Rehearsal:
    weights: object = field(default_factory=lambda: first_weights(CHESS))
    results_vary: dict = field(default_factory=dict)
    on_trial: object = None


@pytest.fixture
def practice(monkeypatch) -> _Practice:
    """Her compiled practice stood in for, on a clock that does not move: every judge took no time, none is given any
    for lessons, and a round is its record's positions alone (see _clocked for a clock that moves)."""
    from types import SimpleNamespace

    stood_in = _Practice()
    monkeypatch.setattr(board, "_engine", lambda: stood_in)
    monkeypatch.setattr(board, "FIT_AT_LEAST", 10 ** 9)
    monkeypatch.setattr(board, "time", SimpleNamespace(monotonic=lambda: 0.0))
    return stood_in


def _judge(practice: _Practice, noise: float):
    rng = random.Random(11)

    def ask(place):
        lean = practice.standing[repr(place)]
        value = 40.0 * (lean + rng.gauss(0.0, noise))
        return value if place[1] == 0 else -value

    return ask


def _all_told_by(better: ABetterOne, judge: str, units: float) -> dict[str, np.ndarray]:
    """Everything ``judge`` told her about, as one: ``told_by`` gives it a sheet at a time."""
    sheets = list(better.told_by(judge, units))
    wide = max(pieces.shape[1] for pieces, *_rest in sheets)
    return {"pieces": np.concatenate([np.pad(pieces, ((0, 0), (0, wide - pieces.shape[1])), constant_values=-1)
                                      for pieces, *_rest in sheets]),
            **{name: np.concatenate([sheet[k] for sheet in sheets])
               for k, name in enumerate(("glance", "slow", "games"), start=1)}}


def test_a_judge_her_record_shows_better_teaches_her(practice):
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=seed)
    record = better.learning.record
    assert len(record.ended) == 6 * board.GAMES_A_ROUND
    assert {HER_FIRST_LOOK, HER_LONGER_LOOK, "outside"} <= set(record.judges())
    assert did["teachers"][0] == "outside" and better.learning.units["outside"] > 1.0
    assert did["told"] > 0 and len(better.taught.parts) == better.learning.asked
    # What each judge said is kept in its own units, for the side to move, row for row.
    assert len(better.taught.slow) == len(better.said["outside"]) == len(better.taught.parts)
    # Her longer look said nothing of the positions of a lesson, which play no longer look.
    assert {x for x in better.taught.slow if not math.isnan(x)} <= set(practice.longer_said)


def _clocked(practice: _Practice, monkeypatch, *, a_game_s: float, a_game_looked_at_longer_s: float) -> list[float]:
    """A clock for the round that moves only as the stand-in plays and the judges answer, so that what each took is
    known: a game takes ``a_game_looked_at_longer_s`` where its positions are looked at longer, ``a_game_s`` where
    not."""
    from types import SimpleNamespace

    now = [0.0]
    monkeypatch.setattr(board, "time", SimpleNamespace(monotonic=lambda: now[0]))
    playing = practice.self_play

    def timed(description, begin, a, b, games, nodes, **options):
        now[0] += games * (a_game_looked_at_longer_s if options.get("deep_nodes") else a_game_s)
        return playing(description, begin, a, b, games, nodes, **options)

    monkeypatch.setattr(practice, "self_play", timed)
    return now


def _taking(ask, now: list[float], seconds: float):
    def asked(place):
        now[0] += seconds
        return ask(place)

    return asked


def test_each_teacher_is_given_as_long_as_the_slowest_judge_took_and_a_quicker_one_is_told_of_more(practice,
                                                                                                    monkeypatch):
    """Her longer look takes a second a game, a quick judge a thousandth of a second a position and a slow one five
    hundredths. Each teacher is given the eight seconds the round's positions took her longer look: the quick one is
    asked about nine more rounds of games played with no longer look (0.8 seconds of games and 0.096 of answers each),
    the slow one about one (0.8 and 4.8, after the 4.8 it took over the round's own)."""
    now = _clocked(practice, monkeypatch, a_game_s=0.1, a_game_looked_at_longer_s=1.0)
    judges = {"quick": _taking(_judge(practice, 0.05), now, 0.001), "slow": _taking(_judge(practice, 0.05), now, 0.05)}
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        a_round(CHESS, rehearsal, better, judges, seed=seed)
    asked_before = better.learning.asked
    rows_before = len(better.taught.parts)
    did = a_round(CHESS, rehearsal, better, judges, seed=6)
    assert {"quick", "slow"} <= set(did["teachers"])
    a_round_of_positions = 12 * board.GAMES_A_ROUND
    assert did["lessons"] == {"quick": 9 * a_round_of_positions, "slow": a_round_of_positions}
    assert did["told"] == a_round_of_positions * 11 and better.learning.asked == asked_before + did["told"]
    # A lesson's positions carry what its teacher said alone.
    new = range(rows_before, len(better.taught.parts))
    by_quick = [i for i in new if not math.isnan(better.said["quick"][i])]
    by_slow = [i for i in new if not math.isnan(better.said["slow"][i])]
    by_both = set(by_quick) & set(by_slow)
    assert len(by_both) == a_round_of_positions
    assert all(math.isnan(better.taught.slow[i]) for i in set(new) - by_both)
    assert len(by_quick) - len(by_both) == 9 * a_round_of_positions and len(by_slow) - len(by_both) == a_round_of_positions
    # Her record of judges is kept of the round's own positions, where every judge was asked of the same ones.
    assert len(better.learning.record.ended) == 7 * board.GAMES_A_ROUND


def test_a_lesson_stops_where_she_is_wanted_and_plays_no_game_her_record_or_another_round_played(practice,
                                                                                                 monkeypatch):
    now = _clocked(practice, monkeypatch, a_game_s=0.1, a_game_looked_at_longer_s=1.0)
    judges = {"quick": _taking(_judge(practice, 0.05), now, 0.001)}
    better, rehearsal = ABetterOne(), _Rehearsal()
    seeded: list[int] = []
    playing = practice.self_play

    def seeds(description, begin, a, b, games, nodes, **options):
        seeded.append(options["seed"])
        return playing(description, begin, a, b, games, nodes, **options)

    monkeypatch.setattr(practice, "self_play", seeds)
    for seed in range(7):
        did = a_round(CHESS, rehearsal, better, judges, seed=seed, threads=3)
    assert did.get("lessons", {}).get("quick")
    assert len(seeded) == len(set(seeded))
    # Wanted elsewhere after two of a lesson's games, the lesson stops there.
    asked = [0]

    def away() -> bool:
        asked[0] += 1
        return asked[0] > 2

    did = a_round(CHESS, rehearsal, better, judges, seed=7, threads=3, called_away=away)
    assert did["lessons"] == {"quick": 12 * board.GAMES_A_ROUND}


def test_a_rounds_games_are_shared_among_her_threads_as_one_rounds(practice, monkeypatch):
    """Played in parts at once, each part with a seed of its own, and every game numbered once."""
    import threading

    calls: list[tuple[int, int]] = []
    lock = threading.Lock()
    playing = practice.self_play

    def in_parts(description, begin, a, b, games, nodes, **options):
        with lock:
            calls.append((games, options["seed"]))
            return playing(description, begin, a, b, games, nodes, **options)

    monkeypatch.setattr(practice, "self_play", in_parts)
    better, rehearsal = ABetterOne(), _Rehearsal()
    did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=4, threads=3)
    assert sorted(games for games, _ in calls) == [2, 3, 3] and len({seed for _, seed in calls}) == 3
    assert sorted(better.learning.record.ended) == list(range(board.GAMES_A_ROUND)) and did["positions"] == 12 * 8


def test_no_two_rounds_give_a_part_one_seed_whatever_cores_each_had(practice, monkeypatch):
    """The cores she practises with change with the heat and the load: round 3 on four cores and round 4 on three would
    both have seeded a first part 12, and with one judgement both parts play the same games."""
    seeded: list[int] = []
    playing = practice.self_play

    def in_parts(description, begin, a, b, games, nodes, **options):
        seeded.append(options["seed"])
        return playing(description, begin, a, b, games, nodes, **options)

    monkeypatch.setattr(practice, "self_play", in_parts)
    weights = first_weights(CHESS)
    by_round: dict[int, set[int]] = {}
    for seed in range(6):
        for threads in range(1, board.GAMES_A_ROUND + 1):
            seeded.clear()
            board._played(practice, CHESS, weights, board.GAMES_A_ROUND, seed=seed, threads=threads)
            assert len(set(seeded)) == len(seeded) == threads
            by_round.setdefault(seed, set()).update(seeded)
    assert all(not (by_round[a] & by_round[b]) for a in by_round for b in by_round if a < b)


def test_a_judge_no_better_than_her_teaches_her_nothing_and_with_no_examiner_nothing_is_fitted(practice, monkeypatch):
    """Her longer look is the better one here and the judge outside her is not: her longer look teaches, what it said of
    each quiet position is kept for the side to move, and her record goes on, but no judge outside her can examine what
    she would learn, so nothing is fitted however much she has been told."""
    monkeypatch.setattr(board, "FIT_AT_LEAST", 200)
    monkeypatch.setattr(board, "WIDTHS_TAUGHT", (8,))
    better, rehearsal = ABetterOne(), _Rehearsal()
    fits_due = 0
    for seed in range(8):
        did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 6.0)}, seed=seed)
        fits_due += better.learning.a_fit_is_due(board.FIT_AT_LEAST)
        assert did["examiner"] is None and "fitted" not in did
    assert did["teachers"] == [HER_LONGER_LOOK] and did["told"] > 0
    assert fits_due and better.learning.candidates == {} and better.learning.testing is None
    assert len(better.taught.parts) == better.learning.asked > 0
    assert set(better.taught.slow) <= set(practice.longer_said)


def test_every_judge_better_than_her_is_fitted_and_the_one_whose_teaching_came_to_the_most_is_tested(practice,
                                                                                                       monkeypatch):
    """Three judges better than her first look, one of them told of by far the most: a judgement is learned from each,
    each held against what every judge said, and the one that foretells them best goes on test and teaches from then
    on."""
    monkeypatch.setattr(board, "FIT_AT_LEAST", 200)
    monkeypatch.setattr(board, "WIDTHS_TAUGHT", (8,))
    judges = {"outside": _judge(practice, 0.05),
              # As good, on a scale of its own: the record cannot tell the two apart, and both teach.
              "another": (lambda sampled: lambda place: 3.0 * sampled(place))(_judge(practice, 0.05))}
    better, rehearsal = ABetterOne(), _Rehearsal()
    did: dict = {}
    for seed in range(8):
        did = a_round(CHESS, rehearsal, better, judges, seed=seed)
        if did.get("fitted"):
            break
    assert {"outside", "another"} <= set(did["fitted"]) and set(did["fitted"]) == set(did["teachers"])
    foretold = did["foretells the judges"]
    best = min(foretold, key=foretold.__getitem__)
    assert set(better.learning.testing) == set(better.learning.candidates) == {did["to be tested"]} == {best}
    assert better.learning.best_taught == best and better.learning.lessons_from() == [best]
    again = type(better.learning).from_dict(better.learning.as_dict())
    assert again.lessons_from() == [best]
    # Where it teaches no more, every teacher there is gives lessons again.
    again.teachers = [teacher for teacher in again.teachers if teacher != best]
    assert again.lessons_from() == again.teachers


def test_lessons_last_as_long_as_they_are_given(practice, monkeypatch):
    """A round's own positions take a judge a moment, and lessons no longer than that teach her little. Given forty
    seconds, two teachers have twenty each, and the one whose teaching came to the most has them all."""
    now = _clocked(practice, monkeypatch, a_game_s=0.1, a_game_looked_at_longer_s=0.0)
    judges = {name: _taking(_judge(practice, 0.05), now, 0.001) for name in ("one", "other")}
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        a_round(CHESS, rehearsal, better, judges, seed=seed)
    a_batch = 12 * board.GAMES_A_ROUND
    # A batch of eight games takes 0.8 seconds and its 96 answers 0.096.
    batches = math.ceil((20.0 - a_batch * 0.001) / 0.896)
    did = a_round(CHESS, rehearsal, better, judges, seed=6, lessons_s=40.0)
    assert did["lessons"] == {"one": batches * a_batch, "other": batches * a_batch}
    better.learning.best_taught = "other"
    did = a_round(CHESS, rehearsal, better, judges, seed=7, lessons_s=40.0)
    assert did["lessons"] == {"other": math.ceil((40.0 - a_batch * 0.001) / 0.896) * a_batch}


def test_positions_taught_are_packed_as_they_fill_a_sheet_and_read_as_they_were(practice, monkeypatch):
    monkeypatch.setattr(told_her, "A_SHEET", 100)
    better, rehearsal = ABetterOne(), _Rehearsal()
    whole, other = ABetterOne(), _Rehearsal()
    for seed in range(4):
        a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=seed)
    practice.rng, practice.standing, practice.sampled = random.Random(3), {}, 0
    monkeypatch.setattr(told_her, "A_SHEET", 10 ** 9)
    for seed in range(4):
        a_round(CHESS, other, whole, {"outside": _judge(practice, 0.05)}, seed=seed)
    assert len(better.sheets) == 3 and not whole.sheets
    assert len(better.taught.parts) < 100 and better.positions() == whole.positions() == better.learning.asked
    again = ABetterOne.from_bytes(better.as_bytes())
    assert [sheet.packed() for sheet in again.sheets] == [sheet.packed() for sheet in better.sheets]
    assert again.what_does_not_hold() == [] == better.what_does_not_hold()
    # What each judge said is read on the scale her rounds gave, those of the positions packed among them.
    assert len(better.taught.scales) == 4 and again.taught.scales == pytest.approx(better.taught.scales)
    for judge in ("outside", HER_LONGER_LOOK):
        told = _all_told_by(whole, judge, 0.5)
        for kept in (better, again):
            read = _all_told_by(kept, judge, 0.5)
            assert len(read["games"]) == better.learning.asked
            for name, column in told.items():
                assert read[name] == pytest.approx(column), (judge, name)
    # No more than a sheet of them is ever in hand.
    assert max(len(games) for _pieces, _glance, _slow, games in better.told_by("outside", 0.5)) == 100
    # Packed to the last position, with none left open.
    monkeypatch.setattr(told_her, "A_SHEET", len(again.taught.parts))
    again.packed_away()
    emptied = ABetterOne.from_bytes(again.as_bytes())
    assert not emptied.taught.parts and emptied.positions() == better.positions()
    assert emptied.taught.kinds == better.taught.kinds and len(emptied.taught.scales) == 4
    assert _all_told_by(emptied, "outside", 0.5)["slow"] == pytest.approx(_all_told_by(whole, "outside", 0.5)["slow"])
    again = ABetterOne.from_bytes(better.as_bytes())
    # A judge's word for a position is never read as another judge's, nor one it counts settled.
    assert not list(better.told_by("nobody", 1.0)) and not list(better.told_by("outside", 1e9))
    damaged = told_her.Taught.from_bytes(again.sheets[1].packed())
    damaged.pieces[5, 0] = 2 * len(ORDER) * SQUARES
    again.sheets[1] = told_her.Sheet(damaged.as_bytes(), 100, 1)
    assert again.what_does_not_hold() == ["a position a better one judged names a part outside its kinds and squares"]
    # More than may be held: the oldest sheets go, and the latest positions stay.
    monkeypatch.setattr(told_her, "TAUGHT_HELD_AT_MOST_BYTES", len(better.sheets[-1].packed()) + 1)
    latest, open_still = better.sheets[-1].packed(), len(better.taught.parts)
    monkeypatch.setattr(told_her, "A_SHEET", 100)
    told_her.held_within(better)
    assert [sheet.packed() for sheet in better.sheets] == [latest] and len(better.taught.parts) == open_still


def test_each_sheet_is_kept_in_a_file_of_its_own_once_and_read_back_when_asked_for(practice, monkeypatch, tmp_path):
    from functools import partial

    from core.runtime import what_she_learned as record

    monkeypatch.setattr(record, "_KEPT_IN", tmp_path)
    monkeypatch.setattr(told_her, "A_SHEET", 100)
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(4):
        a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=seed)
    whole = ABetterOne.from_bytes(better.as_bytes())
    said, read = _all_told_by(whole, "outside", 0.5), partial(record.gathered, "a board")
    written = []

    def keep(name: str, packed: bytes) -> bool:
        written.append(name)
        return record.gather("a board", name, packed)

    data = better.kept_with(keep, read)
    assert len(written) == len(better.sheets) == 3 and all(sheet.held is None for sheet in better.sheets)
    # What is left is as much smaller as the sheets were, the names they go by aside.
    assert len(data) < len(whole.as_bytes()) - sum(sheet.size for sheet in better.sheets) + 600
    assert better.kept_with(keep, read) == data and len(written) == 3, "a sheet kept is not written again"
    for kept in (better, ABetterOne.from_bytes(data, read)):
        assert kept.what_does_not_hold() == [] and kept.positions() == whole.positions()
        told = _all_told_by(kept, "outside", 0.5)
        for name, column in said.items():
            assert told[name] == pytest.approx(column)
    # Let go of with the record that no longer names it, and never while it is named.
    oldest = better.sheets.pop(0)
    assert record.gathered_and_not_named("a board", {sheet.name for sheet in better.sheets}) == 1
    assert read(oldest.name) is None and all(read(sheet.name) for sheet in better.sheets)
    # One whose file is gone, or holds something else, is missing and said to be; the rest still teach.
    again = ABetterOne.from_bytes(data, read)
    (tmp_path / "gathered" / f"a-board.{again.sheets[1].name}").write_bytes(b"something else")
    assert again.what_does_not_hold() == ["2 sheets of the positions taught could not be read back"]
    assert sum(len(games) for *_seen, games in again.told_by("outside", 0.5)) == whole.positions() - 200
    # Where none can be kept apart they are kept within, as they are.
    within = whole.kept_with(lambda _name, _packed: False, read)
    assert ABetterOne.from_bytes(within).what_does_not_hold() == []


def test_every_judge_said_is_kept_row_for_row_and_a_judge_asked_later_said_nothing_before(practice):
    better, rehearsal = ABetterOne(), _Rehearsal()
    a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=1)
    before = len(better.taught.parts)
    a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05), "later": _judge(practice, 1.0)}, seed=2)
    assert len(better.said["later"]) == len(better.said["outside"]) == len(better.taught.parts) > before
    assert all(math.isnan(x) for x in better.said["later"][:before])
    assert not any(math.isnan(x) for x in better.said["later"][before:])


def test_what_was_kept_when_one_teacher_taught_at_a_time_is_read(practice):
    """A store kept with one teacher's judgements in it: its own where it named the teacher, let go where it did not."""
    import io
    import json

    import numpy as np

    better, rehearsal = ABetterOne(), _Rehearsal()
    a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=1)
    slow = list(better.said["outside"])

    def kept_as_before(taught_by: str | None) -> bytes:
        taught = type(better.taught).from_bytes(better.taught.as_bytes())
        taught.slow = list(slow)
        out = io.BytesIO()
        extra = {} if taught_by is None else {"taught_by": np.array(taught_by)}
        np.savez_compressed(out, learning=np.array(json.dumps(better.learning.as_dict())),
                            taught=np.frombuffer(taught.as_bytes(), dtype=np.uint8), games=np.array(better.games),
                            rounds=np.array(better.rounds), **extra)
        return out.getvalue()

    by_outside = ABetterOne.from_bytes(kept_as_before("outside"))
    assert by_outside.said["outside"] == pytest.approx(slow) and all(math.isnan(x) for x in by_outside.taught.slow)
    by_her = ABetterOne.from_bytes(kept_as_before(HER_LONGER_LOOK))
    assert by_her.said == {} and by_her.taught.slow == pytest.approx(slow)
    assert ABetterOne.from_bytes(kept_as_before(None)).taught.parts == []


def test_the_examiner_is_the_judge_outside_her_her_record_shows_best_of_those_better_than_her():
    """Her longer look foretells her games best, and teaches; a judge outside her that is better than her first look
    examines what she learned, and the worse one outside her does not, nor does her longer look."""
    from core.agency.learning_from_a_better_one_at_a_board import _the_examiner
    from core.cognition.who_judges_better import WhoJudgesBetter

    record, rng = WhoJudgesBetter(), random.Random(5)
    for u in range(600):
        standing = rng.gauss(0.0, 1.0)
        record.heard(u, {HER_FIRST_LOOK: standing + rng.gauss(0.0, 2.0), HER_LONGER_LOOK: standing + rng.gauss(0.0, 0.1),
                         "good": standing + rng.gauss(0.0, 0.5), "poor": standing + rng.gauss(0.0, 4.0)})
        record.came_to(u, 1.0 if rng.random() < 1.0 / (1.0 + 2.718 ** (-3.0 * standing)) else 0.0)
    assert record.better_than(HER_FIRST_LOOK)[0][0] == HER_LONGER_LOOK
    assert _the_examiner(record, {"good", "poor"}) == "good"
    # Her longer look never examines: what her own search says of a change is how far it agrees with itself.
    assert _the_examiner(record, {"poor"}) is None
    assert _the_examiner(record, set()) is None


def test_what_her_longer_look_taught_is_examined_by_the_better_judge_outside_her(practice, monkeypatch):
    outside = _judge(practice, 0.05)
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        a_round(CHESS, rehearsal, better, {"outside": outside}, seed=seed)
    assert HER_LONGER_LOOK in better.learning.teachers or "outside" in better.learning.teachers
    better.learning.teachers = [HER_LONGER_LOOK, *better.learning.teachers]
    better.learning.to_be_tested({HER_LONGER_LOOK: {"hidden": 8}})
    monkeypatch.setattr(type(better.learning), "choose", lambda self, _hers, _askable: list(self.teachers))
    examined: list[tuple] = []
    monkeypatch.setattr(board, "_test_some", lambda _b, _f, _w, _p, examiner, ask, **_o: examined.append((examiner, ask)))
    did = a_round(CHESS, rehearsal, better, {"outside": outside}, seed=6)
    assert did["examiner"] == "outside" and examined == [("outside", outside)]


def test_where_the_examiner_can_be_played_what_she_learned_is_tested_by_games_against_it(practice, monkeypatch):
    outside = _judge(practice, 0.05)
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        a_round(CHESS, rehearsal, better, {"outside": outside}, seed=seed)
    better.learning.teachers = [HER_LONGER_LOOK, *better.learning.teachers]
    better.learning.to_be_tested({HER_LONGER_LOOK: {"hidden": 8}})
    monkeypatch.setattr(type(better.learning), "choose", lambda self, _hers, _askable: list(self.teachers))
    examined: list[tuple] = []
    monkeypatch.setattr(board, "_test_some", lambda *_a, **_o: examined.append("by positions"))
    monkeypatch.setattr(board, "_test_by_games",
                        lambda _b, _f, _w, examiner, player, **o: examined.append((examiner, player, o["called_away"])))
    player, away = object(), (lambda: False)
    did = a_round(CHESS, rehearsal, better, {"outside": outside}, seed=6, players={"outside": player},
                  called_away=away)
    assert examined == [("outside", player, away)] and did["examined by"] == "games"
    did = a_round(CHESS, rehearsal, better, {"outside": outside}, seed=7, players={"another": player})
    assert examined[-1] == "by positions" and "examined by" not in did


def test_the_positions_her_test_games_came_to_are_taught_by_each_teacher_outside_her(practice, monkeypatch):
    """Her test games against the examiner come to positions hers against it, as her lessons' games against it do.
    Each is asked of every teacher outside her and kept with what each said, numbered by its game after the round's
    practice games; her longer look, which did not look at them, says nothing of them."""
    from core.agency.games_against_another_player import an_opening

    _reading_what_she_met(practice, monkeypatch)
    judges = {"quick": _answering_anything(practice), "slow": _answering_anything(practice)}
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        a_round(CHESS, rehearsal, better, judges, seed=seed)
    teachers = [HER_LONGER_LOOK, "quick", "slow"]
    better.learning.teachers = teachers
    monkeypatch.setattr(type(better.learning), "choose", lambda self, _hers, _askable: list(self.teachers))
    better.learning.to_be_tested({teacher: {"hidden": 8} for teacher in teachers})
    positions = [an_opening(CHESS, seed)[0] for seed in (20, 21, 22)]

    def the_test(*_a, met, **_o):
        met.extend([(0, positions[0]), (0, positions[1]), (2, positions[2])])
        return None

    monkeypatch.setattr(board, "_test_by_games", the_test)
    rows_before, asked_before = len(better.taught.parts), better.learning.asked
    did = a_round(CHESS, rehearsal, better, judges, seed=6, players={"quick": object(), "slow": object()})
    assert did["taught by the test"] == {"quick": 3, "slow": 3}
    from_the_test = [i for i in range(rows_before, len(better.taught.parts)) if better.taught.glance[i] == 7]
    assert len(from_the_test) == 3 and better.learning.asked == asked_before + did["told"]
    assert all(better.said["quick"][i] == better.said["slow"][i] == 100.0 for i in from_the_test)
    assert all(math.isnan(better.taught.slow[i]) for i in from_the_test)
    first = 7 * told_her.GAMES_NUMBERED_A_ROUND + board.GAMES_A_ROUND
    assert [better.taught.game[i] for i in from_the_test] == [first, first, first + 2]
    # Called away, nothing the test met is taught.
    better.learning.to_be_tested({teacher: {"hidden": 8} for teacher in teachers})
    did = a_round(CHESS, rehearsal, better, judges, seed=7, players={"quick": object(), "slow": object()},
                  called_away=lambda: True)
    assert "taught by the test" not in did


def test_a_test_of_what_was_fitted_on_half_of_what_she_knows_gives_way_and_the_round_fits_instead(practice,
                                                                                                    monkeypatch):
    """Where what is on test was fitted on half of the positions she has been told about or less, the round plays no
    test of it: the test gives way, recorded, and the round ends with a fit on all of them."""
    outside = _judge(practice, 0.05)
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        a_round(CHESS, rehearsal, better, {"outside": outside}, seed=seed)
    teachers = list(better.learning.teachers)
    assert teachers
    monkeypatch.setattr(type(better.learning), "choose", lambda self, _hers, _askable: list(self.teachers))
    examined: list[str] = []
    monkeypatch.setattr(board, "_test_some", lambda *_a, **_o: examined.append("by positions"))
    monkeypatch.setattr(board, "_test_by_games", lambda *_a, **_o: examined.append("by games"))
    fitted_on = better.learning.asked
    better.learning.to_be_tested({teacher: {"hidden": 8} for teacher in teachers})
    monkeypatch.setattr(board, "FIT_AT_LEAST", 1)
    # Told less than as much again since: the test goes on.
    did = a_round(CHESS, rehearsal, better, {"outside": outside}, seed=6)
    assert "given way" not in did and examined == ["by positions"] and "fitted" not in did
    better.learning.told(fitted_on + 1)
    # As much again, but the test not yet at its first look: it goes on.
    did = a_round(CHESS, rehearsal, better, {"outside": outside}, seed=7)
    assert "given way" not in did and examined == ["by positions"] * 2 and "fitted" not in did
    from core.cognition.learning_from_a_better_one import CHOICES_LOOKED_AT

    for choices in better.learning.testing.values():
        choices.differences = [0.0] * CHOICES_LOOKED_AT[0]
    better.learning.told(better.learning.asked)
    examined.clear()
    did = a_round(CHESS, rehearsal, better, {"outside": outside}, seed=8)
    assert did["given way"] == teachers and examined == [] and "tested" not in did
    assert better.learning.tried[-1]["said"] == "given way" and better.learning.tried[-1]["situations"] == fitted_on
    assert better.learning.tried[-1]["judged"] == CHOICES_LOOKED_AT[0]
    assert "fitted" in did and better.learning.fitted_at == better.learning.asked


def test_where_no_judge_outside_her_is_better_a_test_under_way_waits(practice, monkeypatch):
    """A test under way when no judge outside her is better than her first look waits: nothing judges it, and what is
    on test stays on test until an examiner is there again."""
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(4):
        a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 6.0)}, seed=seed)
    better.learning.to_be_tested({HER_LONGER_LOOK: {"hidden": 8}})
    examined: list[str] = []
    monkeypatch.setattr(board, "_test_some", lambda _b, _f, _w, _p, examiner, _ask, **_o: examined.append(examiner))
    did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 6.0)}, seed=4)
    assert did["teachers"] == [HER_LONGER_LOOK] and did["examiner"] is None and "tested" not in did
    assert examined == [] and set(better.learning.testing) == {HER_LONGER_LOOK}
    assert better.learning.testing[HER_LONGER_LOOK].differences == []


def _a_record_of(judge: str) -> ABetterOne:
    better = ABetterOne()
    record = better.learning.record
    rng = random.Random(7)
    for u in range(300):
        standing = rng.gauss(0.0, 1.0)
        record.heard(u, {judge: 100.0 * standing})
        record.came_to(u, 1.0 if rng.random() < 1.0 / (1.0 + 2.718 ** (-standing)) else 0.0)
    return better


def test_a_test_judged_by_another_examiner_begins_again(monkeypatch):
    from types import SimpleNamespace

    from core.cognition.learning_from_a_better_one import ChoicesJudged

    better = _a_record_of("outside")
    better.learning.teachers, better.learning.units = [HER_LONGER_LOOK], {HER_LONGER_LOOK: 1.0}
    better.learning.candidates = {HER_LONGER_LOOK: {"hidden": 8}}
    better.learning.testing = {HER_LONGER_LOOK: ChoicesJudged(differences=[0.5] * 40, by=HER_LONGER_LOOK)}
    monkeypatch.setattr(board, "search", lambda _f, position, **_o: SimpleNamespace(move=None))
    board._test_some(better, CHESS, first_weights(CHESS), [board._place(CHESS.the_start())], "outside",
                     lambda _place: 0.0, threads=1, seconds=60.0)
    testing = better.learning.testing[HER_LONGER_LOOK]
    assert testing.differences == [] and testing.by == "outside"


def test_a_test_is_finished_by_the_examiner_it_began_with_while_that_one_is_still_better_than_her():
    from core.cognition.learning_from_a_better_one import ChoicesJudged

    better = ABetterOne()
    record, rng = better.learning.record, random.Random(5)
    for u in range(400):
        standing = rng.gauss(0.0, 1.0)
        record.heard(u, {"clear": 100.0 * standing, "less clear": 100.0 * (standing + rng.gauss(0.0, 0.4)),
                         "blind": 100.0 * rng.gauss(0.0, 1.0), HER_FIRST_LOOK: 100.0 * (standing + rng.gauss(0.0, 2.0))})
        record.came_to(u, 1.0 if rng.random() < 1.0 / (1.0 + math.exp(-2.0 * standing)) else 0.0)
    judges = ("blind", "clear", "less clear")
    assert board._the_examiner(record, judges) == "clear"
    for by in ("less clear", "less clear, in games"):
        assert board._the_examiner(record, judges, {"a teacher": ChoicesJudged([0.5], by=by)}) == "less clear"
    # One that cannot be asked now, or that her record does not show better than her first look, finishes nothing.
    assert board._the_examiner(record, ("clear",), {"a teacher": ChoicesJudged([0.5], by="less clear")}) == "clear"
    assert board._the_examiner(record, judges, {"a teacher": ChoicesJudged([0.5], by="blind, in games")}) == "clear"
    assert board._the_examiner(record, judges, {"a teacher": ChoicesJudged()}) == "clear"


def test_what_the_test_keeps_is_the_judgement_she_plays_by(practice, monkeypatch):
    better, rehearsal = ABetterOne(), _Rehearsal()
    a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=1)
    a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=2)
    learned = {"hidden": 8, "a judgement": "learned from the outside judge"}
    better.learning.teachers = ["outside"]
    better.learning.to_be_tested({"outside": learned})
    monkeypatch.setattr(type(better.learning), "choose", lambda self, _hers, _askable: list(self.teachers))

    def kept(better_one, *_args, **_kwargs):
        better_one.learning.chosen = ("outside", better_one.learning.candidates["outside"])
        better_one.learning.candidates, better_one.learning.testing = {}, None
        better_one.learning.tried.append({"said": "kept"})
        return "kept"

    monkeypatch.setattr(board, "_test_some", kept)
    weights_before = rehearsal.weights
    did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=3)
    assert did["kept"] == "outside" and rehearsal.weights.learned == learned
    assert rehearsal.weights.worth == weights_before.worth and better.learning.chosen is None


def test_her_learning_from_a_better_one_is_kept_and_read_back_whole(practice):
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(3):
        a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=seed)
    again = ABetterOne.from_bytes(better.as_bytes())
    assert (again.games, again.rounds, again.learning.teachers) == (better.games, better.rounds,
                                                                    better.learning.teachers)
    assert len(again.taught.parts) == len(better.taught.parts) and again.taught.slow == pytest.approx(better.taught.slow)
    assert set(again.said) == {"outside"} and again.said["outside"] == pytest.approx(better.said["outside"])
    assert again.learning.record.ended == better.learning.record.ended
    assert ABetterOne.from_bytes(None).games == 0


def test_her_choices_are_judged_as_the_chance_each_leaves_the_side_that_chose(monkeypatch):
    """Whichever side chose, the choice that leaves the examiner saying the chooser stands better is counted better, by
    the chance the examiner's judgements have turned out worth: no more than one, however large its number."""
    from types import SimpleNamespace

    from core.agency.pieces_by_their_kind import after, moves

    better = _a_record_of("outside")
    learned = {"hidden": 8}
    better.learning.teachers, better.learning.units = ["outside"], {"outside": 1.0}
    better.learning.to_be_tested({"outside": learned})
    start = CHESS.the_start()
    second = after(CHESS, start, moves(CHESS, start)[0])
    # The judgement learned picks the second move it is offered, the one she has the first.
    monkeypatch.setattr(board, "search", lambda _f, position, *, weights, **_o: SimpleNamespace(
        move=moves(CHESS, position)[1 if weights.learned == learned else 0]))
    goes_well = {repr(board._place(after(CHESS, p, moves(CHESS, p)[1]))) for p in (start, second)}

    def ask(place):
        # For the side to move after the choice: badly off after the learned one's move, so its chooser stands well.
        return -999_999.0 if repr(place) in goes_well else 200.0

    assert board._test_some(better, CHESS, first_weights(CHESS), [board._place(start), board._place(second)],
                            "outside", ask, threads=1, seconds=60.0) is None
    differences = better.learning.testing["outside"].differences
    assert len(differences) == 2 and all(0.5 < d <= 1.0 for d in differences)
    assert differences[0] == pytest.approx(differences[1], abs=0.1)


def _positions_reached(count: int, seed: int) -> list:
    """Positions a few random moves into a game, each its own."""
    from core.agency.pieces_by_their_kind import after, moves

    rng, reached = random.Random(seed), []
    while len(reached) < count:
        position = CHESS.the_start()
        for _ in range(rng.randint(2, 12)):
            legal = moves(CHESS, position)
            if not legal:
                break
            position = after(CHESS, position, rng.choice(legal))
        if moves(CHESS, position):
            reached.append(board._place(position))
    return reached


def test_a_judgement_the_same_as_hers_is_never_found_better_nor_worse(monkeypatch):
    """MEASURED 3 December 2026: searched by time one after another, each from where the last left her kept table, a
    judgement the same as hers chose otherwise in about one situation in eight and was found better than hers, +0.00117
    +- 0.00050 of a chance over 2,001 situations. Each from a table of its own, as many positions each, it chooses as she
    does."""
    import zlib

    pytest.importorskip("aura_board_search")
    monkeypatch.setattr(board, "A_MOVE_S", 0.01)
    weights = first_weights(CHESS)
    better = _a_record_of("outside")
    better.learning.teachers, better.learning.units = ["outside"], {"outside": 1.0}
    better.learning.to_be_tested({"outside": weights.learned})

    def ask(place):
        return float(zlib.crc32(repr(place).encode()) % 400) - 200.0

    assert board._test_some(better, CHESS, weights, _positions_reached(200, 5), "outside", ask, threads=1,
                            seconds=600.0) is None
    choices = better.learning.testing["outside"]
    assert len(choices.differences) == choices.alike == 200


def test_each_judgement_on_test_looks_at_what_half_a_second_affords_her_at_its_own_pace(monkeypatch):
    """Her own look is timed once, for how many positions half a second affords her now; then every choice is searched
    by a count of positions, hers at that count and a judgement learned at its own pace, so that a slower one pays for
    its time as it would in a game."""
    from types import SimpleNamespace

    from core.agency.pieces_by_their_kind import moves

    better = _a_record_of("outside")
    better.learning.teachers, better.learning.units = ["outside"], {"outside": 1.0}
    learned = {"hidden": 8}
    better.learning.to_be_tested({"outside": learned})
    asked: list[tuple[bool, int]] = []

    def stand_in(_f, position, *, weights, nodes=0, **_o):
        asked.append((weights.learned == learned, nodes))
        return SimpleNamespace(move=moves(CHESS, position)[0], nodes=40_000)

    monkeypatch.setattr(board, "search", stand_in)
    monkeypatch.setattr(board, "_engine", lambda: object())
    monkeypatch.setattr(board, "_pace", lambda _e, _d, _b, candidate, current, _n: 0.5)
    board._test_some(better, CHESS, first_weights(CHESS), _positions_reached(3, 6), "outside", lambda _p: 0.0,
                     threads=1, seconds=60.0)
    assert asked[0] == (False, 0)
    assert sorted(set(asked[1:])) == [(False, 40_000), (True, 20_000)]


def _another_player(stops_after: int, settings: list[float]):
    """A player that plays the first move offered and gives none after ``stops_after`` of its own moves in a game, so
    that a game against it is short; each setting it was asked at is kept in ``settings``."""
    import contextlib

    @contextlib.contextmanager
    def a_game():
        made = [0]

        def choose(_place, _offered, setting):
            settings.append(setting)
            made[0] += 1
            return 0 if made[0] <= stops_after else None

        yield choose

    return a_game


def _reading_what_she_met(practice: _Practice, monkeypatch) -> list:
    """Her compiled practice's reading of positions met in the world stood in for: each position as the side to move
    sees it, a first look of 7, quiet, its turn. Her own moves stood in for too: the first her rules allow, and each
    side she played them for is kept."""
    from types import SimpleNamespace

    from core.agency.pieces_by_their_kind import moves

    monkeypatch.setattr(board, "placed", lambda position, *_a, **_o: position)

    def seen_as_practice_sees(_description, positions, _weights):
        return ORDER, [(_cells(p.cells, p.turn), 7, True, p.turn) for p in positions]

    practice.seen_as_practice_sees = seen_as_practice_sees
    hers: list[int] = []

    def search(family, position, **_options):
        hers.append(position.turn)
        return SimpleNamespace(move=moves(family, position)[0])

    monkeypatch.setattr(board, "search", search)
    return hers


def _answering_anything(practice: _Practice):
    """A judge that answers of the positions her practice sampled as the others do, and of any other as a pawn up."""
    known = _judge(practice, 0.05)
    return lambda place: known(place) if repr(place) in practice.standing else 100.0


def test_her_games_against_another_player_give_every_position_she_met_read_as_her_practice_reads_one(practice,
                                                                                                    monkeypatch):
    hers = _reading_what_she_met(practice, monkeypatch)
    settings: list[float] = []
    met = board._met_against(practice, CHESS, first_weights(CHESS), _another_player(3, settings), 2.5, [10, 11],
                             threads=2, seconds=1.0)
    assert settings and set(settings) == {2.5}
    assert set(met) >= {"kind_order", "sample_cells", "sample_static", "sample_quiet", "sample_places", "sample_games"}
    assert len(met["sample_cells"]) == len(met["sample_static"]) == len(met["sample_places"]) == len(met["sample_games"])
    assert set(met["sample_games"]) == {0, 1} and set(met["sample_static"]) == {7}
    # She played the first side from an opening of an even seed and the second from an odd one.
    assert set(hers) == {0, 1}
    # Every position a move was asked for is met: each of hers, and each of the player's up to the one it gave none.
    turns = [board._position(p).turn for p in met["sample_places"]]
    theirs = {0: 1, 1: 0}
    assert sum(1 for t, g in zip(turns, met["sample_games"], strict=True) if t == theirs[g]) == 2 * 4
    assert sum(1 for t, g in zip(turns, met["sample_games"], strict=True) if t != theirs[g]) == len(hers)


def test_where_the_examiner_can_be_played_every_second_lesson_is_her_games_against_it(practice, monkeypatch):
    """Her practice games lead only where her own way of playing leads both sides of the board. Where the examiner can
    be played, every second batch of a lesson is her games against it, at the setting of its strength where her
    results against it vary, and the positions she met there are kept with what the teacher said of them."""
    now = _clocked(practice, monkeypatch, a_game_s=0.1, a_game_looked_at_longer_s=1.0)
    hers = _reading_what_she_met(practice, monkeypatch)
    judges = {"quick": _taking(_answering_anything(practice), now, 0.001)}
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        a_round(CHESS, rehearsal, better, judges, seed=seed)
    assert not hers
    better.against = [(4.0, 1.0), (8.0, 0.0)]
    settings: list[float] = []
    rows_before = len(better.taught.parts)
    played_before = practice.sampled
    did = a_round(CHESS, rehearsal, better, judges, seed=6, players={"quick": _another_player(3, settings)})
    from core.agency.where_her_results_vary import LOWEST, Ladder

    ladder = Ladder()
    for setting, points in better.against:
        ladder.came(setting, points)
    assert settings and set(settings) == {ladder.next_setting(LOWEST)}
    assert hers, "no game of hers against the examiner was played"
    kept = range(rows_before, len(better.taught.parts))
    from_practice = practice.sampled - played_before
    from_games_against_it = len(kept) - from_practice
    assert from_games_against_it > 0 and did["lessons"]["quick"] + 12 * board.GAMES_A_ROUND == len(kept)
    # A position met against the examiner is kept with her first look at it and what the teacher said, for the side to
    # move, and nothing of her longer look, which did not look at it.
    against = [i for i in kept if better.taught.glance[i] == 7]
    assert len(against) == from_games_against_it
    assert all(better.said["quick"][i] == 100.0 and math.isnan(better.taught.slow[i]) for i in against)


def _believing_her_first_moves(monkeypatch) -> list[list]:
    """Her searches stood in for: each chooses the first move her rules allow and believes the game goes on by the last
    reply allowed after it, a line of two moves; the positions along each line are kept in the order believed."""
    from types import SimpleNamespace

    from core.agency.pieces_by_their_kind import after, moves

    lines: list[list] = []

    def search(family, position, **_options):
        first = moves(family, position)[0]
        then = after(family, position, first)
        reply = moves(family, then)[-1]
        lines.append([then, after(family, then, reply)])
        return SimpleNamespace(move=first, line=[first, reply])

    monkeypatch.setattr(board, "search", search)
    return lines


def test_her_games_against_another_player_also_give_where_each_of_her_searches_believed_its_game_goes(practice,
                                                                                                       monkeypatch):
    """Her judgement decides her move at the end of the line her search believes, not at the position she moves from:
    each position along that line is met in the game too, once, with the game's number."""
    _reading_what_she_met(practice, monkeypatch)
    lines = _believing_her_first_moves(monkeypatch)
    met = board._met_against(practice, CHESS, first_weights(CHESS), _another_player(3, []), 2.5, [10, 11],
                             threads=1, seconds=1.0)
    places = [board._position(p) for p in met["sample_places"]]
    by_game: dict[int, list] = {}
    for position, game in zip(places, met["sample_games"], strict=True):
        by_game.setdefault(game, []).append(position.key())
    assert all(len(keys) == len(set(keys)) for keys in by_game.values())
    believed = {p.key() for line in lines for p in line}
    assert lines and believed <= {p.key() for p in places}
    # The last reply allowed is not the one the other player gave: those positions were believed, not reached.
    assert len(places) > len(lines) * 2


def test_her_test_games_add_where_each_of_her_searches_believed_its_game_goes_after_each_position_she_met(practice,
                                                                                                          monkeypatch):
    from core.agency.games_against_another_player import an_opening
    from core.cognition.learning_from_a_better_one import ChoicesJudged

    lines = _believing_her_first_moves(monkeypatch)
    better = ABetterOne()
    better.learning.candidates = {"outside": None}
    better.learning.testing = {"outside": ChoicesJudged()}
    monkeypatch.setattr(board, "_afforded_and_paces", lambda *_a: (1000, {"outside": 1.0}))
    away = [False]

    def paired_games(family, openings, ways, _player, _setting, *, threads, met):
        for opening in openings:
            position = an_opening(family, opening)[0]
            for name, way in ways.items():
                way(position, [])
                met[(opening, name)] = [position]
        away[0] = True
        return [(opening, dict.fromkeys(ways, 0.5)) for opening in openings]

    monkeypatch.setattr(board, "paired_games", paired_games)
    met: list = []
    board._test_by_games(better, CHESS, first_weights(CHESS), "outside", object(), threads=2, seconds=60.0, seed=3,
                         called_away=lambda: away[0], met=met)
    assert len(lines) == 2
    starts = [an_opening(CHESS, 3 * board.PARTS_AT_MOST + n)[0] for n in range(2)]
    assert [position.key() for _game, position in met] == [
        starts[0].key(), *(p.key() for p in lines[0]), starts[1].key(), *(p.key() for p in lines[1])]
    assert [game for game, _position in met] == [0, 0, 0, 1, 1, 1]


def test_the_test_s_positions_are_asked_about_a_few_at_a_time_for_no_longer_than_the_test_took(practice, monkeypatch):
    from types import SimpleNamespace

    from core.agency.games_against_another_player import an_opening

    _reading_what_she_met(practice, monkeypatch)
    now = [0.0]
    monkeypatch.setattr(board, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(board, "_ASKED_BETWEEN_LOOKS", 2)
    judges = {"quick": _taking(_answering_anything(practice), now, 1.0)}
    met = [(0, an_opening(CHESS, seed)[0]) for seed in range(20, 27)]
    better = ABetterOne()
    kept, told = board._taught_by_the_test(practice, CHESS, first_weights(CHESS), better, judges, ["quick"], met,
                                           first_game=0, threads=1, for_at_most=3.0)
    # Two at a time: after the second two, four seconds have gone by and none more are asked.
    assert kept == 4 and told == {"quick": 4}
    kept, told = board._taught_by_the_test(practice, CHESS, first_weights(CHESS), better, judges, ["quick"], met,
                                           first_game=0, threads=1, for_at_most=0.0)
    assert kept == 2, "the first few are asked whatever the time"
    kept, told = board._taught_by_the_test(practice, CHESS, first_weights(CHESS), better, judges, ["quick"], met,
                                           first_game=0, threads=1, called_away=lambda: True)
    assert kept == 0 and told == {"quick": 0}


def test_a_round_says_how_long_each_part_of_it_took(practice, monkeypatch):
    rehearsal, better = _Rehearsal(), ABetterOne()
    monkeypatch.setattr(board, "FIT_AT_LEAST", 100)
    monkeypatch.setattr(board, "_fitted", lambda *_a, **_how: {})
    said: list[list[str]] = []
    for seed in range(6):
        did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=seed)
        said.append(list(did["seconds"]))
        assert all(seconds >= 0.0 for seconds in did["seconds"].values())
    assert said[0] == ["her games and what each judge says", "lessons"]
    # The round that came to a fit says so too.
    assert ["her games and what each judge says", "lessons", "the fit"] in said


def test_her_test_goes_on_when_it_has_met_as_many_positions_as_are_taught(practice, monkeypatch):
    """What a round's test hands on is held whole in her process, so it stops gathering where there is enough, and the
    walk along each line with it; the games go on."""
    from core.agency.games_against_another_player import an_opening
    from core.cognition.learning_from_a_better_one import ChoicesJudged

    _believing_her_first_moves(monkeypatch)
    walk, walked = board._where_she_believed_it_goes, []
    monkeypatch.setattr(board, "_where_she_believed_it_goes", lambda *a: walked.append(1) or walk(*a))
    better = ABetterOne()
    better.learning.candidates = {"outside": None}
    better.learning.testing = {"outside": ChoicesJudged()}
    better.against, better.looked = [(1.0, 1.0), (1.0, 0.0)], board.LOOKS_OF_A_GAME
    monkeypatch.setattr(board, "_afforded_and_paces", lambda *_a: (1000, {"outside": 1.0}))
    monkeypatch.setattr(board, "HANDED_ON_AT_MOST", 3)
    batches: list[bool] = []

    def paired_games(family, openings, ways, _player, _setting, *, threads, met=None):
        batches.append(met is not None)
        for opening in openings:
            position = an_opening(family, opening)[0]
            ways[board._KEPT](position, [])
            if met is not None:
                met[(opening, board._KEPT)] = [position]
        return [(opening, dict.fromkeys(ways, 0.5)) for opening in openings]

    monkeypatch.setattr(board, "paired_games", paired_games)
    met: list = []
    board._test_by_games(better, CHESS, first_weights(CHESS), "outside", object(), threads=2, seconds=60.0, seed=3,
                         called_away=lambda: len(batches) >= 4, met=met)
    gathered = sum(batches)
    assert len(batches) == 4 and batches == [True] * gathered + [False] * (4 - gathered) and gathered < 4
    assert len(walked) == 2 * gathered and len(met) >= 3


@pytest.mark.parametrize("legacy", [False, True])
def test_artificial_practice_limit_does_not_teach_a_draw(practice, monkeypatch, legacy):
    play = practice.self_play

    def with_incomplete_second_game(*args, **kwargs):
        round_ = play(*args, **kwargs)
        round_["plies"][1] = board.GAME_PLIES_AT_MOST - 1
        if legacy:
            round_.pop("finished")
        else:
            round_["finished"][1] = False
        round_["samples"] = [(features, 0.5 if game == 1 else result) for (features, result), game in
                             zip(round_["samples"], round_["sample_games"], strict=True)]
        return round_

    monkeypatch.setattr(practice, "self_play", with_incomplete_second_game)
    better = ABetterOne()
    result = a_round(CHESS, _Rehearsal(), better, {}, games=3)
    assert result["games_with_checked_endings"] == 2
    assert better.learning.record.ended.keys() == {0, 2}
    assert better.learning.record.judged.keys() == {0, 2}
    assert better.games == 3
