"""A practice round of learning from a better one: her practice games judged by her own looks and by each judge she can
ask, her record of which foretold them best, and what a better one outside her said kept to teach her. Her compiled
practice is stood in for here, so that the round is tested wherever the compiled search is not built."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import pytest

import core.agency.learning_from_a_better_one_at_a_board as board
from core.agency.learning_from_a_better_one_at_a_board import HER_FIRST_LOOK, ABetterOne, a_round
from core.agency.searching_by_kind import first_weights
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

    def self_play(self, _description, _begin, _a, _b, games, _nodes, **_options):
        played = {key: [] for key in ("samples", "sample_games", "sample_scores", "sample_cells", "sample_static",
                                      "sample_quiet", "sample_turns", "sample_places")}
        played["kind_order"] = ORDER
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
                played["sample_scores"].append(first_side + self.rng.gauss(0.0, 80.0))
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
    stood_in = _Practice()
    monkeypatch.setattr(board, "_engine", lambda: stood_in)
    monkeypatch.setattr(board, "FIT_AT_LEAST", 10 ** 9)
    return stood_in


def _judge(practice: _Practice, noise: float):
    rng = random.Random(11)

    def ask(place):
        lean = practice.standing[repr(place)]
        value = 40.0 * (lean + rng.gauss(0.0, noise))
        return value if place[1] == 0 else -value

    return ask


def test_a_judge_her_record_shows_better_teaches_her(practice):
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=seed)
    record = better.learning.record
    assert len(record.ended) == 6 * board.GAMES_A_ROUND
    assert {HER_FIRST_LOOK, HER_LONGER_LOOK, "outside"} <= set(record.judges())
    assert did["teacher"] == "outside" and better.learning.units > 1.0
    assert did["told"] > 0 and len(better.taught.parts) == better.learning.asked
    # What it said is kept in its own units, for the side to move.
    assert len(better.taught.slow) == len(better.taught.parts)


def test_a_judge_no_better_than_her_teaches_her_nothing(practice):
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 6.0)}, seed=seed)
    assert did["teacher"] in (None, HER_LONGER_LOOK)
    assert not better.taught.parts and better.learning.asked == 0


def test_what_the_test_keeps_is_the_judgement_she_plays_by(practice, monkeypatch):
    better, rehearsal = ABetterOne(), _Rehearsal()
    a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=1)
    a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=2)
    learned = {"hidden": 8, "a judgement": "learned from the outside judge"}
    better.learning.to_be_tested(learned)

    def kept(better_one, *_args, **_kwargs):
        better_one.learning.testing.judged(1.0, 0.0)
        better_one.learning.testing = None
        better_one.learning.tried.append({"said": "kept"})
        return "kept"

    monkeypatch.setattr(board, "_test_some", kept)
    weights_before = rehearsal.weights
    did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=3)
    assert did["kept"] is True and rehearsal.weights.learned == learned
    assert rehearsal.weights.worth == weights_before.worth and better.learning.candidate is None


def test_her_learning_from_a_better_one_is_kept_and_read_back_whole(practice):
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(3):
        a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=seed)
    again = ABetterOne.from_bytes(better.as_bytes())
    assert (again.games, again.rounds, again.learning.teacher) == (better.games, better.rounds, better.learning.teacher)
    assert len(again.taught.parts) == len(better.taught.parts) and again.taught.slow == pytest.approx(better.taught.slow)
    assert again.learning.record.ended == better.learning.record.ended
    assert ABetterOne.from_bytes(None).games == 0


def test_her_choices_are_judged_as_the_chance_each_leaves_the_side_that_chose(monkeypatch):
    """Whichever side chose, the choice that leaves the teacher saying the chooser stands better is counted better, by
    the chance the teacher's judgements have turned out worth: no more than one, however large the teacher's number."""
    from types import SimpleNamespace

    from core.agency.pieces_by_their_kind import after, moves
    from core.cognition.learning_from_a_better_one import ChoicesJudged

    better = ABetterOne()
    record = better.learning.record
    rng = random.Random(7)
    for u in range(300):
        standing = rng.gauss(0.0, 1.0)
        record.heard(u, {"outside": 100.0 * standing})
        record.came_to(u, 1.0 if rng.random() < 1.0 / (1.0 + 2.718 ** (-standing)) else 0.0)
    learned = {"hidden": 8}
    better.learning.teacher, better.learning.units = "outside", 1.0
    better.learning.candidate, better.learning.testing = learned, ChoicesJudged()
    start = CHESS.the_start()
    second = after(CHESS, start, moves(CHESS, start)[0])
    # The judgement learned picks the second move it is offered, the one she has the first.
    monkeypatch.setattr(board, "search", lambda _f, position, *, weights, **_o: SimpleNamespace(
        move=moves(CHESS, position)[1 if weights.learned == learned else 0]))
    goes_well = {repr(board._place(after(CHESS, p, moves(CHESS, p)[1]))) for p in (start, second)}

    def ask(place):
        # For the side to move after the choice: badly off after the learned one's move, so its chooser stands well.
        return -999_999.0 if repr(place) in goes_well else 200.0

    assert board._test_some(better, CHESS, first_weights(CHESS), [board._place(start), board._place(second)], ask,
                            threads=1, seconds=60.0) is None
    differences = better.learning.testing.differences
    assert len(differences) == 2 and all(0.5 < d <= 1.0 for d in differences)
    assert differences[0] == pytest.approx(differences[1], abs=0.1)
