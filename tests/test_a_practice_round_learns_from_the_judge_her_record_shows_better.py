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
    #: What her longer look said of each position sampled, for the side to move.
    longer_said: list = field(default_factory=list)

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


def test_a_judge_no_better_than_her_teaches_her_nothing_and_her_longer_look_teaches(practice):
    """Her longer look is the better one here, and teaches as an outside judge would: what it said of each quiet
    position, for the side to move. Her rehearsal learns from it too, but from fewer positions and narrower layers."""
    outside_said: set[float] = set()
    noisy = _judge(practice, 6.0)

    def outside(place):
        said = noisy(place)
        outside_said.add(said)
        return said

    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        did = a_round(CHESS, rehearsal, better, {"outside": outside}, seed=seed)
    assert did["teacher"] == HER_LONGER_LOOK and did["told"] > 0
    assert len(better.taught.parts) == better.learning.asked > 0
    kept = set(better.taught.slow)
    assert kept <= set(practice.longer_said) and not kept & outside_said


def test_what_one_teacher_told_goes_when_another_teaches(practice, monkeypatch):
    """Each teacher's numbers are in its own units, and one scale is put on all that is kept: under a new teacher the
    last one's positions go, with their count and what was fitted on them."""
    from core.cognition.learning_from_a_better_one import LearningFromABetterOne

    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=seed)
    assert better.taught_by == "outside" and better.taught.parts
    better.learning.to_be_tested({"hidden": 8})

    def her_longer_look_teaches(self, _hers, _askable):
        # The teacher changed as a record kept before the store knew its teacher would have it: the count not begun
        # again.
        self.teacher, self.units = HER_LONGER_LOOK, 1.0
        return HER_LONGER_LOOK

    monkeypatch.setattr(LearningFromABetterOne, "choose", her_longer_look_teaches)
    practice.longer_said.clear()
    did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 0.05)}, seed=6)
    assert better.taught_by == HER_LONGER_LOOK and "tested" not in did and better.learning.candidate is None
    assert len(better.taught.parts) == better.learning.asked == did["told"] > 0
    assert set(better.taught.slow) <= set(practice.longer_said)


def test_the_examiner_is_the_judge_outside_her_her_record_shows_best_of_those_better_than_her():
    """Her longer look foretells her games best, and teaches; a judge outside her that is better than her first look
    still examines what she learned, and the worse one outside her does not."""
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
    assert _the_examiner(record, {"poor"}) == HER_LONGER_LOOK
    assert _the_examiner(record, set()) == HER_LONGER_LOOK


def test_what_her_longer_look_taught_is_examined_by_the_better_judge_outside_her(practice, monkeypatch):
    from core.cognition.learning_from_a_better_one import LearningFromABetterOne

    outside = _judge(practice, 0.05)
    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(6):
        a_round(CHESS, rehearsal, better, {"outside": outside}, seed=seed)

    def her_longer_look_teaches(self, _hers, _askable):
        # As where her longer look foretells her games best of all.
        self.teacher, self.units = HER_LONGER_LOOK, 1.0
        return HER_LONGER_LOOK

    monkeypatch.setattr(LearningFromABetterOne, "choose", her_longer_look_teaches)
    # Fitted on what her longer look told.
    better.taught, better.taught_by = type(better.taught)(), HER_LONGER_LOOK
    better.learning.to_be_tested({"hidden": 8})
    examined: list[tuple] = []
    monkeypatch.setattr(board, "_test_some", lambda _b, _f, _w, _p, examiner, ask, **_o: examined.append((examiner, ask)))
    did = a_round(CHESS, rehearsal, better, {"outside": outside}, seed=6)
    assert did["teacher"] == HER_LONGER_LOOK and did["examiner"] == "outside"
    assert examined == [("outside", outside)]


def test_where_no_judge_outside_her_is_better_her_longer_look_examines(practice, monkeypatch):
    from types import SimpleNamespace

    better, rehearsal = ABetterOne(), _Rehearsal()
    for seed in range(4):
        a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 6.0)}, seed=seed)
    better.learning.to_be_tested({"hidden": 8})
    asked: list[dict] = []
    examined: list[str] = []

    def stand_in(_f, position, **options):
        asked.append(options)
        return SimpleNamespace(move="a move", score=250)

    def test_some(_better, _family, _weights, _places, examiner, ask, **_options):
        examined.append(examiner)
        # The stand-in's places count its samples where a position counts moves toward a draw: asked of a game begun.
        assert ask(board._place(CHESS.the_start())) == 250.0
        return None

    monkeypatch.setattr(board, "search", stand_in)
    monkeypatch.setattr(board, "_test_some", test_some)
    did = a_round(CHESS, rehearsal, better, {"outside": _judge(practice, 6.0)}, seed=4)
    assert did["teacher"] == did["examiner"] == HER_LONGER_LOOK and examined == [HER_LONGER_LOOK]
    # Her longer look as her practice takes it: her search, at its nodes, with the judgement she has.
    from core.agency.what_a_kind_is_worth import LONGER_LOOK_NODES

    assert asked[0]["nodes"] == LONGER_LOOK_NODES and asked[0]["weights"] is rehearsal.weights


def test_a_test_judged_by_another_examiner_begins_again(monkeypatch):
    from types import SimpleNamespace

    from core.cognition.learning_from_a_better_one import ChoicesJudged

    better = ABetterOne()
    record = better.learning.record
    rng = random.Random(7)
    for u in range(300):
        standing = rng.gauss(0.0, 1.0)
        record.heard(u, {"outside": 100.0 * standing})
        record.came_to(u, 1.0 if rng.random() < 1.0 / (1.0 + 2.718 ** (-standing)) else 0.0)
    better.learning.teacher, better.learning.units = HER_LONGER_LOOK, 1.0
    better.learning.candidate = {"hidden": 8}
    better.learning.testing = ChoicesJudged(differences=[0.5] * 40, by=HER_LONGER_LOOK)
    monkeypatch.setattr(board, "search", lambda _f, position, **_o: SimpleNamespace(move=None))
    board._test_some(better, CHESS, first_weights(CHESS), [board._place(CHESS.the_start())], "outside",
                     lambda _place: 0.0, threads=1, seconds=60.0)
    assert better.learning.testing.differences == [] and better.learning.testing.by == "outside"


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
    assert again.taught_by == better.taught_by == "outside"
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

    assert board._test_some(better, CHESS, first_weights(CHESS), [board._place(start), board._place(second)],
                            "outside", ask, threads=1, seconds=60.0) is None
    differences = better.learning.testing.differences
    assert len(differences) == 2 and all(0.5 < d <= 1.0 for d in differences)
    assert differences[0] == pytest.approx(differences[1], abs=0.1)
