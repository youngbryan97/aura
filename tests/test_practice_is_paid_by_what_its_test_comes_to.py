"""Practice is paid for what came of it. A round that gathers for a later test is paid what the test comes to, so that
a kind of round that is always busy and never changes how she plays does not take the time of one that does."""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from core.agency import practising_between_games as practice
from core.agency.what_a_kind_is_worth import TOGETHER
from core.cognition.where_practice_pays import WherePracticePays
from core.runtime import what_she_learned

pytestmark = pytest.mark.unit

BOARD = "a board of pieces"


@pytest.fixture
def rounds(monkeypatch, tmp_path):
    """Each kind of round stood in for, on a clock of its own: what each was asked to do, in order."""
    ran: list[str] = []
    monkeypatch.setattr(what_she_learned, "_KEPT_IN", tmp_path)
    monkeypatch.setattr(practice, "_PAYS", {})
    now = [0.0]
    monkeypatch.setattr(practice, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def stood_in(what: str, seconds: float, came_to):
        def a_round(*_args):
            ran.append(what)
            now[0] += seconds
            return came_to()
        return a_round

    monkeypatch.setattr(practice, "_one_rehearsal",
                        stood_in("rehearses", 130.0, lambda: {"tried": "worth", "kept": False}))
    monkeypatch.setattr(practice, "_prepare_some", stood_in("prepares", 150.0, lambda: (12, 0.02)))
    monkeypatch.setattr(practice, "_look_again_some", stood_in("looks again", 180.0, lambda: 1500))
    for nothing_to_do, said in (("_look_back_some", (0, 0)), ("_investigate_some", 0), ("_work_out_an_ending", 0)):
        monkeypatch.setattr(practice, nothing_to_do, lambda *_args, said=said: said)
    return ran, stood_in


def test_what_is_always_busy_and_never_kept_does_not_take_the_time_of_what_is(rounds, monkeypatch) -> None:
    """As her rounds went between 9 and 12 December 2026: situations few games reach worked out, positions looked at
    again for a judgement never kept, and a judge better than her whose teaching is tested over twelve rounds."""
    ran, stood_in = rounds
    told = [0]

    def lesson():
        told[0] += 1
        return {"told": 60_000, **({"kept": "a judge"} if told[0] % 12 == 0 else {})}

    monkeypatch.setattr(practice, "_learn_from_a_better_one", stood_in("learns", 360.0, lesson))
    monkeypatch.setattr(practice, "_one_rehearsal", stood_in("rehearses", 130.0,
                                                             lambda: {"tried": TOGETHER, "kept": False}))
    for _ in range(200):
        practice._one_round(BOARD, (0, 0))
    latest = ran[-100:]
    took = {"learns": 360.0, "rehearses": 130.0, "prepares": 150.0, "looks again": 180.0}
    spent = {kind: latest.count(kind) * each for kind, each in took.items()}
    assert spent["learns"] > 0.6 * sum(spent.values()), spent
    assert all(ran.count(kind) >= 5 for kind in took), "a kind was left untried"


def test_a_round_that_gathers_is_paid_what_the_test_it_gathered_for_comes_to(rounds, monkeypatch) -> None:
    _ran, stood_in = rounds
    came: list[dict] = [{"told": 5}, {"told": 5}, {"told": 5, "kept": None}, {"told": 5, "kept": "a judge"}]
    monkeypatch.setattr(practice, "_learn_from_a_better_one", stood_in("learns", 1.0, lambda: came.pop(0)))
    monkeypatch.setattr(practice, "_ROUNDS", ("learns from a better one",))
    kind = "learns from a better one"
    for waiting in (1, 2):
        practice._one_round(BOARD, (0, 0))
        pays = practice._PAYS[BOARD]
        assert pays.waiting[kind] == pytest.approx(waiting, abs=0.1) and not pays.tried.get(kind)
    # Not kept: every round that gathered for it paid nothing.
    practice._one_round(BOARD, (0, 0))
    assert not pays.waiting.get(kind) and pays.tried[kind] == pytest.approx(3, abs=0.1) and pays.paid[kind] == 0.0
    practice._one_round(BOARD, (0, 0))
    assert pays.paid[kind] == pytest.approx(1.0) and pays.tried[kind] == pytest.approx(4, abs=0.1)


@pytest.mark.parametrize(("last", "known", "paid"), [
    ({"tried": TOGETHER, "kept": False, "decided": "not yet"}, False, None),
    ({"tried": TOGETHER, "kept": False, "why": "it foretells no better than the one tried last"}, True, 0),
    ({"tried": TOGETHER, "kept": True, "decided": "better"}, True, 1),
    ({"tried": "worth", "kept": True, "decided": "better"}, False, None),
], ids=["still on test", "no better", "kept", "another test"])
def test_looking_again_is_paid_when_what_it_gathers_for_is_decided(rounds, monkeypatch, last, known, paid) -> None:
    monkeypatch.setattr(practice, "_one_rehearsal", lambda *_args: last)
    for kind in ("looks again", "rehearses"):
        monkeypatch.setattr(practice, "_ROUNDS", (kind,))
        practice._one_round(BOARD, (0, 0))
    pays = practice._PAYS[BOARD]
    assert bool(pays.tried.get("looks again")) is known and bool(pays.waiting.get("looks again")) is not known
    if known:
        assert pays.paid["looks again"] == pytest.approx(paid, abs=0.02)


def test_what_practice_has_paid_outlives_the_run_that_found_it(rounds, monkeypatch) -> None:
    """Begun again at every start of hers, each kind was as good as any other until it had been tried again."""
    ran, stood_in = rounds
    monkeypatch.setattr(practice, "_learn_from_a_better_one", stood_in("learns", 360.0, lambda: {"told": 1}))
    for _ in range(30):
        practice._one_round(BOARD, (0, 0))
    before = practice._PAYS[BOARD].as_memory()
    practice._PAYS.clear()
    assert practice._where_it_pays(BOARD).as_memory() == before
    # What cannot be read back begins each kind untried, and practice goes on.
    practice._PAYS.clear()
    what_she_learned.remember_beside(BOARD, practice._WHERE_IT_PAYS, b"[3, 4")
    ran.clear()
    assert practice._one_round(BOARD, (0, 0)) is not None and ran == ["rehearses"]


def test_a_long_round_not_yet_known_to_pay_is_not_passed_over_for_a_short_one() -> None:
    """Her own record of 12 December 2026, with nothing kept yet: a round of lessons took 620 s and one of looking
    again 130 s, both waiting on a test. Lessons were to be drawn once in 500 rounds."""
    record = {"tried": {"rehearses": 2.85, "prepares": 0.92}, "paid": {"rehearses": 0.0, "prepares": 0.04},
              "waiting": {"looks again": 4.84, "learns": 0.94},
              "seconds": {"rehearses": 375.5, "prepares": 160.4, "looks again": 626.3, "learns": 584.4}}
    kinds, first = ("rehearses", "prepares", "looks again", "learns"), []
    for moment in range(1000):
        # The same record a moment on, for each draw is made from the record itself.
        record["seconds"]["learns"] = 584.4 + moment / 1000
        first.append(WherePracticePays.from_memory(record).ranked(kinds)[0])
    assert 0.25 < first.count("learns") / 1000 < 0.5 and 0.25 < first.count("looks again") / 1000 < 0.5
    assert all(first.count(kind) > 50 for kind in kinds)


def test_a_kind_that_has_paid_is_not_passed_over_for_ones_whose_worth_is_not_known() -> None:
    """Her own record of 16 December 2026: lessons had paid 5.8 in 28 rounds whose worth was known, nothing else had
    paid, and trying how she looks had 40 rounds waiting on a test. Lessons were drawn first once in a hundred."""
    record = {"tried": {"rehearses": 4.53, "looks again": 1.49, "learns": 27.83, "prepares": 2.41,
                        "investigates": 5.79, "looks back": 9.25, "plays unseen": 3.39},
              "paid": {"learns": 5.81, "prepares": 0.01, "investigates": 0.02},
              "waiting": {"looks again": 3.9, "tries how she looks": 39.53, "looks back": 0.95},
              "seconds": {"rehearses": 579.0, "looks again": 690.0, "learns": 7454.0, "prepares": 418.0,
                          "tries how she looks": 5543.0, "investigates": 174.0, "looks back": 420.0,
                          "plays unseen": 2367.0}}
    kinds, first = tuple(record["seconds"]), []
    for moment in range(1000):
        record["seconds"]["learns"] = 7454.0 + moment / 1000
        first.append(WherePracticePays.from_memory(record).ranked(kinds)[0])
    assert first.count("learns") > max(first.count(kind) for kind in kinds if kind != "learns")
    assert sum(first.count(kind) for kind in kinds if kind != "learns") > 250


def test_a_kind_waiting_on_a_test_another_kind_decides_does_not_run_for_ever() -> None:
    """Looking again waits on a rehearsal, so it may not hold the turn until the rehearsal comes."""
    pays, ran = WherePracticePays(), []
    for _ in range(40):
        kind = pays.ranked(("gathers", "decides"))[0]
        ran.append(kind)
        pays.came_to(kind, None if kind == "gathers" else 0.0, 60.0)
        if kind == "decides":
            pays.turned_out("gathers", 0.0)
    assert ran.count("decides") >= 10


def test_the_kind_that_pays_is_found_and_found_again_when_another_begins_to() -> None:
    rng, pays, ran = random.Random(2), WherePracticePays(), []
    for n in range(800):
        kind = pays.ranked(("one", "other", "third"))[0]
        ran.append(kind)
        pays.came_to(kind, float(rng.random() < {"one": 0.5 if n < 400 else 0.02, "other": 0.02 if n < 400 else 0.5,
                                                 "third": 0.02}[kind]), 60.0)
    assert ran[200:400].count("one") > 120 and ran[600:].count("other") > 120
    assert min(ran.count(kind) for kind in ("one", "other", "third")) >= 20


def test_a_share_paid_counts_for_that_share_and_never_for_more_than_one_round() -> None:
    pays = WherePracticePays()
    pays.came_to("prepares", 0.25, 60.0)
    pays.came_to("learns", 7.0, 60.0)
    assert pays.paid["learns"] == 1.0 and pays.paid["prepares"] == pytest.approx(0.25, abs=0.01)
    pays.turned_out("nothing of this kind waits", 1.0)
    assert "nothing of this kind waits" not in pays.tried
    assert WherePracticePays.from_memory("no record").ranked(("b", "a")) == ["b", "a"]


@pytest.mark.parametrize(("lengths", "turns"), [([142, 117, 125, 143], 71), ([], practice.PREPARES_TURNS)],
                         ids=["as long as her games go", "none yet rehearsed to its end"])
def test_one_turn_worked_out_is_paid_as_one_turn_of_a_game(rounds, monkeypatch, lengths, turns) -> None:
    """LIVE 12 December 2026 one answer worked out in an opening every game comes to was paid as much as a new way of
    judging, and preparing took seven rounds in ten."""
    monkeypatch.setitem(practice._HELD, "rehearsal", SimpleNamespace(lengths=lengths, weights=None))
    monkeypatch.setattr(practice, "_investigate_some", lambda *_args: 2)
    monkeypatch.setattr(practice, "_work_out_an_ending", lambda *_args: 1)
    for kind in ("investigates", "works out an ending"):
        monkeypatch.setattr(practice, "_ROUNDS", (kind,))
        practice._one_round(BOARD, (0, 0))
        assert practice._PAYS[BOARD].paid[kind] == pytest.approx(1.0 / turns, rel=0.03)


def test_what_was_paid_by_the_game_is_forgotten_and_what_waits_on_a_test_is_not(rounds) -> None:
    import json

    by_the_game = {"tried": {"prepares": 28.1, "rehearses": 3.2}, "paid": {"prepares": 25.9, "rehearses": 0.0},
                   "waiting": {"learns from a better one": 11.5},
                   "seconds": {"prepares": 3613.6, "rehearses": 427.8, "learns from a better one": 3772.7}}
    what_she_learned.remember_beside(BOARD, practice._WHERE_IT_PAYS, json.dumps(by_the_game).encode())
    pays = practice._where_it_pays(BOARD)
    assert "prepares" not in pays.tried and "prepares" not in pays.seconds
    assert pays.waiting == {"learns from a better one": 11.5} and pays.tried == {"rehearses": 3.2}
    # Forgotten once: what is paid from now on is by the turn, and kept as such.
    pays.came_to("prepares", 0.1, 150.0)
    practice._keep_where_it_pays(BOARD, pays)
    practice._PAYS.clear()
    assert practice._where_it_pays(BOARD).as_memory() == pays.as_memory()


def test_what_has_changed_since_a_game_counts_only_what_changed_her_play() -> None:
    """A whole game shows her something her last did not only once her play has changed since it: by rounds known to pay,
    or by rounds that waited on a test that has since been decided, each at what it came to. A round still waiting has
    changed nothing yet, and a new game begins the count again."""
    pays = WherePracticePays()
    pays.came_to("gathers", None, 60.0)
    pays.came_to("gathers", None, 60.0)
    assert pays.since_a_game == 0.0
    pays.came_to("prepares", 0.25, 60.0)
    pays.came_to("learns", 7.0, 60.0)
    assert pays.since_a_game == pytest.approx(1.25)
    waited = pays.waiting["gathers"]
    assert 1.9 < waited < 2.0, "two rounds waited, each faded a little by the rounds since"
    pays.turned_out("gathers", 0.5)
    assert pays.since_a_game == pytest.approx(1.25 + waited * 0.5), "each found to have paid half"
    assert pays.paying() == pytest.approx(sum(pays.paid.values()) / sum(pays.tried.values()))
    again = WherePracticePays.from_memory(pays.as_memory())
    assert again.since_a_game == pytest.approx(pays.since_a_game)
    pays.a_game_begun()
    assert pays.since_a_game == 0.0 and pays.paid == again.paid


def test_a_game_is_due_where_her_results_have_been_seen_on_both_sides_only_once_her_play_has_changed(
        rounds, monkeypatch) -> None:
    """MEASURED 15 December 2026: a practice game came every fourth round whatever the rounds had found, and her record
    showed three kinds of round in eight had never changed what she does. Where her results against the other player
    have not yet been seen on both sides of even, a game is what finds out where they are, and is due as before."""
    from core.agency.where_her_results_vary import Ladder

    varied = SimpleNamespace(results_vary=Ladder(results={4.0: [1.0, 0.0]}).as_dict())
    assert Ladder.from_dict(varied.results_vary).varies()
    assert practice._a_game_would_show_something(BOARD, SimpleNamespace(results_vary={}))
    assert not practice._a_game_would_show_something(BOARD, varied)
    practice._where_it_pays(BOARD).came_to("prepares", 0.6, 60.0)
    assert not practice._a_game_would_show_something(BOARD, varied)
    practice._where_it_pays(BOARD).came_to("learns", 0.4, 60.0)
    assert practice._a_game_would_show_something(BOARD, varied)
