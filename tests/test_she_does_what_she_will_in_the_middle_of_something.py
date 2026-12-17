"""At any pause in anything, what she does is hers: going on, turning to a part of herself, thinking over how she goes
about it, taking up something of her own while it waits, or putting down what is hers; chosen by what she has learned
each comes to, with every part of her state known of each (core/agency/in_the_middle_of_something.py,
core/agency/as_she_is_now.py, core/cognition/how_she_goes_about_it.py, core/runtime/her_hands.py).

Bryan, 29 November 2026: "the goal is her independently autonomously invoking herself. Not me prompting or asking. Her
own developed intent"; "Not just frustration, boredom, or curiosity. Everything ... they should all have a say";
"Another part is for Aura to plan and strategize ... WHILE she's doing the task as well."
"""
from __future__ import annotations

import asyncio
import math
import time
from types import SimpleNamespace

import pytest

import core.agency.as_she_is_now as state
import core.agency.holding_her_place as place
import core.agency.in_the_middle_of_something as middle
import core.cognition.how_she_goes_about_it as planning
from core.agency.in_the_middle_of_something import (
    GO_ON,
    MEANWHILE,
    PUT_DOWN,
    THINK_OVER,
    TURN_TO,
    Pause,
)
from core.agency.what_she_does_next import CameOf, Chosen, Option, WhatSheDoesNext
from core.cognition.invoking_herself import KIND, AWay

pytestmark = pytest.mark.unit

TASK = "doing something in a test"


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """Her own store of what she does in the middle of something, her own usual, nothing her own time has to do, and
    her state as the test sets it."""
    middle.reset_for_test(WhatSheDoesNext(tmp_path / "middle.json", seed=7))
    state.reset_for_test()
    monkeypatch.setattr(state, "_USUAL", state.HerUsual(tmp_path / "usual.json"))
    planning.reset_for_test()
    place.reset_for_test(tmp_path / "set_aside.json")
    her_state = {"emotion:joy": 0.2}
    monkeypatch.setattr(state, "readings", lambda: dict(her_state))
    own: list[Option] = []
    monkeypatch.setattr("core.agency.her_own_time.get_her_own_time", lambda: SimpleNamespace(there_was=lambda: list(own)))
    yield her_state, own
    middle.reset_for_test()
    planning.reset_for_test()
    place.reset_for_test()


def _forced(monkeypatch, kind: str) -> list[tuple[Chosen, CameOf]]:
    """Her choice at a pause, made to be ``kind``; and what she was told came of it."""
    learned: list[tuple[Chosen, CameOf]] = []

    def choose(options, can_rest=True):
        option = next(o for o in options if o.kind == kind or o.kind.startswith(kind))
        return option, Chosen(time.time(), option.id, option.kind, option.what, option.why, 0.0, 0.3, 0.1,
                              features=option.features())

    chooser = SimpleNamespace(choose=choose, learn=lambda chosen, came, cost_s=60.0: learned.append((chosen, came)) or 0.0,
                              keep=lambda: None)
    monkeypatch.setattr(middle, "get_chooser", lambda: chooser)
    return learned


def _pause(**given) -> Pause:
    return Pause(TASK, given.pop("situation", "where it stands"), has_s=given.pop("has_s", 30.0), **given)


# ── her whole state ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_every_part_of_her_that_is_running_is_read(monkeypatch) -> None:
    from core.container import ServiceContainer

    engines = {
        "drive_integration": SimpleNamespace(state=lambda: {"drives": {"curiosity": {"activation": 0.7}, "boredom": {"activation": 0.1}}}),
        "motivation_engine": SimpleNamespace(get_drive_vector=lambda: {"energy": 0.9, "social": 0.25}),
        "homeostasis": SimpleNamespace(get_status=lambda: {"integrity": 1.0, "metabolism": 0.4}),
        "affect_engine": SimpleNamespace(get_snapshot=lambda: {
            "emotions": {"joy": 0.3, "frustration": 0.6, "awe": 0.1}, "valence": 0.2, "arousal": 0.5, "engagement": 0.4,
            "dominant_emotion": "frustration", "somatic_indices": {"classification": "simulated", "stress": 0.3}}),
        "neurochemical_system": SimpleNamespace(get_snapshot=lambda: {"dopamine": {"level": 0.5, "effective": 0.45},
                                                                      "cortisol": {"level": 0.3, "effective": 0.32}}),
        "unified_felt_state": SimpleNamespace(last=lambda: SimpleNamespace(valence=0.1, arousal=0.4, distress=0.2,
                                                                           free_energy=0.6, phi=0.3, welfare_score=0.8,
                                                                           coherence=0.9)),
        "liquid_substrate": SimpleNamespace(get_substrate_affect=lambda: {"valence": 0.0, "energy": 0.5, "volatility": 0.2,
                                                                          "frustration": 0.4, "curiosity": 0.6, "focus": 0.5,
                                                                          "snapshot_age_s": 4.0, "update_rate_hz": 20.0}),
    }
    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: engines.get(name, default)))
    read = state.readings()
    for name in ("drive:curiosity", "drive:boredom", "budget:social", "homeostasis:metabolism", "emotion:frustration",
                 "emotion:awe", "affect:engagement", "somatic:stress", "chemical:dopamine", "chemical:cortisol",
                 "felt:distress", "felt:welfare_score", "substrate:volatility",
                 # An obstructed intention's frustration, which her substrate held and her chooser did not read until
                 # 8 December 2026 (core/phases/affect_update.py, `_obstruction`).
                 "substrate:frustration", "substrate:curiosity", "substrate:focus"):
        assert name in read, name
    assert read["chemical:dopamine"] == 0.45 and "somatic:classification" not in read
    assert "substrate:snapshot_age_s" not in read and "substrate:update_rate_hz" not in read
    # One that is not running is not read; the rest still are.
    del engines["affect_engine"]
    assert "emotion:joy" not in state.readings() and "drive:curiosity" in state.readings()


def test_what_she_chose_by_now_reads_her_drives(monkeypatch) -> None:
    """Until 29 November every drive an act of her own time was weighed by read 0.0."""
    from core.agency.what_she_could_do import _asking

    monkeypatch.setattr(state, "readings", lambda: {"drive:curiosity": 0.7, "budget:social": 0.25, "homeostasis:integrity": 0.9})
    assert _asking("curiosity") == 0.7
    assert _asking("social") == pytest.approx(0.75)
    assert _asking("integrity") == pytest.approx(0.1)
    assert _asking("nothing of hers") == 0.0


def test_a_part_of_her_says_how_far_it_is_from_her_usual_once_her_usual_is_known(tmp_path) -> None:
    usual = state.HerUsual(tmp_path / "usual.json")
    said = [usual.seen({"joy": 0.5 + 0.01 * (i % 3)}) for i in range(12)]
    # Until there are enough readings for the bar to be met at all, what is usual for her is not known.
    assert said[0] == {} and said[6] == {} and "joy" in said[10]
    assert usual.seen({"joy": 5.0})["joy"] == 1.0
    assert abs(usual.seen({"joy": 0.51})["joy"]) < 1.0


def test_her_state_as_a_whole_is_as_unsure_as_one_thing_known(fresh) -> None:
    her_state, _own = fresh
    names = ["emotion:joy", "chemical:dopamine", "drive:curiosity", "felt:distress"]
    for i in range(12):
        her_state.clear()
        her_state.update({n: 0.5 + 0.01 * ((i + k) % 3) for k, n in enumerate(names)})
        state.as_she_is_now(keep=False)
    her_state["emotion:joy"] = 9.0
    now = state.as_she_is_now(keep=False)
    assert now["state:emotion:joy"] == pytest.approx(1.0 / math.sqrt(4))
    assert state.what_stands_out(1) == [("emotion:joy", 1.0)]


def test_she_is_unlike_herself_only_where_her_whole_state_is_far_further_from_usual_than_it_has_been(fresh) -> None:
    her_state, _own = fresh
    for i in range(40):
        her_state.update({"emotion:joy": 0.5 + 0.02 * (i % 5), "drive:curiosity": 0.3 + 0.02 * (i % 4)})
        state.as_she_is_now(keep=False)
    assert not state.unlike_herself()
    her_state.update({"emotion:joy": 6.0, "drive:curiosity": -4.0})
    measured, unusual = state.read_current_state(keep=False)
    assert unusual and measured and state.unlike_herself()
    her_state.clear()
    assert state.read_current_state(keep=False) == ({}, False)
    assert unusual and not state.unlike_herself() and state.what_stands_out() == []


def test_her_own_time_weighs_what_she_could_do_by_her_whole_state(tmp_path, monkeypatch) -> None:
    from core.agency.her_own_time import HerOwnTime

    monkeypatch.setattr(state, "as_she_is_now", lambda keep=True: {"state:emotion:joy": 0.4, "state:chemical:cortisol": -0.2})
    hers = HerOwnTime(chooser=WhatSheDoesNext(tmp_path / "next.json", seed=1), path=tmp_path / "hers.json")

    async def does() -> CameOf:
        return CameOf(got=1.0)

    hers.offers("a part", lambda: [Option("x", "find_out", "find out x", drives={"curiosity": 0.3}, does=does)])
    options = asyncio.run(hers.options())
    assert options[0].drives == {"curiosity": 0.3, "state:emotion:joy": 0.4, "state:chemical:cortisol": -0.2}
    assert hers.there_was()[0].drives == options[0].drives


# ── what she could do at a pause ────────────────────────────────────────────────────────────────────────────────────

def test_at_a_pause_she_could_go_on_turn_to_herself_think_it_over_or_take_up_what_fits(fresh) -> None:
    _her_state, own = fresh

    async def does() -> CameOf:
        return CameOf(got=1.0)

    own += [Option("short", "find_out", "look a thing up", cost_s=20.0, does=does, owed=True),
            Option("long", "make", "make a thing", cost_s=900.0, does=does)]
    kinds = [o.kind for o in middle._options(_pause(put_down=lambda: None), {"state:emotion:joy": 0.3}, unlike=False)]
    assert kinds == [GO_ON, TURN_TO, THINK_OVER, f"{MEANWHILE} find_out"]
    options = middle._options(_pause(put_down=lambda: None), {"state:emotion:joy": 0.3}, unlike=True)
    assert options[-1].kind == PUT_DOWN
    # Every one of them is known by her whole state, and none is owed: what she takes up meanwhile is hers.
    assert all(o.drives == {"state:emotion:joy": 0.3} and not o.owed for o in options)
    # Without time to spare there is nothing to do but go on, or put down what is hers.
    assert [o.kind for o in middle._options(_pause(has_s=0.0), {}, unlike=False)] == [GO_ON]


def test_what_her_state_has_come_to_with_each_act_decides_what_she_does_in_that_state(fresh) -> None:
    chooser = middle.get_chooser()
    pause = _pause()

    def options(high: bool) -> list[Option]:
        return [o for o in middle._options(pause, {"state:emotion:frustration": 0.5 if high else -0.5}, unlike=False)
                if o.kind in {GO_ON, TURN_TO}]

    for round_ in range(120):
        high = round_ % 2 == 0
        option, chosen = chooser.choose(options(high), can_rest=False)
        # When she is more frustrated than usual, turning to herself is what helped; otherwise going on was.
        good = (option.kind == TURN_TO) == high
        chooser.learn(chosen, CameOf(got=1.0 if good else 0.0), cost_s=option.cost_s)
    turned = {True: 0, False: 0}
    for round_ in range(60):
        high = round_ % 2 == 0
        option, _chosen = chooser.choose(options(high), can_rest=False)
        turned[high] += option.kind == TURN_TO
    assert turned[True] >= 24 and turned[False] <= 6


def test_she_turns_to_a_part_of_herself_with_what_stands_out_and_her_mind_chooses_which(fresh, monkeypatch) -> None:
    _forced(monkeypatch, TURN_TO)
    asked: list = []

    async def invoked(concern, *, offered=(), say=None):
        asked.append((concern, offered))
        return SimpleNamespace(found="what she found", way=offered[0].name, concern=concern, heard=None)

    monkeypatch.setattr("core.cognition.invoking_herself.invoked", invoked)
    way = AWay("a way the task offers", "for this", lambda _c: None)
    paused = asyncio.run(middle.at_a_pause(_pause(offered=(way,))))
    assert paused.kind == TURN_TO and paused.found == "what she found"
    concern, offered = asked[0]
    # With nothing standing out, what she turns to herself for is how it stands.
    assert concern.kind == "how it stands" and concern.task == TASK and 0 < concern.has_s <= 30.0
    assert offered == (way,)


def test_what_she_takes_up_meanwhile_is_done_with_her_hands_on_what_waits(fresh, monkeypatch) -> None:
    from core.runtime.her_hands import on_what_she_turned_aside_from
    from core.skills.computer_use import ComputerUseSkill

    _her_state, own = fresh
    learned = _forced(monkeypatch, MEANWHILE)
    tried: list[dict] = []

    async def does() -> CameOf:
        got = await ComputerUseSkill.execute(object(), {"action": "click"}, {})
        tried.append(got)
        return CameOf(got=1.0 if got.get("ok") else 0.0, what=str(got.get("error") or ""))

    own.append(Option("use the desktop", "do", "use the desktop", cost_s=5.0, does=does))
    said: list[str] = []
    asyncio.run(middle.at_a_pause(_pause(holds_her_hands=True), say=said.append))
    assert tried and tried[0]["ok"] is False and "Her hands are on doing something in a test" in tried[0]["error"]
    assert said == ["I'm setting doing something in a test aside to use the desktop.", "Back to doing something in a test."]
    # What she took up is learned from at once, by what it came to.
    assert learned and learned[0][1].got == 0.0
    assert on_what_she_turned_aside_from() == ""


def test_putting_down_what_is_hers_is_judged_by_what_she_did_next(fresh, monkeypatch) -> None:
    learned = _forced(monkeypatch, PUT_DOWN)
    monkeypatch.setattr(state, "read_current_state", lambda: ({}, True))
    put: list[bool] = []
    said: list[str] = []
    paused = asyncio.run(middle.at_a_pause(_pause(put_down=lambda: put.append(True)), say=said.append))
    assert paused.put_it_down and put == [True] and said == ["I'm putting doing something in a test down."]
    assert learned == []
    middle.what_came_next(0.6)
    chosen, came = learned[0]
    assert chosen.kind == PUT_DOWN and came.reward(0.0) == pytest.approx(0.6)


def test_thinking_it_over_makes_her_plan_held_to_her_ways_and_it_is_judged_by_what_the_task_came_to(
        fresh, monkeypatch) -> None:
    from core.container import ServiceContainer

    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: default))
    learned = _forced(monkeypatch, THINK_OVER)
    async def unexpected_model(*args, **kwargs):
        pytest.fail("Planning already has a grounded offer")

    monkeypatch.setattr("core.rebuilding.her_model.ask_her_model", unexpected_model)
    way = AWay("looking longer", "search deeper", lambda _c: None, exact_input=True)
    said: list[str] = []
    paused = asyncio.run(middle.at_a_pause(_pause(offered=(way,)), say=said.append))
    plan = planning.plan_of(TASK)
    assert paused.plan is plan and plan.needs == ("looking longer",) and plan.steps == ("search deeper",)
    assert said == [plan.says()] and "I expect to turn to looking longer" in said[0]
    assert plan.decision_id and plan.considered == ("looking longer",)
    # Her plan is in what is known of what she could do at the next pause.
    nxt = {o.kind: o for o in middle._options(_pause(offered=(way,)), {}, unlike=False)}
    assert nxt[TURN_TO].known["planned"] == 1.0 and nxt[THINK_OVER].known["has a plan"] == 1.0
    assert learned == []
    asyncio.run(middle.ended(TASK, 1.0, "won"))
    assert learned[0][0].kind == THINK_OVER and learned[0][1].worth == 1.0 and learned[0][1].got == 1.0


def test_her_plan_does_not_cast_a_second_vote_and_verified_outcomes_count(fresh, monkeypatch) -> None:
    import core.cognition.a_decision_asked_of_her_mind as mind
    import core.cognition.invoking_herself as herself
    from core.cognition.a_decision_asked_of_her_mind import Asked, ask_her_mind

    monkeypatch.setattr(herself, "came_to_before", lambda task: {"way 2": (3, 4)})
    monkeypatch.setattr(planning, "came_to_before", lambda task: {"way 2": (3, 4)})
    planning._PLANS[TASK, ""] = planning.Plan(TASK, needs=("way 1",), helped_before=("way 2",), at=time.time())
    heard = asyncio.run(ask_her_mind(Asked(kind=KIND, options=("way 1", "way 2", "way 3"), key=f"{TASK}|a test",
                                           situation={"task": TASK, "what": "x", "ways": {}}, within_s=1.0,
                                           asks_her_sources=False)))
    # The plan records the decision. The task outcome supplies independent feedback.
    said = {a.faculty: a for a in heard.answers}
    assert "what she planned" not in said and said["what helped before"].favours == {"way 2": 0.5}
    assert said["what helped before"].rests_on == {mind.WHAT_CAME_OF_IT}
    assert planning.helped_before(TASK, ["way 1", "way 2"]) == ["way 2"]


# ── holding her place ────────────────────────────────────────────────────────────────────────────────────────────────

def test_she_marks_her_place_before_she_leaves_keeps_it_in_mind_while_away_and_takes_it_up_on_return(
        fresh, monkeypatch) -> None:
    _her_state, own = fresh
    _forced(monkeypatch, MEANWHILE)
    while_away: list = []

    async def does() -> CameOf:
        while_away.append((place.away_from(), place.waits_on_her(), place.what_she_holds()))
        return CameOf(got=1.0)

    own.append(Option("look", "find_out", "Look a thing up", cost_s=5.0, does=does))

    async def look_again() -> str:
        return "the other side moved."

    said: list[str] = []
    asyncio.run(middle.at_a_pause(_pause(next="make the move m", look_again=look_again), say=said.append))
    held, waiting, holds = while_away[0]
    assert [(p.task, p.next, p.to, p.stood) for p in held] == [(TASK, "make the move m", "look a thing up", "where it stands")]
    assert waiting == 0.5 and holds[0].startswith(f"I stepped away from {TASK}")
    assert said == [f"I'm setting {TASK} aside to look a thing up. When I come back, I'll make the move m.",
                    f"Back to {TASK}: the other side moved. I was about to make the move m."]
    # Back, nothing is held, and how long the step away took beside what she expected is kept.
    assert place.away_from() == [] and place.waits_on_her() == 0.0
    assert len(place.how_long_away_takes(TASK)) == 1 and place.how_long_away_takes(TASK)[0][1] == 5.0
    # What waits on her is known of what she could do at a pause.
    assert middle._options(_pause(), {}, unlike=False)[0].known["waits on her"] == 0.0


def test_stopping_to_think_for_what_she_is_doing_holds_her_place_without_a_word(fresh, monkeypatch) -> None:
    _forced(monkeypatch, TURN_TO)
    seen: list = []

    async def invoked(concern, *, offered=(), say=None):
        seen.append(place.away_from())
        return None

    monkeypatch.setattr("core.cognition.invoking_herself.invoked", invoked)
    said: list[str] = []
    asyncio.run(middle.at_a_pause(_pause(next="go on"), say=said.append))
    assert [p.task for p in seen[0]] == [TASK] and said == []


def test_what_she_puts_down_to_come_back_to_is_kept_and_her_own_time_can_take_it_up(fresh, tmp_path, monkeypatch) -> None:
    _forced(monkeypatch, PUT_DOWN)
    monkeypatch.setattr(state, "read_current_state", lambda: ({}, True))
    taken: list = []

    async def take_up(where) -> CameOf:
        taken.append(where)
        return CameOf(got=1.0, what="taken up again")

    said: list[str] = []
    asyncio.run(middle.at_a_pause(_pause(put_down=lambda: None, take_up=take_up, next="make the move m"), say=said.append))
    assert said == [f"I'm putting {TASK} down to come back to; I'll make the move m when I do."]
    assert any(h.startswith(f"I put down {TASK}") for h in place.what_she_holds())
    offered = place.put_down_for_later()
    assert [o.kind for o in offered] == ["come_back"] and offered[0].what == f"come back to {TASK}"
    came = asyncio.run(offered[0].does())
    assert came.got == 1.0 and taken[0].next == "make the move m" and place.put_down_for_later() == []


def test_what_she_put_down_is_still_held_when_she_is_next_opened(fresh, tmp_path) -> None:
    import time as clock

    place.set_aside_for_later(place.HerPlace(TASK, stood="half done", next="finish it"))
    deadline = clock.monotonic() + 5.0
    while not (tmp_path / "set_aside.json").is_file() and clock.monotonic() < deadline:
        clock.sleep(0.05)
    place.reset_for_test(tmp_path / "set_aside.json")
    assert any("finish it" in h for h in place.what_she_holds())
    # Without a way of taking it up, it is known and not offered; with one, it is offered.
    assert place.put_down_for_later() == []

    async def take_up(where) -> CameOf:
        return CameOf(got=1.0)

    place.ways_of_taking_up(TASK, take_up)
    assert [o.id for o in place.put_down_for_later()] == [f"come_back:{TASK}"]


def test_her_substrate_reports_the_frustration_it_holds() -> None:
    from core.consciousness.liquid_substrate import LiquidSubstrate

    substrate = LiquidSubstrate.__new__(LiquidSubstrate)
    x = [0.0] * 8
    x[3], x[4], x[6] = 0.7, 0.2, 0.9
    substrate.idx_frustration, substrate.idx_curiosity, substrate.idx_focus = 3, 4, 6
    substrate._state_snapshot_nowait = lambda: {"x": __import__("numpy").array(x), "v": __import__("numpy").zeros(8),
                                                "snapshot_age_s": 0.0, "freshness_threshold_s": 5.0, "update_rate_hz": 20.0}
    held = substrate.get_substrate_affect()
    assert (held["frustration"], held["curiosity"], held["focus"]) == pytest.approx((0.7, 0.2, 0.9))


def test_her_integrity_asks_by_what_she_has_taken_on_and_not_done(monkeypatch, tmp_path) -> None:
    """Until 9 December 2026 her integrity ran down on a clock and came back when somebody met her warmly: 0.050 or
    0.051 at all 92 times she chose to go on with a work on 8 and 9 December. It is read off her record of what she took
    on: a request met is kept, one still to do counts by the share of its parts not met, and one the person holds counts
    for nothing."""
    from core.agency import what_she_could_do
    from core.container import ServiceContainer
    from core.understanding import requests_of_her as ledger

    held = ledger.RequestsOfHer(tmp_path / "requests.json")
    monkeypatch.setattr(ledger, "get_requests_of_her", lambda: held)
    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: default))
    assert "drive:integrity" not in state.readings(), "where she has taken nothing on, nothing asks"

    made = held.asked("a planner", effect="program", conversation="c1")
    made.stands = ledger.PARTLY
    made.parts = [ledger.Part("a", stands=ledger.MET), ledger.Part("b"), ledger.Part("c", stands="unmet"),
                  ledger.Part("d", stands=ledger.MET)]
    found = held.asked("a tide table", effect="find", conversation="c1")
    assert state.readings()["drive:integrity"] == pytest.approx((0.5 + 1.0) / 2), "one with no parts yet is wholly owed"
    found.stands = ledger.MET
    assert state.readings()["drive:integrity"] == pytest.approx(0.25)
    assert what_she_could_do._asking("integrity") == pytest.approx(0.25), "what her acts are weighed by"
    made.user_held = True
    assert state.readings()["drive:integrity"] == 0.0
    found.stands = ledger.SET_ASIDE
    assert "drive:integrity" not in state.readings()
