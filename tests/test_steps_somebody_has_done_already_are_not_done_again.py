"""Steps of how something is done, where some were done before she came to them: she goes on from where it stands.

Bryan, 18 December 2026, asked that taking up something already under way work for more than a game. In an application
somebody has used before her, the first steps of what she is to do may be done already. A tab a step names is the one
already chosen, and pressing it changes nothing; or the control of the first step is still in view when what it brings
is there already, and pressing it begins again what somebody had half set up.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.skills.screen_pursuit_a_way_on as way_on
import core.skills.screen_pursuit_finding_out_how as how
from core.skills.screen_pursuit_what_a_control_led_to import noted, what_has_come

APP, GOAL = "Letter Writer", "send a parcel"
STEPS = ["press New Order", "choose Parcel", "press Print Label"]
LIST = ["Orders", "New Order", "Help"]
KINDS = ["Orders", "New Order", "Help", "Letter", "Parcel", "Weight"]
READY = ["Orders", "New Order", "Help", "Sender", "Print Label"]


def _keep(steps, *, where="https://example.org/guide", done=()):
    return {"finding_out_how": {"read": {GOAL: {"steps": list(steps), "done": list(done), "cannot": [], "where": where,
                                                "question": "", "depth": 0}}, "asked": [GOAL], "asking": {}}}


def _each(labels):
    return [[label] for label in labels]


def test_a_step_whose_option_is_the_one_chosen_already_is_done() -> None:
    controls = _each(["Letter", "Parcel", "Print Label"])
    for where in ("https://example.org/guide", how.TOLD):
        keep = _keep(STEPS, where=where, done=[0])
        assert how.the_step_now(keep, GOAL, controls)[0] == 1
        assert how.the_step_now(keep, GOAL, controls, chosen={1}) == (2, STEPS[2], 2)
        assert how.found_out_how(keep, GOAL)["done"] == [0, 1]


def test_an_option_chosen_already_does_not_say_the_steps_before_it_are_done() -> None:
    """Options come chosen to begin with: the step before is still the one she is at."""
    keep = _keep(["press Unlock Form", "choose Parcel", "type the address"])
    assert how.the_step_now(keep, GOAL, _each(["Letter", "Parcel"]), chosen={1}) == (0, "press Unlock Form", None)
    assert how.found_out_how(keep, GOAL)["done"] == []


def _seen_before() -> None:
    noted(APP, LIST, "New Order", KINDS)
    noted(APP, KINDS, "Parcel", READY)
    noted(APP, READY, "Print Label", ["Orders", "New Order", "Help", "Printed"])


def test_what_a_press_brings_is_known_again_where_all_of_it_is_there() -> None:
    _seen_before()
    assert what_has_come(APP, KINDS) == {"New Order": True, "Parcel": False, "Print Label": False}
    assert not any(what_has_come(APP, LIST).values())
    assert not what_has_come(APP, [*LIST, "Parcel"])["New Order"], "some of it there is not all of it"
    # What came with it only sometimes is not what it brings.
    noted(APP, LIST, "New Order", ["Orders", "New Order", "Help", "Letter", "Parcel", "Sale ends today"])
    assert what_has_come(APP, ["Letter", "Parcel"])["New Order"]
    # A press that brings a different thing each time says nothing of whether it was pressed.
    noted(APP, ["page 1", "Next"], "Next", ["page 2", "Next"])
    noted(APP, ["page 2", "Next"], "Next", ["page 3", "Next"])
    assert not what_has_come(APP, ["page 2", "page 3", "Next"])["Next"]


def test_steps_whose_outcome_is_there_are_behind_her_and_the_next_is_the_one_she_is_at() -> None:
    _seen_before()
    keep = _keep(STEPS)
    assert how.the_step_now(keep, GOAL, _each(LIST), has_come=what_has_come(APP, LIST))[0] == 0
    assert how.the_step_now(keep, GOAL, _each(KINDS), has_come=what_has_come(APP, KINDS)) == (1, STEPS[1], 4)
    keep = _keep(STEPS)
    assert how.the_step_now(keep, GOAL, _each(READY), has_come=what_has_come(APP, READY)) == (2, STEPS[2], 4)


def test_an_outcome_left_over_from_last_time_skips_nothing_where_no_later_step_can_be_done() -> None:
    """What the last step brings stands from the last time it was done, and she is asked to do it again."""
    _seen_before()
    left_over = ["Orders", "New Order", "Help", "Printed"]
    keep = _keep(STEPS)
    assert how.the_step_now(keep, GOAL, _each(left_over), has_come=what_has_come(APP, left_over)) == (0, STEPS[0], 1)


def test_steps_she_was_told_are_done_as_told() -> None:
    _seen_before()
    keep = _keep(STEPS, where=how.TOLD)
    assert how.the_step_now(keep, GOAL, _each(KINDS), has_come=what_has_come(APP, KINDS))[0] == 0


@pytest.fixture
def at_a_form(monkeypatch):
    """An application whose buttons and options do what they say, its first steps done by somebody before her."""
    state = {"labels": list(KINDS), "kind": "Letter"}
    pressed: list[str] = []

    def screen():
        options = [label for label in state["labels"] if label in ("Letter", "Parcel")]
        place = {label: (0.1, 0.1 + 0.12 * at, 0.3, 0.14 + 0.12 * at) for at, label in enumerate(state["labels"])}
        offered = [{"kind": "press", "name": label, "box": place[label], "at": [at], "role": "AXButton", "shown": True}
                   for at, label in enumerate(state["labels"]) if label not in options]
        if options:
            offered.append({"kind": "choose", "name": "", "value": state["kind"], "options": options, "shown": True,
                            "box": place[options[0]], "option_boxes": [place[o] for o in options],
                            "option_at": [[90, at] for at, _ in enumerate(options)], "at": [90]})
        return {"ok": True, "window_number": 7, "bounds": [0, 0, 1000, 700], "layout": [], "offered": offered}

    async def touch(region, *_args, **_kwargs):
        pressed.append(region["text"])
        if region["text"] == "New Order":
            state.update(labels=list(KINDS), kind="Letter")
        elif region["text"] in ("Letter", "Parcel") and region["text"] != state["kind"]:
            state.update(labels=[*KINDS, "Print Label"] if region["text"] == "Parcel" else list(KINDS),
                         kind=region["text"])
        elif region["text"] == "Print Label":
            state.update(labels=["Orders", "New Order", "Help", "Printed"])
        return True

    async def read(*_args, **_kwargs):
        return screen()

    async def mind(target_app, act, texts, meant, meaning=None, **_kw):
        return SimpleNamespace(chosen=meant, answers=[])

    async def nothing_found(question, passed_over=(), **_how):
        return [], ""

    monkeypatch.setattr(way_on, "_a_reading", read)
    monkeypatch.setattr(way_on, "_touch_control", touch)
    monkeypatch.setattr(way_on, "_which_leads_on", mind)
    monkeypatch.setattr(way_on, "SHOWS_IN_S", 0.0)
    monkeypatch.setattr(way_on, "what_each_says_it_does", lambda act, controls: [0.0] * len(controls))
    monkeypatch.setattr(way_on, "_stands_out", lambda scores: None)
    monkeypatch.setattr("core.language.what_she_is_asked_to_do.the_parts_that_ask_her", lambda said: [said])
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences",
                        lambda texts: [[1.0, float(i)] for i, _ in enumerate(texts)])
    monkeypatch.setattr(how, "_what_her_sources_say", nothing_found)
    monkeypatch.setattr("core.skills.screen_pursuit._tell", lambda *a, **k: None)
    return state, pressed, screen


def _goes_on(keep, screen, times):
    for _ in range(times):
        asyncio.run(way_on._a_way_on_pressed(APP, GOAL, keep, screen(), None, False))


def test_she_goes_on_from_the_step_somebody_left_it_at(at_a_form) -> None:
    state, pressed, screen = at_a_form
    _seen_before()
    _goes_on(_keep(STEPS), screen, 2)
    assert pressed == ["Parcel", "Print Label"] and "Printed" in state["labels"]


def test_she_presses_no_option_that_is_chosen_already(at_a_form) -> None:
    state, pressed, screen = at_a_form
    state.update(labels=[*KINDS, "Print Label"], kind="Parcel")
    _goes_on(_keep(STEPS, done=[0]), screen, 1)
    assert pressed == ["Print Label"] and "Printed" in state["labels"]
