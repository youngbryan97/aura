"""A control is used on the thing it is for when she is beside it, and what came of it is kept.

"Press the SPACE BAR to open doors": beside a door her eyes have seen, she presses space; a door she is far from is
not pressed at. What a press did is judged by a current measurement of the same door. Nothing changed twice, and that key
is no longer used on that kind. Nothing here is any one game.
"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from core.agency.using_a_control_on_a_thing import (
    JUDGED_AFTER_S,
    UsingOnThings,
    a_name_for,
    a_place_to_go,
    use_controls_on_things,
)
from core.cognition.a_guide_to_a_place import THE_GUIDE, TOLD, Guide

pytestmark = pytest.mark.unit


def _thing(number: int, kind: int, x: float, y: float, w: float = 20.0, h: float = 30.0) -> SimpleNamespace:
    return SimpleNamespace(number=number, kind=kind, x=x, y=y, w=w, h=h)


class _Hands:
    def __init__(self) -> None:
        self.done: list[tuple[str, object]] = []

    async def tap(self, key: str) -> None:
        self.done.append(("tap", key))

    async def down(self, key: str) -> None:
        self.done.append(("down", key))

    async def click(self, x: float, y: float) -> None:
        self.done.append(("click", (round(x, 2), round(y, 2))))


def _world(things: list[SimpleNamespace]) -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    moves = SimpleNamespace(things={t.number: t for t in things}, share=lambda x, y: (x / 400, y / 300), shape=(300, 400))
    hers = SimpleNamespace(thing=lambda m: m.things.get(1))
    run = SimpleNamespace(using=UsingOnThings(), held="", letting_go={}, input_key_downs=Counter(), last_click=0.0)
    return moves, hers, run


def _guide(*said: str) -> Guide:
    guide = Guide(place="a place")
    guide.take_in(TOLD, list(said))
    guide.seen.saw(1, "boy")
    guide.seen.saw(5, "wooden door")
    guide.seen.saw(6, "ladder")
    return guide


@pytest.mark.asyncio
async def test_beside_a_door_she_presses_the_key_that_opens_doors_and_sees_it_did_something():
    guide = _guide("Press the SPACE BAR to open doors, revealing secret passageways.")
    token = THE_GUIDE.set(guide)
    try:
        hands, said = _Hands(), []
        moves, hers, run = _world([_thing(1, 1, 100.0, 200.0), _thing(2, 5, 128.0, 200.0), _thing(3, 5, 380.0, 200.0)])
        assert await use_controls_on_things(hands, run, moves, hers, [], 1.0, lambda line, once: said.append(line))
        assert hands.done == [("down", "space")] and "space" in run.letting_go     # held a moment, as a person's is
        assert said and "wooden door next to me" in said[0] and "space is to open doors" in said[0].lower()
        moves.things[2].w = 7.0                               # the same tracked door opens
        await use_controls_on_things(hands, run, moves, hers, [], 1.0 + JUDGED_AFTER_S, lambda line, once: said.append(line))
        assert ("space", "wooden door") in run.using.worked and "did something" in said[-1]
        # The far door is not pressed at from where she stands.
        assert hands.done == [("down", "space")]
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
async def test_an_owned_observation_can_receive_an_outcome_without_starting_another_input():
    token = THE_GUIDE.set(_guide("Press the SPACE BAR to open doors."))
    try:
        hands = _Hands()
        target = _thing(2, 5, 120., 200.)
        moves, hers, run = _world([_thing(1, 1, 100., 200.), target])
        assert not await use_controls_on_things(hands, run, moves, hers, [], 1., allow_input=False)
        assert not hands.done and run.using.pending is None
        assert await use_controls_on_things(hands, run, moves, hers, [], 1.1)
        target.w = 7.
        run.letting_go.clear()
        moves.things[3] = _thing(3, 5, 118., 200.)
        assert not await use_controls_on_things(hands, run, moves, hers, [], 2., allow_input=False)
        assert run.using.pending is None
        assert ("space", "wooden door") in run.using.worked
        assert hands.done == [("down", "space")]
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
async def test_writing_observed_on_an_unnamed_track_cannot_become_a_physical_target():
    token = THE_GUIDE.set(_guide("Press the SPACE BAR to open doors."))
    try:
        hands = _Hands()
        body = _thing(1, 1, 100., 200.)
        readout, door = _thing(2, 9, 104., 200.), _thing(3, 5, 128., 200.)
        readout.moved = door.moved = False
        moves, hers, run = _world([body, readout, door])
        assert a_place_to_go(run, moves, hers, 1.0, writing={readout.number}) == (door.x, door.y)
        assert await use_controls_on_things(hands, run, moves, hers, [], 1.0, writing={readout.number})
        assert run.using.pending.spot.number == door.number
        assert hands.done == [("down", "space")]
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(("instruction", "key"), [
    ("Click on the doors to open them.", "click"),
    ("Press the SPACE BAR to open doors.", "down"),
])
async def test_a_refused_input_cannot_teach_an_object_interaction(instruction, key, monkeypatch):
    token = THE_GUIDE.set(_guide(instruction))
    try:
        hands = _Hands()
        attempts = []

        async def refused(*args):
            attempts.append(args)
            return False

        monkeypatch.setattr(hands, key, refused)
        target = _thing(2, 5, 128.0, 200.0)
        moves, hers, run = _world([_thing(1, 1, 100.0, 200.0), target])
        assert not await use_controls_on_things(hands, run, moves, hers, [], 1.0)
        assert len(attempts) == 1
        target.w = 7.0
        assert run.using.judged(moves, None, 1.0 + JUDGED_AFTER_S) is None
        assert not run.using.last and not run.using.worked and not run.using.nothing
        assert not run.input_key_downs and not run.letting_go and not run.last_click
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_to", ["occlusion", "stale_measurement", "new_screen", "return_to_screen"])
async def test_missing_or_unrelated_activity_cannot_teach_an_interaction_outcome(lost_to):
    token = THE_GUIDE.set(_guide("Press the SPACE BAR to open doors."))
    try:
        hands = _Hands()
        target = _thing(2, 5, 128.0, 200.0)
        moves, hers, run = _world([_thing(1, 1, 100.0, 200.0), target])
        assert await use_controls_on_things(hands, run, moves, hers, [], 1.0)
        at = 1.0 + JUDGED_AFTER_S
        moves.things[3] = _thing(3, 5, 124.0, 200.0)
        if lost_to == "stale_measurement":
            target.seen = 1.0
        else:
            del moves.things[2]
        if lost_to in {"new_screen", "return_to_screen"}:
            what = "new screen" if lost_to == "new_screen" else "same screen back"
            run.using.new_screen([{"what": what}], at)
        assert run.using.judged(moves, None, at) is None
        assert run.using.pending is None
        assert not run.using.worked and not run.using.nothing
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
async def test_a_visible_lookalike_cannot_inherit_the_old_target_at_a_scene_boundary():
    from core.perception.what_is_in_a_place import Landmark

    token = THE_GUIDE.set(_guide("Click on the doors to open them."))
    try:
        hands = _Hands()
        stale = _thing(2, 5, 128.0, 200.0)
        stale.seen = 1.0
        moves, hers, run = _world([stale])
        run.using.heading = ("thing", 2)
        run.using.landmarks = [Landmark("door", (0.2, 0.4, 0.4, 0.7))]
        events = [{"what": "new screen"}]
        run.using.new_screen(events, 2.0)
        assert not await use_controls_on_things(hands, run, moves, hers, events, 2.0)
        assert run.using.screens == 1 and run.using.heading is None and not run.using.landmarks
        assert not hands.done
        stale.seen = 3.0
        assert await use_controls_on_things(hands, run, moves, hers, [], 3.0)
        assert hands.done == [("click", (0.32, 0.67))]
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ("body_only", "target_also_changes", "body_replaced", "camera_moved"))
async def test_a_landmark_outcome_is_measured_outside_both_body_poses(change):
    from core.perception.what_is_in_a_place import Landmark

    token = THE_GUIDE.set(_guide("Click on the doors to open them."))
    try:
        hands = _Hands()
        body = _thing(1, 1, 70., 120., 80., 80.)
        body.born, body.seen = 0., 1.
        moves, hers, run = _world([body])
        run.using.landmarks = [Landmark("door", (.5, .4, .8, .8))]
        before = np.zeros((300, 400, 3), np.uint8)
        assert await use_controls_on_things(hands, run, moves, hers, [], 1., picture=before)
        at = 1. + JUDGED_AFTER_S
        body.x, body.y, body.seen = 240., 180., at
        after = before.copy()
        after[140:220, 200:280] = 250
        if change == "target_also_changes":
            after[120:240, 280:320] = 250
        elif change == "body_replaced":
            body.born = at
        elif change == "camera_moved":
            moves.view_is_moving = True
        judged = run.using.judged(moves, after, at, mine=body)
        if change in ("body_replaced", "camera_moved"):
            assert judged is None
        else:
            assert judged is not None and judged[1] is (change == "target_also_changes")
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("evidence", ["exact", "other_label", "overlapping", "unobserved"])
async def test_label_and_geometry_admit_a_target_without_asking_a_model(monkeypatch, evidence):
    from core.perception import what_is_in_a_place
    from core.perception.the_drawing_as_objects import described

    def box(x, y, width, height):
        return {"x": x, "y": y, "width": width, "height": height}

    frame = np.zeros((300, 400, 3), np.uint8)
    scene = {
        "source": "canvas-paint-v1", "complete": evidence != "unobserved", "width": 400, "height": 300,
        "objects": [box(20, 20, 300, 250) | {"shape": "rectangle"},
                    box(70, 60, 200, 100) | {"shape": "rectangle"},
                    box(100, 100, 60, 40) | {"shape": "rectangle"}],
        "texts": [box(111, 111, 38, 14) | {"text": "Blue Crate" if evidence == "other_label" else "Red Crate"}],
    }
    if evidence == "overlapping":
        scene["objects"].append(box(108, 98, 60, 40) | {"shape": "rectangle"})
    monkeypatch.setattr(what_is_in_a_place, "what_is_here", lambda *_: pytest.fail("a model was asked to supply a target"))
    token = THE_GUIDE.set(_guide("Click on the red crate to open it."))
    try:
        hands = _Hands()
        moves, hers, run = _world([])
        picked = await use_controls_on_things(hands, run, moves, hers, [], 1.0, picture=described(frame, scene))
        assert picked is (evidence == "exact")
        if evidence == "exact":
            assert hands.done == [("click", (0.33, 0.4))]
            assert await use_controls_on_things(hands, run, moves, hers, [], 2.0, picture=frame) is False
            assert not run.using.landmarks
        else:
            assert not hands.done
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
async def test_a_key_that_does_nothing_twice_at_a_kind_is_not_used_on_it_again():
    guide = _guide("Press RETURN to open doors.")
    token = THE_GUIDE.set(guide)
    try:
        hands = _Hands()
        moves, hers, run = _world([_thing(1, 1, 100.0, 200.0), _thing(2, 5, 112.0, 200.0)])
        at = 0.0
        for _ in range(6):
            await use_controls_on_things(hands, run, moves, hers, [], at)
            run.letting_go.clear()                                            # let go, as play lets go
            at += 3.0
        assert run.using.nothing[("return", "wooden door")] == 2
        assert hands.done.count(("down", "return")) == 2
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
async def test_a_climb_is_held_and_a_click_named_for_things_goes_to_the_thing():
    guide = _guide("Press the up arrow to climb ladders.", "Click on the doors to open them.")
    token = THE_GUIDE.set(guide)
    try:
        hands = _Hands()
        moves, hers, run = _world([_thing(1, 1, 100.0, 200.0), _thing(4, 6, 90.0, 190.0, 16.0, 80.0)])
        assert await use_controls_on_things(hands, run, moves, hers, [], 1.0)
        assert hands.done == [("down", "up")] and "up" in run.letting_go
        moves2, hers2, run2 = _world([_thing(2, 5, 200.0, 150.0)])
        assert await use_controls_on_things(hands, run2, moves2, hers2, [], 1.0)
        assert hands.done[-1] == ("click", (0.5, 0.5))
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.parametrize(("on", "seen", "bears", "usually", "act", "someone", "used"), [
    ("doors", "red door", "", "", "open", False, True),
    ("boxes", "wooden box", "", "", "push", False, True),
    ("people", "old man", "", "", "talk", True, True),
    ("items", "golden key", "to get", "", "pick up", False, True),
    ("enemies", "zombie", "danger", "", "punch", False, True),
    ("enemies", "coin", "to get", "", "punch", False, False),
    ("", "rope ladder", "to use", "a ladder is climbed to reach somewhere higher", "climb", False, True),
    ("", "rock", "scenery", "a rock is scenery", "climb", False, False),
])
def test_what_a_control_is_used_on_is_known_by_name_or_by_what_such_things_are(on, seen, bears, usually, act, someone, used):
    assert a_name_for(on, seen, bears, usually, act, someone) is used


def test_her_eyes_answer_is_read_as_the_things_standing_in_the_place():
    from core.perception.what_is_in_a_place import landmarks_from

    said = landmarks_from('```json\n{"things": [{"what": "wooden door", "bbox_2d": [250, 600, 310, 880]}, '
                          '{"what": "Score", "bbox_2d": [10, 10, 1000, 1000]}, {"what": "", "bbox_2d": [1, 1, 5, 5]}, '
                          '{"what": "ladder", "bbox_2d": [700, 300, 740, 900]}]}\n```')
    assert [s.what for s in said] == ["wooden door", "ladder"]          # the whole picture and the unnamed, left out
    assert said[0].box == pytest.approx((0.25, 0.6, 0.31, 0.88))
    assert [s.what for s in landmarks_from('[{"label": "chest", "bbox_2d": [100, 100, 200, 200]}]')] == ["chest"]


@pytest.mark.asyncio
async def test_a_door_standing_in_the_place_is_gone_to_used_and_seen_to_have_opened():
    """A door is part of the backdrop to play; her eyes saw it, she goes to it, presses space, and the picture there
    changed: it did something."""
    from core.perception.what_is_in_a_place import Landmark

    guide = _guide("Press the SPACE BAR to open doors.")
    token = THE_GUIDE.set(guide)
    try:
        hands, said = _Hands(), []
        moves, hers, run = _world([_thing(1, 1, 60.0, 250.0)])
        run.using.landmarks = [Landmark("door", (0.5, 0.7, 0.56, 0.9))]
        where = a_place_to_go(run, moves, hers, 1.0, lambda line, once: said.append(line))
        assert where == pytest.approx((212.0, 240.0)) and said == ["I'll go over to the door and press space."]
        picture = np.full((300, 400, 3), 200, np.uint8)
        picture[210:270, 200:224] = (139, 90, 43)                           # the door
        assert not await use_controls_on_things(hands, run, moves, hers, [], 2.0, picture=picture)   # not beside it yet
        moves.things[1] = _thing(1, 1, 190.0, 250.0)
        assert await use_controls_on_things(hands, run, moves, hers, [], 3.0, picture=picture)
        assert hands.done == [("down", "space")]
        picture[210:270, 200:224] = 200                                     # opened: gone from the picture
        await use_controls_on_things(hands, run, moves, hers, [], 3.0 + JUDGED_AFTER_S, picture=picture)
        assert ("space", "door") in run.using.worked and run.using.landmarks == []
    finally:
        THE_GUIDE.reset(token)


def test_she_keeps_going_to_one_thing_until_another_is_much_nearer():
    """Two doors about as far: she goes to one and keeps to it as she goes, and turns to the other only where it is
    much the nearer (LIVE 2026-10-11 she turned between five things in two seconds)."""
    from core.perception.what_is_in_a_place import Landmark

    token = THE_GUIDE.set(_guide("Press the SPACE BAR to open doors."))
    try:
        said: list[str] = []
        moves, hers, run = _world([_thing(1, 1, 200.0, 250.0)])
        run.using.landmarks = [Landmark("door", (0.2, 0.7, 0.26, 0.9)), Landmark("door", (0.74, 0.7, 0.8, 0.9))]
        first = a_place_to_go(run, moves, hers, 1.0, lambda line, once: said.append(once))
        for x in (190.0, 210.0, 195.0, 205.0):                        # wavering about the middle
            moves.things[1] = _thing(1, 1, x, 250.0)
            assert a_place_to_go(run, moves, hers, 1.1, lambda line, once: said.append(once)) == first
        moves.things[1] = _thing(1, 1, first[0] + (300.0 if first[0] < 200 else -300.0) * 0.9, 250.0)
        assert a_place_to_go(run, moves, hers, 1.2, lambda line, once: said.append(once)) != first
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
async def test_after_a_press_that_did_nothing_she_comes_right_up_to_the_thing_before_pressing_again():
    guide = _guide("Press the SPACE BAR to open doors.")
    token = THE_GUIDE.set(guide)
    try:
        hands = _Hands()
        moves, hers, run = _world([_thing(1, 1, 100.0, 200.0), _thing(2, 5, 128.0, 200.0)])
        assert await use_controls_on_things(hands, run, moves, hers, [], 0.0)
        run.letting_go.clear()
        await use_controls_on_things(hands, run, moves, hers, [], JUDGED_AFTER_S)
        assert run.using.nothing[("space", "wooden door")] == 1
        assert not await use_controls_on_things(hands, run, moves, hers, [], 5.0)     # beside, but not up to it
        moves.things[1] = _thing(1, 1, 120.0, 200.0)
        assert await use_controls_on_things(hands, run, moves, hers, [], 6.0)
    finally:
        THE_GUIDE.reset(token)


@pytest.mark.asyncio
async def test_controls_for_the_game_itself_or_for_moving_are_not_used_on_things():
    """"P to pause", "Space to jump", "Space to fire": none is done to the thing beside her."""
    guide = _guide("Press P to pause.", "Press space to jump.", "Press Z to fire at the doors.")
    token = THE_GUIDE.set(guide)
    try:
        hands = _Hands()
        moves, hers, run = _world([_thing(1, 1, 100.0, 200.0), _thing(2, 5, 112.0, 200.0)])
        assert not await use_controls_on_things(hands, run, moves, hers, [], 1.0)
        assert hands.done == []
    finally:
        THE_GUIDE.reset(token)


def test_a_control_for_her_own_going_is_not_used_on_what_is_beside_her():
    """LIVE 2026-10-11 "There's a grey bar next to me. Right is to increases forward speed, so I'm pressing right." """
    from core.agency.using_a_control_on_a_thing import _the_controls_with_a_use

    guide = _guide("Right increases forward speed.", "Up to boost.", "Press SPACE to open doors.")
    assert [c.key for c in _the_controls_with_a_use(guide)] == ["space"]


@pytest.mark.asyncio
async def test_a_key_that_drives_her_is_not_used_on_what_is_beside_her():
    """Offline 2026-10-11 "Up is to forward, so I'm pressing up" beside each car of a parking game."""
    guide = _guide("Press up to go forward and down to reverse.", "Press space to brake.")
    token = THE_GUIDE.set(guide)
    try:
        hands = _Hands()
        moves, hers, run = _world([_thing(1, 1, 100.0, 200.0), _thing(2, 5, 112.0, 200.0)])
        assert not await use_controls_on_things(hands, run, moves, hers, [], 1.0)
    finally:
        THE_GUIDE.reset(token)


def test_a_key_said_to_confirm_input_is_not_used_on_things_whatever_form_its_verb_takes():
    """Offline 2026-10-12 "Return confirms input" was taken for a key to use on things, and she walked up to each thing
    in a platform game and pressed Return at it."""
    from types import SimpleNamespace

    from core.agency.using_a_control_on_a_thing import _the_controls_with_a_use

    guide = SimpleNamespace(controls={"return": SimpleNamespace(act="confirms input", on="", key="return"),
                                      "space": SimpleNamespace(act="opens doors", on="doors", key="space"),
                                      "z": SimpleNamespace(act="launches bombs", on="", key="z")})
    assert [control.key for control in _the_controls_with_a_use(guide)] == ["space"]


def test_unknown_action_text_cannot_make_unnamed_scenery_a_control_target():
    from core.agency.using_a_control_on_a_thing import _a_use_for

    spot = SimpleNamespace(mark='patch', name='blue patch', bears='', usually='', someone=False, unnamed=True)
    for act in ('glorp', 'n4v1gate', 'unfamiliar'):
        control = SimpleNamespace(key='left', act=act, on='')
        guide = SimpleNamespace(controls={'left': control})
        using = UsingOnThings()
        assert _a_use_for(guide, using, spot, 1.) is None
        control.on = 'panels'
        assert _a_use_for(guide, using, spot, 1.) is control
        control.on = ''
        using.worked.add(('left', 'blue patch'))
        assert _a_use_for(guide, using, spot, 1.) is control


@pytest.mark.asyncio
async def test_a_use_that_brings_back_only_what_it_brought_before_is_left_for_other_things():
    """A cupboard opened, shut and opened again shows what it showed: after two uses that bring back only what they
    brought before, it is left, and the door across the room is tried. LIVE 2026-10-13 she stood in a kitchen opening a
    closet again and again, with the way out in sight."""
    from core.agency.using_a_control_on_a_thing import AGAIN_AFTER_S, SAME_AGAIN_TWICE

    guide = _guide("Click on the doors to open them.")
    token = THE_GUIDE.set(guide)
    try:
        hands = _Hands()
        cupboard, far_door = _thing(2, 5, 120.0, 150.0), _thing(3, 5, 330.0, 150.0)
        moves, hers, run = _world([cupboard, far_door])
        shut = np.zeros((300, 400, 3), np.uint8)
        shut[100:200, 80:160] = 90
        opened = shut.copy()
        opened[100:200, 80:160] = 230
        picture, at = shut, 0.0
        for _ in range(8):
            before = len(hands.done)
            await use_controls_on_things(hands, run, moves, hers, [], at, picture=picture)
            if hands.done[before:] == [("click", (0.3, 0.5))]:            # the cupboard, opened or shut by the click
                cupboard.w = 40.0 if cupboard.w == 20.0 else 20.0
                picture = opened if picture is shut else shut
            at += JUDGED_AFTER_S + AGAIN_AFTER_S
        at_the_cupboard = hands.done.count(("click", (0.3, 0.5)))
        assert at_the_cupboard == 2 + SAME_AGAIN_TWICE                    # open, shut, and twice more what they were
        assert ("click", (0.82, 0.5)) in hands.done                       # then the door across the room
    finally:
        THE_GUIDE.reset(token)
