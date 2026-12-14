"""Her imagined body is moved against what stops her, as the world's own physics moves a box: stopped at the first face
it meets, sliding along it, a press's path cut short where something is in the way (core/agency/imagining_ahead.py)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from core.agency.a_way_through import AWayThrough
from core.agency.choosing_where_to_be import _Choosing
from core.agency.imagining_ahead import (
    HORIZON_S,
    STEP_S,
    Plan,
    _her_path,
    _Scene,
    _the_scene,
    _what_stops_her,
    best_plan,
    plans_to_imagine,
)
from core.cognition.swept_boxes import SweptBoxes

SIZE = (20.0, 20.0)


def _scene(solids=None, *, start=(100.0, 200.0), ways=None, paths=None):
    times = np.arange(1, int(round(HORIZON_S / STEP_S)) + 1) * STEP_S
    return _Scene(times=times, start=start, size=SIZE, bounds=(10.0, 10.0, 790.0, 590.0),
                  ways=ways or {"right": (200.0, 0.0), "left": (-200.0, 0.0), "down": (0.0, 200.0)},
                  rest=(0.0, 0.0), paths=paths or {}, solids=solids)


def _wall(*boxes):
    return SweptBoxes(list(boxes), SIZE)


def test_held_into_a_wall_she_stops_at_its_face():
    wall = ((200.0, 200.0), (40.0, 200.0))  # left face at x = 180
    xs, ys, *_ = _her_path(_scene(_wall(wall)), Plan(held=((0.0, "right"),)))
    assert abs(xs.max() - (180.0 - SIZE[0] / 2)) < 1e-6
    assert np.allclose(ys, 200.0)


def test_with_nothing_known_to_stop_her_she_goes_through_as_before():
    xs, _ys, *_ = _her_path(_scene(None), Plan(held=((0.0, "right"),)))
    assert xs[-1] > 300.0


def test_against_a_wall_she_slides_along_it():
    # Going down and right into a wall on her right: the right part is stopped, the down part goes on.
    wall = ((200.0, 300.0), (40.0, 400.0))
    scene = _scene(_wall(wall), ways={"down-right": (200.0, 100.0)})
    xs, ys, *_ = _her_path(scene, Plan(held=((0.0, "down-right"),)))
    assert abs(xs.max() - 170.0) < 1e-6
    assert ys[-1] > 200.0 + 100.0 * HORIZON_S * 0.9


def _jump(seconds: float) -> tuple[float, float]:
    """Up 120 pixels and back down over 0.8 s, as a watched press of a lifting key would be kept."""
    t = min(seconds, 0.8)
    return 0.0, -600.0 * t + 750.0 * t * t


def test_a_jump_onto_a_ledge_stays_on_it():
    # A ledge whose top is 50 pixels above her middle, reached by going right while she is up.
    ledge = ((260.0, 225.0), (200.0, 150.0))  # top at y = 150, left face at x = 160
    scene = _scene(_wall(ledge), paths={"jump": _jump})
    xs, ys, *_ = _her_path(scene, Plan(held=((0.0, "right"),), presses=((0.0, "jump"),)))
    assert xs[-1] > 160.0
    assert abs(ys[-1] - (150.0 - SIZE[1] / 2)) < 1e-6


def test_a_jump_under_a_ceiling_comes_back_down_to_where_it_began():
    ceiling = ((100.0, 150.0), (200.0, 20.0))  # under face at y = 160
    scene = _scene(_wall(ceiling), paths={"jump": _jump})
    _xs, ys, *_ = _her_path(scene, Plan(held=((0.0, ""),), presses=((0.0, "jump"),)))
    assert ys.min() >= 160.0 + SIZE[1] / 2 - 1e-6
    assert abs(ys[-1] - 200.0) < 1e-6


def test_a_jump_with_nothing_in_the_way_is_the_watched_path():
    scene = _scene(_wall(((700.0, 500.0), (20.0, 20.0))), paths={"jump": _jump})
    _xs, ys, *_ = _her_path(scene, Plan(held=((0.0, ""),), presses=((0.0, "jump"),)))
    free = _her_path(_scene(None, paths={"jump": _jump}), Plan(held=((0.0, ""),), presses=((0.0, "jump"),)))[1]
    assert np.allclose(ys, free)


def test_a_body_carried_on_by_its_going_keeps_none_of_it_into_a_wall():
    wall = ((200.0, 200.0), (40.0, 400.0))
    scene = _scene(_wall(wall))
    scene.pushes, scene.going = {"": (0.0, 0.0)}, (300.0, 50.0)
    _xs, _ys, _speeds, going, _last = _her_path(scene, Plan(held=((0.0, ""),)))
    assert going[0] == 0.0 and going[1] == 50.0


def _thing(number, kind, x, y, w=40.0, h=40.0, moved=False):
    return SimpleNamespace(number=number, kind=kind, x=x, y=y, w=w, h=h, moved=moved)


def _choosing(things, *, solid=(), stance="ignore", walls=(), cell=0.0):
    meetings = SimpleNamespace(solid_to=lambda kind: {k: 0.0 for k in solid})
    return SimpleNamespace(
        others=lambda: list(things), physics=SimpleNamespace(meetings=meetings), who=None,
        stance=lambda thing: stance,
        moves=SimpleNamespace(view_is_moving=False),
        way_through=AWayThrough(cell=cell, walls=set(walls)),
    )


def test_a_still_thing_of_a_kind_seen_to_stop_her_stops_her():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    block = _thing(2, 5, 200.0, 200.0)
    solids = _what_stops_her(_choosing([block], solid={5}), mine)
    assert solids is not None
    assert not solids.clear((100.0, 200.0), (200.0, 200.0))


def test_what_moves_is_weighed_where_it_will_be_not_held_still():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    assert _what_stops_her(_choosing([_thing(2, 5, 200.0, 200.0, moved=True)], solid={5}), mine) is None


def test_a_kind_never_seen_to_stop_her_does_not():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    assert _what_stops_her(_choosing([_thing(2, 6, 200.0, 200.0)], solid={5}), mine) is None


def test_what_is_worth_meeting_or_costs_her_is_weighed_not_stopped_at():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    for stance in ("meet", "avoid"):
        assert _what_stops_her(_choosing([_thing(2, 5, 200.0, 200.0)], solid={5}, stance=stance), mine) is None


def test_the_walls_her_way_round_has_found_stop_her():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    solids = _what_stops_her(_choosing([], walls={(5, 5)}, cell=40.0), mine)
    assert solids is not None
    assert not solids.clear((150.0, 220.0), (250.0, 220.0))
    assert solids.clear((150.0, 150.0), (250.0, 150.0))


def test_terrain_snapshot_does_not_duplicate_object_cells_or_survive_a_moving_view():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    choosing = _choosing([], walls={(5, 5)}, cell=40.0)
    choosing.way_through.see_blocking_objects([(80, 80, 120, 120)])
    solids = _what_stops_her(choosing, mine)
    assert solids.clear((60.0, 100.0), (140.0, 100.0))
    assert not solids.clear((150.0, 220.0), (250.0, 220.0))
    choosing.moves.view_is_moving = True
    assert _what_stops_her(choosing, mine) is None


def test_diagonal_motion_cannot_detour_around_an_obstacle_during_one_step():
    solids = SweptBoxes([((5.0, 5.0), (2.0, 2.0))], (2.0, 2.0))
    position, stopped = solids.slide((0.0, 0.0), (10.0, 10.0))
    np.testing.assert_allclose(position, (3.0, 3.0))
    assert stopped == {0, 1}


def test_three_dimensional_motion_preserves_tangential_components():
    solids = SweptBoxes([((5.0, 0.0, 0.0), (2.0, 50.0, 50.0))], (2.0, 2.0, 2.0))
    position, stopped = solids.slide((0.0, 0.0, 0.0), (9.0, 4.0, -7.0))
    np.testing.assert_allclose(position, (3.0, 4.0, -7.0))
    assert stopped == {0}


def test_the_held_input_cannot_cross_a_wall_before_a_new_plan_takes_effect():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    block = _thing(2, 5, 150.0, 200.0)
    choosing = _choosing([block], solid={5})
    choosing.mine, choosing.moves = mine, SimpleNamespace(shape=(600, 800))
    choosing.ways, choosing.held_now, choosing.response_s = {"right": (200.0, 0.0)}, "right", 0.5
    assert _the_scene(choosing, HORIZON_S).start == (120.0, 200.0)


def test_a_carried_forward_object_does_not_supply_current_collision_geometry():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    block = _thing(2, 5, 150.0, 200.0)
    choosing = _choosing([block], solid={5})
    choosing.at, block.seen = 2.0, 1.0
    assert _what_stops_her(choosing, mine) is None
    block.seen = choosing.at
    assert _what_stops_her(choosing, mine) is not None


def test_walking_off_witnessed_support_falls_to_the_next_surface():
    upper = ((100.0, 215.0), (120.0, 10.0))
    lower = ((400.0, 345.0), (750.0, 10.0))
    scene = _scene(_wall(upper, lower))
    scene.support_gravity = (0.0, 600.0)
    xs, ys, *_ = _her_path(scene, Plan(held=((0.0, "right"),)))
    assert (ys[xs < 170.0] == 200.0).all()
    assert (ys[xs > 170.0] > 200.0).all()
    assert ys[-1] == 330.0


def test_a_lateral_impulse_can_leave_support_with_gravity_in_any_orientation():
    start = np.array([100.0, 200.0])
    upper = (np.array([100.0, 215.0]), (120.0, 10.0))
    lower = (np.array([350.0, 290.0]), (600.0, 10.0))
    for axes in ([0, 1], [1, 0]):
        scene = _scene(_wall(*((center[axes], np.array(size)[axes]) for center, size in (upper, lower))),
                       start=tuple(start[axes]), paths={"impulse": lambda t: np.array([min(t, 0.5) * 240, 0.0])[axes]})
        scene.support_gravity = tuple(np.array([0.0, 600.0])[axes])
        coordinates = _her_path(scene, Plan(held=((0.0, ""),), presses=((0.0, "impulse"),)))[:2]
        assert coordinates[axes[0]][-1] == 220.0
        assert coordinates[axes[1]][0] == 200.0
        assert coordinates[axes[1]][-1] == 275.0


def test_a_measured_jump_does_not_add_gravity_a_second_time():
    floor = ((100.0, 215.0), (400.0, 10.0))
    scene = _scene(_wall(floor), paths={"jump": _jump})
    plan = Plan(held=((0.0, ""),), presses=((0.0, "jump"),))
    expected = _her_path(scene, plan)
    scene.support_gravity = (0.0, 600.0)

    np.testing.assert_array_equal(_her_path(scene, plan)[1], expected[1])


def test_a_nearby_box_does_not_establish_ground_support():
    mine = _thing(1, 0, 100.0, 180.0, *SIZE)
    floor = _thing(2, 5, 100.0, 215.0, 120.0, 10.0)
    choosing = _choosing([floor], solid={5})
    choosing.mine, choosing.moves = mine, SimpleNamespace(shape=(600, 800))
    choosing.ways = {"right": (200.0, 0.0)}
    choosing.physics.gravity = lambda _kind: (0.0, 600.0)
    assert _the_scene(choosing, HORIZON_S).support_gravity is None
    mine.y = 200.0
    assert _the_scene(choosing, HORIZON_S).support_gravity == (0.0, 600.0)


def test_an_obstructed_approach_uses_the_forecast_when_a_jump_makes_progress():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    ledge = _thing(2, 5, 165.0, 239.0, 26.0, 120.0)
    choosing = _choosing([ledge], solid={5})
    choosing.mine, choosing.moves = mine, SimpleNamespace(shape=(600, 800))
    choosing.ways = {"right": (120.0, 0.0), "left": (-120.0, 0.0)}
    choosing.lifts, choosing.press_paths, choosing.caution = ["jump"], lambda _: _jump, 1.0
    result = best_plan(choosing, "", (234.0, None))
    assert result.decides
    assert result.plan.first == "right"
    assert result.plan.presses
    assert result.ends_at[0] > ledge.x + ledge.w / 2 + mine.w / 2


def test_an_independent_press_cannot_be_planned_on_the_held_key():
    plans = plans_to_imagine(["", "up", "right"], ["up"], "")
    assert any(plan.first == "right" and plan.press_now() == "up" for plan in plans)
    assert all(key != plan.first for plan in plans for _, key in plan.presses)


def test_a_body_with_only_a_measured_press_can_forecast_its_clearance():
    mine = _thing(1, 0, 100.0, 200.0, *SIZE)
    ceiling = _thing(2, 5, 100.0, 161.0, 120.0, 10.0)
    choosing = _choosing([ceiling], solid={5})
    choosing.mine, choosing.moves = mine, SimpleNamespace(shape=(600, 800))
    choosing.ways, choosing.lifts, choosing.caution = {}, ["jump"], 1.0
    choosing.press_paths = lambda _: _jump
    scene = _the_scene(choosing, HORIZON_S)
    assert scene is not None
    _, heights, *_ = _her_path(scene, Plan(((0.0, ""),), ((0.0, "jump"),)))
    assert heights.min() == 176.0
    assert best_plan(choosing, "", (None, 176.0)) is not None
    choosing.press_paths = lambda _: None
    assert _the_scene(choosing, HORIZON_S) is None


def test_a_rejected_steering_forecast_cannot_authorize_its_secondary_press():
    state = SimpleNamespace(
        planned=SimpleNamespace(decides=True, plan=Plan(((0.0, "right"),), ((0.0, "up"),))),
        lifts=["up"], ways={}, danger=lambda _: 0.0,
    )
    assert _Choosing.a_press_that_clears(state, None, "right") == "up"
    assert _Choosing.a_press_that_clears(state, None, "") is None
