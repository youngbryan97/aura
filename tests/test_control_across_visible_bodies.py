from types import SimpleNamespace

import pytest

from core.agency.which_one_answers_to_her import WhichIsHers


def _played(*, counter_moves=True, synchronized=True, continuous_scene=True, same_speed=True):
    hers = WhichIsHers()
    for index, (key, began) in enumerate((("", 1.), ("drive", 2.), ("", 3.), ("drive", 4.))):
        for number, sign in ((1, 1.), (2, -1. if counter_moves else 1.)):
            reading = hers._by_thing[number]
            skew = .05 if number == 2 and not synchronized else 0.
            for step in (.24, .28, .32, .36):
                speed = sign * 80. if key else 0.
                if not same_speed and number == 2:
                    speed *= .5
                reading.add(key, speed, 0., press=began, when=began + step + skew,
                            position=(90. + sign * (10. * index if key else 0.), 100.))
    moves = SimpleNamespace(things={
        n: SimpleNamespace(number=n, seen=4.5, born=0., kind=n, moved=True) for n in (1, 2)
    })
    if not continuous_scene:
        hers._new_screen_at = 4.25
    hers._decide(moves, 4.5)
    return hers


def test_pixel_control_keeps_a_shared_response_without_selecting_an_owner():
    hers = _played(same_speed=False)
    observation, = hers.joint_control
    assert observation.key == "drive"
    assert observation.bodies == (1, 2)
    assert observation.neutral_trials == (1., 3.)
    assert observation.active_trials == (2., 4.)
    assert hers.number is None


@pytest.mark.parametrize("broken", ("counter_moves", "synchronized", "continuous_scene"))
def test_joint_response_requires_current_simultaneous_relative_motion(broken):
    assert _played(**{broken: False}).joint_control == ()


def test_delivered_input_and_current_observations_feed_the_joint_measurement():
    hers = WhichIsHers()
    bodies = {n: SimpleNamespace(number=n, x=x, y=100., w=14., h=14., vx=0., vy=0.,
                                 seen=0., born=0., kind=n, moved=True) for n, x in ((1, 80.), (2, 250.))}
    moves = SimpleNamespace(things=bodies)
    for key, began in (("", 1.), ("drive", 2.), ("", 3.), ("drive", 4.)):
        hers.holding(key, began, trying=True)
        for offset in (.24, .30, .36, .42):
            at = began + offset
            for number, body in bodies.items():
                body.vx = (80. if number == 1 else -80.) if key else 0.
                body.x += body.vx * .06
                body.seen = at
            hers.saw(moves, [], at)
    observation, = hers.joint_control
    assert observation.bodies == (1, 2)
    assert hers.number is None
    hers.numbered_afresh()
    assert not hers.joint_control
