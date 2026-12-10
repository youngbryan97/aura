from types import SimpleNamespace

import pytest

from core.agency.which_one_answers_to_her import WhichIsHers


def _played(*, counter_moves=True, synchronized=True, continuous_scene=True, same_speed=True,
            newcomer=False, reborn=False):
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
    at = 8.5 if newcomer else 4.5
    moves = SimpleNamespace(things={
        n: SimpleNamespace(number=n, seen=at, born=3.5 if reborn and n == 2 else 0., kind=n, moved=True)
        for n in (1, 2)
    })
    if newcomer:
        reading = hers._by_thing[3]
        for key, began in (("", 5.), ("drive", 6.), ("", 7.), ("drive", 8.)):
            for step in (.24, .28, .32, .36):
                reading.add(key, 160. if key else 0., 0., press=began, when=began + step,
                            position=(100. + (15. * step if key else 0.), 200.))
        moves.things[3] = SimpleNamespace(number=3, seen=at, born=5., kind=3, moved=True)
    if not continuous_scene:
        hers._new_screen_at = 4.25
    hers._decide(moves, at)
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


def test_a_new_track_does_not_invalidate_the_existing_pair():
    hers = _played(newcomer=True)
    observation, = hers.joint_control
    assert observation.bodies == (1, 2)
    assert hers.number is None


def test_reusing_an_identity_cannot_reuse_the_previous_tracks_trials():
    assert _played(reborn=True).joint_control == ()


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
