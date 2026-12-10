from tools.measure_playing_as_it_happens import _run_measurements


def test_a_reset_round_does_not_erase_the_recorded_score_or_observations():
    tally = {"state": "play", "score": 2, "ended": [{"score": 45}]}
    stretches = [{"pictures": 501, "observations": {"pixels": 501}},
                 {"pictures": 99, "observations": {"pixels": 90, "drawing": 9}}]
    assert _run_measurements(tally, stretches, 60.0) == {
        "score": 47, "completed_score": 45, "fps": 10.0,
        "observations": {"pixels": 591, "drawing": 9},
    }


def test_a_finished_round_is_counted_once_without_inventing_camera_samples():
    tally = {"state": "over", "score": 15, "ended": [{"score": 15}]}
    result = _run_measurements(tally, [{}], 30.0)
    assert result == {"score": 15, "completed_score": 15, "fps": None, "observations": {}}
