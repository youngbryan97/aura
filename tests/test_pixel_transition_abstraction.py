"""Acquire an observed visual representation without world or control labels."""

from dataclasses import replace
import hashlib
from types import SimpleNamespace

import numpy as np

from core.agency.measure_pixel_transitions import discover_pixel_transition_abstraction
from core.agency.pixels_inside_control_trials import FrozenPixelFrame, PixelPress, ScheduledPixelPress
from core.agency.searching_before_a_body_is_known import _observed_trace_summary


def _frame(sequence, at, level):
    image = np.full((24, 24, 3), 8, dtype=np.uint8)
    image[:6, :6, 0] = level
    # An unrelated part of the image changes on every capture.
    image[-1, -1, 2] = sequence
    pixels = image.tobytes()
    return FrozenPixelFrame("instrument", 1, sequence, at, at, at, "screenshot-bracket", 24, 24,
                            pixels, hashlib.sha256(pixels).hexdigest())


def _trials():
    trials = []
    for index, (cohort, key) in enumerate(
        (cohort, key) for cohort in ("discovery", "confirmation") for key in ("red", "blue", "red", "blue")
    ):
        at = 2.0 + index
        trials.append(PixelPress(
            ScheduledPixelPress(index, key, cohort), at + .1, at + .11, at + .5, at + .51, at - .01,
            _frame(2 * index + 1, at, 8), _frame(2 * index + 2, at + .25, 248 if key == "red" else 8),
        ))
    return trials


def test_a_visual_layout_is_learned_from_discovery_and_kept_for_confirmation():
    trials = _trials()
    evidence = discover_pixel_transition_abstraction(trials[0].before, trials)
    assert evidence["status"] == "supported"
    assert evidence["confirmed_trials"] == 4 and not evidence["unsupported_trials"]
    assert evidence["exact_observed_states"] == 16
    assert list(evidence["regions"].values()) == [(0, 0, 6, 6, 0)]
    assert evidence["repeated_discovery_transitions"] == 2
    ground = evidence["grounded"]
    assert len(ground["observed_state_signatures"]) == 2
    assert ground["model"]["observed_state_actions"] == 2
    assert ground["status"] == "unresolved"
    live = _observed_trace_summary(SimpleNamespace(trials=trials))
    assert live["observed_states"] == 2 and live["abstraction"]["receipt_sha256"] == evidence["receipt_sha256"]


def test_a_changed_confirmation_refutes_the_frozen_projection():
    trials = _trials()
    original = discover_pixel_transition_abstraction(trials[0].before, trials)
    last = trials[-2]  # a red input on the confirmation cohort
    frame = last.after
    trials[-2] = replace(last, after=_frame(frame.sequence, frame.lower, 8))
    result = discover_pixel_transition_abstraction(trials[0].before, trials)
    assert result["regions"] == original["regions"]
    assert result["status"] == "refuted" and "grounded" not in result
    assert result["counterexample"]["predicted"] != result["counterexample"]["observed"]
    live = _observed_trace_summary(SimpleNamespace(trials=trials))
    assert live["observed_states"] == result["exact_observed_states"]


def test_an_unseen_state_needs_a_new_observation():
    trials = _trials()
    last = trials[-1]
    frame = last.before
    trials[-1] = replace(last, before=_frame(frame.sequence, frame.lower, 128))
    evidence = discover_pixel_transition_abstraction(trials[0].before, trials)
    assert evidence["status"] == "unresolved" and evidence["unsupported_trials"] == 1
    assert "grounded" not in evidence
    assert discover_pixel_transition_abstraction(trials[0].before, trials[:4])["reason"] == "independent_cohorts_required"
