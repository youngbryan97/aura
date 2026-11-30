"""Her boot screen is one surface lit by her mark, and it says how her start stands as it is.

Bryan, 29 November 2026: "can we polish this boot screen ... Attention to detail and taste should matter here", and "also
the ugly borders on the launcher too". Each thing found wrong with it is held here. How it looks was judged from the
window itself, drawn to a picture in each of its states.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SWIFT = (Path(__file__).resolve().parents[1] / "scripts" / "AuraLauncher.swift").read_text(encoding="utf-8")


def _between(start: str, end: str) -> str:
    return SWIFT.split(start, 1)[1].split(end, 1)[0]


WINDOW = _between("private func buildWindow() {", "private func resolvePythonExecutable(")
BUTTONS = _between("private final class CapsuleButton: NSButton {", "/// A borderless panel that is still allowed to hold keyboard focus.")
METER = _between("private final class PixelMeterView: NSView {", "private final class PhaseLineView: NSView {")


def test_nothing_behind_the_window_shows_through_it():
    # It was glass that blended with what was behind the window, so whatever the person had open was a smear across it.
    assert "NSVisualEffectView" not in WINDOW and "behindWindow" not in WINDOW
    assert "LauncherBackgroundView(frame: frame)" in WINDOW


def test_it_is_not_panels_in_panels_and_nothing_has_a_border():
    assert not re.search(r"\w+Panel = NSView\(\)|\w+Card = NSView\(\)|\w+Tray = NSView\(\)", WINDOW)
    for part in (WINDOW, BUTTONS):
        assert "borderColor" not in part
        assert not re.search(r"borderWidth = (?!0\b)", part)


def test_her_light_is_round_and_has_the_middle_her_mark_has():
    light = _between("private final class SigilLightView: NSView {", "/// How far her start has come")
    assert "light.type = .radial" in light and "transform.scale" not in light
    for axis in ("X", "Y"):
        assert f"sigilLight.center{axis}Anchor.constraint(equalTo: iconPlate.center{axis}Anchor)" in WINDOW


def test_what_it_is_doing_sits_in_the_middle_of_its_line():
    assert "private var phaseBadge: PhaseLineView!" in SWIFT
    line = _between("private final class PhaseLineView: NSView {", "/// Scanline-cut wordmark")
    assert "label.centerYAnchor.constraint(equalTo: centerYAnchor)" in line


def test_the_meter_and_her_mark_keep_their_places_as_the_words_change():
    assert "progressIndicator.bottomAnchor.constraint(equalTo: openDesktopButton.topAnchor" in WINDOW
    assert "iconPlate.centerYAnchor.constraint(equalTo: stage.centerYAnchor)" in WINDOW


def test_a_start_that_was_refused_or_failed_does_not_look_as_though_it_were_coming_along():
    refused = _between("private func renderBootBlocked(", "private func renderPendingLaunch(")
    assert "progress: 0.0" in refused and "progress: 100" not in refused
    assert "progressIndicator.isStopped = isStopped" in SWIFT and "badgeStyle == .rose" in SWIFT
    assert "let isDone = whole >= count || isStopped" in METER, "nothing blinks as if it were being filled"


def test_the_meter_says_how_far_it_is_to_a_screen_reader():
    assert "setAccessibilityRole(.progressIndicator)" in METER and "setAccessibilityValue(Int(progress.rounded()))" in METER


def test_everything_that_moves_keeps_still_where_less_motion_is_asked_for():
    assert "accessibilityDisplayShouldReduceMotion" in SWIFT
    mark = _between("private final class AuraSigilView: NSView {", "private final class CapsuleButton: NSButton {")
    assert "where !motionIsReduced" in mark and "if !motionIsReduced {\n            somaLayer.add(fire" in mark
    for part in (METER, _between("private final class SigilLightView: NSView {", "/// How far her start has come")):
        assert part.index("guard !motionIsReduced") < part.index(".repeatCount = .infinity")


def test_somebody_using_the_keyboard_can_see_where_they_are():
    assert "focusRingType = .none" not in BUTTONS and BUTTONS.count("drawFocusRingMask()") == 2


def test_it_says_nothing_about_a_model_she_does_not_run():
    assert "32B lane" not in SWIFT
