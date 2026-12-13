"""A native drag can fail partway through, without leaving a synthetic press held."""
from __future__ import annotations

import pytest

from core.capabilities import window_server

_POST_DRAG = window_server.post_drag_delivery
_PATH = [(10.0, 20.0), (20.0, 30.0), (30.0, 40.0)]


class _Quartz:
    kCGEventMouseMoved = "move"
    kCGEventLeftMouseDown = "down"
    kCGEventLeftMouseDragged = "drag"
    kCGEventLeftMouseUp = "up"
    kCGMouseButtonLeft = "left"
    kCGMouseEventClickState = "click count"
    kCGHIDEventTap = "HID"

    def __init__(self, *, allocation_failure: str = "", fail_later_releases: bool = False, post_failure: str = "") -> None:
        self.allocation_failure = allocation_failure
        self.fail_later_releases = fail_later_releases
        self.post_failure = post_failure
        self.release_allocated = False
        self.posted = []

    def CGEventCreateMouseEvent(self, _source, kind, point, _button):  # noqa: N802
        if kind == self.allocation_failure:
            return None
        if kind == "up":
            if self.release_allocated and self.fail_later_releases:
                return None
            self.release_allocated = True
        return [kind, point]

    def CGEventSetLocation(self, event, point):  # noqa: N802
        event[1] = point

    def CGEventSetFlags(self, _event, _flags):  # noqa: N802
        return None

    def CGEventSetIntegerValueField(self, _event, _field, _value):  # noqa: N802
        pass

    def CGEventPost(self, _tap, event):  # noqa: N802
        self.posted.append(tuple(event))
        if event[0] == self.post_failure:
            self.post_failure = ""
            raise ValueError("the window server did not acknowledge the post")


@pytest.mark.parametrize("fail_later_releases", [False, True])
def test_a_missing_motion_event_releases_the_press(monkeypatch, fail_later_releases):
    quartz = _Quartz(allocation_failure="drag", fail_later_releases=fail_later_releases)
    posted = []
    monkeypatch.setattr(window_server, "_quartz", lambda: quartz)
    monkeypatch.setattr(window_server, "her_hands_posted", lambda: posted.append(True))

    assert _POST_DRAG(_PATH, between_s=0.0) is window_server.DragDelivery.INTERRUPTED
    assert quartz.posted == [("move", _PATH[0]), ("down", _PATH[0]), ("up", _PATH[0])]
    assert posted == [True]


def test_a_press_requires_a_reserved_release(monkeypatch):
    quartz = _Quartz(allocation_failure="up")
    monkeypatch.setattr(window_server, "_quartz", lambda: quartz)
    assert _POST_DRAG(_PATH, between_s=0.0) is window_server.DragDelivery.NOT_STARTED
    assert quartz.posted == []


def test_an_unacknowledged_press_is_released(monkeypatch):
    quartz = _Quartz(post_failure="down")
    monkeypatch.setattr(window_server, "_quartz", lambda: quartz)
    assert _POST_DRAG(_PATH, between_s=0.0) is window_server.DragDelivery.INTERRUPTED
    assert quartz.posted == [("move", _PATH[0]), ("down", _PATH[0]), ("up", _PATH[0])]
