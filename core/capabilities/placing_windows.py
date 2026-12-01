"""Putting windows where they are wanted on a screen, and seeing where they went.

Her watching put her window and a video's side by side, and nothing else she did could place a window. Bryan, 29
November 2026: she should be able to "adjust her own window and the window of the thing to fit". This is that, for any
window and any place.

A window is moved through her Accessibility access, and is found there by where the window server says it is, since
several windows of one application can share a title or have none. An application can refuse a size, so where each
window went is read again afterwards and told as it is.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from core.capabilities.window_server import Window, window_of, windows
from core.runtime.wall_clock import monotonic_time

logger = logging.getLogger("Aura.PlacingWindows")

__all__ = ["Area", "her_window", "place", "the_window", "usable_area_holding", "went_there"]

#: A place on a screen, in points from its top left: left, top, width, height.
Area = tuple[float, float, float, float]
#: How far from where it was put a window may be and be there, in points: a title bar's shadow and rounding to a pixel.
NEAR_ENOUGH = 8.0
#: How long a window is given to come to rest, in seconds: windows are moved at once, and one that animates takes a moment.
COMES_TO_REST_S = 1.0


@dataclass(frozen=True)
class _Seen:
    """One window as her Accessibility access sees it."""

    element: Any
    title: str
    frame: Area


def usable_area_holding(left: float, top: float, width: float, height: float) -> Area:
    """The usable area (less the menu bar and the Dock) of the screen this place's centre is on, or of the main one."""
    from AppKit import NSScreen

    screens = list(NSScreen.screens())
    tallest = screens[0].frame().size.height  # the screen whose bottom left is the origin of the others
    middle_x, middle_y = left + width / 2, top + height / 2
    on = screens[0]
    for screen in screens:
        frame = screen.frame()
        its_top = tallest - (frame.origin.y + frame.size.height)
        if frame.origin.x <= middle_x < frame.origin.x + frame.size.width and its_top <= middle_y < its_top + frame.size.height:
            on = screen
            break
    usable = on.visibleFrame()
    return (usable.origin.x, tallest - (usable.origin.y + usable.size.height), usable.size.width, usable.size.height)


def her_window() -> Window | None:
    """Her own app's window on screen: the one titled with her name, of the process that is not a browser."""
    return next((one for one in windows() if one.layer == 0 and one.title == "Aura" and one.owner in ("Python", "Aura")), None)


def the_window(named: str) -> Window | None:
    """The window somebody means by ``named``: her own where it is empty or her name, the largest of the application of
    that name, or the front one whose title has those words."""
    wanted = " ".join(str(named or "").split()).casefold()
    if wanted in ("", "aura"):
        return her_window()
    found = window_of(named, on_screen_only=True)
    if found is not None:
        return found
    return next((one for one in windows() if one.layer == 0 and one.width >= 50 and one.height >= 50
                 and f" {wanted} " in f" {' '.join(one.title.split()).casefold()} "), None)


def _seen_by_accessibility(pid: int) -> list[_Seen]:
    from ApplicationServices import (
        AXUIElementCopyAttributeValue,
        AXUIElementCreateApplication,
        AXValueGetValue,
        kAXPositionAttribute,
        kAXSizeAttribute,
        kAXTitleAttribute,
        kAXValueCGPointType,
        kAXValueCGSizeType,
        kAXWindowsAttribute,
    )

    error, held = AXUIElementCopyAttributeValue(AXUIElementCreateApplication(pid), kAXWindowsAttribute, None)
    out = []
    for element in (held or []) if not error else []:
        _error, title = AXUIElementCopyAttributeValue(element, kAXTitleAttribute, None)
        at_error, at = AXUIElementCopyAttributeValue(element, kAXPositionAttribute, None)
        size_error, size = AXUIElementCopyAttributeValue(element, kAXSizeAttribute, None)
        if at_error or size_error or at is None or size is None:
            continue
        got_point, point = AXValueGetValue(at, kAXValueCGPointType, None)
        got_size, extent = AXValueGetValue(size, kAXValueCGSizeType, None)
        if got_point and got_size:
            out.append(_Seen(element, str(title or ""), (point.x, point.y, extent.width, extent.height)))
    return out


def _which(window: Window, seen: list[_Seen]) -> _Seen | None:
    """The one of ``seen`` that is ``window``: the one where it is, and by its title where none is."""
    here = (window.left, window.top, window.width, window.height)
    at = [one for one in seen if went_there(one.frame, here)]
    if len(at) == 1:
        return at[0]
    titled = [one for one in (at or seen) if window.title and one.title == window.title]
    return titled[0] if len(titled) == 1 else None


def place(window: Window, area: Area) -> bool:
    """Move and size ``window`` to ``area`` and raise it; False where it could not be told which it is, or was refused."""
    from ApplicationServices import (
        AXUIElementPerformAction,
        AXUIElementSetAttributeValue,
        AXValueCreate,
        kAXPositionAttribute,
        kAXRaiseAction,
        kAXSizeAttribute,
        kAXValueCGPointType,
        kAXValueCGSizeType,
    )
    from Quartz import CGPoint, CGSize

    found = _which(window, _seen_by_accessibility(window.pid))
    if found is None:
        logger.info("a window of %s could not be told apart, so it was not moved", window.owner)
        return False
    left, top, width, height = area
    moved = AXUIElementSetAttributeValue(found.element, kAXPositionAttribute, AXValueCreate(kAXValueCGPointType, CGPoint(left, top)))
    sized = AXUIElementSetAttributeValue(found.element, kAXSizeAttribute, AXValueCreate(kAXValueCGSizeType, CGSize(width, height)))
    AXUIElementPerformAction(found.element, kAXRaiseAction)
    return not moved and not sized


def went_there(is_at: Area, area: Area) -> bool:
    """Whether a window at ``is_at`` is where ``area`` is."""
    return all(abs(a - b) <= NEAR_ENOUGH for a, b in zip(is_at, area, strict=True))


def where_it_is(window: Window, area: Area) -> Area | None:
    """Where ``window`` is once it has come to rest or its time is up, or None where it is not on screen. Not on the
    event loop."""
    ends = monotonic_time() + COMES_TO_REST_S
    while True:
        now = next((one for one in windows() if one.number == window.number), None)
        at = (now.left, now.top, now.width, now.height) if now is not None else None
        if (at is not None and went_there(at, area)) or monotonic_time() >= ends:
            return at
        time.sleep(0.05)
