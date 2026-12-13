"""The window server, asked directly, from inside the process.

Everything a loop acting on an application needs to know about its window is
already known to the window server: where the window is, which process owns
it, what is drawn in it, and what sits in front of it. It was being asked
through AppleScript and a `screencapture` subprocess. Spawning either costs
about a third of a second before any work is done, every glance left a picture
of the person's screen on disk that then had to be deleted under governance,
and a question about an application that was not running waited out a
timeout. Measured 2026-09-17: fourteen seconds of every cycle were the window's
bounds, asked of System Events about a process that did not exist.

Here the same questions take milliseconds and leave nothing behind:

* :func:`windows` and :func:`window_of` read the window list.
* :func:`capture` takes the pixels of ONE window by its number, so a window
  sitting over hers does not end up in the picture of hers.
* :func:`post_keys` delivers keystrokes to the process that owns a window
  rather than to whatever happens to be in front, which is the difference
  between a key with an address and a key without one.

Nothing here knows what any application is for. Every function answers for
any window on the machine, and every one of them returns an empty answer
rather than raising when the window server cannot be reached, because a
missing answer is something the caller can reason about and an exception in
the middle of an act is not.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

logger = logging.getLogger("Aura.WindowServer")

__all__ = [
    "DragDelivery",
    "Window",
    "capture",
    "display_bounds",
    "front_owner",
    "key_code",
    "pixels_per_line",
    "post_chord",
    "post_click",
    "post_drag",
    "post_drag_delivery",
    "post_keys",
    "post_scroll",
    "post_text",
    "window_of",
    "windows",
]

#: Keys by the name a person uses, as the virtual key codes the keyboard sends.
#: Named keys only; a printable character is typed, not pressed.
_KEY_CODES: dict[str, int] = {
    "return": 36, "enter": 36, "tab": 48, "space": 49, "delete": 51,
    "backspace": 51, "escape": 53, "esc": 53,
    "left": 123, "right": 124, "down": 125, "up": 126,
    "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
}


def key_code(name: str) -> int | None:
    """The virtual key code for a named key, or None for a key with no name."""
    return _KEY_CODES.get(str(name or "").strip().lower())


def cliclick_point(point: tuple[int, int]) -> str:
    """Encode a global point without interpreting a negative axis as relative movement."""
    return ",".join(f"={axis}" if axis < 0 else str(axis) for axis in point)


def drag_waypoints(start: tuple[int, int], end: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    """Integer waypoints on the segment for adapters that cannot post fractional positions."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    steps = math.gcd(dx, dy)
    if steps < 2:
        return (end,)
    middle = steps // 2
    return ((start[0] + middle * (dx // steps), start[1] + middle * (dy // steps)), end)


@dataclass(frozen=True)
class Window:
    """One window as the window server reports it. Pixels are points."""

    number: int
    owner: str
    pid: int
    title: str
    left: float
    top: float
    width: float
    height: float
    layer: int
    on_screen: bool

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return (int(self.left), int(self.top), int(self.width), int(self.height))

    @property
    def area(self) -> float:
        return self.width * self.height


def _quartz() -> Any:
    try:
        import Quartz  # noqa: PLC0415

        return Quartz
    # not a failure: the module is optional here, and its absence is the answer.
    except ImportError:
        return None


def display_bounds() -> tuple[tuple[float, float, float, float], ...]:
    """Active displays in Quartz global points, with the primary display first."""
    quartz = _quartz()
    if quartz is None:
        return ()
    try:
        error, _, count = quartz.CGGetActiveDisplayList(0, None, None)
        if error or not count:
            return ()
        error, displays, count = quartz.CGGetActiveDisplayList(count, None, None)
        if error:
            return ()
        primary = quartz.CGMainDisplayID()
        bounds = []
        for display in sorted(displays[:count], key=lambda display: display != primary):
            rect = quartz.CGDisplayBounds(display)
            frame = (rect.origin.x, rect.origin.y, rect.size.width, rect.size.height)
            if not all(map(math.isfinite, frame)) or frame[2] <= 0 or frame[3] <= 0:
                continue
            bounds.append(frame)
        return tuple(bounds)
    except (AttributeError, RuntimeError, TypeError, ValueError) as why:
        logger.debug("the active display bounds could not be read: %s", why)
        return ()


def windows(*, on_screen_only: bool = True) -> tuple[Window, ...]:
    """Every window the window server will describe, front to back."""
    quartz = _quartz()
    if quartz is None:
        return ()
    option = (
        quartz.kCGWindowListOptionOnScreenOnly
        if on_screen_only
        else quartz.kCGWindowListOptionAll
    )
    try:
        listed = quartz.CGWindowListCopyWindowInfo(option, quartz.kCGNullWindowID) or []
    except (AttributeError, RuntimeError, TypeError, ValueError) as why:
        logger.debug("the window server did not answer: %s", why)
        return ()
    found: list[Window] = []
    for one in listed:
        try:
            box = one.get("kCGWindowBounds") or {}
            found.append(
                Window(
                    number=int(one.get("kCGWindowNumber", 0) or 0),
                    owner=str(one.get("kCGWindowOwnerName", "") or ""),
                    pid=int(one.get("kCGWindowOwnerPID", 0) or 0),
                    title=str(one.get("kCGWindowName", "") or ""),
                    left=float(box.get("X", 0.0)),
                    top=float(box.get("Y", 0.0)),
                    width=float(box.get("Width", 0.0)),
                    height=float(box.get("Height", 0.0)),
                    layer=int(one.get("kCGWindowLayer", 0) or 0),
                    on_screen=bool(one.get("kCGWindowIsOnscreen", False)),
                )
            )
        except (AttributeError, TypeError, ValueError):
            continue
    return tuple(found)


def _folded(name: str) -> str:
    return " ".join(str(name or "").replace(".app", "").split()).casefold()


def _names_the_owner(wanted: str, owner: str) -> int:
    """How closely a name somebody used names a window's owner. 0 is not at all.

    A person says "2048" or "Chrome" and the window server says "2048 Game" or
    "Google Chrome". The name an application calls itself is rarely the name it
    is called by, so a whole-word containment either way counts, with the exact
    name preferred when there is one.
    """
    asked, owned = _folded(wanted), _folded(owner)
    if not asked or not owned:
        return 0
    if asked == owned:
        return 3
    if f" {asked} " in f" {owned} " or f" {owned} " in f" {asked} ":
        return 2
    return 0


def window_of(app: str, *, on_screen_only: bool = False) -> Window | None:
    """The main window of the application someone named, or None.

    Ordinary windows only, and the largest of the best-named owner's, because
    an application's toolbars, sheets and hidden helper windows are windows
    too and none of them is the thing a person means.
    """
    best: tuple[int, int, float, Window] | None = None
    for one in windows(on_screen_only=on_screen_only):
        if one.layer != 0 or one.width < 50 or one.height < 50:
            continue
        match = _names_the_owner(app, one.owner)
        if not match:
            continue
        key = (match, int(one.on_screen), one.area, one)
        if best is None or key[:3] > best[:3]:
            best = key
    return best[3] if best else None


def front_owner() -> str:
    """Whose ordinary window is in front of every other ordinary window."""
    for one in windows(on_screen_only=True):
        if one.layer == 0 and one.owner and one.width >= 50 and one.height >= 50:
            return one.owner
    return ""


def capture(window: Window) -> Any:
    """The pixels of one window as a BGR array, or None.

    Taken by window number, so whatever is drawn over the window is not in the
    picture. A rectangle of the display is a different question: it answers
    with whatever happens to be on top, which is how a reading of her game
    once came back full of another application's headlines.
    """
    quartz = _quartz()
    if quartz is None or window is None:
        return None
    try:
        import numpy as np  # noqa: PLC0415

        image = quartz.CGWindowListCreateImage(
            quartz.CGRectNull,
            quartz.kCGWindowListOptionIncludingWindow,
            int(window.number),
            quartz.kCGWindowImageBoundsIgnoreFraming
            | quartz.kCGWindowImageNominalResolution,
        )
        if image is None:
            return None
        wide = int(quartz.CGImageGetWidth(image))
        tall = int(quartz.CGImageGetHeight(image))
        if wide < 2 or tall < 2:
            return None
        per_row = int(quartz.CGImageGetBytesPerRow(image))
        raw = quartz.CGDataProviderCopyData(quartz.CGImageGetDataProvider(image))
        # Read through a view, never bytes(raw): PyObjC's bytes() of the data kept every copy it made, a whole frame
        # per look. LIVE 21 November 2026 her process grew 2.6 GB over one seven-minute game, and a probe measured
        # 5.83 MB kept per capture that way and none through a view. The array returned below is a copy, so nothing
        # keeps the data once it is read.
        pixels = np.frombuffer(memoryview(raw), dtype=np.uint8)
        pixels = pixels[: per_row * tall].reshape(tall, per_row)[:, : wide * 4]
        pixels = pixels.reshape(tall, wide, 4)
        info = int(quartz.CGImageGetBitmapInfo(image))
        little = (info & quartz.kCGBitmapByteOrderMask) == quartz.kCGBitmapByteOrder32Little
        alpha = int(quartz.CGImageGetAlphaInfo(image))
        alpha_first = alpha in (
            quartz.kCGImageAlphaPremultipliedFirst,
            quartz.kCGImageAlphaFirst,
            quartz.kCGImageAlphaNoneSkipFirst,
        )
        if little and alpha_first:
            return np.ascontiguousarray(pixels[:, :, :3])  # BGRA
        if not little and alpha_first:
            return np.ascontiguousarray(pixels[:, :, [3, 2, 1]])  # ARGB
        return np.ascontiguousarray(pixels[:, :, [2, 1, 0]])  # RGBA
    except (AttributeError, RuntimeError, TypeError, ValueError, ImportError) as why:
        logger.debug("could not take the pixels of window %s: %s", getattr(window, "number", "?"), why)
        return None


#: What a keyboard's arrow keys carry and a key made from its code alone does
#: not: they sit on the numeric pad and the function layer. Some applications
#: read an arrow by those, and a synthetic one without them is a key they do
#: not recognise as an arrow.
_ARROW_FLAGS = 0x00200000 | 0x00800000
_ARROWS = frozenset({"up", "down", "left", "right"})


#: What a key carries while each of these is held with it, by the names a shortcut is written with.
_CARRIED_WITH = {
    "command": 0x00100000, "cmd": 0x00100000, "shift": 0x00020000, "option": 0x00080000, "alt": 0x00080000,
    "control": 0x00040000, "ctrl": 0x00040000,
}
#: How many of a keyboard's key positions print a character: the codes below the named keys'.
_PRINTING_CODES = 51


def _carrying(quartz: Any, event: Any, flags: int = 0) -> Any:
    """``event``, carrying the keys named in ``flags`` held with it and no others.

    An event made without saying so carries whatever is held on the keyboard when it is made. LIVE 13 December 2026
    something lay on the Command key from 12:54: the "24" she typed for the other player's strength went as two
    shortcuts and the field kept its 4, and a click posted in a window of a test's own came as a Command-click."""
    if event is not None:
        quartz.CGEventSetFlags(event, flags)
    return event


def _key_event(quartz: Any, name: str, code: int, down: bool, flags: int = 0) -> Any:
    arrow = _ARROW_FLAGS if str(name or "").strip().lower() in _ARROWS else 0
    return _carrying(quartz, quartz.CGEventCreateKeyboardEvent(None, code, down), flags | arrow)


def _code_that_prints(quartz: Any, character: str) -> int | None:
    """The key that prints ``character`` on the keyboard layout in use, with nothing held; None where no key does."""
    for code in range(_PRINTING_CODES):
        event = _carrying(quartz, quartz.CGEventCreateKeyboardEvent(None, code, True))
        if quartz.CGEventKeyboardGetUnicodeString(event, 4, None, None)[1] == character:
            return code
    return None


def post_chord(key: str, held: Sequence[str] = ()) -> bool:
    """One press of ``key``, a named key or a character, with ``held`` held with it and nothing else, whatever is held
    on the keyboard. It goes to what is in front, as a person's does. False where it was not sent, for the caller to
    send it another way."""
    quartz = _quartz()
    name = str(key or "").strip().lower()
    if quartz is None or not name or any(one not in _CARRIED_WITH for one in held):
        return False
    flags = 0
    for one in held:
        flags |= _CARRIED_WITH[one]
    try:
        code = key_code(name)
        if code is None:
            code = _code_that_prints(quartz, name)
        if code is None:
            return False
        events = [_key_event(quartz, name, code, down, flags) for down in (True, False)]
        if any(event is None for event in events):
            return False
        for event in events:
            quartz.CGEventPost(quartz.kCGHIDEventTap, event)
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as why:
        logger.info("%s was not posted: %s", "+".join([*held, name]), why)
        return False
    her_hands_posted()
    return True


def post_text(text: str) -> bool:
    """``text`` typed where typing goes, a character at a time, each carrying itself and no key held on the keyboard.
    False where none of it was sent, for the caller to type it another way."""
    quartz = _quartz()
    if quartz is None or not text or not text.isprintable():
        return False
    try:
        events = []
        for character in text:
            for down in (True, False):
                event = _carrying(quartz, quartz.CGEventCreateKeyboardEvent(None, 0, down))
                if event is None:
                    return False
                # A character past the first 65,536 is two of the units an event counts by.
                quartz.CGEventKeyboardSetUnicodeString(event, len(character.encode("utf-16-le")) // 2, character)
                events.append(event)
        for event in events:
            quartz.CGEventPost(quartz.kCGHIDEventTap, event)
    except (AttributeError, RuntimeError, TypeError, ValueError) as why:
        logger.info("%d character(s) were not typed: %s", len(text), why)
        return False
    her_hands_posted()
    return True


def type_keys(keys: Sequence[str], *, between_s: float = 0.0) -> int:
    """Send named keys the way a keyboard does. Returns how many were sent.

    Into the stream typing goes into, so they reach whatever is in front and
    nothing else. The caller makes sure what is in front is what it means to
    type into; an application that ignores keys addressed to it still takes
    these, as it takes a person's.
    """
    quartz = _quartz()
    if quartz is None:
        return 0
    sent = 0
    for name in keys:
        code = key_code(name)
        if code is None:
            break
        try:
            quartz.CGEventPost(quartz.kCGHIDEventTap, _key_event(quartz, name, code, True))
            quartz.CGEventPost(quartz.kCGHIDEventTap, _key_event(quartz, name, code, False))
        except (AttributeError, RuntimeError, TypeError, ValueError) as why:
            logger.debug("a key did not go: %s", why)
            break
        sent += 1
        if between_s > 0.0 and sent < len(keys):
            time.sleep(between_s)
    return sent


#: When her own hands last posted an event, on the monotonic clock.
_HER_OWN_LAST = [0.0]


def her_hands_posted() -> None:
    """Note that her own hands just posted an input event."""
    _HER_OWN_LAST[0] = time.monotonic()


def post_click(x: float, y: float, button: str = "left") -> bool:
    """A click at a point of the display, posted where a mouse posts it: the pointer moved there, then pressed and let
    go, each a single click. False where Quartz is not here or would not take it, for the caller to click another way.

    From her own process, in a millisecond. Each click of hers had started cliclick as a process of its own: in game 6
    of 5 December 2026 her 338 clicks took a median of 0.95 s and 384 s in all, and a sample of her process that
    morning caught a thread of hers forking it."""
    quartz = _quartz()
    if quartz is None:
        return False
    return _post_click(quartz, float(x), float(y), button)


def _post_click(quartz: Any, x: float, y: float, button: str) -> bool:
    right = button == "right"
    which = quartz.kCGMouseButtonRight if right else quartz.kCGMouseButtonLeft
    kinds = (quartz.kCGEventMouseMoved,
             quartz.kCGEventRightMouseDown if right else quartz.kCGEventLeftMouseDown,
             quartz.kCGEventRightMouseUp if right else quartz.kCGEventLeftMouseUp)
    try:
        events = [_carrying(quartz, quartz.CGEventCreateMouseEvent(None, kind, (x, y), which)) for kind in kinds]
        if any(event is None for event in events):
            return False
        for event in events[1:]:
            # One click each, said so: two of hers on one square in quick succession are two clicks, not a double one.
            quartz.CGEventSetIntegerValueField(event, quartz.kCGMouseEventClickState, 1)
        for event in events:
            quartz.CGEventPost(quartz.kCGHIDEventTap, event)
    except (AttributeError, RuntimeError, TypeError, ValueError) as why:
        logger.info("a click was not posted at (%.0f, %.0f): %s", x, y, why)
        return False
    her_hands_posted()
    return True


def seconds_since_someone_touched_it() -> float:
    """Seconds since a person last used the keyboard or the mouse, as the hardware reports it.

    The hardware counts her own posted events as input too, so right after
    she pressed something it reads nought and she would wait on herself.
    Where the latest input could have been hers, nobody else has touched it
    since, and that reads as nobody there. Infinite where it cannot be read.
    """
    quartz = _quartz()
    if quartz is None:
        return float("inf")
    try:
        idle = float(
            quartz.CGEventSourceSecondsSinceLastEventType(
                quartz.kCGEventSourceStateHIDSystemState, quartz.kCGAnyInputEventType
            )
        )
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return float("inf")
    if _HER_OWN_LAST[0] and time.monotonic() - _HER_OWN_LAST[0] <= idle + 0.05:
        return float("inf")
    return idle


def owns_the_front(app: str) -> bool:
    """Whether the ordinary window in front belongs to the application someone named."""
    front = front_owner()
    return bool(front) and _names_the_owner(app, front) > 0


def post_keys(pid: int, keys: Sequence[str], *, between_s: float = 0.0) -> int:
    """Send named keys to one process. Returns how many were sent.

    Addressed to the process, so a key goes to the application it was meant
    for whatever is in front, and the person can keep using the rest of the
    machine while it happens. A key with no known code stops the batch there,
    because a sequence with a hole in it is a different sequence.
    """
    quartz = _quartz()
    if quartz is None or int(pid or 0) <= 0:
        return 0
    sent = 0
    for name in keys:
        code = key_code(name)
        if code is None:
            break
        try:
            quartz.CGEventPostToPid(int(pid), _key_event(quartz, name, code, True))
            quartz.CGEventPostToPid(int(pid), _key_event(quartz, name, code, False))
        except (AttributeError, RuntimeError, TypeError, ValueError) as why:
            logger.debug("a key to %s did not go: %s", pid, why)
            break
        sent += 1
        if between_s > 0.0 and sent < len(keys):
            time.sleep(between_s)
    return sent


def pixels_per_line() -> float:
    """How many pixels the system scrolls for one line of a scroll wheel, as its event source says; 0.0 where it
    cannot be asked."""
    quartz = _quartz()
    if quartz is None:
        return 0.0
    try:
        source = quartz.CGEventSourceCreate(quartz.kCGEventSourceStateHIDSystemState)
        return float(quartz.CGEventSourceGetPixelsPerLine(source))
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return 0.0


class DragDelivery(Enum):
    NOT_STARTED = "not_started"
    INTERRUPTED = "interrupted"
    POSTED = "posted"


def post_drag(path: Sequence[tuple[float, float]], *, between_s: float) -> bool:
    """Whether Quartz posted the entire drag."""
    return post_drag_delivery(path, between_s=between_s) is DragDelivery.POSTED


def post_drag_delivery(path: Sequence[tuple[float, float]], *, between_s: float) -> DragDelivery:
    """A drag along ``path``, posted where a mouse posts it: pressed at its first point, carried through every point
    after it, one each ``between_s``, and let go at its last. An interrupted drag may already have affected its
    destination and needs a fresh observation before another attempt.

    A drag of three points (down, the middle, up) is a jump to an application that follows the pointer while the
    button is held: a slider or a piece carried across a board sees it nowhere between."""
    quartz = _quartz()
    if quartz is None or len(path) < 2:
        return DragDelivery.NOT_STARTED
    button_may_be_down = False
    last_posted: tuple[float, float] | None = None
    release = None
    try:
        left = quartz.kCGMouseButtonLeft
        up, down = quartz.kCGEventLeftMouseUp, quartz.kCGEventLeftMouseDown
        end_x, end_y = path[-1]
        end = (float(end_x), float(end_y))
        # Reserve the release before any press, even if allocation later fails.
        release = _carrying(quartz, quartz.CGEventCreateMouseEvent(None, up, end, left))
        if release is None:
            return DragDelivery.NOT_STARTED
        quartz.CGEventSetIntegerValueField(release, quartz.kCGMouseEventClickState, 1)
        moves = [(quartz.kCGEventMouseMoved, path[0]), (down, path[0]),
                 *((quartz.kCGEventLeftMouseDragged, point) for point in path[1:])]
        for step, (kind, (x, y)) in enumerate(moves):
            point = (float(x), float(y))
            event = _carrying(quartz, quartz.CGEventCreateMouseEvent(None, kind, point, left))
            if event is None:
                return DragDelivery.INTERRUPTED if button_may_be_down else DragDelivery.NOT_STARTED
            if kind == down:
                quartz.CGEventSetIntegerValueField(event, quartz.kCGMouseEventClickState, 1)
                button_may_be_down = True
            quartz.CGEventPost(quartz.kCGHIDEventTap, event)
            last_posted = point
            if kind == quartz.kCGEventLeftMouseDragged and step < len(moves) - 1:
                time.sleep(between_s)
        quartz.CGEventPost(quartz.kCGHIDEventTap, release)
        button_may_be_down = False
        return DragDelivery.POSTED
    except (AttributeError, RuntimeError, TypeError, ValueError) as why:
        logger.info("a drag was not posted from %s: %s", path[0], why)
        return DragDelivery.INTERRUPTED if button_may_be_down else DragDelivery.NOT_STARTED
    finally:
        if button_may_be_down:
            _let_go(quartz, release, last_posted)
        if last_posted is not None:
            her_hands_posted()


def _let_go(quartz: Any, reserved: Any, point: tuple[float, float] | None) -> None:
    event = reserved
    if point is not None:
        try:
            quartz.CGEventSetLocation(reserved, point)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            try:
                here = quartz.CGEventCreateMouseEvent(None, quartz.kCGEventLeftMouseUp, point, quartz.kCGMouseButtonLeft)
                if here is not None:
                    quartz.CGEventSetIntegerValueField(here, quartz.kCGMouseEventClickState, 1)
                    event = here
            except (AttributeError, RuntimeError, TypeError, ValueError):
                event = reserved
    try:
        quartz.CGEventPost(quartz.kCGHIDEventTap, event)
    except (AttributeError, RuntimeError, TypeError, ValueError) as why:
        logger.warning("the window server did not release the button after an interrupted drag: %s", why)


def post_scroll(at: tuple[float, float] | None, steps: Sequence[tuple[float, float]], *, between_s: float) -> bool:
    """A scroll in pixels over what is at ``at`` (where the pointer is, without it): the pointer taken there, then one
    wheel event for each of ``steps``, one each ``between_s``. Each step is how far the scroll has gone by then,
    ``(across, down)`` pixels from where it began, and positive ``down`` brings what is above into view, as a wheel
    turned toward the person does. Each event carries the whole pixels of that distance not yet posted, so the events
    together come to the last step with nothing lost to rounding. False where Quartz is not here or would not take it."""
    quartz = _quartz()
    if quartz is None or not steps:
        return False
    try:
        if at is not None:
            moved = quartz.CGEventCreateMouseEvent(None, quartz.kCGEventMouseMoved, (float(at[0]), float(at[1])),
                                                   quartz.kCGMouseButtonLeft)
            if moved is None:
                return False
            quartz.CGEventPost(quartz.kCGHIDEventTap, moved)
        posted_x = posted_y = 0
        for index, (across, down) in enumerate(steps):
            dy, dx = int(round(down)) - posted_y, int(round(across)) - posted_x
            if dx or dy:
                event = _carrying(quartz, quartz.CGEventCreateScrollWheelEvent(
                    None, quartz.kCGScrollEventUnitPixel, 2, dy, dx))
                if event is None:
                    return False
                quartz.CGEventSetIntegerValueField(event, quartz.kCGScrollWheelEventIsContinuous, 1)
                quartz.CGEventPost(quartz.kCGHIDEventTap, event)
                posted_x, posted_y = posted_x + dx, posted_y + dy
            if index < len(steps) - 1:
                time.sleep(between_s)
    except (AttributeError, RuntimeError, TypeError, ValueError) as why:
        logger.info("a scroll was not posted at %s: %s", at, why)
        return False
    her_hands_posted()
    return True
