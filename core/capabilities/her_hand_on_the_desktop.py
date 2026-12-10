"""Her hand on the desktop: each act shown where it is made, and the motions a person watches made as a hand makes them.

Bryan, 6 December 2026: "scrolling on a page. and dragging. and of course aura's pointer overlay, the "aura is using the
computer" tag, the computer highlight, the smoothness and quickness with actually using the computer".

Her browser shows an act on its page as it begins: her neuron glides to the place, a ring spreads where a press lands,
and her label says what she is doing (core/perception/browser_presence.js). On the desktop the launcher heard of an act
only once it was over, and drew her neuron wherever the system's pointer then stood. An act made through an
application's own tree (a button pressed, a row chosen, a control scrolled into view) does not move that pointer, so
none of those was shown anywhere.

Here each act is told to the launcher with the place it is made, as it begins and once it is done, in the order they
were made, from any thread and with nothing waited for. A drag and a scroll are posted as a path of small steps, slow
at each end and quick in the middle as a reaching arm moves (the minimum-jerk path, Flash and Hogan 1985), one step
for each frame the display draws, over the time her neuron takes to glide. What is drawn and what is done arrive
together.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.capabilities.window_server import DragDelivery

logger = logging.getLogger("Aura.HerHand")

__all__ = ["GLIDE_S", "drag_delivery", "dragged", "frames_per_second", "path", "scrolled", "settled", "shown", "smooth"]

#: The time her neuron takes to glide from one place to the next: her browser's (browser_presence.js, the cursor's
#: transition). A drag or a scroll of hers takes the same time, so her neuron and what it moves stay together.
GLIDE_S = 0.32

#: The rate nearly every display draws at: used only where the display in front cannot be asked its own.
_FRAMES_EVERY_DISPLAY_DRAWS = 60

#: What one note to the launcher may take before it is given up: the launcher holds her hue at least this long.
_NOTE_MAY_TAKE_S = 1.0

#: One worker, so that the notes arrive in the order her acts were made: a press shown begun after it was shown done
#: would leave her label saying she is still at it.
_NOTES = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aura-hand-shown")

#: What each act is called on her label while she makes it.
_DOING = {"click": "clicking", "press": "pressing", "choose": "choosing", "scroll": "scrolling", "drag": "dragging",
          "type": "typing", "keys": "pressing keys"}


def smooth(fraction: float) -> float:
    """How far along a reach is at a fraction of its time: the minimum-jerk path, 10t^3 - 15t^4 + 6t^5."""
    t = min(1.0, max(0.0, float(fraction)))
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def frames_per_second() -> int:
    """How many frames a second the main display draws, as it says; the rate every display draws at where it cannot
    be asked."""
    try:
        from AppKit import NSScreen

        rate = int(NSScreen.mainScreen().maximumFramesPerSecond())
    # not a failure: without AppKit there is no display to ask, and its motion is drawn at the common rate
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return _FRAMES_EVERY_DISPLAY_DRAWS
    return rate if rate > 0 else _FRAMES_EVERY_DISPLAY_DRAWS


def path(start: tuple[float, float], end: tuple[float, float], *, seconds: float = GLIDE_S,
         per_second: int | None = None) -> list[tuple[float, float]]:
    """The points a hand passes from ``start`` to ``end``, one for each frame drawn in ``seconds``, ending at ``end``."""
    steps = max(1, round(seconds * (per_second or frames_per_second())))
    (x0, y0), (x1, y1) = start, end
    return [(x0 + (x1 - x0) * smooth(i / steps), y0 + (y1 - y0) * smooth(i / steps)) for i in range(1, steps + 1)]


def _tell(payload: dict[str, Any]) -> None:
    """Hand the launcher one note; nothing where it is not running."""
    try:
        from core.security.native_desktop_bridge import invoke_native_desktop_bridge

        invoke_native_desktop_bridge("note_action", read_only=True, timeout=_NOTE_MAY_TAKE_S, allow_one_shot=False,
                                     **payload)
    # not a failure: without the launcher there is no mark to show, and the act was made either way
    except (ImportError, OSError, RuntimeError, TimeoutError, TypeError, ValueError):
        return


def what_she_is_doing(act: str, *, name: str = "", using: str = "") -> str:
    """Her label while she acts: what she does, to what, and in which application, as far as each is known."""
    doing = _DOING.get(act, "")
    if doing and name:
        doing = f"{doing} {name}"
    if using:
        return f"{doing} in {using}" if doing else f"using {using}"
    return doing


def shown(act: str, stage: str, *, at: tuple[float, float] | None = None, to: tuple[float, float] | None = None,
          name: str = "", using: str = "", tell: Callable[[dict[str, Any]], None] | None = None) -> None:
    """Show an act of hers on the desktop: ``stage`` is "started" or "completed"; ``at`` is where on the screen it is
    made, in points from the top left of the main display, and ``to`` where a drag ends. Without ``at`` the launcher
    draws her neuron where the system's pointer is. Returns at once; the note goes in order behind any before it."""
    payload: dict[str, Any] = {"act": act, "stage": stage, "glide": GLIDE_S,
                               "activity": what_she_is_doing(act, name=" ".join(name.split()), using=using)}
    for key, point in (("", at), ("to_", to)):
        if point is not None:
            payload[f"{key}x"], payload[f"{key}y"] = float(point[0]), float(point[1])
    try:
        _NOTES.submit(tell or _tell, payload)
    # not a failure: an interpreter shutting down takes no more notes, and the act stands without one
    except RuntimeError:
        logger.debug("her hand was not shown: the notes have stopped")


def scrolled(at: tuple[float, float] | None, across: float, down: float, *, using: str = "") -> bool:
    """Scroll ``across`` and ``down`` pixels over what is at ``at`` (where the pointer is, without it) as a hand
    scrolls, a little each frame, shown as hers as it begins; whether Quartz took it. Positive ``down`` brings what is
    above into view. Blocks for the glide: not on the event loop."""
    from core.capabilities import window_server

    if not (across or down):
        return False
    per_second = frames_per_second()
    shown("scroll", "started", at=at, using=using)
    return window_server.post_scroll(at, path((0.0, 0.0), (across, down), per_second=per_second),
                                     between_s=1.0 / per_second)


def dragged(start: tuple[float, float], end: tuple[float, float], *, using: str = "") -> bool:
    """Whether the whole drag was posted. Blocks for the glide."""
    from core.capabilities.window_server import DragDelivery

    return drag_delivery(start, end, using=using) is DragDelivery.POSTED


def drag_delivery(start: tuple[float, float], end: tuple[float, float], *, using: str = "") -> DragDelivery:
    """Show and post a drag through one point each frame. Run off the event loop."""
    from core.capabilities import window_server

    per_second = frames_per_second()
    shown("drag", "started", at=start, to=end, using=using)
    return window_server.post_drag_delivery(
        [start, *path(start, end, per_second=per_second)], between_s=1.0 / per_second,
    )


def settled(within_s: float = 1.0) -> bool:
    """Whether every note queued so far has been handed over within ``within_s``."""
    try:
        _NOTES.submit(lambda: None).result(timeout=within_s)
    # not a failure: notes still going after the time given are reported as not settled
    except (RuntimeError, TimeoutError):
        return False
    return True
