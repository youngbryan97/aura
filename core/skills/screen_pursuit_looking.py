"""Getting a screen worth looking at, and saying what she saw.

Her own window is in front of the thing she is acting in more often than
anything else, so most of this is about clearing a view and then waiting for
one: what covers what, which window to put away, how long a look takes on this
host. The rest is narration — what she says she is about to do, and what she
says when it did not land, which is the only part of a pursuit a person watching
can actually follow.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import math
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.wall_clock import monotonic_time

from .screen_pursuit_bearings import (
    _AS_IT_USUALLY_IS,  # noqa: F401
    A_SCREENFUL_AT_LEAST,  # noqa: F401
    ENOUGH_TO_BE_A_THING,  # noqa: F401
    MOST_OF_A_SCREEN,  # noqa: F401
    RESTART_LABELS,
    SCREENFULS_TO_LOOK,  # noqa: F401
    SETTLE_AFTER_SCROLL_S,  # noqa: F401
    _a_screenful,  # noqa: F401
    _a_step_back,  # noqa: F401
    _by_how_much_room,  # noqa: F401
    _moves_that_leave_her_nothing,  # noqa: F401
    _time_left,  # noqa: F401
    _within_a_move,  # noqa: F401
    restart_control,
)
from .screen_pursuit_surface import (
    DECLINES_AND_NOTHING_ELSE,
    LABEL_REACH,  # noqa: F401
    _bound_to_a_window,  # noqa: F401
    _matches,  # noqa: F401
    _value_is_on_screen,  # noqa: F401
    click_normalized,
    labelled_by,  # noqa: F401
    window_bounds,
)

logger = logging.getLogger("Aura.ScreenPursuit")


#: How long a single observation may take before the cycle is abandoned. A
#: screen read finishes well inside this. A capture still running when the
#: timeout expires is wedged, and waiting on it only makes the loop less
#: responsive.
OBSERVE_TIMEOUT_S = 8.0


async def _move_her_own_surface_aside(
    over: tuple[float, float, float, float] | None,
    mine: tuple[int, int, int, int] | None,
) -> bool:
    """Move her own window off the thing she is working on.

    A window she owns and a window somebody else owns want opposite answers.
    Declining is right for a dialog; it does nothing to her companion bubble,
    which floats above everything by design and has no decline key — so in
    companion mode the loop found something in front, pressed Escape at it,
    reported that it would not close, and stopped, with the board visible the
    whole time and her own window the only thing on it.

    She can place that window. So she places it somewhere else, on the far
    side from the work, and carries on. Nothing here closes it: it is how the
    person is talking to her.
    """
    if over is None or mine is None:
        return False
    try:
        from core.perception.ambient_presence import PresenceMode, get_ambient_presence

        presence = get_ambient_presence()
        placeable = (
            presence.mode is PresenceMode.BUBBLE and presence.drawing_surface_attached()
        )
        where = presence.bubble_position() if placeable else None
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        placeable, where = False, None
    if not placeable:
        # Her whole window, which she cannot place but can put away.
        #
        # This covered only the companion bubble, so in desktop mode her own
        # window sat over the work and nothing here touched it. LIVE
        # 2026-08-31: asked to play a game in a browser, every reading for
        # eighteen moves was of her own panels — LIVE NEURAL FEED, TELEMETRY,
        # MEMORY, SETTINGS — and the board appeared in none of them. She
        # pressed arrow keys into herself and her predictions about what would
        # change were correct, which is why it looked like playing.
        #
        # Asking the thing to the front is not enough on its own: hers is
        # drawn above everything by design and comes straight back. Hiding is
        # what a person does with their own window when it is over their work.
        # Nothing closes, nothing stops, and it returns the moment it is
        # wanted.
        return await _put_her_own_window_away()
    if not where:
        return False
    left, top, right, bottom = (float(edge) for edge in over)
    x, y, wide, tall = (float(edge) for edge in mine)
    if wide <= 0.0 or tall <= 0.0:
        return False
    across = (float(where[0]) - x) / wide
    down = (float(where[1]) - y) / tall
    if not (left <= across <= right and top <= down <= bottom):
        # It is above her window without being over the work, which is not in
        # the way. Moving it would be fussing at the person's screen.
        return False
    # The far side from the work, in whichever direction there is more room.
    room_left, room_right = left, 1.0 - right
    room_up, room_down = top, 1.0 - bottom
    if max(room_left, room_right) >= max(room_up, room_down):
        across = 0.0 if room_left >= room_right else 1.0
    else:
        down = 0.0 if room_up >= room_down else 1.0
    asked = presence.request_bubble_move(x + across * wide, y + down * tall)
    if asked is None:
        return False
    logger.info("her own window was over the work; asked it to move aside")
    return True


def _how_full(reading: Any) -> float:
    """What share of a reading's places hold something."""
    places = int(getattr(reading, "rows", 0) or 0) * int(getattr(reading, "columns", 0) or 0)
    if places <= 0:
        return 0.0
    return float(reading.occupied()) / float(places)


def _what_she_could_not_learn_from(dropped: dict[str, int]) -> str:
    """The moves she made and learned nothing from, said out loud.

    A move whose before and after could not be compared is a move that cost
    her a keystroke and taught her nothing, and it was thrown away in silence.
    The only trace was the rule staying unworked-out, which reads as a hard
    world rather than as evidence going missing on the way to the learner.
    """
    lost = {why: count for why, count in (dropped or {}).items() if count}
    if not lost:
        return ""
    said = ", ".join(f"{count} to {why}" for why, count in sorted(lost.items()))
    return f" | could not learn from {said}"


def _placed_in(lattice: Any, places: Any) -> list[tuple[int, int]]:
    """Places named in shares of the window, said as rows and columns.

    The part of her that works out what moves counts places where they sit on
    the screen; the part that works out how they move counts them by row and
    column in the thing. The lattice is what turns one into the other, and
    without it the two cannot tell each other anything.
    """
    down, across = getattr(lattice, "down_at", ()), getattr(lattice, "across_at", ())
    if not down or not across:
        return []
    said: list[tuple[int, int]] = []
    for place in places or ():
        try:
            x, y = float(place[0]) / 100.0, float(place[1]) / 100.0
        except (IndexError, TypeError, ValueError):
            continue
        row = min(range(len(down)), key=lambda one: abs(down[one] - y))
        column = min(range(len(across)), key=lambda one: abs(across[one] - x))
        said.append((row, column))
    return said


def _how_it_has_been_going(began_at: dict[str, Any], now: Any) -> float:
    """What she has been getting per act so far, positive when it is working.

    The same statistic a trial is judged by — gain per observation — because
    where she stands is not comparable across two stretches of a run and the
    rate she is moving at is.
    """
    was = began_at.get("worth")
    if was is None or now is None:
        return 0.0
    numbers = getattr(now, "numbers", None)
    here = sum(numbers() or (0.0,)) if callable(numbers) else 0.0
    return (here - float(was)) / max(1, int(began_at.get("seen") or 1))


def _the_thing_she_is_acting_in(whole: Any, lattice: Any, like: Any = None) -> Any:
    """The thing inside a reading — unless she is already holding its frame.

    The crop keeps the largest regular block in a reading, and which block
    that is depends on which places happen to be filled. So a reading placed
    into a four-by-four lattice came back four by four and was then cut to
    three by four, or four by three, differently almost every glance. The
    comparison that teaches her how a world moves needs both readings in the
    SAME frame, and it slices the frame's own lines along with the cells, so
    nearly every pair was thrown away.

    LIVE 2026-08-31 on the real game: a correct four-by-four lattice held
    across forty acts, and one comparison out of forty reached the rule. So
    "how this moves is not worked out yet" after fifty-four moves, and a full
    language generation for every move of a world she had already read
    correctly.

    A lattice is what she has instead of a crop. Working the frame out afresh
    from a reading that was just placed into one is asking the question she is
    holding the answer to.
    """
    from core.perception.the_thing_itself import the_thing_itself  # noqa: PLC0415

    if (
        lattice is not None
        and getattr(lattice, "held", False)
        and whole is not None
        and (whole.rows, whole.columns) == (lattice.rows, lattice.columns)
    ):
        return whole
    return the_thing_itself(whole, like=like)


def _the_kind_of_world_this_is(state: Any, acts: Sequence[str], toward: str) -> str:
    """A name this world shares with every world that moves like it."""
    try:
        from core.agency.what_kind_of_problem import recognise  # noqa: PLC0415

        return recognise(
            acts=list(acts), knows_how_it_moves=None, state=state, toward=toward
        ).shape.of_this_kind()
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        record_degradation(
            "screen_pursuit", exc, severity="info", action="acted without naming the kind"
        )
        return ""


def _no_more_than_a_fresh_one_is_worth(held: Any) -> float:
    """How much of another world's evidence to carry; see `no_more_than_a_fresh_start`."""
    from core.perception.how_it_moves import no_more_than_a_fresh_start  # noqa: PLC0415

    return no_more_than_a_fresh_start(held)


#: How much longer than usual a look may take before it is a wedge rather than
#: a busy machine. Four, because a read competing with a resident model for
#: the same hardware was measured taking about three times its idle cost, and
#: a bound at the thing being measured refuses the first read that reaches it.
LONGER_THAN_USUAL = 4.0


def _how_long_a_look_takes(took: Sequence[float]) -> float:
    """How long to wait for a reading, from how long they have taken here.

    A fixed bound is a guess about a machine. This one is a measurement of the
    machine she is on, and it widens when the machine gets busy — which is
    exactly when a read is slow and exactly when calling it broken is wrong.

    Until she has looked enough times to have an opinion, the standing bound
    applies, which is what every caller assumed before there was anything to
    measure.
    """
    seen = [one for one in took or () if one > 0.0]
    if len(seen) < 3:
        return OBSERVE_TIMEOUT_S
    usual = sorted(seen)[len(seen) // 2]
    return max(OBSERVE_TIMEOUT_S, usual * LONGER_THAN_USUAL)


async def _the_best_reading_available(
    observation: dict[str, Any],
    band: tuple[float, float, float, float] | None,
    *,
    like: Any,
    in_a_browser: bool,
    answering: frozenset[tuple[int, int]] | None = None,
    lattice: Any = None,
) -> Any:
    """Ask the page what it is showing; look at the screen when it will not say.

    A page knows exactly what it is showing and where. LIVE 2026-08-29 on
    play2048.co the screen reading found five of the sixteen places on the
    board, at two distinct columns out of four — no lattice in a handful of
    scattered cells, so no thing to model, so nothing to look ahead over, so
    every move fell through to a full language generation. The board was drawn
    perfectly well the whole time.

    The reader for this was written then and never called by anything. Taken
    only when it sees MORE than the screen does, so a page that answers
    poorly, or an application that is not a browser at all, changes nothing.
    """
    from core.perception.where_it_responds import (
        what_is_there,
        what_the_page_is_showing,
    )

    seen = what_is_there(
        observation, band, like=like, answering=answering, lattice=lattice
    )
    if not in_a_browser:
        return seen
    try:
        from core.perception.what_the_page_says import what_the_page_says

        said = await what_the_page_says()
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(
            "screen_pursuit", exc, severity="info",
            action="read the screen because the page would not say",
        )
        return seen
    if not said:
        return seen
    from_page = what_the_page_is_showing(said, band, like=like, lattice=lattice)
    # Whichever shows the THING more clearly, not whichever holds more text.
    #
    # A page that draws its board on a canvas has no text in the board at all,
    # and plenty around it — a score, a best, a New Game, a footer. Preferring
    # the reading with more things in it therefore preferred the furniture and
    # threw the board away. What matters is the laid-out thing inside each
    # reading, which is the question the crop already answers.
    from core.perception.the_thing_itself import the_thing_itself

    theirs = the_thing_itself(from_page)
    mine = the_thing_itself(seen)
    # By how full each one is, not by how much it holds. The crop hands back
    # the reading unchanged when it finds no lattice, so an uncropped page of
    # furniture — ten pieces of text with no grid among them, spread over
    # thirty-five places — beat a real board of eight over twenty every time.
    # A thing laid out is full of its own cells; a page with text scattered
    # about it is not, and that is the difference between them.
    # Both: more of the thing, and more thing than page. One cell read on its
    # own is a full reading by the second measure alone.
    if theirs.occupied() <= mine.occupied() or _how_full(theirs) <= _how_full(mine):
        return seen
    logger.info(
        "the page shows the thing better: %dx%d with %d in it, against %dx%d with %d",
        theirs.rows, theirs.columns, theirs.occupied(),
        mine.rows, mine.columns, mine.occupied(),
    )
    return from_page


#: What each way of being refused a look means for her, and what it takes to
#: change it.
#:
#: Seven distinct refusals were reported as one sentence — "your screen is
#: locked" — whatever had actually happened. A setting switched off was a
#: locked screen. Something private in front was a locked screen. Not being
#: able to tell what was in front was a locked screen. The person was told to
#: unlock a screen that was not locked, and the one thing that would have
#: helped went unsaid.
#:
#: Waiting is right for a condition that passes on its own: a person unlocks a
#: screen, closes a private window, brings something forward. It is wrong for
#: one that does not, and waiting out the whole budget on a setting nobody is
#: going to change during the task is the same as failing, slower.
PASSES_ON_ITS_OWN = frozenset({
    "session_locked",
    "private_foreground",
    "private_visible",
    "foreground_unknown",
    "browser_title_unknown",
})


#: Refusals that are about whatever happens to be in front of the display,
#: rather than about reading at all. A picture of one window by its number
#: holds that window and nothing else, so these are asked again of it.
ABOUT_WHAT_IS_IN_FRONT = frozenset({
    "private_foreground",
    "private_visible",
    "foreground_unknown",
    "browser_title_unknown",
})


def _what_being_refused_a_look_means(why: str) -> str:
    """The refusal in her own words, and what would change it."""
    return {
        "session_locked": (
            "your screen is locked, so there is nothing for me to look at yet"
        ),
        "runtime_setting_disabled": (
            "I am not allowed to read the screen at the moment — the setting "
            "that lets me is switched off"
        ),
        "private_foreground": (
            "something private is in front, so I am not reading the screen "
            "while it is there"
        ),
        "private_visible": (
            "something private is on screen, so I am not reading it while it "
            "is showing"
        ),
        "foreground_unknown": (
            "I cannot tell what is in front of me, so I will not act on it"
        ),
        "browser_title_unknown": (
            "I cannot tell which page is in front, so I will not act on it"
        ),
        "policy_unavailable": (
            "I could not check whether I am allowed to read the screen, so I "
            "am not going to"
        ),
    }.get(str(why or ""), f"I am not able to read the screen ({why or 'no reason given'})")


def _set_aside_the_foreground() -> list[str]:
    try:
        from core.runtime.foreground_guard import set_aside  # noqa: PLC0415

        return set_aside("desktop_task")
    except (ImportError, AttributeError, RuntimeError) as exc:
        record_degradation("screen_pursuit", exc, severity="info",
                           action="waited for a screen holding the foreground")
        return []


def _take_up_the_foreground(tokens: list[str]) -> None:
    try:
        from core.runtime.foreground_guard import taken_up_again  # noqa: PLC0415

        taken_up_again(tokens)
    except (ImportError, AttributeError, RuntimeError) as exc:
        record_degradation("screen_pursuit", exc, severity="info",
                           action="went on with a task without holding the foreground again")


async def wait_for_a_screen_to_look_at(ends_at: float, *, app: str = "") -> bool:
    """Wait for a locked screen, rather than failing at one.

    A locked screen is a condition that passes, like a model still warming.
    Failing at it turns "ask her, then sit down at the machine" into "ask her
    again once you are there", and the person has no way to know that is what
    happened — LIVE 2026-08-30, a request to play a game came back as a fault.

    Bounded by the deadline the task already has, so nothing waits longer than
    the work was given. Checked about once a second because that is the
    granularity of the thing being waited for: a person reaching over and
    unlocking. Checking faster cannot see it sooner.

    A refusal about what is in front is not a refusal about her own window.
    LIVE 2026-09-17: asked from a browser to play a desktop game, she waited
    on "I cannot tell which page is in front" — the browser's page, which no
    picture of the game's window could have held. With ``app`` named, those
    refusals are put again to the window she will actually read.
    """
    from core.skills.screen_pursuit_on_a_page import on_her_page

    if on_her_page() is not None:
        # Her own page is photographed by her own browser; no screen is read.
        return True
    from core.security.screen_capture_policy import (
        evaluate_screen_capture_admission_async,
        evaluate_window_capture_admission_async,
    )

    async def may_she_look() -> Any:
        # The whole screen first: when all of it may be read, so may any one
        # window in it, and the answer costs nothing.
        admission = await evaluate_screen_capture_admission_async()
        why = str(getattr(admission.reason, "value", admission.reason) or "")
        if admission.allowed or not app or why not in ABOUT_WHAT_IS_IN_FRONT:
            return admission
        try:
            from core.capabilities import window_server  # noqa: PLC0415

            window = await asyncio.to_thread(window_server.window_of, app)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "screen_pursuit", exc, severity="info",
                action="kept the whole screen's answer, having no window to ask about",
            )
            return admission
        if window is None:
            return admission
        return await evaluate_window_capture_admission_async(window.owner, window.title)

    # Let the settings land before believing a refusal.
    #
    # Permission reads answer from a snapshot a worker keeps current, and
    # until it has run once there is no snapshot — so every permission reads
    # as denied, which is indistinguishable from the person having switched
    # them all off. Measured on this machine with screen access ON: the first
    # read said off, and the run reported having nothing to look at.
    try:
        from core.runtime.runtime_settings import wait_until_settled  # noqa: PLC0415

        await asyncio.to_thread(wait_until_settled, 1.0)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(
            "screen_pursuit", exc, severity="info",
            action="checked whether she may look before the settings had settled",
        )

    reported_reasons: set[str] = set()
    # Waiting on a person, she is not working: the foreground this task holds is set aside while she waits, so that
    # what she does by herself goes on meanwhile, and held again when she can look (core/runtime/foreground_guard.py).
    set_aside: list[str] = []
    try:
        while True:
            try:
                admission = await may_she_look()
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
                _WHY_SHE_CANNOT_LOOK["value"] = ""
                return True
            why = str(getattr(admission.reason, "value", admission.reason) or "")
            if admission.allowed:
                if reported_reasons:
                    logger.info("she can see the screen again; carrying on")
                _WHY_SHE_CANNOT_LOOK["value"] = ""
                return True
            _WHY_SHE_CANNOT_LOOK["value"] = why
            if why not in PASSES_ON_ITS_OWN:
                # Nothing about waiting changes this one, and waiting out the
                # whole budget on it is failing slowly.
                logger.info("she cannot look and waiting will not help: %s", why)
                return False
            left = ends_at - time.monotonic()
            if left <= 0.0:
                logger.info("she could not look for the whole of this task: %s", why)
                return False
            if not reported_reasons:
                set_aside = _set_aside_the_foreground()
            if why not in reported_reasons:
                logger.info("she cannot look yet (%s); waiting rather than failing", why)
                # Say it where the person asked, which is the conversation.
                #
                # Waiting in silence for the whole deadline and then explaining is
                # the same information delivered too late to act on — the person
                # is the one who can change it. Said to the bubble alone it never
                # arrived at all: LIVE 2026-09-17, two requests to play a game
                # waited out an hour of locked screen and the conversation showed
                # nothing until the run ended, "no_screen_to_look_at".
                await _say_line(
                    f"{_what_being_refused_a_look_means(why).capitalize()}. "
                    "I will start the moment that changes."
                )
                reported_reasons.add(why)
            # Looked again as often as a person unlocks a screen, not as seldom as the task is long: LIVE 20 November
            # 2026 a task given 34,024 s looked every 567 s, and missed an unlock by nine minutes.
            await asyncio.sleep(min(1.0, left))
    finally:
        if set_aside:
            _take_up_the_foreground(set_aside)


#: Why the last look was refused, for the caller that has to say so. Kept
#: beside the wait rather than returned, so every existing caller keeps its
#: boolean and none of them has to learn a new shape to stop lying.
_WHY_SHE_CANNOT_LOOK: dict[str, str] = {"value": ""}


async def clear_what_is_in_front(on_top: str) -> bool:
    """Try to get whatever is covering her work out of the way.

    A dialog in front of the thing she is acting in is an obstacle, not a
    reason to stop — a person closes it and carries on. She could see one and
    name it and had no way to move it, because every key she can send is bound
    to her own window and the dialog is not in it.

    Only ever the key that declines. She may clear something out of her way;
    she may not agree to something on somebody's behalf, and a dialog asking
    for a permission or a consent is exactly the case where those two come
    apart. blocking_overlay.py holds the same line for a dialog inside a page:
    it dismisses and never agrees.
    """
    # Imported here rather than at module level: the module these
    # came from imports this one. A call-time import also still
    # sees a test's patch of the original.
    from .screen_pursuit import (
        _everything_on_top,
    )

    if not str(on_top or "").strip():
        return False
    try:
        from core.capabilities.host_automation import get_host_automation

        logger.info("something is in front of her work (%s) — declining it", on_top)
        await get_host_automation().hotkeys([DECLINES_AND_NOTHING_ELSE])
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(
            "screen_pursuit", exc, severity="info", action="could not decline what was in front"
        )
        return False
    # Ask whether THAT is still there, not whether something else is.
    #
    # This called _whats_on_top(on_top), whose first argument names the window
    # to leave OUT — so the check for "did it close" excluded the very thing
    # it was checking for, and reported success whenever the overlay was the
    # only thing above her. Every claim it made was unfalsifiable. LIVE
    # 2026-08-29: "UserNotificationCenter was in front of this. Closed it."
    # four times over, with the notification exactly where it had been.
    above = await _everything_on_top("")
    wanted = str(on_top).strip().lower()
    if any(name.strip().lower() == wanted for name in above):
        logger.info("%r is still in front and will not decline", on_top)
        return False
    logger.info("%s is out of the way", on_top)
    return True


async def _put_her_own_window_away() -> bool:
    """Hide her own application, so what she was asked to act in is visible."""
    from core.skills.screen_pursuit_on_a_page import on_her_page

    if on_her_page() is not None:
        # Pictures of her own page are the page's own, whatever is drawn over
        # it on the screen; hiding her window would only hide the conversation.
        return False
    from core.config import get_config

    named = ""
    try:
        named = str(getattr(get_config(), "app_name", "") or "").strip()
    except (AttributeError, RuntimeError, TypeError, ValueError) as why:
        logger.debug("could not read her own app name from the config: %s", why)
        named = ""
    for candidate in (named, "Aura"):
        if not candidate:
            continue
        try:
            from core.capabilities.host_automation import get_host_automation

            receipt = await get_host_automation().hide_app(candidate)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            logger.debug("could not put %r away", candidate, exc_info=True)
            continue
        if bool(getattr(receipt, "ok", False) or getattr(receipt, "success", False)):
            logger.info("put her own window away so the thing is visible")
            return True
    return False


async def _bring_the_thing_back_to_the_front(app: str) -> bool:
    """Raise the window she was asked to act in, rather than close what is over it.

    Whatever is in front, the thing she wants is behind it, and asking for it
    is both gentler and more general than closing the other: it works for her
    own window, for a notification, for anything.

    LIVE 2026-08-31, asked to play a game in a browser: her own desktop window
    was frontmost the whole run, so every reading was of her own interface —
    LIVE NEURAL FEED, TELEMETRY, MEMORY, SETTINGS — and not one was of the
    board. She pressed keys into herself for eighteen moves. Moving her own
    surface aside covered only the companion bubble, which is not the window
    that was in the way.
    """
    from core.skills.screen_pursuit_on_a_page import on_her_page

    if on_her_page() is not None:
        return True
    named = str(app or "").strip()
    if not named:
        return False
    try:
        from core.capabilities.host_automation import get_host_automation

        host = get_host_automation()
        receipt = await host.focus_app(named)
        raised = bool(getattr(receipt, "ok", False) or getattr(receipt, "success", False))
        if not raised:
            # Not in front because it is not running.
            #
            # Raising a window asks the window system for a process by name,
            # and there is no process. Asked to play a game that was not open,
            # she would fail to raise it, read whatever happened to be
            # frontmost, and play that instead — which on this machine means
            # pressing arrow keys into somebody's editor. Starting it is the
            # same request, one step earlier.
            receipt = await host.launch_app(named)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        logger.debug("could not raise %r", named, exc_info=True)
        return False
    raised = bool(getattr(receipt, "ok", False) or getattr(receipt, "success", False))
    if raised:
        logger.info("brought %r back to the front", named)
    return raised


async def _why_nothing_answers(
    mine: str, over: tuple[float, float, float, float] | None = None
) -> str:
    """Why nothing she does is changing anything, before blaming the thing.

    A world that has stopped answering and a world she cannot reach look
    identical from inside the loop: keys reported sent, her window reported in
    front, and nothing moving. LIVE 2026-08-26, a system permission dialog sat
    above every window, took the keyboard, and swallowed every keystroke for
    an hour — and what she said was that the game had ended.

    Something else holding the keyboard is a different thing from a thing that
    is finished, and it has a different answer: one of them somebody can fix.
    """
    from .screen_pursuit import (
        _whats_on_top,
    )

    on_top = await _whats_on_top(mine, over=over)
    if on_top:
        # Hers first. A window she owns is moved, not declined — declining
        # does nothing to it and stopping because of it is stopping because
        # of herself.
        hers = await window_bounds(mine) if over else None
        if await _move_her_own_surface_aside(over, hers):
            return (
                "My own window was over the board. I have moved it aside — "
                "carrying on."
            )
        # Ask for the thing back before closing anything. It is gentler and it
        # covers every occluder rather than the one kind she can place.
        if await _bring_the_thing_back_to_the_front(mine):
            return f"{on_top} was in front. I have brought {mine} back — carrying on."
        # Try to move it before saying it cannot be moved.
        if await clear_what_is_in_front(on_top):
            return f"{on_top} was in front of this. I have closed it — carrying on."
        return (
            f"Nothing I do is reaching this — {on_top} is in front of it and taking "
            "the keyboard, and it will not close. Nothing I press is getting through."
        )
    return "Nothing I do is changing anything here — this attempt is over."


def _covers(
    window: Any, over: tuple[float, float, float, float], mine: tuple[int, int, int, int]
) -> bool:
    """Whether a window actually overlaps the part of her window she is using.

    Being above her window is not the same as being in her way. A notification
    banner sits in a corner; the thing she is acting on is somewhere else, and
    nothing about the banner stops her.

    ``over`` is a band, and a band means a share of the WINDOW she is driving —
    that is the space read_screen measures in, deliberately, so that a band is
    portable across window sizes and monitors. So the overlay's rectangle,
    which the window server gives in screen pixels, is put into that same space
    before the two are compared. Measured against the screen instead, a banner
    halfway down the display reads as sitting on a board halfway down a window
    that starts lower, and the answer is wrong in both directions.
    """
    try:
        bounds = window.get("kCGWindowBounds") or {}
        if not bounds:
            # No bounds is not a window of no size. It is a window she cannot
            # place, and she cannot place it in front of or beside anything.
            return True
        x, y = float(bounds.get("X", 0.0)), float(bounds.get("Y", 0.0))
        wide, tall = float(bounds.get("Width", 0.0)), float(bounds.get("Height", 0.0))
    except (AttributeError, TypeError, ValueError, KeyError):
        # Unreadable bounds mean she cannot tell, and cannot tell is in the way.
        return True
    ox, oy, ow, oh = (float(edge) for edge in mine)
    if ow <= 0.0 or oh <= 0.0:
        return True
    left, top, right, bottom = over
    return not (
        (x - ox) / ow >= right
        or (x + wide - ox) / ow <= left
        or (y - oy) / oh >= bottom
        or (y + tall - oy) / oh <= top
    )


def _her_reasoning(stakes: float) -> Any:
    """Her own judgement, sized to what rides on the move."""
    from core.agency.her_reasoning import reasoning_for

    return reasoning_for(stakes)


def _reasoning_for_a_plan() -> Any:
    """Her judgement on how to go about something, which is not a move."""
    from core.agency.her_reasoning import reasoning_for_a_plan

    return reasoning_for_a_plan()


def _say_intent(
    key: str, chosen: Any = None, *, out_loud: bool = False, following_on: bool = False
) -> None:
    """Say what she is about to do, before her body does it.

    A commentary that only ever reports finished moves is a log. Somebody
    watching wants the intention and then the action, in that order, because
    that is the order a person doing something narrates it in.

    The reason this was ever the other way round is real and does not go
    away: an intention is not an act, and a keystroke refused for focus would
    be described as a move she made. So the intention is said here and the
    body is watched afterwards — an intention that was not carried out is
    corrected out loud by :func:`_say_it_did_not_land`, and the RECORD of
    what she did is still written only from what landed.
    """
    from core.agency.acts_on_two_places import two_places_of
    from core.agency.what_i_can_do_here import what_is_clicked

    from .screen_pursuit import (
        _publish_decision,
        _tell,
    )

    clicked, two = what_is_clicked(str(key)), two_places_of(str(key))
    named = str(key).strip().lower()
    # A key named for a way is gone in; any other key is pressed: "Going up", "Pressing space" (not "Going space").
    said = (two.said() if two is not None else f'Clicking "{clicked}"' if clicked is not None
            else f"Going {named}" if named in ("up", "down", "left", "right") else f"Pressing {named}")
    # A reason she did not give does not erase the one she has.
    #
    # This read the other way round and the assignment was unconditional, so
    # a choice carrying no rationale of its own — the ordinary case — wiped
    # out "same plan" and left a bare keystroke. LIVE 2026-08-26: a whole
    # game of "Going up", "Going down", with every reason she had for them
    # discarded one line before it was said.
    because = str(getattr(chosen, "rationale", "") or "") if chosen is not None else ""
    if not because and following_on:
        because = "same plan"
    _publish_decision(said, because, _expected_of(chosen), chosen)
    line = f"{said} — {because}" if because else said
    paced = MOVES_SAID.get()
    # A line said a moment ago tells a watcher nothing the second time: LIVE
    # 2026-10-06 the chat filled with "Going right — to see what it does".
    lately: list[str] = paced.setdefault("lately", []) if paced is not None else []
    if out_loud and line not in lately and (paced is None or _the_last_move_could_be_read(paced)):
        if paced is not None:
            paced.update(at=time.monotonic(), line=line)
            lately[:] = [*lately, line][-SAID_LATELY:]
        _tell(line)


#: How many of the move lines said last are not said again.
SAID_LATELY = 6


#: The last move a run said out loud and when, set when a run begins; None
#: outside one. A game does not wait for anyone to finish reading, so a move
#: line that comes before the last one could be read is not said: LIVE
#: 2026-10-03 04:48 the chat got one a second, every one of them "Clicking ...
#: — this is the one that would settle how this moves".
MOVES_SAID: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "aura_play_moves_said", default=None
)


def _where_the_way_on_was(observation: dict[str, Any], clickable: Any, says: str, paced: Any) -> Any:
    """Look for a remembered way on in current pixels before offering it again."""
    from core.agency.what_i_can_do_here import THE_PICTURE, a_click_on, what_is_clicked
    from core.language.a_way_on import how_much_it_leads_on
    from core.perception.visual_anchor import VisualAnchor, reacquire, remember_label

    from .screen_pursuit_as_it_happens import asks_to_choose, reads_as_rules

    if not isinstance(paced, dict):
        return clickable
    labels = [what_is_clicked(move) or "" for move in clickable]
    ways_on = [label for label in labels if how_much_it_leads_on(label) >= 1.4 and not label.startswith("the ")]
    # Read with its labels too: a screen's heading can be read as a thing to click ("Please Select Number Of Players").
    said = " ".join([says or "", *labels])
    choosing = asks_to_choose(said)
    episode = str(paced.get("episode") or "")
    # On a screen that asks her to choose, the choices are not its way on: what goes on after a choice is.
    if ways_on and not choosing:
        anchor = remember_label(ways_on[0], observation, episode=episode)
        paced.pop("way_on_at", None)
        if anchor is not None:
            paced["way_on_at"] = (anchor, says)
        return clickable
    held = paced.get("way_on_at")
    own = [label for label in labels if label and label != THE_PICTURE]
    if (not held or not isinstance(held[0], VisualAnchor) or held[1] == says or held[0].label in labels
            or not (reads_as_rules(said) or choosing or not own)):
        return clickable
    anchor, _said = held
    box = reacquire(anchor, observation, episode=episode)
    if box is None:
        return clickable
    x, y, width, height = box
    label = anchor.label
    observation.setdefault("shapes", []).append({"text": label, "x": x, "y": y, "width": width, "height": height,
                                               "center_x": x + width / 2, "center_y": y + height / 2, "shape": True})
    return (*clickable, a_click_on(label))


def _the_place_its_words_name(observation: dict[str, Any], clickable: Any, can_do: Any) -> Any:
    """Where its words say things are carried to ("the end of another device's arrow"), as her eyes found it on the
    screen (core/perception/where_the_words_point.py): a place to carry things to, though no writing is there."""
    from core.agency.what_i_can_do_here import a_click_on, what_is_clicked
    from core.perception.where_the_words_point import PLACES

    from .screen_pursuit_bearings import where_to_click

    place = str(getattr(can_do, "place_named", "") or "")
    paced = MOVES_SAID.get()
    PLACES.set_context(surface=str(observation.get("surface_id") or observation.get("scoped_to") or ""),
                       episode=str((paced or {}).get("episode") or ""),
                       viewport=tuple(observation.get("bounds") or ()))
    snapshot = getattr(observation, "picture_snapshot", None)
    if snapshot is not None and (observation.get("settled") is True or observation.get("still_but_unread")):
        import numpy as np

        # This consumer runs on the task loop. The IPC reader works in a
        # thread and cannot cancel that loop's in-flight localization tasks.
        PLACES.remember(np.frombuffer(snapshot.data, dtype=np.uint8).reshape(snapshot.height, snapshot.width, snapshot.channels))
    if place and getattr(can_do, "carrying_said", False):
        wanted = " ".join(place.split()).casefold()
        if any(" ".join((what_is_clicked(move) or "").split()).casefold() == wanted
               and where_to_click(observation, what_is_clicked(move)) is not None for move in clickable):
            return clickable
    at = PLACES.where(place) if place and getattr(can_do, "carrying_said", False) else None
    if at is None or a_click_on(place) in clickable:
        return clickable
    observation.setdefault("shapes", []).append({"text": place, "center_x": at[0], "center_y": at[1], "shape": True})
    return (*clickable, a_click_on(place))


def _what_paused_it(observation: dict[str, Any], clickable: Any, can_do: Any, paced: Any) -> Any:
    """On a screen that says it is paused, the click of hers that paused it, where she clicked it, though it is not read
    there now: a pause is let go by what made it."""
    from core.agency.what_i_can_do_here import what_is_clicked

    label = what_is_clicked(str(getattr(can_do, "paused_by", "") or ""))
    if not label or not getattr(can_do, "paused_here", False) or not isinstance(paced, dict) or can_do.paused_by in clickable:
        return clickable
    at = (paced.get("clicked_at") or {}).get(" ".join(label.split()).lower())
    if at is None:
        return clickable
    observation.setdefault("shapes", []).append({"text": label, "center_x": at[0], "center_y": at[1], "shape": True})
    return (*clickable, can_do.paused_by)


def _what_answers_the_pointer(observation: dict[str, Any], clickable: Any) -> Any:
    """What the screen has that the pointer turns into a hand over, among what she can click, though nothing else made
    it so (core/perception/where_the_pointer_turns.py): offline 2026-10-12 a title's "start", small letters the pointer
    turned into a hand over, was read and never offered, and its title was played with keys for four minutes."""
    from core.agency.what_i_can_do_here import a_click_on

    have = {_label_of(move) for move in clickable}
    more = []
    for region in [*(observation.get("layout") or ()), *(observation.get("shapes") or ())]:
        text = " ".join(str(region.get("text") or "").split()) if isinstance(region, dict) else ""
        if text and region.get("answers_the_pointer") and not region.get('pointer_ambiguous') and text not in have:
            have.add(text)
            more.append(a_click_on(text))
    return (*clickable, *more)


def _take_in_the_screen(can_do: Any, observation: dict[str, Any], drawn_where: Any, narrate: bool) -> None:
    """What she can click on the screen now, and what it says that she has not yet read.

    LIVE 2026-10-03 04:48 she clicked a game's instructions a line at a time.
    Its prose is read out once a run instead, so a watcher hears the rules she
    is playing by. A reading that mostly repeats one already given is the same
    words read again, a frame later or with the text recognised a little
    differently, and is not said twice.
    """
    from .screen_pursuit import _tell
    from .screen_pursuit_bearings import what_it_says
    from .screen_step_evidence import current_controls

    if hasattr(can_do, "observe_objects"):
        can_do.observe_objects(observation)
    clickable, says, paced = current_controls(observation, drawn_where, can_do), what_it_says(observation, drawn_where), MOVES_SAID.get()
    from core.agency.what_i_can_do_here import a_click_on
    from core.cognition.a_guide_to_a_place import THE_GUIDE

    guide = THE_GUIDE.get()
    clickable = _what_answers_the_pointer(observation, clickable)
    clickable = _where_the_way_on_was(observation, clickable, says, paced)
    clickable = _what_paused_it(observation, clickable, can_do, paced)
    clickable = _the_place_its_words_name(observation, clickable, can_do)
    from core.cognition.a_guide_to_a_place import THE_GUIDE

    from .screen_step_evidence import screen_evidence

    guide = THE_GUIDE.get()
    for procedure in (getattr(guide, "rules", None), getattr(guide, "plan", None)):
        if procedure is not None:
            procedure.observe_context(screen_evidence(observation, clickable))
    leads = getattr(can_do, "leads", None)
    if hasattr(can_do, "observe_placements"):
        can_do.observe_placements(observation)
    _what_she_has_built(can_do)
    from core.agency.mending_what_broke import heard_the_test

    heard_the_test(guide, can_do, observation, str(getattr(can_do, "last_tried", "") or ""), _tell if narrate else None)
    clickable = _as_the_guide_reads_it(clickable, says, paced, narrate,
                                       found=leads.what_things_do() if leads is not None else (),
                                       last_act=str(getattr(can_do, "last_tried", "") or ""))
    # Her bearings here (core/cognition/her_bearings.py): what tells her what to do, what stands out, and what would
    # take her away from the thing, which is not offered at all.
    bearings = _her_bearings(observation, clickable, says, can_do)
    clickable = tuple(move for move in clickable if _label_of(move) not in bearings.leaving_alone)

    looks = {a_click_on(str(region["text"])): region["look"]
             for region in (*(observation.get("shapes") or ()), *(observation.get("objects") or ()))
             if isinstance(region, dict) and region.get("text") and region.get("look")}
    from .screen_pursuit_bearings import where_to_click

    where = {move: at for move in clickable if (at := where_to_click(observation, _label_of(move))) is not None}
    from core.cognition.selector_view import UNKNOWN_SELECTOR_VIEW

    selector_view = None
    for procedure in (getattr(guide, "rules", None), getattr(guide, "plan", None)):
        current_view = getattr(procedure, "current_selector_view", None)
        held = current_view(observation, clickable) if callable(current_view) else None
        if held is None:
            continue
        if (held is UNKNOWN_SELECTOR_VIEW or (selector_view is not None
                                             and held.signature != selector_view.signature)):
            selector_view = UNKNOWN_SELECTOR_VIEW
            break
        selector_view = held
    from core.perception.presses_on_the_same_material import current_material_presses

    can_do.material_presses = current_material_presses(observation)
    can_do.looked_at(clickable, says, looks=looks, where=where, selector_view=selector_view)
    if hasattr(can_do, "pictures"):
        # What the screen reading found drawn, not written: the things that are carried (putting_things_in_place.py).
        can_do.pictures = {" ".join(str(s.get("text") or "").split()) for s in observation.get("shapes") or ()
                           if isinstance(s, dict) and s.get("text")}
    if hasattr(can_do, "asked_for_by"):
        from core.agency.what_i_can_do_here import what_is_clicked

        from .screen_pursuit_as_it_happens import AS_IT_HAPPENS

        labels = [what_is_clicked(move) or "" for move in clickable]
        reflexes = AS_IT_HAPPENS.get()
        can_do.asked_for_by(" ".join([says or "", *labels]), clickable,
                            drawn=[str(key.get("key")) for key in observation.get("keys_drawn") or () if key.get("key")],
                            counsel=str((getattr(reflexes, "keep", None) or {}).get("counsel") or ""))
        # A place whose reading says things are put in place there (core/cognition/what_this_place_is.py) is offered
        # carries as one whose words say so is.
        from core.cognition.a_guide_to_a_place import THE_GUIDE

        guide = THE_GUIDE.get()
        if guide is not None and "carry" in guide.reading.acts() and hasattr(can_do, "carrying_said"):
            can_do.carrying_said = True
        if guide is not None and hasattr(can_do, "carrying_said") and guide.rules.asks_to_carry():
            # Its rules, as read, ask for things to be carried, and say where to.
            can_do.carrying_said = True
            can_do.place_named = guide.rules.carried_to().lower() or can_do.place_named
        planned = guide.plan.next_step() if guide is not None and guide.plan is not None else None
        if planned is not None and planned.act == "carry" and planned.where and hasattr(can_do, "carrying_said"):
            # Her plan's next step carries something somewhere: there, first.
            can_do.carrying_said = True
            can_do.place_named = planned.where.lower()
    if not says or not narrate or paced is None:
        return
    words = set(says.lower().split())
    read: list[set[str]] = paced.setdefault("read", [])
    if any(len(words & before) * 2 > len(words) for before in read):
        return
    read.append(words)
    _tell(f"It says: {says}")
    if bearings.said():
        _tell(bearings.said())


def _what_she_has_built(can_do: Any) -> None:
    """What she has put in place here so far, said in a line to the guide, for a plan made again after the build is
    tested (core/cognition/a_plan_to_an_end.py): the machine builders that turned what a test showed into the right edit
    were the ones told the state of what they had built, not only that it failed (BesiegeField, 2025)."""
    from core.cognition.a_guide_to_a_place import THE_GUIDE

    guide = THE_GUIDE.get()
    placed = can_do.placed_count() if hasattr(can_do, "placed_count") else 0
    end = getattr(can_do, "chain_ends_at", None)
    if guide is None:
        return
    if not placed:
        from core.runtime.skill_contract import PredicateState

        states = getattr(can_do, "placement_states", {})
        if (any(state is PredicateState.UNKNOWN for state in states.values())
                or not states and guide.built):
            guide.built = "Previously placed work needs another look before its current state is known."
        else:
            guide.built = ""
        return
    guide.built = (f"{placed} part{'s' if placed != 1 else ''} put in place"
                   + (f", the last at {end[0]:.0%} across and {end[1]:.0%} down" if end else "")
                   + (f", turned {can_do.turned_since_placed} time(s) since" if getattr(can_do, "turned_since_placed", 0) else ""))


def read_what_the_app_runs_beside(run: dict[str, Any] | None, app: str, ends_at: float) -> bool:
    """At the start of a task in an app on this Mac: what its own program says of how it is worked, read from its
    bundle beside her work (core/perception/the_code_an_app_carries.py), to be taken into the guide when it is in.
    Read for as long as the task has. Whether it was set going."""
    import asyncio
    import time

    if not isinstance(run, dict) or not app or ends_at - time.monotonic() <= 0:
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # not a failure: with no running loop there is nowhere to set it going, and False says it was not.
        return False
    from core.perception.the_code_an_app_carries import read_what_the_app_runs
    from core.runtime.executors import run_heavy_cpu
    from core.runtime.task_ownership import create_owned_asyncio_task

    task = create_owned_asyncio_task(
        run_heavy_cpu(read_what_the_app_runs, app, timeout_s=ends_at - time.monotonic(), label="the app's program"),
        name="reading what the app runs")
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    run["what the app runs"] = task
    return True


def _take_in_what_the_app_runs(guide: Any, run: dict[str, Any] | None) -> bool:
    """What the app's program was read to say, taken into the guide once it is in, and once only. Whether it was."""
    task = (run or {}).get("what the app runs")
    if task is None or not task.done():
        return False
    run["what the app runs"] = None
    if task.cancelled() or task.exception() is not None:
        return False
    read = task.result()
    if not read:
        return False
    guide.take_in_program(read)
    return True


def _as_the_guide_reads_it(clickable: Any, says: str, paced: Any, narrate: bool, found: Any = (),
                           last_act: str = "") -> Any:
    """The screen taken into the guide to where she is (core/cognition/a_guide_to_a_place.py), what it changed said;
    and what it is to read (a count, a meter, a clock) not offered to be pressed.

    LIVE 2026-10-09 she clicked a game's "PAUSED" and "CHARGING..." to see what they did, and read a charge meter
    filling as her health.
    """
    from core.agency.what_i_can_do_here import what_is_clicked
    from core.cognition.a_guide_to_a_place import SCREEN, the_guide
    from core.language.a_way_on import how_much_it_leads_on

    from .screen_pursuit import _tell

    run = paced if isinstance(paced, dict) else None
    guide = the_guide(run, place=str((run or {}).get("place") or ""))
    _take_in_what_the_app_runs(guide, run)
    labels = [what_is_clicked(move) or "" for move in clickable]
    # What the screen asks is read from its words as a whole, not from its labels one by one: the pieces of a lesson
    # laid out around what they point at are one passage (core/cognition/reading_the_rules.py).
    news = guide.take_in(SCREEN, [says or "", *labels], passages=[says] if says else [])
    # What its sentences ask, read from their grammar and meaning beside her work (core/cognition/reading_the_rules.py),
    # set going wherever the guide takes them in; what that reading changed is said here.
    guide.read_beside()
    unsaid, guide.unsaid[:] = list(guide.unsaid), []
    if narrate:
        for line in unsaid:
            _tell(line)
    # A plan she holds is held to what the screen shows (core/cognition/a_plan_to_an_end.py). Nothing makes one now: her
    # model made them until 1 December 2026; the lesson and her map of where things lead stand in.
    from core.cognition.a_plan_to_an_end import the_screen_answered

    if found:
        guide.found_to_do = list(found)
    the_screen_answered(guide, " ".join([says or "", *labels]))
    # A way that would not open, kept with what it wants; a gain that names it, a way to go back to
    # (core/cognition/locks_she_met.py).
    from core.cognition.locks_she_met import heard_on_a_screen

    news = [*heard_on_a_screen(guide, says, [label for label in labels if label], last_act), *news]
    if narrate:
        # Said once it holds more than the screen itself says: the screen's words are read out on their own.
        if not guide.said and guide.sources - {SCREEN} and guide.says():
            guide.said = True
            _tell(guide.says())
        for line in news[:2]:
            _tell(line)
    if run is not None and run.get("goal") and says:
        # What is said of where she is (a program, a site, a game), looked up beside her work.
        from core.cognition.what_i_know_of_a_place import look_it_up_beside
        from core.rebuilding.her_model import ask_her_model

        look_it_up_beside(guide, task=str(run["goal"]), ask=ask_her_model, tell=_tell if narrate else None)
        _glance_at_where_she_is(guide, says, str(run["goal"]), _tell if narrate else None)
    return tuple(move for move, label in zip(clickable, labels, strict=True)
                 if not (label and guide.is_to_read(label) and how_much_it_leads_on(label) < 1.2))


def _glance_at_where_she_is(guide: Any, says: str, task: str, tell: Any) -> None:
    """A site or a program taken in at a glance, as a game handed to her reflexes is (core/perception/what_a_scene_is.py):
    its setting and what stands out in it, for the reading of what the place is. Where her reflexes are playing, they
    glance themselves."""
    from core.cognition.what_this_place_is import read_what_this_place_is
    from core.perception.what_a_scene_is import glance_beside

    from .screen_pursuit_as_it_happens import AS_IT_HAPPENS

    if AS_IT_HAPPENS.get() is not None:
        return
    glance_beside(_a_picture_of_what_is_in_front, guide, screen=says,
                  then=lambda: read_what_this_place_is(guide, tell=tell))


async def _a_picture_of_what_is_in_front() -> Any:
    """A picture of what she is working in: her own page where she is on one, else the screen as the person sees it
    (taken under the screen-capture policy); None where neither can be had."""
    import asyncio

    from core.skills.screen_pursuit_on_a_page import on_her_page

    on = on_her_page()
    pictures = getattr(on, "_pictures", None) if on is not None else None
    if pictures is not None:
        return await pictures()
    from core.perception.screen_perception import get_screen_perception

    path = await get_screen_perception().a_picture_of_the_screen()
    if not path:
        return None

    def read() -> Any:
        import numpy as np
        from PIL import Image

        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))

    return await asyncio.to_thread(read)


def _label_of(move: str) -> str:
    from core.agency.what_i_can_do_here import what_is_clicked

    return what_is_clicked(move) or ""


def _her_bearings(observation: dict[str, Any], clickable: Any, says: str, can_do: Any) -> Any:
    """Her bearings on the screen in front of her, kept with the play in hand for taking stock."""
    from core.cognition.her_bearings import Place, take_bearings
    from core.language.a_way_on import how_much_it_leads_on
    from core.perception.recording_the_frames_and_inputs import record_screen_options

    from .screen_pursuit_as_it_happens import AS_IT_HAPPENS

    keys = tuple(getattr(can_do, 'works', lambda: ())())
    reflexes = AS_IT_HAPPENS.get()
    labels = tuple(dict.fromkeys(_label_of(move) for move in clickable if _label_of(move)))
    apart = tuple(str(s.get("text") or "") for s in observation.get("shapes") or () if isinstance(s, dict) and s.get("stands_apart"))
    leads_on = tuple(label for label in labels if how_much_it_leads_on(label) > 1.0)
    moving = any(isinstance(r, dict) and r.get("of_its_own") for r in observation.get("layout") or ())
    place = Place(asked=str(getattr(reflexes, "goal", "") or ""), says=str(says or ""), labels=labels,
                  stands_out=tuple(dict.fromkeys(apart + leads_on)), moving=moving,
                  keys=keys)
    bearings = take_bearings(place)
    record_screen_options(observation, clickable, keys, leaving_alone=getattr(bearings, 'leaving_alone', ()))
    if reflexes is not None:
        reflexes.bearings = bearings
    return bearings


def _the_last_move_could_be_read(paced: dict[str, Any]) -> bool:
    from core.agency.reading_pace import time_to_read

    since = time.monotonic() - float(paced["at"])
    return since >= time_to_read(str(paced["line"]))


def _say_it_did_not_land(key: str, *, out_loud: bool = False) -> None:
    """Say that what she meant to do did not happen.

    Without this, saying the intention first would let the commentary drift
    from the body the moment anything refused a keystroke — which is the
    failure that put the narration after the act in the first place.
    """
    from .screen_pursuit import (
        _publish_decision,
        _tell,
    )

    said = f"{str(key).strip().capitalize()} did not land"
    _publish_decision(said, "the window did not take it", "", None)
    if out_loud:
        _tell(said)


def _expected_of(chosen: Any) -> str:
    option = getattr(chosen, "chosen", None)
    expectation = getattr(option, "expectation", None)
    return str(getattr(expectation, "describes", "") or "")


#: The longest a change has taken to appear, and how long a poll takes, both
#: measured rather than chosen. Waiting is bounded by what this world has
#: actually done, so a slow surface is waited for and a fast one is not.
_ANSWERING_TOOK: dict[str, float] = {"longest": 0.0, "quickest": 0.0}

#: The last few answers, for asking what this world usually takes.
_ANSWERS: list[float] = []

#: How many answers make a usual one. Enough to be a habit of the world
#: rather than one slow reply, few enough to follow it as it changes.
_A_FEW_ANSWERS = 8


#: How long to leave the world alone after acting, found by probing it.
_WAIT: dict[str, float] = {"seconds": 0.0}

#: The least a still reading has cost the eyes: two pictures that agree. What
#: a reading took beyond this was the world still moving when she looked.
_STILL_FLOOR: dict[str, float] = {"seconds": math.inf}


def _before_looking_again() -> float:
    """How long to leave the world alone between looks.

    Looking before the world has answered costs a look; looking long after
    costs the wait. Neither is measured by timing an answer from before the
    wait: that counted her own pause as the world's, the next pause was the
    middle of those, and each move waited longer than the one before — two
    seconds a move on a board that answers in a third of one (live,
    2026-09-18).

    So it is probed. A look that found the world already still says the wait
    was long enough and it is halved; a look that found it still moving says
    by how much it was short. Before anything is measured she looks at once,
    because the look is the measurement.
    """
    return max(0.0, _WAIT["seconds"])


def _it_was_ready(waited: float, first_look: bool, reading: dict[str, Any]) -> None:
    """What one answer says about the wait: halve it, or add what it was short by.

    Whether the world was still moving is counted, not timed. It was timed:
    a look longer than the shortest look ever taken counted as the world
    still moving, and once a look's own cost began to vary — recognition
    getting a tile on the second picture rather than the first — every look
    read as late and the wait grew by that difference every move. LIVE
    2026-09-20: eleven seconds a move by the end of a game that answers in
    a fifth of one.

    Two pictures is a world that was already at rest when she looked. More
    than two is a world that was still moving, and the time past the first
    comparison is what the wait was short by.
    """
    took = float(reading.get("seconds_to_still") or 0.0)
    if took > 0.0:
        _STILL_FLOOR["seconds"] = min(_STILL_FLOOR["seconds"], took)
    floor = _STILL_FLOOR["seconds"] if math.isfinite(_STILL_FLOOR["seconds"]) else took
    pictures = int(reading.get("pictures_to_still") or 0)
    # Pictures spent on a place that would not read were spent on
    # recognition, not on the world, which was at rest the whole time.
    was_moving = (
        False
        if reading.get("still_but_unread")
        else (pictures > 2 if pictures else took > floor)
    )
    short_by = max(0.0, took - floor) if was_moving else 0.0
    if first_look and not was_moving:
        _WAIT["seconds"] = waited / 2.0
    else:
        _WAIT["seconds"] = waited + short_by


def _how_long_to_wait() -> float:
    """How long to give the world to answer, from how long it has taken.

    Nothing is chosen here. Before she has seen a change there is no
    measurement, so the old default stands; after that it is a little more
    than the longest of the last few, which is what "long enough" means when
    the thing being waited on is the same thing every time.

    The last few, not the longest ever. One slow answer — a dialog over the
    window, a machine busy for a minute — set every wait after it for the rest
    of the run, and nothing could bring it down. LIVE 2026-09-24: a press that
    changed nothing took 105 seconds before she moved again, on a game that
    answers in under a second.
    """
    # A world found going on under her hand never comes to rest, and is not waited on to: offline 2026-10-11 a food
    # fight's first round went on for twelve seconds after an arrow was pressed, watched for a rest that never came,
    # and was lost before she threw once.
    from .screen_pursuit_as_it_happens import AS_IT_HAPPENS, a_screen_of_play_in_time

    reflexes = AS_IT_HAPPENS.get()
    if (getattr(reflexes, "under_her_hand", False) or getattr(reflexes, "play_in_sight", False)
            or a_screen_of_play_in_time(reflexes)):
        return GOING_ON_ANSWERS_S
    longest = max(_ANSWERS) if _ANSWERS else _ANSWERING_TOOK["longest"]
    return max(1.0, longest * 2) if longest else 4.0


#: How long a world that goes on under her hand is given to answer a move.
GOING_ON_ANSWERS_S = 0.6
#: How many looks in a row must find the picture still changing for the world to be taken as going on by itself.
GOING_ON_AFTER_LOOKS = 3


def _answering_took(seconds: float) -> None:
    """Remember how long the world took to answer this time."""
    took = max(0.0, float(seconds))
    _ANSWERING_TOOK["longest"] = max(_ANSWERING_TOOK["longest"], took)
    quickest = _ANSWERING_TOOK["quickest"]
    _ANSWERING_TOOK["quickest"] = took if not quickest else min(quickest, took)
    _ANSWERS.append(took)
    del _ANSWERS[:-_A_FEW_ANSWERS]


async def _settled_after(
    before: dict[str, Any],
    app: str,
    *,
    patience: float = 0.0,
    arrived: Callable[[dict[str, Any]], bool] | None = None,
    response_state: Callable[[dict[str, Any]], Any] | None = None,
    over: tuple[float, float, float, float] | None = None,
) -> tuple[dict[str, Any], bool | None]:
    """The screen once it has changed AND stopped changing, and whether it did.

    An action that moves a surface is not done when the keystroke returns; it
    is done when the surface says so. Waiting on the change rather than on a
    fixed delay means a slow page is waited for and a fast one is not.

    Waiting for it to stop as well as to start is the part that was missing.
    A board mid-slide has half moved, and half a move is not a state any rule
    describes: taken as the result of the move it disagrees with every
    hypothesis, including the true one.

    The second value is the part that matters. A click that lands on nothing
    still reports success — the click happened — so a caller that only waits
    goes on to claim a reset that never occurred. Measured live: "Began again
    1 time(s)" while the score sat unchanged at 996 the whole time.
    """
    # Compared by WHERE things are, not by what words are on the screen.
    #
    # A thing sliding across a surface changes no text at all: the same
    # numbers are there throughout, in different places. So a board mid-slide
    # reads identical to the board before the move, the settle finished on
    # the first look, and whatever was still travelling was read at wherever
    # it had got to.
    #
    # LIVE 2026-09-04 on a correctly read four by four board: the row nearest
    # the direction pressed came back unmoved, move after move, while every
    # other row landed exactly where the rule said. The true rule sat at 59%
    # of 29 — under the bar to be trusted, so nothing ever looked ahead, all
    # game, on a board she was reading perfectly.
    from core.perception.where_it_responds import places_and_text  # noqa: PLC0415
    from core.runtime.skill_contract import PredicateState

    from .screen_pursuit import (
        read_screen,
    )

    def _reading(observation: dict[str, Any]) -> tuple[Any, str]:
        """Where things are, and what the whole reading says.

        Positions alone miss a change that happens in place. A score going from
        996 to 0 does not move anything, and the reset that produced it is
        exactly what this function was written to notice — measured live,
        "Began again 1 time(s)" while the score sat unchanged. Positions alone
        also cannot be dropped: a board mid-slide has the same words in
        different places, and comparing words alone calls that unchanged.
        """
        return places_and_text(observation), str(observation.get("text") or "")

    was = _reading(before)
    started = monotonic_time()
    seen = before
    moved = False
    # Whether a look has found the world itself not yet at rest. A look that
    # timed out, or that waited out a place it could not read, says nothing
    # about the world; counted as the world being late, each one doubled the
    # next pause (live, 2026-09-24: 51 seconds before the first look).
    early = False
    first_pause: float | None = None
    still_going = 0
    while monotonic_time() - started < (patience or _how_long_to_wait()):
        pause = 0.3 if before.get("settled") is None else _before_looking_again()
        await asyncio.sleep(pause)
        looked_after = monotonic_time() - started
        if first_pause is None:
            first_pause = looked_after
        try:
            reading = read_screen(app, over=over) if over is not None else read_screen(app)
            now = await asyncio.wait_for(reading, timeout=OBSERVE_TIMEOUT_S)
        except TimeoutError:
            continue
        said = _reading(now)
        at_rest = now.get("settled") is True or bool(now.get("still_but_unread"))
        # A world still changing look after look is going on by itself and will not come to rest: offline 2026-10-12
        # each act on a timed game's court was waited on for four and a half seconds, and its clock ran out on the
        # seventh. A slide or a page turning has finished by the third look.
        # Changing: its pixels were seen moving, or, where they were not measured, it reads otherwise than the look
        # before it (things in other places, other words).
        changing = ((now.get("settled") is False and not now.get("still_but_unread"))
                    or (now.get("settled") is None and said != _reading(seen)))
        still_going = still_going + 1 if changing else 0
        if still_going >= GOING_ON_AFTER_LOOKS and response_state is None:
            if said != was and not moved:
                _answering_took(monotonic_time() - started)
            return now, said != was or moved
        measured = response_state(now) if response_state is not None else None
        if measured is PredicateState.UNKNOWN:
            early, seen = True, now
            continue
        if measured is PredicateState.UNSATISFIED and at_rest:
            return now, False
        differs = said != was if measured is None else measured is PredicateState.SATISFIED
        # A reading that was only taken once its pixels had stopped changing
        # is already the second look. Changed and still is finished, and the
        # extra reading used to confirm it cost most of a move. Still apart
        # from a place that would not read is still: the next look would
        # carry that place as unsure too.
        if differs and at_rest:
            if not moved:
                # When the change was first seen; a look that saw it moving
                # has already said so.
                _answering_took(monotonic_time() - started)
            if early:
                _it_was_ready(looked_after, False, now)
            else:
                _it_was_ready(first_pause, True, now)
            return now, True
        # Unchanged, or changed and still moving: either way she was early.
        early = True
        if not moved and differs:
            moved = True
            _answering_took(monotonic_time() - started)
            # Where she foretold the result, recognising it is knowing it has
            # landed.
            #
            # Watching until it stops changing is what she has to do when she
            # cannot say what the change will be. When she can, the arrival of
            # exactly that is the same fact and costs one reading instead of
            # two — and a reading is most of what a move costs. Measured on
            # the real board: about four seconds a move, of which nearly two
            # were the second look.
            # Only a still picture can show what she foretold having landed. A
            # picture taken while the world was still adding its own piece
            # matches the prediction and then disagrees with the next move.
            if arrived is not None and now.get("settled") is not False:
                try:
                    if arrived(now):
                        return now, True
                except (AttributeError, TypeError, ValueError) as exc:
                    record_degradation(
                        "screen_pursuit", exc, severity="info",
                        action="waited for stillness rather than for what she foretold",
                    )
        elif moved and said == _reading(seen) and (measured is None or now.get("settled") is not False):
            # Changed, and now the same twice running: it has finished.
            return now, True
        seen = now
    return seen, None if response_state is not None and not moved else moved


#: Words a dialog uses when it is asking whether you meant it.
ASKING_TO_CONFIRM = ("are you sure", "do you want to", "confirm", "this will")


def _where_it_asks(observation: dict[str, Any]) -> float | None:
    """How far down the question sits, when something is asking one."""
    for region in observation.get("layout") or []:
        text = str(region.get("text") or "").strip().lower()
        # Where a word begins: "confirm" is not in "unconfirmed".
        if any(re.search(rf"\b{re.escape(phrase)}", text) for phrase in ASKING_TO_CONFIRM):
            try:
                return float(region.get("center_y", region.get("y")))
            except (TypeError, ValueError) as why:
                # A region whose position will not parse is a region dropped
                # from the reading, and the reading is what everything about
                # the board is worked out from.
                logger.info(
                    "a region was dropped for an unreadable position: %s", why
                )
                return None
    return None


async def _answer_own_confirmation(
    before: dict[str, Any], app: str, label: str
) -> tuple[dict[str, Any], bool]:
    """Finish a reset that asked "are you sure".

    A consequential control usually asks. An agent that clicks it and walks
    away leaves the question open and nothing happens — measured live: the
    click on "New Game" landed correctly, play2048 asked "Are you sure you
    want to start a new game?", and the score sat unchanged while the run
    reported it had begun again.

    The dialog's own button is found by the question, not by classifying the
    dialog: whatever is asking sits next to the control that answers it, and
    the control that answers is not the one already pressed. On that page the
    question is "Are you sure you want to start a new game?" and the answer
    is "Start New Game", directly below it.

    Only ever done when she chose the action being confirmed, and only for a
    control carrying the label she already decided to press.
    """
    seen, changed = await _settled_after(before, app)

    # A change that is a question is not a completed action.
    #
    # The screen does change when a dialog opens, so "it changed" would have
    # been read as "it worked" — and the run would carry on with the question
    # still up and nothing actually done.
    asked_at = _where_it_asks(seen)
    if asked_at is None:
        return seen, changed

    pressed = _where_clicked(before, label)
    best: tuple[float, float, float] | None = None
    for region in seen.get("layout") or []:
        text = str(region.get("text") or "").strip().lower()
        if not any(word in text for word in RESTART_LABELS):
            continue
        try:
            cx = float(region.get("center_x", region.get("x")))
            cy = float(region.get("center_y", region.get("y")))
        except (TypeError, ValueError):
            continue
        if pressed is not None and abs(cx - pressed[0]) < 0.02 and abs(cy - pressed[1]) < 0.02:
            # The control she already pressed. Pressing it again re-asks.
            continue
        # The answer sits below the question and near it.
        if cy <= asked_at:
            continue
        distance = cy - asked_at
        if best is None or distance < best[0]:
            best = (distance, cx, cy)

    if best is None:
        return seen, False
    _distance, cx, cy = best
    if not await click_normalized(cx, cy, expect_app=app, bounds=list(seen.get("bounds") or [])):
        return seen, False
    answered, moved = await _settled_after(seen, app)
    # And it is only done when nothing is still asking.
    return answered, bool(moved and _where_it_asks(answered) is None)


def _where_clicked(observation: dict[str, Any], label: str) -> tuple[float, float] | None:
    """Where the control she pressed was, so it is not pressed again."""
    found = restart_control(observation)
    if found is None:
        return None
    _label, x, y = found
    return (x, y)


def _where(region: Any) -> tuple[str, float, float]:
    """A text run's identity: what it says and roughly where it says it."""
    try:
        return (
            str(region.get("text") or "").strip().lower(),
            round(float(region.get("center_x", region.get("x", 0.0))), 2),
            round(float(region.get("center_y", region.get("y", 0.0))), 2),
        )
    except (TypeError, ValueError, AttributeError):
        return ("", 0.0, 0.0)


async def _say_line(line: str) -> None:
    """Hand one line to every surface a person might be watching. Never raises."""
    try:
        from core.agency.narrator import Narrator

        Narrator.say_everywhere(line)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        await _narrate(line)


async def _narrate(line: str, because: str = "") -> None:
    """Offer one line to whatever surface is listening. Never raises."""
    try:
        from core.perception.ambient_presence import get_ambient_presence

        get_ambient_presence().offer_utterance(
            f"{line} — {because}" if because else line
        )
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        logger.debug("screen pursuit narration unavailable: %s", line)
