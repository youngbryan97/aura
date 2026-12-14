"""Pursue a goal on screen: look, act, look again, until it is done.

Every part of this already existed and none of them were connected.

``FluidExecutor.pursue`` closes a perceive-decide-act loop with governance and
verification. ``host_automation.get_screen_text`` reads the screen and now
returns WHERE each run of text sat. ``perception_demand`` keeps her eyes open
at task cadence while she acts, instead of the 0.1Hz a foreground generation
used to impose. ``hotkey`` and ``click_at`` press keys and click points.

What was missing was any way to ASK for the combination. Every skill in the
registry performs ONE act and returns; nothing could watch something change
and keep going. So tasks that are trivially describable — "wait for that build
to finish and tell me if it fails", "keep pressing next until the form is
done", "play this until you win" — had no path through the system at all, and
the shape of the failure was always the same: she did one step and stopped.

This is deliberately not about any particular screen. It takes a goal, a way
to recognise success in what is read back, and a bound; it decides each move
from the CURRENT reading rather than from a plan written in advance. A build
log, a wizard, an installer and a game are the same problem.

The decision itself is delegated to a policy callable, so the loop does not
own any judgement about what to press. That keeps the cognition where
cognition lives and leaves this module as what it is: a way to keep looking.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, Field

from core.cognition.getting_ready_for_what_is_coming import WhatUsuallyComes
from core.cognition.how_far_to_go_before_looking import HowFarToGo
from core.cognition.marks_she_leaves_behind import MarksOnTheGround
from core.cognition.the_furthest_she_has_got import TheFurthestSheHasGot
from core.cognition.the_ones_she_reaches_for import (
    TheOnesSheReachesFor,  # noqa: F401  (read at call time by the lifted module)
)
from core.cognition.what_an_act_costs_beyond_now import WhatEachActHasLeft
from core.cognition.what_happens_while_she_acts import WhatItCostsToBeBusy
from core.cognition.what_having_it_lets_her_do import WhatOpensWhat
from core.cognition.what_she_has_set_in_motion import WhatIsComing
from core.cognition.which_way_to_win import (
    which_way_to_win,  # noqa: F401  (read at call time by the lifted module)
)
from core.runtime.errors import (
    record_degradation,  # noqa: F401  (read at call time by the lifted module)
)
from core.runtime.task_ownership import create_owned_asyncio_task
from core.runtime.watched_goal import PURSUIT_SECONDS, a_cycle_took
from core.runtime.what_she_learned import (  # noqa: F401  (read at call time by the lifted module)
    TRUST_CARRIED_OVER,
    named,
    recall,
    remember,
    what_it_is_called,
)
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

from .screen_pursuit_bearings import (
    _AS_IT_USUALLY_IS,  # noqa: F401
    A_SCREENFUL_AT_LEAST,  # noqa: F401
    DEFAULT_MOVES,
    ENOUGH_TO_BE_A_THING,  # noqa: F401
    LANGUAGE_EVERY,
    MOST_OF_A_SCREEN,  # noqa: F401
    PRESS_ON,  # noqa: F401
    RESTART_LABELS,  # noqa: F401
    SAY_LESS,  # noqa: F401
    SCREENFULS_TO_LOOK,  # noqa: F401
    SEE_IT_THROUGH,  # noqa: F401
    SETTLE_AFTER_SCROLL_S,  # noqa: F401
    SLOW_DOWN,  # noqa: F401
    START_OVER,  # noqa: F401  (read at call time by the lifted module)
    _a_screenful,  # noqa: F401
    _a_step_back,  # noqa: F401
    _ask_again_after,  # noqa: F401
    _both_of_the_thing,  # noqa: F401
    _bring_it_into_view,
    _by_how_much_room,  # noqa: F401
    _how_much_the_tally_moved,  # noqa: F401
    _in_the_same_grid,  # noqa: F401
    _is_a_thing_laid_out,  # noqa: F401
    _moves_she_will_not_make,  # noqa: F401
    _moves_that_leave_her_nothing,  # noqa: F401
    _she_got_further,  # noqa: F401
    _take_the_run_its_bearings,  # noqa: F401
    _the_biggest_thing_on_it,  # noqa: F401
    _time_left,  # noqa: F401
    _was_of_that_window,  # noqa: F401
    _what_she_is_not_reading,  # noqa: F401
    _what_there_is_to_aim_at,  # noqa: F401
    _within_a_move,  # noqa: F401
    _within_the_run,
    _worth_holding,  # noqa: F401
    a_run_she_can_carry,  # noqa: F401
    a_way_back_that_was_not_there,  # noqa: F401
    am_i_there,  # noqa: F401
    pacing_options,  # noqa: F401
    restart_control,
    restart_controls,  # noqa: F401
    screen_options,  # noqa: F401
    ways_out,
)
from .screen_pursuit_blockers import clear_what_blocks_the_run
from .screen_pursuit_decision import decide_the_next_move
from .screen_pursuit_judging import (  # noqa: F401  (re-exported: they were defined here)
    _judge_what_she_judges_by_in_her_model,
)
from .screen_pursuit_looking import (
    _ANSWERING_TOOK,  # noqa: F401
    _WHY_SHE_CANNOT_LOOK,  # noqa: F401  (read at call time by screen_pursuit_steps)
    ASKING_TO_CONFIRM,  # noqa: F401
    LONGER_THAN_USUAL,  # noqa: F401
    MOVES_SAID,
    OBSERVE_TIMEOUT_S,  # noqa: F401
    PASSES_ON_ITS_OWN,  # noqa: F401  (read at call time by screen_pursuit_steps)
    _answer_own_confirmation,  # noqa: F401  (read at call time by the lifted module)
    _bring_the_thing_back_to_the_front,
    _covers,
    _expected_of,  # noqa: F401
    _her_reasoning,
    _how_full,  # noqa: F401
    _how_long_a_look_takes,  # noqa: F401
    _how_long_to_wait,  # noqa: F401
    _move_her_own_surface_aside,  # noqa: F401
    _narrate,  # noqa: F401
    _no_more_than_a_fresh_one_is_worth,  # noqa: F401
    _say_intent,  # noqa: F401
    _say_line,  # noqa: F401  (read at call time by screen_pursuit_steps)
    _settled_after,  # noqa: F401
    _the_best_reading_available,  # noqa: F401
    _the_kind_of_world_this_is,  # noqa: F401
    _the_thing_she_is_acting_in,  # noqa: F401
    _what_being_refused_a_look_means,  # noqa: F401  (read at call time by screen_pursuit_steps)
    _what_she_could_not_learn_from,  # noqa: F401
    _where,  # noqa: F401
    _where_clicked,  # noqa: F401
    _where_it_asks,  # noqa: F401
    _why_nothing_answers,  # noqa: F401
    clear_what_is_in_front,  # noqa: F401
    wait_for_a_screen_to_look_at,  # noqa: F401  (read at call time by screen_pursuit_steps)
)
from .screen_pursuit_observing import observe_the_screen
from .screen_pursuit_steps import (  # noqa: F401  (re-exported: they were defined here)
    _how_this_world_answers_her,
    _keep_the_screen_awake,
    _pursue_on_screen_part_2,
    _pursue_on_screen_part_5,
    _pursue_on_screen_part_6,
    _pursue_on_screen_part_7,
    _pursue_on_screen_result,
    _pursue_on_screen_she_has_taken,
    _pursue_on_screen_where_her_actions,
    _remember_how_worlds_like_it_move,
    _start_the_narrator,
    _the_endings_kept,
    _wait_for_a_screen_or_stop,
)
from .screen_pursuit_surface import (
    DECLINES_AND_NOTHING_ELSE,  # noqa: F401
    LABEL_REACH,  # noqa: F401
    PRESSABLE_KEYS,
    _a_pass_in_moves,  # noqa: F401
    _bound_to_a_window,  # noqa: F401
    _looks_like,  # noqa: F401
    _matches,  # noqa: F401
    _the_part_of,
    _value_is_on_screen,  # noqa: F401
    _who_the_screen_belongs_to,
    click_normalized,  # noqa: F401  (read at call time by the lifted module)
    goal_reached,
    labelled_by,  # noqa: F401
    press,
    the_end_read_as_reached,
    window_bounds,
)

#: Returned by an extracted block that did NOT return early. A unique
#: object, so no value a block legitimately returns can be mistaken for it.
_SEAM_FELL_THROUGH = object()

logger = logging.getLogger("Aura.ScreenPursuit")


def _read_back(part: str, reader: str) -> None:
    """Registers how the part of a world's record kept under ``part`` is read again: by the reader the pursuit reads it
    with (``reader``, "module:Class"), and written back out. A part kept with something in it that reads back as
    nothing is a world she has forgotten without being told."""
    from core.runtime.what_she_learned_still_holds import replays

    @replays(part)
    def _read_again(_world: str, record: dict[str, Any]) -> list[str]:
        import importlib

        module, name = reader.split(":")
        kept = record.get(part)
        held = getattr(importlib.import_module(module), name).from_memory(kept or {})
        return ["it was kept with something in it and reads back as nothing"] if kept and not held.as_memory() else []


for _part, _reader in (("acts", "core.agency.what_i_can_do_here:WhatWorksHere"),
                       ("moves", "core.perception.how_it_moves:HowItMoves"),
                       ("skill", "core.agency.what_worked_before:WhatWorkedBefore"),
                       ("lines", "core.agency.what_worked_before:WhatWorkedBefore"),
                       ("world", "core.perception.what_the_world_does:WhatTheWorldDoes")):
    _read_back(_part, _reader)


#: How many times a blocker may be attacked before the run reports it.
#:
#: A dismissal Step succeeds when the KEY WAS PRESSED, not when the overlay
#: went away — the same "an action that ran is not an action that worked"
#: distinction the loop exists to enforce, which the blocker path was itself
#: exempt from. Measured live: a page modal that ignores Escape produced forty
#: cycles of Escape and zero moves, each one reported as verified progress.
#:
#: After this many attempts the loop stops trying and says what is in the way.
#: Deciding what ELSE to do about an unknown dialog is cognition's job, not a
#: loop's: the honest end is a named obstacle, never a spin.
MAX_BLOCKER_ATTEMPTS = 3

#: How many graded attempts travel into the next decision. Enough to notice a
#: move that stopped working, short enough that old evidence stops steering.
RECENT_ATTEMPTS = 4
#: How many times one run will go back and look up how the task is done.
#: How many readings in a row have to show the same thing before a run is
#: handed back to the person. A page carries things that go away on their
#: own; a dialog only the person can answer does not.
TWICE_BEFORE_HANDING_BACK = 2

#: Beyond this the problem is not that she is missing a strategy.
MAX_RELEARNS = 2



class ScreenPursuitInput(BaseModel):
    goal: str = Field(..., min_length=1, max_length=400)
    #: Text that appearing on screen means the goal is reached. Matched
    #: case-insensitively against the reading, as a regular expression when it
    #: is one and as plain text otherwise.
    #:
    #: Allowed to be empty, because a request can name a process without
    #: naming an end — "play it and work out how it moves". Then the screen
    #: never says finished, ``goal_reached`` never fires, and the run ends on
    #: the cycle count and the clock it was given, which it always had.
    success_when: str = Field(default="", max_length=200)
    #: Restrict the match to a horizontal band of the screen, top-down, 0..1.
    #:
    #: Needed the moment this meets a real page. On play2048.co the word "2048"
    #: appears in the browser tab, the page heading and a welcome modal — all
    #: above y=0.15 — while the board tiles sit between y=0.25 and y=0.85. A
    #: whole-reading match for "2048" therefore succeeds before a single move
    #: is made, and the loop reports victory on the title.
    #:
    #: Nothing here is about 2048. Any page whose chrome repeats the word being
    #: waited for has the same problem: a build log inside a window titled with
    #: the branch name, a progress dialog in an app whose name contains
    #: "complete". The band is how a caller says "in the content, not the
    #: furniture".
    success_region_top: float = Field(default=0.0, ge=0.0, le=1.0)
    success_region_bottom: float = Field(default=1.0, ge=0.0, le=1.0)
    #: A control this task may click when something is blocking it and nothing
    #: generic is safe to press — "New Game", "Start", "Continue". The loop
    #: never infers this; the caller declares it.
    unblock_with: str = Field(default="", max_length=80)
    #: The moves this task is about, when they are not the arrow keys.
    #:
    #: A vocabulary is part of a task, not part of a screen. Stepping through
    #: a wizard is tab and return; a board is the arrows; a video is space.
    #: Offering every pressable key everywhere would put escape and return in
    #: front of a decision that has no business reaching for them.
    move_keys: list[str] = Field(default_factory=lambda: list(DEFAULT_MOVES), max_length=12)
    #: Where the task happens, when she has to get there first. A URL is
    #: opened; a name is searched for and the destination decided.
    open_page: str = Field(default="", max_length=300)
    #: How much rides on this run, 0..1. Above 0.7 the decision is sharpened
    #: by deep deliberation rather than a single amplified pass.
    stakes: float = Field(default=0.5, ge=0.0, le=1.0)
    #: A URL or title fragment identifying the page this run is about.
    #:
    #: Checked every cycle and restored by tab when it drifts. Without it a
    #: run cannot tell that the browser moved: a stray click sent one to a
    #: different site and it carried on reading and acting there, because
    #: appearance alone cannot answer "is this still the thing I was working
    #: on" — two pages can look alike and one page can change.
    expect_page: str = Field(default="", max_length=200)
    #: The application this run is driving. Its keystrokes are refused unless
    #: this application is frontmost at the moment of sending, so a run cannot
    #: type into whatever the person switched to. Empty means unaimed, which is
    #: only right when nothing is being driven.
    target_app: str = Field(default="", max_length=120)
    max_cycles: int = Field(default=200, ge=1, le=2000)
    max_seconds: float = Field(default=600.0, ge=1.0, le=3600.0)
    #: When the whole thing must be over, on the same monotonic clock. Set by
    #: a caller that started counting before this action did.
    deadline_at: float = Field(default=0.0, ge=0.0)
    narrate: bool = Field(default=True)
    resume: bool = Field(default=False)


ObservationPolicy = Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]]











def a_board_waited_on(pending: dict[str, Any]) -> bool:
    """Whether a board of pieces she found would not take a move yet: it is waited on, and the controls around it are
    the way on, not the keys, however long the look for one took. LIVE 26 November 2026 her model spent eleven seconds
    on which control to press, the board's eight-second wait ran out, and she pressed the up arrow at a finished game."""
    return bool(pending.get("board_would_not_take")) or time.monotonic() < float(pending.get("board_left_until", 0.0))


def nothing_has_answered(pending: dict[str, Any], can_do: Any) -> bool:
    """Whether nothing she has done here has answered her: nothing she did changed the screen, or the board of pieces
    on it has not taken a move since it last would not. A board that would not take a move has not answered her
    either, so the controls around it are the way on, until the board takes one. LIVE 23 November 2026 En Croissant showed a game already over, and she sat down
    at its board sixteen times in four and a half minutes and never pressed "New Game", because a key of hers had done
    something there before."""
    if pending.get("board_would_not_take") or time.monotonic() < float(pending.get("board_left_until", 0.0)):
        return True
    return not any((getattr(can_do, "did_something", None) or {}).values())

async def read_screen(
    app_name: str = "", over: tuple[float, float, float, float] | None = None
) -> dict[str, Any]:
    """One reading: the words, and where they were.

    Scoped to `app_name`'s window when one is given, and this is not an
    optimisation.

    A full-screen reading is a reading of the DESKTOP, and a loop driving one
    application then sees every other application's text as if it belonged to
    the task. Measured live: a run driving a browser detected an "overlay" in
    another app's window, clicked at those screen coordinates, and pulled focus
    away from the thing it was driving — after which every keystroke was
    correctly refused and every reading described the wrong window. The loop
    had no way to notice, because to it the desktop and the task looked the
    same.

    Positions stay normalized 0..1, now against the WINDOW rather than the
    screen, so a caller's region band means "part of the thing I am driving"
    instead of "part of the display it happens to sit on" — which is what makes
    a band portable across window sizes and monitors.
    """
    from core.skills.screen_pursuit_on_a_page import on_her_page

    on = on_her_page()
    if on is not None:
        return await on.read(over)
    from core.capabilities.host_automation import get_host_automation
    from core.perception.what_the_pixels_show import look_at_window

    # From the window's own pixels, when the window server can be asked.
    #
    # A capture by window number cannot contain anything drawn over the
    # window, takes a tenth of a second rather than a subprocess and a file,
    # and comes back with the places a grid has whether or not anything is
    # written in them. The path below is kept for when there is no window
    # server to ask.
    if app_name:
        seen = await look_at_window(app_name, over)
        if seen is not None:
            return seen
        logger.info("reading %r from a picture of its rectangle, not from its own pixels", app_name)
    window = await window_bounds(app_name) if app_name else None
    if app_name and not window:
        return {
            "ok": False, "text": "", "layout": [], "bounds": [],
            "error": "target_window_unavailable",
        }
    # Read the thing at the size the thing is.
    #
    # A window is mostly not the task. Reading all of it spends the whole
    # picture on tabs, an address bar, an advertising rail and a footer, and
    # what is left for the part she is acting on is a few pixels a character —
    # which is how a board drawn on a canvas comes back as scattered noise.
    # LIVE 2026-08-29: 67 acts that moved something, and the best hypothesis
    # got 5 of them right, on a board that was drawn perfectly well.
    #
    # Given the part she is using, only that part is read, so every pixel of
    # the picture is spent on it.
    bounds = _the_part_of(window, over) if (window and over) else window
    receipt = await get_host_automation().get_screen_text(
        region=bounds, retain_screenshot=False
    )
    # Who the picture is actually of.
    #
    # A rectangle is not a window. The capture takes whatever is drawn in
    # that part of the display, so a window sitting over hers comes back
    # scoped to her app, the right shape, the right size, and full of
    # somebody else's words — and scoped_to, which exists to catch a reading
    # of the desktop, says it is hers because the bounds were found.
    #
    # LIVE 2026-09-04, driving the 2048 app: arrangements laid into her four
    # by four board reading ". The White House 12h Walker Kessler | .
    # ARCADE.GOV . Show more", learned from as though they were the game, and
    # every move across one of them recorded as having changed nothing.
    #
    # She already refuses to TYPE into a window that is not in front. This is
    # the same rule for looking, and it is the same reason.
    in_front, showing = _who_the_screen_belongs_to(app_name) if app_name else ("", True)
    return {
        "ok": bool(getattr(receipt, "success", False)),
        "text": str(getattr(receipt, "result", "") or ""),
        "layout": list(getattr(receipt, "layout", []) or []),
        "error": str(getattr(receipt, "error", "") or ""),
        "scoped_to": app_name if bounds else "",
        "bounds": list(bounds) if bounds else [],
        # What the positions in the layout are shares OF. A caller that asked
        # for part of a window gets positions within that part, and saying so
        # is what stops a band being applied twice.
        "read_within": "the part" if (window and over) else "the window",
        #: What was in front when the picture was taken. Empty when nobody
        #: asked for an application, which is the unaimed case.
        "in_front_then": in_front,
        #: Whether that application was drawing anything on the screen at
        #: all. A window on another Space keeps its position — the bounds
        #: come back exactly as before — while none of its pixels are on the
        #: display being photographed.
        "her_window_showing": showing,
        "at": time.time(),
    }

















async def current_page_identity() -> dict[str, str]:
    """Where the browser is right now, or empty strings. Never raises."""
    from core.skills.screen_pursuit_on_a_page import on_her_page

    on = on_her_page()
    if on is not None:
        return await on.identity()
    try:
        from core.capabilities.browser_controller import get_browser_controller

        return await get_browser_controller().current_page()
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as why:
        # "unavailable" was true of a browser that is not running, one that
        # refused, and one that is not installed, and told them apart for
        # nobody.
        return {"url": "", "title": "", "error": f"unavailable: {type(why).__name__}: {why}"}
















class ScreenPursuitSkill(BaseSkill):
    """Keep looking at the screen and acting until a goal is reached."""
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT


    name = "pursue_on_screen"
    description = (
        "Pursue a goal on screen over many steps: read the screen, decide one "
        "action, do it, read again, and repeat until a described condition "
        "appears or a bound is reached. Use for anything that needs watching "
        "rather than a single action — waiting for a long job and reacting to "
        "how it ends, stepping through a wizard, or playing something. Give "
        "the goal and the text that means it is done."
    )
    input_model: type[BaseModel] | None = ScreenPursuitInput
    timeout_seconds: float = 900.0
    metabolic_cost: int = 6
    requires_approval = False
    # Same authority as computer_use: this presses keys on the foreground
    # desktop, and calling it anything gentler would be understating it.
    effect_scope = "foreground_desktop_control"

    async def execute(self, params: Any, context: dict[str, Any]) -> dict[str, Any]:
        if isinstance(params, dict):
            params = ScreenPursuitInput(**params)
        policy = (context or {}).get("screen_policy")
        return await pursue_on_screen(
            goal=params.goal,
            success_when=params.success_when,
            policy=policy,
            max_cycles=params.max_cycles,
            max_seconds=params.max_seconds,
            deadline_at=params.deadline_at,
            narrate=params.narrate,
            region_top=params.success_region_top,
            region_bottom=params.success_region_bottom,
            target_app=params.target_app,
            expect_page=params.expect_page,
            unblock_with=params.unblock_with,
            move_keys=tuple(params.move_keys or DEFAULT_MOVES),
            stakes=params.stakes,
            open_page=params.open_page,
            resume=params.resume,
        )



































#: The one heading every line she takes in a world is filed under.
#:
#: A move is graded against the KIND of position it was made from, because a
#: move that helps in a corner may not help in the middle. A line is not: it
#: is the thing she holds ACROSS positions, and grading it per position would
#: be grading it as if it were a move.
A_LINE_HERE = "the line to take here"

#: What a property she has just invented is worth, until a trial says
#: otherwise. The same weight the authored measures start at, because there is
#: no reason to trust one she wrote less than one she was given before either
#: has been tried.
WORTH_TRYING_AT = 0.4

























































async def _only_her_own_window_in_front() -> bool:
    """Whether the application in front is hers: the one she talks to the person in, never the thing she acts in.

    Only while a window of hers is up, which her host polling her says: with none, what is in front is not hers.
    """
    from core.config import get_config

    try:
        from core.perception.ambient_presence import get_ambient_presence

        if not get_ambient_presence().drawing_surface_attached():
            return False
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Whether her drawing surface is attached could not be read: %s", exc)
        return False
    try:
        named = str(getattr(get_config(), "app_name", "") or "").strip().lower()
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Her app's name could not be read: %s", exc)
        named = ""
    front = (await _frontmost()).strip().lower()
    return bool(front) and front in {named, "aura", "aura-launcher"} - {""}


async def _frontmost() -> str:
    """The application in front, for a run that was never told which one."""
    from core.skills.screen_pursuit_on_a_page import on_her_page

    on = on_her_page()
    if on is not None:
        return on.name
    try:
        from core.capabilities import window_server

        owner = window_server.front_owner()
        if owner:
            return owner
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as why:
        logger.debug("the window server could not say what is in front: %s", why)
    try:
        from core.capabilities.host_automation import get_host_automation

        receipt = await get_host_automation().get_frontmost_app()
        found = str(getattr(receipt, "result", "") or "").strip()
        return found if getattr(receipt, "success", False) else ""
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(
            "screen_pursuit", exc, severity="info", action="acted without knowing the window"
        )
        return ""












#: What she learned in one world carries to another world of the same kind,
#: and what stays behind.
#:
#: A rule about how a thing moves is about the kind of thing, so it carries.
#: Which of her keys do anything, what has worked from a position of a given
#: shape, whether the world adds things of its own, which lines were worth
#: holding — all of those are about the kind too.
#:
#: What does not carry is everything about WHERE: which part of this screen
#: answers to her, the grid it is drawn on, which of its places move rather
#: than report, and how to get to it. Two worlds of a kind move alike; they
#: are not drawn alike, and carrying a band from one to another would put her
#: keystrokes into the wrong part of the second.
CARRIES_TO_A_WORLD_LIKE_IT = ("moves", "acts", "skill", "world", "lines", "lines_held")














#: How many looks are kept to work out what looking costs here. Enough that
#: one slow read does not move the bound, few enough that it follows a machine
#: that has become busy.
LOOKS_REMEMBERED = 12








#: The refusals that mean there IS a screen and she cannot tell what is on it,
#: which is a different situation from having nothing to look at: the thing
#: she wants may simply not be in front, and going to get it is hers to do.
SOMETHING_ELSE_IS_IN_FRONT = frozenset({"foreground_unknown", "browser_title_unknown"})


















async def _whats_on_top(
    mine: str, over: tuple[float, float, float, float] | None = None
) -> str:
    """The first thing above her work, or nothing. See :func:`_everything_on_top`."""
    from core.skills.screen_pursuit_on_a_page import on_her_page

    if on_her_page() is not None:
        # Nothing on the screen is over a page the browser photographs itself.
        return ""
    above = await _everything_on_top(mine, over=over)
    return above[0] if above else ""


async def _everything_on_top(
    mine: str, over: tuple[float, float, float, float] | None = None
) -> tuple[str, ...]:
    """What is above her window AND over the part of it she is using.

    Read from the window server rather than from what claims to be frontmost:
    a dialog can sit above everything while the application underneath is
    still the frontmost one, which is exactly the case that fools every other
    check.

    ``over`` is the part of the screen that answers to her, as she worked it
    out. Without it, anything above her counts — which is the honest reading
    before she knows where the task lives, and the wrong one after.

    Being above her window is not being in her way. LIVE 2026-08-29, on
    play2048.co with the board found and read: a notification banner in the
    corner was reported as in front of the game, she pressed Escape at it
    three times, it stayed where it was, and the run ended having made no
    moves — "nothing on screen offered a move" — with the board untouched and
    entirely visible the whole time.
    """
    try:
        import Quartz  # noqa: PLC0415

        windows = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID
        )
        hers = await window_bounds(mine) if over else None
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(
            "screen_pursuit", exc, severity="info", action="could not see what is on top"
        )
        return ""
    ours = str(mine or "").strip().lower()
    above: list[str] = []
    for window in windows or []:
        try:
            layer = int(window.get("kCGWindowLayer", 0) or 0)
            owner = str(window.get("kCGWindowOwnerName", "") or "")
        except (TypeError, ValueError, AttributeError):
            continue
        # Ordinary windows sit at zero. Anything above that is over everything,
        # including hers, whatever claims to be frontmost.
        if not (0 < layer < ABOVE_EVERYTHING and owner and owner.lower() != ours):
            continue
        if over is not None and hers and not _covers(window, over, hers):
            continue
        above.append(owner)
    return tuple(sorted(set(above), key=above.index))


#: Where the menu bar, the dock and the system's own furniture live. A window
#: above ordinary windows but below these is something put in front of her.
ABOVE_EVERYTHING = 20






async def _set_out(
    *, goal: str, target_app: str, move_keys: Any, narrate: bool, ends_at: float, display: AsyncExitStack,
) -> Any:
    """Prepare for the first look and acquire a display lease if needed.

    The early response is ``_SEAM_FELL_THROUGH`` when the pursuit goes on.
    """
    # A walk to something in a world seen through a camera is its own loop.
    from core.runtime.watched_goal import a_trip_asked_for

    if target_app and a_trip_asked_for(goal):
        from core.skills.in_a_world_through_a_camera import a_trip_for_the_pursuit

        return await a_trip_for_the_pursuit(
            a_trip_asked_for(goal), target_app, move_keys,
            tell=_tell if narrate else None, within_s=max(1.0, ends_at - time.monotonic()),
        )
    # How far she could see is a fact about this run, not the last one.
    from core.agency.looking_ahead import forget_how_far_she_saw

    forget_how_far_she_saw()
    # The display stays awake from here, not from the first keystroke.
    #
    # Between being asked and getting to the thing there is finding it,
    # bringing it forward and waiting for whatever is in the way — minutes,
    # in which nobody has touched the machine and its idle timer runs out
    # under her (live, 2026-09-18, twice).
    await _keep_the_screen_awake(display, target_app)
    return await _wait_for_a_screen_or_stop(ends_at=ends_at, target_app=target_app)


def _a_handed_over_run_is_over(observation: dict[str, Any], can_do: Any) -> bool:
    """Whether the run handed over is over; a run whose page has shown nothing for a while is, to be begun again
    (core/agency/a_page_gone_blank.py)."""
    from core.agency.a_page_gone_blank import GONE_BLANK, gone_blank

    from .screen_pursuit_as_it_happens import AS_IT_HAPPENS, a_handed_over_run_is_over

    quick = AS_IT_HAPPENS.get()
    if quick is not None and not quick.over_because and gone_blank(quick.keep, observation, time.monotonic()):
        logger.info("the run is over: %s", GONE_BLANK)
        quick.over_because = GONE_BLANK
    return a_handed_over_run_is_over(observation, made=sum(can_do.did_something.values()), can_do=can_do)


async def pursue_on_screen(
    *,
    goal: str,
    success_when: str,
    policy: ObservationPolicy | None = None,
    think: Any = None,
    move_keys: Sequence[str] = DEFAULT_MOVES,
    max_cycles: int = 200,
    max_seconds: float = PURSUIT_SECONDS,
    deadline_at: float = 0.0,
    finish_by: float = 0.0,
    narrate: bool = True,
    region_top: float = 0.0,
    region_bottom: float = 1.0,
    target_app: str = "",
    expect_page: str = "",
    unblock_with: str = "",
    stakes: float = 0.5,
    open_page: str = "",
    research: bool = True,
    lived: bool = True,
    spine: Any = None,
    graph: Any = None,
    drawn_at: tuple[float, float, float, float] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run the loop. Returns the receipt the executor produced.

    ``drawn_at`` is where in the window the page draws the thing, when the
    caller has already measured it — a browser pursuit handing over the game it
    opened knows the canvas exactly, including one inside a component's shadow
    root that the front browser cannot be asked about.

    With neither ``policy`` nor ``think``, the loop decides through her own
    reasoning: :func:`core.agency.deliberate_action.deliberate` picks from the
    moves that are really available, predicts what should be different once
    the move lands, and the next reading checks that prediction. A broken
    prediction is fed back as evidence, which is what lets a run change its
    mind rather than repeat a move that does nothing.

    ``policy`` still overrides everything, for a caller that has its own
    judgement or a test that needs a fixed one. ``think`` replaces only the
    reasoning, keeping the predict-and-check loop around it.
    """
    # What she says out loud in this run, kept for the report of it: the turn that hands the run over reports what
    # happened from these, not from a count of steps.
    said_this_run: list[str] = []
    said_token = _SAID_THIS_RUN.set(said_this_run)
    from core.agency import what_she_is_doing as doing
    from core.agency.deliberate_action import Attempt
    from core.agency.how_good_is_this import (
        AS_GOOD_A_GUESS_AS_ANY,
        INVENTED,
        promote,
    )
    from core.agency.how_good_is_this import a_trial_is_running as _a_trial_is_running
    from core.agency.inventing_a_measure import measure_named
    from core.agency.standing_strategy import Strategy
    from core.agency.what_i_can_do_here import WhatWorksHere
    from core.agency.what_i_cannot_explain import WhatICannotExplain
    from core.agency.what_makes_it_good_here import WhatMakesItGoodHere
    from core.agency.what_worked_before import WhatWorkedBefore
    from core.perception.how_it_moves import HowItMoves
    from core.perception.what_the_world_does import WhatTheWorldDoes
    from core.perception.where_it_responds import describe, what_is_there
    from core.skills.fluid_executor import Step
    from core.world_model.unified_world_model import UnifiedWorldModel

    # The clock starts when she takes this on, not when the first key lands.
    #
    # Finding the page and opening it is part of the task and used to be free:
    # the pursuit's own budget began afterwards, so the outer deadline — the
    # one that only has room to report — was reached first and won. Live
    # 2026-08-26: sixty-five narrated moves, nine approaches held, cancelled
    # from outside and reported as "Completed 0/0 steps".
    began = time.monotonic()
    ends_at = min(began + float(max_seconds), float(deadline_at) if deadline_at > 0.0 else math.inf)
    # A game begun before ``ends_at`` is played to its own end, up to ``finish_by`` (WatchedGoal.finishing_seconds).
    finishes_at = max(ends_at, float(finish_by))
    # What her own practice changed in this application is set back before anything else is done there
    # (core/skills/screen_pursuit_a_setting.py).
    from .screen_pursuit_a_setting import with_what_she_puts_back

    goal = with_what_she_puts_back(goal, target_app)
    from uuid import uuid4

    MOVES_SAID.set({"at": 0.0, "line": "", "goal": goal, "place": target_app or expect_page or open_page,
                    "episode": uuid4().hex})
    # What the app's own program says of how it is worked, where it carries one that can be read, read beside her work
    # and taken into the guide when it is in. A page's program is read where the page is (sovereign_browser_guide).
    if target_app and not (expect_page or open_page):
        from .screen_pursuit_looking import read_what_the_app_runs_beside

        read_what_the_app_runs_beside(MOVES_SAID.get(), target_app, ends_at)
    # Somewhere to act in. A run that names no application and no page acts in what is in front, and where that is her
    # own window there is nothing to act in: LIVE 8 November 2026, rehearsal 10, a request to pick a cartoon was kept
    # at as a game, 200 key presses into her own window ("brought 'Aura' back to the front"), for 14 minutes.
    if not (target_app or expect_page or open_page) and await _only_her_own_window_in_front():
        logger.info("nothing in front but her own window, and nothing named to act in; not started")
        return {"ok": False, "outcome": "needs_person", "moves": [], "goal": goal,
                "needs_person": "nothing is in front of me but my own window, so I need to be told where to do it"}
    async with AsyncExitStack() as display:
        # How what she was asked is done in the application she is in, asked of her sources from the start, beside her
        # work, so the answer is there by the time she needs it (core/skills/screen_pursuit_finding_out_how.py). It is
        # asked before she waits for a screen, since asking needs none: LIVE 7 December 2026, the Mac was locked when
        # she was asked to play, and she waited for it with the question not yet asked.
        from .screen_pursuit_finding_out_how import ask_beside, stop_asking

        found_out: dict[str, Any] = {}
        ask_beside(found_out, goal, target_app)
        if not resume:
            from .screen_pursuit_a_setting import her_practice_begins_from_the_opening

            await her_practice_begins_from_the_opening(target_app)
            early_response = await _set_out(
                goal=goal, target_app=target_app, move_keys=move_keys, narrate=narrate, ends_at=ends_at, display=display,
            )
            if early_response is not _SEAM_FELL_THROUGH:
                stop_asking(found_out)
                return early_response
        else:
            await _keep_the_screen_awake(display, target_app)
        moves: list[dict[str, Any]] = []
        history: list[Attempt] = []
        #: Situations she has been in and whether things went well from there,
        #: which is what a property gets weighed against. Watching somebody clear
        #: 2048 in 989 moves and beat a hard checkers engine while three pieces
        #: down, the difference was never how far they searched. It was that they
        #: had decided on something to keep true, and most of what she considers
        #: they never considered at all.
        went: list[tuple[Any, bool]] = []
        #: What she has settled on keeping true, and why. Named apart from the
        #: line she is taking, which `decide` already calls `holding`.
        she_keeps: dict[str, Any] = {"it": None, "why": "", "at": -1}
        #: Situations she was in and how things went from there, so a property her
        #: measure cannot account for has somewhere to come from. See
        #: core/agency/what_i_cannot_explain.py.
        cannot_explain = WhatICannotExplain()
        #: The property she is currently trying out, if any. Nothing replays a
        #: life, so a change to her own judgement is tried IN one.
        #
        # Read from where trials actually live, not started blank. A trial takes
        # sixty observations, which is more than one run, so a handle kept in the
        # run that started it is lost the moment that run ends — and the property
        # went on being used with no verdict ever reached about it.
        trying: dict[str, Any] = {"name": _a_trial_is_running()}
        #: Where she stood when this run began, so what it came to can be reported
        #: as a rate rather than a total. A total says where the window sat.
        began_at: dict[str, Any] = {"worth": None, "seen": 0}
        #: The largest thing she has ever made in this world. A watcher of a run
        #: wants to know when it goes past what she has managed here before, and
        #: she has the fact and has never said it.
        #: ``here`` is what she brought in, ``again`` is the biggest she has seen
        #: THIS sitting. A carried record is provisional until something at least
        #: that big turns up again — see below.
        furthest: dict[str, float] = {"here": 0.0, "again": 0.0}
        #: Where the page says it draws, asked once when the run gets its bearings.
        drawn: dict[str, Any] = {"where": drawn_at, "asked": drawn_at is not None}
        #: Why the last cycle ended without a move. Eleven different facts used
        #: to arrive at the executor as one silence, and the run then reported
        #: "nothing on screen offered a move" for every one of them — which cost
        #: three wrong diagnoses in a row before this line existed.
        no_move: dict[str, str] = {"because": ""}
        #: The picture of the surface once it had come to rest, kept for the
        #: reading that would otherwise be taken of exactly the same thing.
        #:
        #: Waiting for a move to land means watching until the screen changes and
        #: then stops changing, which is two readings at least. The next cycle
        #: then took a third of the same still surface, and a reading is a
        #: screenshot and an OCR — about a third of the whole cost of a move.
        at_rest: dict[str, Any] = {"reading": None}
        #: How long her last few looks took, so a busy machine is not mistaken
        #: for a wedged one.
        reading_took: list[float] = []
        #: Whether a restart control has APPEARED — turned up where there was
        #: none — which is a thing saying it has finished.
        #:
        #: ``was_there`` is what the first reading of this task showed, and it is
        #: the whole point: a control that has been on screen since before she
        #: made a move is furniture, not an ending. LIVE 2026-09-04: the 2048
        #: desktop app keeps a "New Game" button above the board at all times, so
        #: the presence test fired on cycle one, every cycle, and a run of twelve
        #: cycles pressed no key at all and clicked New Game eleven times. Every
        #: form with a Reset, every wizard with Start Over, every game with a
        #: permanent restart is the same page.
        #:
        #: ``said`` keeps it said once rather than every cycle.
        offered_a_restart: dict[str, Any] = {"was_there": None, "said": False}
        pending: dict[str, Any] = {
            "deliberation": None,
            "before": "",
            "observed_before": {},
            "arranged": None,
            # The whole reading, uncropped. The shape of the NEXT reading is held
            # against this one — a board whose top row is empty has no top row to
            # infer, so without a previous reading to place it in, the thing
            # changes shape under her and no rule can survive the comparison. The
            # cropped board beside it is what she learns from; this is what keeps
            # the two readings comparable.
            "whole": None,
            "watched": {},
            **found_out,
        }
        # One surface for questions about what a world would do. The rules facet
        # is per-run on purpose: a rule that held on one thing is a guess about
        # the next one, and she should find out rather than assume.
        # What she worked out about this thing last time she was in it.
        #
        # Everything she learns about a world — which part answers to her, how it
        # moves when she pushes it — has been dying with the process, so the
        # fortieth run started as ignorant as the first. Brought back discounted:
        # something she worked out yesterday is evidence about today and not a
        # fact about it, and a few acts that disagree should overturn it.
        this_world = named(target_app, expect_page or open_page)
        knew = recall(this_world)
        # And whether she has been anywhere LIKE it, asked once she has seen it.
        like_it: dict[str, Any] = {"kind": "", "looked": False, "this_world": this_world}
        # Moves she made and could not learn from, by what stopped her.
        # A tally, not a fixed set of keys.
        #
        # It was a plain dict holding the two reasons that had ever fired, and
        # two later reasons were written as `dropped[name] += 1` against keys
        # that were not in it. Both raise KeyError out of the middle of the
        # deciding step — so a branch written to protect the learner took the
        # whole run down the first time it was reached. LIVE 2026-09-04: it had
        # never been reached, because the count it was gated on was never set.
        dropped: Counter[str] = Counter()
        if knew:
            logger.info("she has been in %r before: %s", this_world, sorted(knew))
        # Which of her acts do anything here, found out rather than declared.
        #
        # A solver written for one thing is handed its action set. She was handed
        # hers the same way, and it was the last large thing about an unfamiliar
        # world that somebody else was still establishing for her.
        can_do = WhatWorksHere.from_memory(knew.get("acts") or {}, told=tuple(move_keys))
        knows = UnifiedWorldModel(
            rules=HowItMoves.from_memory(knew.get("moves") or {}, TRUST_CARRIED_OVER)
        )
        # And what she has got GOOD at here, which is a different thing from what
        # she has worked out. Knowing exactly how a world moves and still paying
        # the full price of deciding every time is what she was doing.
        skilled = WhatWorkedBefore.from_memory(knew.get("skill") or {}, TRUST_CARRIED_OVER)
        # And what the world does between her acts, which she was tolerating
        # without ever learning. A future worked out as if the world sits still is
        # a future that cannot happen.
        world = WhatTheWorldDoes.from_memory(knew.get("world") or {}, TRUST_CARRIED_OVER)
        # And which of the lines she has taken here actually left her better off.
        #
        # She wrote down the last approach she happened to be holding when a run
        # ended, and nothing ever read it back — a writer with no reader, storing
        # the most recent line rather than the one that worked. Graded the same
        # way a move is, and resumed as a stance rather than as words, so the
        # first reading of the new run can drop it.
        lines = WhatWorkedBefore.from_memory(knew.get("lines") or {}, TRUST_CARRIED_OVER)
        lines_held: dict[str, Any] = dict(knew.get("lines_held") or {})
        undecided: dict[str, str] = {"reason": ""}
        #: Why the screen could not be read, when that is what stopped her.
        #:
        #: "Nothing on screen offered a move" and "I cannot see the screen" are
        #: different facts and only one of them is about the screen's contents.
        #: LIVE 2026-08-27: nine runs reported the first while the truth was the
        #: second — the machine had no interactive session, so no capture was
        #: possible at all, and every layer above read that as an empty board.
        cannot_see: dict[str, str] = {"reason": ""}
        #: She decided to play this attempt out rather than restart it.
        seen_through: dict[str, Any] = {"value": False, "because": ""}
        #: The finishing condition was already met on the first reading.
        already: dict[str, bool] = {"value": False}
        #: What she has just deliberately decided to do, so a dialog confirming
        #: that decision is not read as an ambush. Named apart from the policy's
        #: own "intent" local, which made this one local to decide() and unbound.
        intending: dict[str, str] = {"value": ""}
        #: Attempts she chose to begin again, and why.
        restarts: dict[str, Any] = {"count": 0, "because": ""}
        foreseen: dict[str, bool] = {"said": False}
        #: The last call about whether a decision was worth thinking over, so a
        #: standing answer is not said again every cycle.
        last_call: dict[str, Any] = {"asked": None, "why": ""}
        #: How she has decided to handle acting faster than she can speak.
        pacing: dict[str, Any] = {"choice": "", "because": "", "brief": False, "waits": 0}
        #: When language was last consulted, so it is asked where it counts.
        asked: dict[str, int] = {"at": -LANGUAGE_EVERY, "after_restarts": 0}
        #: What she knows about doing this, learned once at the start and again
        #: whenever what she is doing stops working.
        knowledge: dict[str, Any] = {"held": None, "relearned": 0, "meant": []}
        # The approach she is taking, and how often she has had to change it.
        plan: dict[str, Any] = {"held": None, "changes": 0, "asked_at": -1}

        async def observe() -> dict[str, Any]:
            """Lifted to screen_pursuit_observing.py; the scope is handed over per call.

            Where the hand-over brought reflexes, what moves on its own is played
            as it happens first, and this look is of the screen that play ends on.
            """
            from .screen_pursuit_as_it_happens import looked_at_as_it_happens
            from .screen_pursuit_board_of_pieces import played_a_board_of_pieces

            # A game this run handed to its own player, once it has come to an end of any kind, is what every later look
            # of the run sees. LIVE 8 December 2026 a practice game kept at the end of her time, 15 moves in, was taken
            # up again by the run's next two looks and ended each time with no move made; the run reported the last of
            # those, as if it had moved nothing since it took the game up, and the call was made again from the start.
            handed = drawn.get("board_of_pieces")
            if handed and handed.get("ended"):
                return {"board_of_pieces": dict(handed)}
            given_way = her_practice_gives_way()
            if given_way is not None:
                drawn["board_of_pieces"] = dict(given_way)
                return {"board_of_pieces": given_way}
            if resume:
                played = await played_a_board_of_pieces(target_app, ends_at, pending, resume=True, finishes_at=finishes_at)
                if played is None:
                    played = {"ended": "resume unavailable", "moves": 0, "theirs": 0}
                drawn["board_of_pieces"] = dict(played)
                return {"board_of_pieces": played}

            seen = await looked_at_as_it_happens(lambda: observe_the_screen(
                SimpleNamespace(
                    anchor=anchor,
                    at_rest=at_rest,
                    drawn=drawn,
                    ends_at=ends_at,
                    expect_page=expect_page,
                    lost_page=lost_page,
                    open_page=open_page,
                    reading_took=reading_took,
                    target_app=target_app,
                ),
            ))
            if seen.get("laid_over") and blocker_attempts["count"] < MAX_BLOCKER_ATTEMPTS:
                # A panel laid over the window, the rest darkened behind it: what is under it cannot be pressed or played
                # until it is closed, and closing it is this cycle's (core/perception/something_laid_over_it.py). LIVE 23
                # November 2026 "Player not found" lay over the board and she pressed the up arrow at the board under it.
                return seen
            # Two sides of pieces at their start, in the window she is working in: a game to learn and play by search, not
            # to press keys at (core/skills/screen_pursuit_board_of_pieces.py).
            played = await played_a_board_of_pieces(target_app or anchor.get("app", ""), ends_at, pending, seen,
                                                    finishes_at=finishes_at)
            if played is not None:
                drawn["board_of_pieces"] = dict(played)
                return {**seen, "board_of_pieces": played}
            # A window of labelled choices that nothing she has pressed has changed: the way on is the control whose words
            # mean what she was asked (core/skills/screen_pursuit_a_way_on.py), not the arrow keys.
            from .screen_pursuit_a_way_on import took_a_way_on

            if await took_a_way_on(target_app or anchor.get("app", ""), goal, pending,
                                   nothing_answered=nothing_has_answered(pending, can_do), seen=seen):
                # What the press changed is looked at again before anything is done on it.
                fresh = await looked_at_as_it_happens(lambda: observe_the_screen(
                    SimpleNamespace(
                        anchor=anchor,
                        at_rest=at_rest,
                        drawn=drawn,
                        ends_at=ends_at,
                        expect_page=expect_page,
                        lost_page=lost_page,
                        open_page=open_page,
                        reading_took=reading_took,
                        target_app=target_app,
                    ),
                ))
                # What the press changed may be a board now ready to play: it is looked for at once, not after the wait a
                # board that would not take a move was left for. LIVE 20 November 2026 she pressed "Start game", and in the
                # eight seconds the setup's board was left for she pressed the up arrow at the game twice.
                pending.pop("board_left_until", None)
                pending.pop("board_looked_for_at", None)
                pending.pop("board_refused_with_words", None)
                return {**fresh, "surface": "a way on taken"}
            if pending.get("surface_is_controls"):
                return {**seen, "surface": "controls", "nothing_to_press": bool(pending.get("way_on_found_nothing"))}
            if a_board_waited_on(pending):
                return {**seen, "surface": "a board of pieces"}
            return seen

        async def satisfied(observation: dict[str, Any]) -> bool:
            if _a_handed_over_run_is_over(observation, can_do):
                return True
            if (observation.get("board_of_pieces") or {}).get("ended"):
                return True
            # A layout is met on the board, which the decision reads and says.
            if pending.get("the_layout_is_made"):
                return _already_or_not(True)
            reached = goal_reached(
                observation,
                success_when,
                region_top=region_top,
                region_bottom=region_bottom,
            )
            if not reached:
                reached = await asyncio.to_thread(the_end_read_as_reached, goal, observation)
            # Met where she is acting, or only in the furniture around it.
            #
            # A window that names its own purpose says the finishing words from
            # the first glance: an app called 2048 has "2048" as its heading, a
            # build tool says "Build succeeded" in its history, a form says
            # "Submit" before anything is filled in. LIVE 2026-09-17: asked to
            # play until a 2048 tile, the run ended on its first reading, twice,
            # "already true after 0 moves", because the heading was a run of text
            # that said 2048 and nothing else.
            #
            # Where she can see the thing she is acting in, the condition counts
            # only inside it.
            if reached:
                reached = _met_where_she_acts(observation)
            return _already_or_not(reached)

        def _met_where_she_acts(observation: dict[str, Any]) -> bool:
            from .screen_pursuit_surface import where_the_goal_shows

            places = where_the_goal_shows(observation, success_when)
            if not places:
                # Matched across runs with no one place to it; nothing to judge by
                # position, so the reading stands as it was.
                return True
            outlines: list[tuple[float, float, float, float]] = []
            for grid in observation.get("grids") or []:
                try:
                    across, down = list(grid["across_at"]), list(grid["down_at"])
                    half_w, half_h = float(grid["cell_width"]) / 2.0, float(grid["cell_height"]) / 2.0
                    outlines.append(
                        (across[0] - half_w, down[0] - half_h, across[-1] + half_w, down[-1] + half_h)
                    )
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
            if outlines:
                inside = [
                    (x, y)
                    for x, y in places
                    if any(left <= x <= right and top <= y <= bottom
                           for left, top, right, bottom in outlines)
                ]
                if not inside and not furniture_said["value"]:
                    furniture_said["value"] = True
                    logger.info(
                        "%r is on screen outside the thing she is acting in; that is the page, not the goal",
                        success_when,
                    )
                return bool(inside)
            # Without the thing's own places she cannot tell furniture from a
            # result, and the reading stands as it always did: a condition met
            # before she moved is reported as met before she moved.
            return True

        def _already_or_not(reached: bool) -> bool:
            # True before she did anything is not something she did.
            #
            # A run that reports success off its first reading has not achieved
            # the goal, it has found the condition already met — which usually
            # means the condition is describing something other than the thing
            # being waited for. Measured live: asked to play until a 128 tile,
            # she opened the game, matched the number in the score, and reported
            # the goal reached in 1.2 seconds without a move.
            if (
                reached
                and not moves
                and not restarts["count"]
                and not blocker_attempts["dismissed"]
            ):
                already["value"] = True
            return reached

        #: Whether it has been said that the goal's words are furniture here.
        furniture_said: dict[str, Any] = {"value": False}

        async def clear_blocker(observation: dict[str, Any]) -> Step | None:
            """Lifted to screen_pursuit_blockers.py; the scope is handed over per call."""
            return await clear_what_blocks_the_run(
                observation,
                SimpleNamespace(
                    anchor=anchor,
                    intending=intending,
                    needs_person=needs_person,
                    target_app=target_app,
                    unblock_with=unblock_with,
                ),
            )

        #: ``count`` is the consecutive run, reset the moment the screen is clear,
        #: because that is what decides whether dismissal is working. ``dismissed``
        #: only goes up: clearing a banner IS something she did, and without a
        #: record that survives the reset, a goal met on the very next reading was
        #: reported as "already true before she started" — completed False on a
        #: pursuit that had just succeeded.
        blocker_attempts = {"count": 0, "last": "", "dismissed": 0}
        lost_page = {"value": False}
        needs_person: dict[str, Any] = {"reason": "", "seen": "", "times": 0}
        #: The page this run belongs to, learned on the first cycle when the caller
        #: did not name one.
        anchor: dict[str, str] = {"page": expect_page.strip(), "app": target_app.strip()}
        reaches, responds = _pursue_on_screen_where_her_actions(knew, knows, skilled, world)
        #: How long her acts take, and what the world does while they run. A jump
        #: in Ghosts 'n Goblins cannot be called off, and for that second the
        #: knight cannot answer anything — so the decision to jump is a decision
        #: to be unable to respond, taken while knowing what is coming. Pressing a
        #: key and starting something that runs for five minutes were the same
        #: kind of move to her, and the difference is the whole of it.
        busy = WhatItCostsToBeBusy()
        #: What a language pass costs and what a whole cycle costs, both measured
        #: here, so "is this worth thinking about" can weigh the price.
        costs: dict[str, float] = {
            "pass_s": 0.0, "passes": 0.0, "quiet_s": 0.0, "quiet": 0.0, "at": 0.0,
            # What a whole cycle takes, so a pass has something to be dear
            # against before she has ever gone without one.
            "cycle_s": 0.0, "cycles": 0.0,
        }
        #: How far she has got into this before, and where it stopped. A player on
        #: their sixth go at Ninja Gaiden is not reacting — they are replaying
        #: what they know and thinking only where they died last time.
        got_to = TheFurthestSheHasGot.from_memory(knew.get("got_to") or {})
        #: How far ahead her model of this world has been worth using, measured
        #: while she uses it. What bounds a search is not the clock: a level
        #: deeper than her model is right is a level of fiction.
        from core.agency.how_far_her_model_carries import HowFarHerModelCarries

        #: What she is working toward, the rungs she has passed on the way, and
        #: whether this one is taking longer than her own record says it should.
        #: A goal that exists only as a finishing condition can be passed or
        #: failed and says nothing in between, which is where all the deciding is.
        from core.agency.how_it_is_going import HowItIsGoing

        carries = HowFarHerModelCarries.from_memory(knew.get("carries") or {})
        going = HowItIsGoing.from_memory(
            knew.get("how_it_is_going") or {},
            toward=_a_number_in(success_when),
        )
        # What each thing about a situation is worth HERE, rather than the
        # standing guess. The organ was written, tested and never called by
        # anything: she judged every world by the same five numbers somebody
        # picked, including the worlds she had played for hours.
        matters = WhatMakesItGoodHere.from_memory(
            knew.get("matters") or {}, TRUST_CARRIED_OVER
        )
        # Each discounted memory as it came back, before this sitting added to it.
        # A part that is still exactly this at the end learned nothing here, and is
        # written back as it was remembered — see _kept_as_it_was.
        loaded_as = {
            "moves": knows.rules.as_memory() if knows.rules is not None else {},
            "skill": skilled.as_memory(),
            "world": world.as_memory(),
            "lines": lines.as_memory(),
            "matters": matters.as_memory(),
        }
        # And the properties she invented here and proved worth steering by.
        #
        # A measure she composed lived in the process that composed it. Inventing
        # one takes a run's worth of unexplained pairs and proving one takes sixty
        # observations under trial — more than a run — so every restart threw away
        # the only part of her judgement that was hers rather than authored, and
        # the next run started composing it again from nothing.
        #
        # A measure is four words and a weight; putting it back is looking its
        # name up in the space it came from.
        for name, worth in (knew.get("judging") or {}).items():
            try:
                found = measure_named(str(name))
            except (AttributeError, TypeError, ValueError):
                continue
            if found is not None:
                promote(found, float(worth))
                logger.info("she judges situations here by %r, worth %.2f", name, float(worth))
        # A finished game is a whole game played by what she judges by, so it is
        # the moment to play those out in her model — not only the end of a run.
        # LIVE 2026-09-20: a run asked to reach 2048 carried two invented
        # measures that had been measured to cost three games in four, because
        # the run had not ended yet and would not for hours.
        pending["when_a_game_ends"] = lambda: _judge_what_she_judges_by_in_her_model(
            knows, world, pending, matters, move_keys,
            success_when or pending.get("aiming_at") or "", narrate,
            within_s=max(0.0, ends_at - time.monotonic()), this_world=this_world,
        )
        try:
            furthest["here"] = float(knew.get("furthest") or 0.0)
        except (TypeError, ValueError):
            # not a failure: a record that is not a number is not a record.
            furthest["here"] = 0.0
        #: Places she has been, marked, so the way back is on the ground rather
        #: than in her head.
        marks = MarksOnTheGround.from_memory(knew.get("marks") or {})
        #: Which of her acts started working once something else was true. An act
        #: that does nothing is written down as an act that does nothing HERE,
        #: which is true and useless — the interesting thing is that it would work
        #: given one thing, and that the thing is gettable. Without it a wall is a
        #: wall for ever and the way round it is never something to go and fetch.
        opens = WhatOpensWhat.from_memory(knew.get("opens") or {})
        #: What has turned up before, how often, and what it wanted — so the work
        #: is done in the light rather than when the sun is already down.
        coming = WhatUsuallyComes.from_memory(knew.get("coming") or {})
        #: How many uses each act has of its own. The strong move runs out while
        #: the weak one is still there, and a fight is lost by somebody who never
        #: lost a turn.
        supply = WhatEachActHasLeft()
        #: What she has started and not seen the end of. Sending a fourth fleet to
        #: a place three are already arriving at is not caution, it is doing the
        #: thing twice.
        in_flight = WhatIsComing()
        #: How her runs here have ended, so she can play for the one she can
        #: bring about rather than the one that sounds best. Kept as the shapes
        #: she passed through and the word it finished on.
        endings: list[tuple[list[str], str]] = [
            (list(one.get("shapes") or []), str(one.get("ended") or ""))
            for one in (knew.get("endings") or [])
            if isinstance(one, dict)
        ]
        beats, repeats, wears = _how_this_world_answers_her(knew)
        #: How the stretch in progress is going. A stretch is over once the score
        #: has moved as many times as there are ways of leaning to compare, which
        #: is how long it takes for the comparison to be worth making and is read
        #: off the size of the choice rather than picked.
        stretch: dict[str, int] = {"rises": 0}
        #: How far she is willing to go on the model between looks, and the board
        #: she expects to find when she next looks.
        far = HowFarToGo()
        expected: dict[str, Any] = {"after": None, "took": 0}
        #: Said once, when the thing she is working in stops answering at all.
        said_it_ended: dict[str, bool] = {"value": False}
        #: Whether she has confirmed being in the thing she was asked to act in.
        confirmed_here: dict[str, bool] = {"value": False}
        not_there: dict[str, str] = {"reason": ""}
        #: What she last tried to move out of her way, so a thing that will not
        #: close is not pressed at once a cycle for the rest of the run.
        in_the_way: dict[str, str] = {"last": ""}

        async def decide(observation: dict[str, Any]) -> Step | None:
            """Lifted to screen_pursuit_decision.py; the scope is handed over per call."""
            if observation.get("surface") in ("a way on taken", "a board of pieces"):
                # A control pressed in the look changed the screen: progress, and the new screen is looked at next. A board
                # of pieces is played by its own player when it takes a move, never by the arrow keys.
                from core.skills.fluid_executor import WAITING

                return WAITING
            if observation.get("surface") == "controls":
                # An application's own interface: its controls are pressed by what they mean, in the look
                # (core/skills/screen_pursuit_a_way_on.py). The arrow keys are for a surface that answers to them. Where
                # the look read it and found nothing to press, that is no progress; otherwise it is looked at again.
                logger.info("a surface of controls: pressed by what they mean, not tried with keys")
                if observation.get("nothing_to_press"):
                    return None
                from core.skills.fluid_executor import WAITING

                return WAITING
            return await decide_the_next_move(
                observation,
                SimpleNamespace(
                    anchor=anchor,
                    asked=asked,
                    at_rest=at_rest,
                    beats=beats,
                    began=began,
                    began_at=began_at,
                    blocker_attempts=blocker_attempts,
                    busy=busy,
                    can_do=can_do,
                    cannot_explain=cannot_explain,
                    clear_blocker=clear_blocker,
                    coming=coming,
                    confirmed_here=confirmed_here,
                    costs=costs,
                    drawn=drawn,
                    dropped=dropped,
                    ends_at=ends_at,
                    expect_page=expect_page,
                    expected=expected,
                    far=far,
                    foreseen=foreseen,
                    furthest=furthest,
                    goal=goal,
                    got_to=got_to,
                    going=going,
                    carries=carries,
                    graph=graph,
                    history=history,
                    in_flight=in_flight,
                    in_the_way=in_the_way,
                    intending=intending,
                    knowledge=knowledge,
                    knows=knows,
                    last_call=last_call,
                    like_it=like_it,
                    lines=lines,
                    lines_held=lines_held,
                    lived=lived,
                    marks=marks,
                    matters=matters,
                    move_keys=move_keys,
                    moves=moves,
                    narrate=narrate,
                    needs_person=needs_person,
                    no_move=no_move,
                    not_there=not_there,
                    observe=observe,
                    offered_a_restart=offered_a_restart,
                    open_page=open_page,
                    opens=opens,
                    pacing=pacing,
                    pending=pending,
                    plan=plan,
                    policy=policy,
                    reaches=reaches,
                    region_bottom=region_bottom,
                    region_top=region_top,
                    repeats=repeats,
                    wears=wears,
                    research=research,
                    responds=responds,
                    restarts=restarts,
                    said_it_ended=said_it_ended,
                    seen_through=seen_through,
                    she_keeps=she_keeps,
                    skilled=skilled,
                    spine=spine,
                    stakes=stakes,
                    stretch=stretch,
                    success_when=success_when,
                    reading_took=reading_took,
                    target_app=target_app,
                    think=think,
                    trying=trying,
                    undecided=undecided,
                    went=went,
                    world=world,
                ),
            )

        # Get to where the task happens before looking at anything.
        #
        # A goal that names a place is not doing anything until she is there, and
        # somebody else opening the page first is the part of the task she should
        # be doing herself. Naming a URL makes it an open; naming only the thing
        # makes it a search and then a decision about which result really is it.
        reached = None
        if open_page:
            from core.agency.reach_place import reach

            reached = await reach(open_page, think=think, lived=lived, purpose=goal, graph=graph)
            if not reached.arrived:
                return {
                    "goal": goal,
                    "completed": False,
                    "outcome": "could_not_get_there",
                    "could_not_get_there": reached.reason,
                    "wanted": open_page,
                    "considered": list(reached.considered),
                    "moves": [],
                    "attempts": [],
                    "success_when": success_when,
                }
            if not expect_page:
                # The run belongs to the page she just opened.
                expect_page = reached.url or reached.title
                anchor["page"] = expect_page
            if not target_app and reached.app:
                # And to the application that page is in.
                #
                # Opening a page does not put it in front. Measured live: she
                # found the game, opened it, and then read whatever window
                # happened to be frontmost — reporting that nothing on screen
                # offered a move, half a second in, having never seen the board.
                target_app = reached.app
        elif target_app:
            # An application is a place too, and arriving at one was the only
            # arrival nobody made.
            #
            # `reach` puts a page in front before anything looks at it, and the
            # docstring above says why: a goal that names a place is not doing
            # anything until she is there. An application named instead of a page
            # got none of that. It was raised only reactively — when a reading
            # came back covered, or when the thing changed shape — so the first
            # look, the first decision and the first keystroke all happened
            # against whatever was already frontmost.
            #
            # LIVE 2026-09-01: asked to play 2048, the run anchored to the
            # installed "2048 Game", never launched it, read a job posting that
            # was open in a browser behind everything, reasoned about its "Did you
            # finish applying?" prompt, and made zero moves in 176 seconds.
            if not await _bring_the_thing_back_to_the_front(target_app):
                return {
                    "goal": goal,
                    "completed": False,
                    "outcome": "could_not_get_there",
                    "could_not_get_there": (
                        f"{target_app!r} would not come to the front and would not start"
                    ),
                    "wanted": target_app,
                    "considered": [],
                    "moves": [],
                    "attempts": [],
                    "success_when": success_when,
                }

        # A goal already met by what was left behind is a decision, not a finish.
        #
        # Someone else's finished board satisfies "play until a 128 tile" without
        # her having played, and stopping there hands back a result she did not
        # produce. Whether to accept it or begin again is hers, made the same way
        # every other choice is, and it is only offered when there is really a
        # way to begin again.
        # The line that worked here before, resumed as a stance rather than as
        # words. She holds it from the first move, and the ordinary machinery
        # tests it against what is really here: still_holds drops it the moment
        # its condition stops being true, exactly as it would drop a fresh one.
        if plan["held"] is None:
            worked = lines.suggests(A_LINE_HERE)
            if worked:
                again = Strategy.from_memory(lines_held.get(worked) or knew.get("approach") or worked)
                if again is not None:
                    plan["held"] = again
                    logger.info("taking up the line that worked here before: %r", again.approach)

        # Before anything else, put what she came for on screen.
        #
        # A page is taller than a screen, and what she came for is usually below
        # the writing about it. Without this she reads the heading and the
        # advertising, finds no part of what she can see that answers to her, and
        # says so — truthfully, with the thing itself further down.
        await _bring_it_into_view(
            observe, lambda seen: what_is_there(seen, None, like=None), cannot_see
        )

        if not moves:
            first = await observe()
            # What the place says it is for, when she was not told what finishing
            # is. "Play until you win" names no thing to wait for; the place
            # usually does — a board saying to get to a tile, a wizard saying what
            # done looks like — and it is the thing that would know. Where the
            # person named a finish, theirs stands.
            if first.get("ok") and not success_when:
                success_when = _the_finish_the_place_says(first, goal, narrate, region_top, region_bottom)
            if first.get("ok") and await satisfied(first):
                already["value"] = False
                fresh = restart_control(first)
                if fresh is not None:
                    from core.agency.deliberate_action import deliberate as _decide

                    settle = await _decide(
                        goal,
                        f"the finishing condition ({success_when}) is already true, "
                        "and nothing here was done by me",
                        # By this task's own measure the attempt in front of her has ended: what finishes it holds.
                        # Offered as still going, seeing it through stood beside starting again, and starting again
                        # needs words, which decide nothing since 1 December 2026: she took the old game's result as
                        # it stood every time, and began again never.
                        ways_out(first, ended=True),
                        think=_within_the_run(think or _her_reasoning(stakes), ends_at),
                        control_point="screen_pursuit.pre_met",
                        lived=lived,
                        spine=spine,
                        graph=graph,
                    )
                    began = await _pursue_on_screen_part_2(already, anchor, began, first, fresh, intending, restarts, settle, target_app)
                else:
                    already["value"] = True

        # Narration runs beside the pursuit, never inside it.
        #
        # Asking for it starts a separate faculty that listens to the global
        # workspace and speaks; the loop below offers its decisions there and
        # carries on regardless. Not asking for it changes nothing else — silent
        # play is the absence of a narrator, not a different code path.
        #
        # Scoped to this run's decisions by default, because a caller asking for
        # a running commentary on a game wants that and not everything she is
        # thinking. A narrator started with no scope narrates whatever reaches
        # her, which is the same faculty doing the more general thing.
        speaker = None
        speaker = _start_the_narrator(
            narrate=narrate,
            speaker=speaker,
        )

        executor, holding_the_foreground = _pursue_on_screen_she_has_taken(goal, target_app)
        try:
            receipt = await executor.pursue(
                goal,
                observe=observe,
                decide=decide,
                is_satisfied=satisfied,
                max_cycles=max_cycles,
                max_seconds=max(1.0, ends_at - time.monotonic()),
                perception_reason=f"pursuing on screen: {goal[:60]}",
            )
        finally:
            try:
                if speaker is not None:
                    await speaker.stop()
            finally:
                if holding_the_foreground is not None:
                    holding_the_foreground.close()
    result = _pursue_on_screen_result(already, blocker_attempts, history, moves, pacing, receipt, restarts, seen_through, success_when, drawn)
    result["said_along_the_way"] = list(said_this_run)
    _SAID_THIS_RUN.reset(said_token)
    where_it_answers = responds["state"].band()
    if responds["state"].nothing_answers():
        result["stopped_responding"] = True
    if where_it_answers is not None:
        result["responds_within"] = [round(edge, 3) for edge in where_it_answers]
        result["responds_described"] = describe(where_it_answers)
    _pursue_on_screen_part_5(began_at, cannot_explain, endings, narrate, pending, plan, result, trying)

    # What she worked out about this thing, for the next time she is in it: gathered here, and written off the loop. LIVE
    # 1 December 2026 it was written with an fsync on her event loop, which every task waited on.
    record = (
        _kept_as_it_was(knew, loaded_as, {
            "responds": responds["state"].as_memory(),
            # What a person calls it, for saying so when another thing is shaped like it.
            "_called": what_it_is_called(target_app, expect_page or open_page),
            # The largest thing she has made here — the carried record only
            # where this sitting saw something at least as big, so a reading
            # that was wrong once cannot stand for ever.
            "furthest": furthest["here"] if furthest["again"] >= furthest["here"] else furthest["again"],
            # And what each thing about a situation turned out to be worth.
            "matters": matters.as_memory(),
            # The properties she composed here and kept, by name and weight.
            "judging": {
                str(name): float(AS_GOOD_A_GUESS_AS_ANY.get(str(name), 0.0))
                for name in INVENTED
            },
            # Which of the places that answer to her are the thing itself,
            # rather than a score reporting on it. Kept, because working it
            # out costs her several moves of a fresh game every time.
            "moves_within": responds["moving"].as_memory(),
            "lattice": responds["lattice"].as_memory(),
            "reaches": reaches.as_memory(),
            "got_to": got_to.as_memory(),
            # The ladder: what she reached here, what each rung cost, and
            # what she was holding when she reached it.
            "how_it_is_going": going.as_memory(),
            # And how far her model of it carried, by distance.
            "carries": carries.as_memory(),
            "opens": opens.as_memory(),
            "supply": supply.as_memory() if hasattr(supply, "as_memory") else {},
            "coming": coming.as_memory(),
            "marks": marks.as_memory(),
            "endings": _the_endings_kept(endings, marks, doing, restarts),
            "beats": beats.as_memory(),
            "repeats": repeats.as_memory(),
            "wears": wears.as_memory(),
            "moves": knows.rules.as_memory() if knows.rules is not None else {},
            # The look in front of her when her rule settled, kept so the next
            # world shaped like this one can find it. See
            # `core.agency.the_world_it_is_most_like`.
            "shape": like_it.get("shape") or knew.get("shape") or [],
            "acts": can_do.as_memory(),
            "skill": skilled.as_memory(),
            "world": world.as_memory(),
            "lines": lines.as_memory(),
            # Only the lines she has actually held, so the record does not
            # grow a stance for every phrasing she tried once.
            "lines_held": {
                said: kept
                for said, kept in lines_held.items()
                if said in (lines.known.get(A_LINE_HERE) or {})
            },
            "approach": plan["held"].as_memory() if plan["held"] is not None else {},
        })
    )
    await asyncio.to_thread(remember, this_world, record)
    # And the half of it that is about the KIND of world rather than this one,
    # filed under the kind, so the next world that moves like this starts
    # knowing how it moves. Written only when she got far enough to have
    # worked the rule out, because a record of what she failed to establish
    # would be carried into every world of the kind and slow each of them down.
    _remember_how_worlds_like_it_move(
        can_do=can_do,
        knows=knows,
        like_it=like_it,
        lines=lines,
        skilled=skilled,
        world=world,
    )
    from .screen_pursuit_as_it_happens import AS_IT_HAPPENS

    # These modes can play an entire nested session inside an observation.
    # Calibrate the ordinary loop from its own completed action cycles.
    if receipt.acting_cycles and not drawn.get("board_of_pieces") and AS_IT_HAPPENS.get() is None:
        await asyncio.to_thread(a_cycle_took, receipt.acting_cycle_seconds / receipt.acting_cycles)
    # How the line she took turned out, written where consequences live, so
    # an approach that keeps failing is harder to reach for next time.
    doing.how_it_went(
        bool(receipt.completed),
        f"{len(moves)} move(s), {plan['changes']} change(s) of approach",
        graph=graph,
    )
    _pursue_on_screen_part_6(cannot_see, moves, no_move, not_there, receipt, result, success_when, undecided)
    result["success_region"] = [region_top, region_bottom]
    # Where nothing led on and finding out how gave all it could, what she needs to be told is why it ended.
    needs_person["reason"] = needs_person["reason"] or str(pending.get("needs_to_be_told") or "")
    _pursue_on_screen_part_7(anchor, expect_page, lost_page, moves, needs_person, receipt, result, target_app)
    # And what she judges by, played out in her own model of this world before
    # she carries it into the next run. After the run, and beside it rather
    # than in front of it, so nothing she says about this run waits on it.
    # No longer than the run she is judging was given: a rehearsal is not
    # worth more time than the living it stands in for.
    _judge_what_she_judges_by_in_her_model(
        knows, world, pending, matters, move_keys, success_when or pending.get("aiming_at") or "", narrate,
        within_s=max(1.0, ends_at - began), this_world=this_world,
    )
    pending.pop("when_a_game_ends", None)
    # Where the ways on she pressed led: on, where it was done; nowhere, the last of them, where it was not.
    from .screen_pursuit_a_way_on import ways_on_came_to

    ways_on_came_to(pending, led_on=bool(receipt.completed))
    return result


def _kept_as_it_was(
    knew: dict[str, Any], loaded_as: dict[str, Any], now: dict[str, Any]
) -> dict[str, Any]:
    """What to write back: a part that learned nothing here, as it was remembered.

    What she carries comes back discounted, and it was written back
    discounted, so a sitting that added nothing halved it. LIVE: her rule for
    2048 held "slides and combines", 90 of 92 moves right, in the memory of
    the kind of world; in this world's own memory every count was nought by
    2026-09-20, after a run of sittings that ended at their first reading
    ("already true after 0 moves") and each wrote back half. Each new run
    then started from nothing and spent its first moves finding out again
    how the board moves.

    A part that is exactly what it was when it came back gathered no
    evidence, so the record of it is the record she had. A part that moved
    is written as it now is.
    """
    kept = dict(now)
    for part, as_loaded in loaded_as.items():
        if part in kept and kept[part] == as_loaded and knew.get(part):
            kept[part] = knew[part]
    return kept


def _keep_what_matters_here(this_world: str, matters: Any) -> None:
    """Write what she worked out matters here into her record of the world.

    The record was written when the run ended and this was still being
    worked out, so it is read back and this part of it replaced.
    """
    from core.runtime.what_she_learned import recall, remember

    record = recall(this_world)
    if record:
        record["matters"] = matters.as_memory()
        remember(this_world, record)


def _a_number_in(said: str) -> float:
    """The number a finishing condition names, or nothing when it names none."""
    import re as _re

    found = _re.search(r"\d[\d,]*(?:\.\d+)?", str(said or ""))
    if not found:
        return 0.0
    try:
        return float(found.group(0).replace(",", ""))
    # not a failure: a value that is not a number is not one this can read.
    except ValueError:
        return 0.0


def _the_finish_the_place_says(first: dict[str, Any], goal: str, narrate: bool, region_top: float, region_bottom: float) -> str:
    """The finish the place states, where she was given none; "" where it states none, or one already met.

    A finish that already holds before she has done anything only describes
    the place: LIVE 2026-10-07 "make the craziest, creepiest..." was read as
    the finish 'craziest', met by its own sentence, and the game ended after
    two seconds.
    """
    from core.cognition.what_the_place_says import what_this_place_tells_her

    written = "\n".join(str(region.get("text") or "") for region in first.get("layout") or []) or str(first.get("text") or "")
    told = what_this_place_tells_her(written, asked=goal, success_when="")
    finish = told.aim or told.states
    if not finish:
        return ""
    if goal_reached(first, finish, region_top=region_top, region_bottom=region_bottom):
        logger.info("the place's %r already holds at the first look; not a finish", told.states)
        return ""
    logger.info("finishing here is %r, as the place says", finish)
    if narrate and told.worth_saying:
        _tell(told.said_out_loud())
    return finish


#: The lines a run says out loud, for the report of it; at most this many, the first ones.
_SAID_THIS_RUN: ContextVar[list[str] | None] = ContextVar("said_this_run", default=None)
SAID_KEPT_AT_MOST = 400


def _tell(line: str, *, news: bool = False) -> None:
    """Say something that is not a move — the line she is taking, or a change of it. ``news`` for what happened, said
    as it happens whatever the pace (core/language/what_a_watcher_hears.py).

    A watcher who only ever hears the keystrokes sees a twitch every second
    and no thinking behind it. What she is trying, and the moment she stops
    trying it, is what a watcher came to hear.
    """
    from core.language.what_a_watcher_hears import heard

    # Once a shape, in words she could read (core/language/what_a_watcher_hears.py).
    said = heard(" ".join(str(line or "").split()), news=news)
    if not said:
        return
    logger.info("saying out loud: %r", said[:160])
    kept = _SAID_THIS_RUN.get()
    if kept is not None and len(kept) < SAID_KEPT_AT_MOST:
        kept.append(said)
    try:
        from core.agency.narrator import Narrator

        Narrator.say_everywhere(said)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("screen_pursuit", exc, severity="info", action="held a plan without saying it")








def her_practice_gives_way() -> dict[str, Any] | None:
    """Where this pursuit is a game of her own practice and work somebody asked her for is under way, the end it
    gives way at; None otherwise. Her practice gives way to what somebody asks, as it does to somebody at the machine.
    LIVE 29 November 2026 a game asked for in En Croissant began while a practice game of hers was under way there."""
    from core.runtime.work_somebody_asked_for import under_way

    from .screen_pursuit_a_setting import FOR_HER_PRACTICE

    if FOR_HER_PRACTICE.get() and under_way():
        return {"ended": "somebody asked her for something", "moves": 0, "theirs": 0}
    return None


def _publish_decision(said: str, because: str, expected: str, chosen: Any) -> None:
    """Offer one decision to the workspace, whatever kind of line it is."""
    try:
        from core.consciousness.workspace_candidate import ContentType
        from core.container import ServiceContainer

        workspace = ServiceContainer.get("global_workspace", default=None)
        publish = getattr(workspace, "publish", None) if workspace else None
        if publish is None:
            return
        coroutine = publish(
            priority=0.9,
            source="screen_pursuit.moved",
            payload={
                "schema": "aura.decision.v1",
                "decision": {
                    "chose": said,
                    "because": because,
                    "expected": expected,
                    "spoke": bool(getattr(chosen, "spoke", True)) if chosen is not None else True,
                },
            },
            reason=said,
            content_type=ContentType.SOMATIC,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # not a failure: nothing to publish to when there is no loop
            # running, and closing the coroutine is the tidy way to say so.
            coroutine.close()
            return
        task = create_owned_asyncio_task(coroutine)
        task.add_done_callback(lambda done: done.exception())
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("screen_pursuit", exc, severity="info", action="acted without saying so")
























__all__ = [
    "OBSERVE_TIMEOUT_S",
    "PRESSABLE_KEYS",
    "ScreenPursuitInput",
    "ScreenPursuitSkill",
    "goal_reached",
    "press",
    "pursue_on_screen",
    "read_screen",
]
