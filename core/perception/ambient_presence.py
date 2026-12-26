"""Companion mode: she keeps looking, so she already knows when you ask.

WHAT THIS IS FOR
────────────────
When the Aura window is closed she is still running, and the only way she can
answer "what do you think of this?" without a long pause is to have been
looking already. Latency is the whole point: a question about the screen
should be answered from something she saw thirty seconds ago, not from a
capture that starts when you finish typing.

That means a continuous observation loop, and a continuous observation loop
pointed at a person's screen is the most invasive thing in this codebase. So
the privacy rules are structural, not policy:

  INCOGNITO IS NEVER READ.       Not read-then-discarded, not read-then-
                                 redacted. The capture does not happen. A
                                 private window is the one place a person has
                                 explicitly said "not this", and honouring
                                 that after reading it is not honouring it.

  SUPPRESSION WINS.              The same suppression that stops her speaking
                                 unprompted stops her looking unprompted.
                                 Reading someone's screen is not a lesser act
                                 than talking to them.

  NOTHING IS RETAINED RAW.       Captures land in ObservationMemory, which
                                 ages them out, and reach reasoning through
                                 Observation.for_reasoning() — labelled, not
                                 as a blob. That path is already the one that
                                 stopped a screen dump being reproduced
                                 verbatim as an answer.

WHAT MAKES IT CHEAP
───────────────────
Re-reading an unchanged screen costs a capture and buys nothing. The loop
watches the frontmost app and window title first — a cheap query — and only
pays for a text capture when the CONTEXT changed. An idle machine costs
almost nothing; a person moving between windows costs one capture per move.

WHAT MAKES HER QUIET
────────────────────
Having something to say is not a reason to say it. The bubble stays empty
unless an utterance clears the Will, and the default is silence: a companion
that comments on everything is a companion you turn off.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any
from weakref import ReferenceType, ref

from core.conversation.said_unasked import new_remark_id
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock
from core.runtime.resource_psutil import NoSuchProcess
from core.security.screen_capture_policy import is_private_screen_context

from .ambient_bubble import _CarriesTheBubble

if TYPE_CHECKING:
    from core.perception.observation_evidence import Observation

#: The most the bubble holds of one thing she says.
_BUBBLE_CHARS = 600


def _what_fits(body: str) -> str:
    """What the bubble shows of what she said: all of it when it fits, else her finished sentences that do.

    It was sliced at 600 characters. LIVE 15 November 2026, her remark on a failing script ended "That'll let m",
    and the next one "She's holdi": her turn had already been trimmed to finished sentences
    (core/brain/her_unprompted_turn.what_she_finished), and the slice cut it again.
    """
    if len(body) <= _BUBBLE_CHARS:
        return body
    from core.brain.her_unprompted_turn import what_she_finished

    return what_she_finished(body[:_BUBBLE_CHARS]) or body[:_BUBBLE_CHARS].rsplit(" ", 1)[0]

#: How many asked-for lines wait their turn. Deep enough that a run
#: narrating steadily is never truncated mid-thought, shallow enough
#: that nobody is read a backlog from several minutes ago.
_NARRATION_DEPTH = 12
#: How long one asked-for line stays up before the next takes its place.
#:
#: Long enough to read a short sentence, short enough that a run acting
#: several times a second is not describing something from a minute ago. It
#: only applies to lines somebody asked for; an offer she volunteered still
#: waits to be dismissed.
_NARRATION_DWELL_S = 2.0
AMBIENT_SCHEMA = "aura.perception.ambient_presence.v1"

#: How long a context stays "the same thing" before a re-read is worth paying
#: for even when the title has not changed — a long document being scrolled is
#: the same window and different content.
_RESTALE_AFTER_S = 30.0

#: How recently the bubble must have polled for it to count as a surface that
#: can actually draw. Comfortably longer than its 4s idle cadence, short
#: enough that a launcher which quit is noticed before she claims to have
#: pointed at something on a screen nobody is drawing on.
_SURFACE_ALIVE_S = 15.0

#: Who can draw a queued highlight: the bubble's page, and her launcher itself while her window is up. The bubble is
#: ordered out then and does not poll, so a highlight asked for from her window was declined as having nowhere to be
#: drawn (15 November 2026). Each collects it when it reads her state, exactly once.
DRAWING_SURFACES = frozenset({"native-bubble", "native-host"})

#: A queued highlight that nobody collected is stale — the screen has moved on
#: and a rectangle drawn around where something USED to be is worse than no
#: rectangle. Roughly two idle polls.
_HIGHLIGHT_TTL_S = 10.0

#: How long a "she is working" signal stands without being renewed.
#:
#: The companion page renews it while a turn is in flight, so this only has to
#: outlast the gap between renewals. Its real job is the failure case: a window
#: that is closed, crashes, or loses its fetch mid-turn never sends the
#: completion, and a bubble that claims she is working forever is worse than
#: one that claims nothing.
_COMPANION_WORKING_TTL_S = 25.0


def _nonnegative_finite_float(value: Any) -> float:
    """Normalize untrusted receipt telemetry without endangering perception."""
    try:
        number = float(value or 0.0)
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and number >= 0.0 else 0.0


#: What she and the person are doing while she sits in the bubble.
KEEPING_COMPANY = "keeping company at the desk"


def _keeping_company() -> Any:
    """The with she is in beside the person, in the bubble or with her window up, begun if it is not; None if nobody is
    there.

    It is held under whoever she is talking with (core/together/taking_it_up.the_person_she_is_with), so each thing the
    person says to her is a turn in it, and whether her remarks are taken up is learned from them.
    """
    try:
        from core.conversation.sitting import current_desk_conversation
        from core.together.a_with import THEM, get_together
        from core.together.taking_it_up import the_person_she_is_with

        desk = current_desk_conversation()
        who = the_person_she_is_with()
        return get_together().begin(who, KEEPING_COMPANY, proposed_by=THEM,
                                    session_id=desk.session_id if desk else None) if who else None
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("ambient_presence", exc, severity="warning",
                           action="she sat beside the person without keeping company, so nothing on the screen reached her")
        return None


def _her_own_process(pid: int) -> bool | None:
    """Whether ``pid`` is this process or one it started: her window is drawn by a child of hers
    (interface/gui_actor.py)."""
    import os

    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    from core.runtime.resource_observation import get_resource_observer

    observed = get_resource_observer().process(pid)
    if observed is None or not observed.ancestor_pids:
        return None
    return os.getpid() in observed.ancestor_pids


def _stop_keeping_company() -> None:
    """She was hidden: the company she was keeping at the desk ends. Her window opening does not end it; the person
    is still there, and so is she."""
    try:
        from core.conversation.sitting import current_desk_conversation
        from core.together.a_with import THEM, get_together

        desk = current_desk_conversation()
        together = get_together()
        held = together.current(session_id=desk.session_id if desk else None)
        if held is not None and held.what == KEEPING_COMPANY:
            together.end(held.who, by=THEM, expected=held, session_id=held.session_id)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("ambient_presence", exc, severity="warning", action="company kept at the desk was left open")


async def _keep_it_in_her_conversation(thought: str, *, receipt_id: str, at: float) -> bool:
    """What she said in the bubble is said in her conversation (core/conversation/said_unasked.py).

    It was shown and kept nowhere, so her next turn did not know she had said it, and a person's "yes, go on"
    in the companion chat answered nothing she could read. LIVE 15 November 2026, her remark at the desk was her
    chat reply of an hour before, word for word: the remarks between were not in what she read.
    """
    try:
        from core.conversation.said_unasked import she_said_unasked

        return await she_said_unasked(thought, origin=_REMARK_ORIGIN, remark_id=receipt_id, at=at)
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("ambient_presence", exc, severity="warning",
                           action="her remark was shown in the bubble and not kept in her conversation")
        return False


#: What a remark of hers in the bubble is kept as (core/perception/ambient_utterance.py names its generation so).
_REMARK_ORIGIN = "ambient_remark"


class PresenceMode(StrEnum):
    """What surface she is present on right now."""

    #: The full desktop window is open. The bubble does not exist.
    WINDOW = "window"
    #: Window closed, runtime alive. Bubble only.
    BUBBLE = "bubble"
    #: The person hid her. She observes nothing and says nothing.
    HIDDEN = "hidden"


def _a_private_window_is_what_she_last_saw() -> None:
    """Her screen sense's newest observation is that a private window is in front and nothing was read, so a reading
    of the window before it is not given to a turn as the screen.

    LIVE 17 November 2026, 08:30, a private Chrome window in front: asked "What is on my screen right now?", her turn
    was given her screen sense's last reading, of the Reddit page in front before it, and her reply began "I can see
    what you're looking at"; her reply check refused it. The window's name is not kept. Recorded once while it stays
    in front, so older readings are not pushed out of what she can recall."""
    try:
        from core.perception.observation_evidence import (
            Observation,
            ObservationKind,
            get_observation_memory,
            remember_observation,
        )

        latest = get_observation_memory().latest_screen()
        if latest is not None and latest.is_empty and (latest.detail or {}).get("declined") == "private window":
            return
        remember_observation(Observation(kind=ObservationKind.SCREEN_TEXT, capture="", source="a private window",
                                         detail={"declined": "private window"}))
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("ambient_presence", exc, severity="info",
                           action="a private window in front was not kept as her newest observation")


class SkipReason(StrEnum):
    """Why an observation tick did not observe. Every one is reportable."""

    NONE = "none"
    PRIVATE_WINDOW = "private_window"
    SUPPRESSED = "proactivity_suppressed"
    HIDDEN = "hidden_by_user"
    UNCHANGED = "context_unchanged"
    NO_FOREGROUND = "no_foreground_window"
    PRIVACY_DEFERRED = "privacy_deferred"
    SESSION_LOCKED = "session_locked"
    SCREEN_DISABLED = "screen_disabled"
    NO_PERMISSION = "no_permission"
    CAPTURE_FAILED = "capture_failed"


def the_screen_is_locked() -> bool:
    """Whether the session's screen is locked, where the host can say. False where it cannot."""
    try:
        import Quartz

        session = Quartz.CGSessionCopyCurrentDictionary() or {}
    # not a failure: a host with no session dictionary has no lock to report.
    except (ImportError, AttributeError, RuntimeError, OSError):
        return False
    return bool(session.get("CGSSessionScreenIsLocked", False))


def why_the_screen_cannot_be_read() -> str:
    """Why her screen may not be read now, as the capture policy gives it (core/security/screen_capture_policy.py), or
    "" where it may. It names no window and nothing on one. Blocks; run it off the loop."""
    try:
        from core.security.screen_capture_policy import evaluate_screen_capture_admission

        admission = evaluate_screen_capture_admission()
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return f"the screen could not be checked ({type(exc).__name__})"
    return "" if admission.allowed else str(admission.reason.value)


#: Skips that mean the organ is broken rather than behaving. PRIVATE_WINDOW,
#: UNCHANGED, HIDDEN and SUPPRESSED are all the design working — they must
#: never raise an alarm, or the alarm becomes noise and stops being read.
_BROKEN_SKIP_REASONS = frozenset(
    {SkipReason.CAPTURE_FAILED, SkipReason.NO_PERMISSION}
)

_DEFERRED_SKIP_REASONS = frozenset(
    {
        SkipReason.PRIVACY_DEFERRED,
        SkipReason.SESSION_LOCKED,
        SkipReason.SCREEN_DISABLED,
    }
)

#: How many consecutive broken ticks mean "blind" rather than "unlucky".
#: At the 6s default cadence this is about two minutes of seeing nothing.
_BROKEN_SKIP_ESCALATION = 20


@dataclass(frozen=True)
class ScreenContext:
    """The cheap query: what is in front, without reading anything."""

    app: str = ""
    title: str = ""
    at: float = field(default_factory=lambda: time.time())
    adapter: str = ""
    receipt_id: str = ""
    duration_ms: float = 0.0
    #: The process that owns the window in front; 0 when the probe did not say.
    owner_pid: int = 0

    @property
    def drawn_by_her(self) -> bool | None:
        """Whether the window in front belongs to her own process or one it started: her own window, showing what she
        wrote. LIVE 17 November 2026, 09:50, her window in front with two of her earlier replies on it, her remark was
        a description of her own window."""
        return _her_own_process(self.owner_pid)

    @property
    def key(self) -> tuple[str, str, int]:
        return self.app.strip().casefold(), self.title.strip().casefold(), self.owner_pid

    @property
    def is_private(self) -> bool:
        """Is this a window the person has marked as not-for-observation?

        Checked BEFORE any capture. The app name and the window title are
        both consulted because a private tab shows in the title and a
        password manager shows in the app.
        """
        return is_private_screen_context(self.app, self.title)


@dataclass
class TickResult:
    """What one ambient tick did, and why."""

    observed: bool
    skip_reason: SkipReason = SkipReason.NONE
    context: ScreenContext | None = None
    characters: int = 0
    detail: str = ""
    capture_adapter: str = ""
    capture_receipt_id: str = ""
    capture_duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": AMBIENT_SCHEMA,
            "observed": self.observed,
            "skip_reason": self.skip_reason.value,
            "app": self.context.app if self.context else "",
            # The TITLE is deliberately absent from the receipt when the
            # window was private: a receipt naming "Chase Bank — Private" has
            # leaked the thing the skip existed to protect.
            "title": (
                ""
                if (self.context is None or self.context.is_private)
                else self.context.title[:120]
            ),
            "characters": self.characters,
            "detail": self.detail[:200],
            "context_adapter": self.context.adapter if self.context else "",
            "context_receipt_id": self.context.receipt_id if self.context else "",
            "context_duration_ms": (
                round(self.context.duration_ms, 3) if self.context else 0.0
            ),
            "capture_adapter": self.capture_adapter,
            "capture_receipt_id": self.capture_receipt_id,
            "capture_duration_ms": round(self.capture_duration_ms, 3),
        }




class AmbientPresence(_CarriesTheBubble):
    """The companion-mode organ: keep looking, stay quiet, never read private.

    One instance per runtime. It owns the bubble's state and the observation
    cadence; it does not own the UI, which reads ``state()``.
    """

    def __init__(self) -> None:
        self._lock = checked_lock("ambient_presence.state")
        self._mode = PresenceMode.WINDOW
        self._foreground_context: ScreenContext | None = None
        self._foreground_context_at = 0.0
        self._context_lookup_failure = ""
        self._last_context: ScreenContext | None = None
        self._last_observation: ReferenceType[Observation] | None = None
        self._last_observed_at = 0.0
        self._pending_utterance: str = ""
        self._utterance_id = ""
        self._on_utterance_display: Callable[[str, str, float], Awaitable[bool | None]] | None = None
        self._utterance_retaining = ""
        self._utterance_displayed: tuple[str, float] = ("", 0.0)
        self._utterance_can_present: Callable[[], bool] | None = None
        #: Lines the person asked for, waiting their turn. Bounded, because a
        #: loop that narrates faster than anyone reads must not grow forever;
        #: what falls off is the oldest, which is the part already overtaken.
        self._narration: deque[str] = deque(maxlen=_NARRATION_DEPTH)
        self._utterance_at = 0.0
        # A companion turn the person cannot see. The companion page keeps
        # running when its window is ordered out, so a message sent and then
        # collapsed is answered into a window that is not on screen — and the
        # bubble it collapsed into showed nothing at all, neither that she was
        # working nor that an answer had landed. Reported live 2026-08-10:
        # "no typing indicator, no indicator when a message has arrived or is
        # waiting".
        self._companion_working = False
        self._companion_working_at = 0.0
        self._companion_reply_waiting = False
        self._companion_reply_at = 0.0
        self._bubble_position: tuple[float, float] = self._load_bubble_position()
        self._ticks = 0
        self._observations = 0
        self._skips: dict[str, int] = {}
        # Why each reason last fired. A bare count cannot distinguish "no
        # frontmost window" from "the OCR returned nothing", and those want
        # completely different fixes.
        self._skip_details: dict[str, str] = {}
        self._last_skip: tuple[str, str, float] | None = None
        self._consecutive_broken_skips = 0
        self._observation_deferred_reason = ""
        self._private_skips = 0
        self._running = False
        self._last_spoke_at = 0.0
        self._last_observation_provenance: dict[str, Any] = {}
        self._last_compute_budget = None
        #: A rectangle waiting for the bubble to collect and draw, and when
        #: that surface was last known to be alive. Both live here rather
        #: than in the route because "can anything actually draw right now"
        #: must be answerable BEFORE she claims to have pointed at something.
        self._pending_highlight: dict[str, float] | None = None
        self._pending_bubble_move: dict[str, float | int] | None = None
        self._bubble_move_sequence = 0
        self._bubble_move_acks: dict[int, tuple[float, float]] = {}
        self._last_surface_poll_at = 0.0

    # ── mode ─────────────────────────────────────────────────────────────

    def set_mode(self, mode: PresenceMode | str) -> PresenceMode:
        resolved = mode if isinstance(mode, PresenceMode) else PresenceMode(str(mode))
        with self._lock:
            self._mode = resolved
            if resolved is PresenceMode.HIDDEN:
                # Hidden means hidden: the queued thought goes too, rather
                # than waiting to appear the moment she is unhidden.
                self._pending_utterance = ""
                self._utterance_id = ""
                self._on_utterance_display = None
                self._utterance_can_present = None
                self._pending_highlight = None
                self._pending_bubble_move = None
        if resolved is PresenceMode.HIDDEN:
            _stop_keeping_company()
        return resolved

    @property
    def mode(self) -> PresenceMode:
        with self._lock:
            return self._mode

    def hide(self) -> None:
        self.set_mode(PresenceMode.HIDDEN)

    def show(self) -> None:
        self.set_mode(PresenceMode.BUBBLE)

    # ── the bubble ───────────────────────────────────────────────────────

    def offer_utterance(
        self, text: str, *, requested: bool = False,
        on_display: Callable[[str, str, float], Awaitable[bool | None]] | None = None,
        can_present: Callable[[], bool] | None = None,
    ) -> bool:
        """Queue something for the bubble, if she is allowed to speak.

        Returns whether it was accepted. The gate is the same one that
        governs unprompted speech everywhere else — companion mode does not
        get its own, quieter authority.

        ``requested`` marks speech the person asked for: "tell me what you
        are doing as you go" is a request for a stream, and the rule that
        protects them from one does not apply to it. Those lines queue and
        are shown in order, so a run narrating twenty moves says twenty
        things rather than overwriting nineteen of them before anyone reads
        them. Unprompted thoughts keep the old behaviour exactly — including
        the quiet window, which is about her volunteering something and not
        about answering.

        The quiet-window check sat above that split and applied to both, so
        the commentary a person asked to watch disappeared whenever the
        control could not confirm permission she had already given — and the
        control fails closed, so a moment without an orchestrator silences
        the whole run. Nothing said, and nothing saying why.
        """
        body = str(text or "").strip()
        if not body:
            return False
        if not requested and _proactivity_suppressed():
            return False
        fitted = _what_fits(body)
        if not fitted:
            return False
        with self._lock:
            if self._mode is PresenceMode.HIDDEN:
                return False
            if self._pending_utterance:
                if not requested:
                    return False
                self._narration.append(fitted)
                return True
            self._pending_utterance = fitted
            self._utterance_id = new_remark_id()
            self._on_utterance_display = on_display
            self._utterance_can_present = can_present
            self._utterance_at = time.time()
        return True

    def _promote_next_narration(self) -> None:
        """Bring the next asked-for line forward when the last has had its turn.

        Called while rendering state, which is the moment the surface is
        actually looking. Nothing is dropped silently: the queue is bounded,
        and what falls off the end is old rather than new.

        A line moves on by itself once it has been up long enough to read.
        An unprompted thought waits to be dismissed, because it is an offer
        and nobody asked for it; a commentary is a stream, and waiting for a
        dismissal that is never coming leaves the first line of it on screen
        while everything after it queues up behind. Measured live: she played
        for a minute and the bubble showed one move the whole time.
        """
        if not self._narration:
            return
        if self._pending_utterance:
            showing_for = time.time() - self._utterance_at
            if showing_for < _NARRATION_DWELL_S:
                return
        self._pending_utterance = self._narration.popleft()
        self._utterance_id = new_remark_id()
        self._on_utterance_display = None
        self._utterance_can_present = None
        self._utterance_at = time.time()

    def narration_backlog(self) -> dict[str, int]:
        """How far behind the voice is, so she can notice and decide about it.

        Two faculties running at once will not run at the same speed, and the
        one that falls behind is normally invisible to the one that does not.
        Publishing the gap is what lets her reason about her own pacing —
        speak faster, act slower, or accept that some of it goes unsaid — as
        a choice rather than a silent loss.
        """
        # Only the bubble can fall behind. It shows one line at a time and
        # holds each long enough to read; the conversation window receives
        # every line the moment it is said. Measured 2026-09-17 with the full
        # window open: the bubble queue was always behind at a move a second,
        # so every move was offered as a choice about pacing and bought a
        # language pass for a surface nobody was looking at.
        if self.mode is not PresenceMode.BUBBLE or not self.drawing_surface_attached():
            return {"waiting": 0, "showing": 0, "capacity": 0}
        with self._lock:
            return {
                "waiting": len(self._narration),
                "showing": 1 if self._pending_utterance else 0,
                "capacity": self._narration.maxlen or 0,
            }

    def _validated_utterance_id(self) -> str:
        with self._lock:
            receipt_id = self._utterance_id
            can_present = self._utterance_can_present
        if receipt_id and can_present is not None and not can_present():
            self.clear_utterance(receipt_id)
            return ""
        return receipt_id

    async def acknowledge_utterance(self, receipt_id: str) -> bool:
        """Record an occurrence once when a surface actually presents its text."""
        if not receipt_id or receipt_id != self._validated_utterance_id():
            return False
        with self._lock:
            if receipt_id != self._utterance_id:
                return False
            callback = self._on_utterance_display
            if callback is None:
                return True
            if self._utterance_retaining == receipt_id:
                return False
            self._utterance_retaining = receipt_id
            text = self._pending_utterance
            if self._utterance_displayed[0] != receipt_id:
                self._last_spoke_at = time.time()
                self._utterance_displayed = (receipt_id, self._last_spoke_at)
            at = self._utterance_displayed[1]
        retained = False
        try:
            outcome = await callback(text, receipt_id, at)
            retained = outcome is not False
            return retained
        finally:
            with self._lock:
                if self._utterance_retaining == receipt_id:
                    self._utterance_retaining = ""
                if retained and receipt_id == self._utterance_id:
                    self._on_utterance_display = None

    def clear_utterance(self, receipt_id: str = "") -> bool:
        """The person dismissed it. It does not come back.

        Whatever they asked to hear next still does: dismissing one line of a
        commentary they requested is not a request for silence.
        """
        with self._lock:
            if receipt_id and receipt_id != self._utterance_id:
                return False
            self._pending_utterance = ""
            self._utterance_id = ""
            self._on_utterance_display = None
            self._utterance_can_present = None
            self._promote_next_narration()
        return True

    def note_companion_turn(self, *, working: bool) -> None:
        """A companion turn started or finished.

        Renewed while the turn is in flight so the signal can expire on its
        own if the window that raised it never comes back to lower it.
        """
        with self._lock:
            self._companion_working = bool(working)
            self._companion_working_at = time.time()
            if working:
                # A new question supersedes the answer to the last one.
                self._companion_reply_waiting = False
                self._companion_reply_at = 0.0

    def note_companion_reply_waiting(self) -> None:
        """A reply landed in a window the person is not looking at.

        The companion keeps running while its window is ordered out, so the
        answer arrives correctly and invisibly. This is what the bubble shows
        instead of nothing.
        """
        with self._lock:
            self._companion_working = False
            self._companion_reply_waiting = True
            self._companion_reply_at = time.time()

    def clear_companion_reply_waiting(self) -> None:
        """The person opened the window, so the answer is no longer waiting."""
        with self._lock:
            self._companion_reply_waiting = False
            self._companion_reply_at = 0.0









    # ── pointing at things ───────────────────────────────────────────────

    def note_surface_poll(self, surface: str = "") -> None:
        """A surface that can draw just polled (DRAWING_SURFACES), so something exists that can draw.

        Only those count. The restrained chat window reads the same
        state endpoint, and treating its one read on open as "a drawing
        surface is attached" would let her claim to have pointed at something
        when no overlay host was listening.
        """
        if str(surface).strip().lower() not in DRAWING_SURFACES:
            return
        with self._lock:
            self._last_surface_poll_at = time.time()

    def drawing_surface_attached(self) -> bool:
        """Is there a live host that could put a rectangle on the screen?

        Asked BEFORE she says she pointed at something. Without this the
        overlay path returns "drawn" into a void — the honest answer when
        nothing is listening is that she could not point, and then she
        describes the location in words instead.
        """
        with self._lock:
            last = self._last_surface_poll_at
        return bool(last) and (time.time() - last) < _SURFACE_ALIVE_S

    def request_highlight(
        self, x: float, y: float, width: float, height: float, seconds: float
    ) -> bool:
        """Queue a rectangle for the bubble to draw. False if nothing can.

        False is not a failure to be retried — it is the answer. The caller
        turns it into "I could not point at it, here is where it is in
        words", which is a true sentence, where a claimed highlight nobody
        drew is not.
        """
        if not self.drawing_surface_attached():
            return False
        if self.mode is PresenceMode.HIDDEN:
            # Hidden means she is not on this person's screen at all, and an
            # overlay is the most present thing she can put there.
            return False
        with self._lock:
            self._pending_highlight = {
                "x": float(x),
                "y": float(y),
                "width": float(width),
                "height": float(height),
                "seconds": float(seconds),
                "queued_at": time.time(),
            }
        return True

    def take_highlight(self) -> dict[str, float] | None:
        """Collect the queued rectangle, exactly once.

        Popped rather than read so a rectangle is never drawn twice, and
        dropped when stale: the screen has moved on, and a box around where
        something used to be points at the wrong thing with full confidence.
        """
        with self._lock:
            pending = self._pending_highlight
            self._pending_highlight = None
        if pending is None:
            return None
        if time.time() - float(pending.get("queued_at", 0.0)) > _HIGHLIGHT_TTL_S:
            return None
        return pending

    # ── the loop ─────────────────────────────────────────────────────────

    async def tick(self) -> TickResult:
        """One ambient observation cycle. Cheap when nothing changed."""
        with self._lock:
            self._ticks += 1
            mode = self._mode

        if mode is PresenceMode.HIDDEN:
            return self._skip(SkipReason.HIDDEN)
        if _proactivity_suppressed():
            # Not looking is part of not intruding. Reading someone's screen
            # unprompted is not a lesser act than speaking to them unprompted.
            return self._skip(SkipReason.SUPPRESSED)
        if the_screen_is_locked():
            # Nothing is showing, and asking which window is in front of a
            # locked screen waited out the whole tick: twenty seconds, four
            # times in a row, then a warning that the organ was failing
            # (live, 2026-09-23, all evening on a locked Mac).
            return self._skip(SkipReason.SESSION_LOCKED, detail="the screen is locked")

        context = await self._current_context()
        if context is None:
            self._invalidate_foreground()
            if self._context_lookup_failure:
                return self._skip(
                    SkipReason.CAPTURE_FAILED,
                    detail=self._context_lookup_failure,
                )
            return self._skip(
                SkipReason.NO_FOREGROUND,
                detail="no foreground window is currently eligible",
            )

        # Record the cheap foreground identity before the privacy decision.
        # This never captures content. It prevents a cached observation from a
        # previous public window being presented as the CURRENT screen after
        # the person switches to a private or otherwise different window.
        with self._lock:
            self._foreground_context = context
            self._foreground_context_at = time.time()

        if context.is_private:
            with self._lock:
                self._private_skips += 1
            # No capture is attempted. This is the entire point.
            _a_private_window_is_what_she_last_saw()
            return self._skip(SkipReason.PRIVATE_WINDOW, context=context)

        with self._lock:
            unchanged = (
                self._last_context is not None
                and self._last_context.key == context.key
                and (time.time() - self._last_observed_at) < _RESTALE_AFTER_S
            )
        if unchanged:
            return self._skip(SkipReason.UNCHANGED, context=context)

        return await self._observe(context)

    def _invalidate_foreground(self) -> None:
        with self._lock:
            self._foreground_context = None
            self._foreground_context_at = time.time()

    async def _observe(self, context: ScreenContext) -> TickResult:
        try:
            from core.governance_context import local_internal_governed_scope
            from core.perception.observation_evidence import (
                Observation,
                ObservationKind,
                remember_observation,
            )
        except ImportError as exc:
            return self._skip(SkipReason.NO_PERMISSION, context=context, detail=str(exc))

        try:
            with local_internal_governed_scope(
                "ambient_presence.observe", domain="environment_action"
            ):
                reading = await self._read_screen_text()
        except NoSuchProcess:
            self._invalidate_foreground()
            return self._skip(SkipReason.NO_FOREGROUND, detail="the window process exited during capture")
        except (RuntimeError, OSError, TypeError, ValueError) as exc:
            record_degradation(
                "ambient_presence",
                exc,
                severity="warning",
                action="ambient observation skipped; she will have to look when asked",
            )
            return self._skip(SkipReason.CAPTURE_FAILED, context=context, detail=str(exc))

        if hasattr(reading, "success"):
            if not bool(getattr(reading, "success", False)):
                deferred = self._capture_deferral(reading)
                if deferred is not None:
                    reason, detail = deferred
                    if reason is SkipReason.PRIVACY_DEFERRED:
                        with self._lock:
                            self._private_skips += 1
                        # A private window her capture refused when its title did not say so: Chrome's private
                        # windows carry the page's title (LIVE 17 November 2026, 08:44, "Example Domain").
                        _a_private_window_is_what_she_last_saw()
                    return self._skip(reason, context=context, detail=detail)
                return self._skip(
                    SkipReason.CAPTURE_FAILED,
                    context=context,
                    detail=str(getattr(reading, "error", "") or "screen read failed"),
                )
            text = str(getattr(reading, "result", "") or "")
            capture_adapter = str(getattr(reading, "adapter", "") or "")
            capture_receipt_id = str(getattr(reading, "receipt_id", "") or "")
            capture_duration_ms = _nonnegative_finite_float(
                getattr(reading, "duration_ms", 0.0)
            )
        else:
            # Compatibility for injected faculties and older tests. Production
            # host automation always returns an immutable receipt.
            text = str(reading or "")
            capture_adapter = "injected"
            capture_receipt_id = ""
            capture_duration_ms = 0.0

        if not text.strip():
            # This branch reported nothing at all, so a capture that succeeded
            # and returned an empty screen was indistinguishable from one that
            # never ran. Naming the adapter is what separates "OCR is broken"
            # from "the window really is blank".
            return self._skip(
                SkipReason.CAPTURE_FAILED,
                context=context,
                detail=f"empty capture from adapter {capture_adapter or 'unknown'!r}",
            )

        ownership = await asyncio.to_thread(lambda: context.drawn_by_her)
        if ownership is None:
            # The context may no longer identify the window that was read.
            # The next tick starts with a fresh foreground observation.
            self._invalidate_foreground()
            return self._skip(SkipReason.NO_FOREGROUND, detail="the observed window owner could not be read")

        capture = {
            "adapter": capture_adapter,
            "receipt_id": capture_receipt_id,
            "duration_ms": round(capture_duration_ms, 3),
        }
        evidence = getattr(reading, "evidence", None)
        if isinstance(evidence, dict):
            frame_receipt = evidence.get("capture_receipt_id")
            if isinstance(frame_receipt, str) and frame_receipt:
                capture["frame_receipt_id"] = frame_receipt
                capture["frame_adapter"] = str(evidence.get("capture_adapter") or "")
        provenance = {
            "context": {
                "adapter": context.adapter,
                "receipt_id": context.receipt_id,
                "duration_ms": round(context.duration_ms, 3),
            },
            "capture": capture,
            "drawn_by_her": ownership,
        }

        observation = Observation(
            kind=ObservationKind.SCREEN_TEXT,
            capture=text,
            source=context.app or "screen",
            detail=provenance,
        )

        def keep_if_current() -> bool:
            with self._lock:
                if self._foreground_context is not context or self._mode is PresenceMode.HIDDEN:
                    return False
                remember_observation(observation)
                self._last_context = context
                self._last_observation = ref(observation)
                self._last_observed_at = observation.at
                self._observations += 1
                self._last_observation_provenance = provenance
                self._consecutive_broken_skips = 0
                self._observation_deferred_reason = ""
                return True

        if not await asyncio.to_thread(keep_if_current):
            return self._skip(SkipReason.NO_FOREGROUND, detail="the foreground changed before publication")
        return TickResult(
            observed=True,
            context=context,
            characters=len(text),
            capture_adapter=capture_adapter,
            capture_receipt_id=capture_receipt_id,
            capture_duration_ms=capture_duration_ms,
        )

    @staticmethod
    def _capture_deferral(reading: Any) -> tuple[SkipReason, str] | None:
        """Map a typed capture admission to ambient semantics.

        Only a schema-valid policy receipt can turn a failed capture into a
        benign deferral. Backend errors and malformed/untyped failures remain
        broken skips so privacy handling cannot accidentally hide an outage.
        """
        try:
            from core.security.screen_capture_policy import (
                SCREEN_CAPTURE_ADMISSION_SCHEMA,
                ScreenCaptureDenial,
            )
        # not a failure: the module is optional here, and its absence is the answer.
        except ImportError:
            return None

        evidence = getattr(reading, "evidence", None)
        if not isinstance(evidence, dict):
            return None
        admission = evidence.get("capture_admission")
        if not isinstance(admission, dict):
            return None
        if admission.get("schema") != SCREEN_CAPTURE_ADMISSION_SCHEMA:
            return None
        if admission.get("allowed") is not False:
            return None
        try:
            denial = ScreenCaptureDenial(str(admission.get("reason", "")))
        # not a failure: a reason that is not a known denial is not one this reports.
        except ValueError:
            return None
        authority = str(admission.get("authority", "") or "unknown")
        detail = f"capture admission deferred by {authority}: {denial.value}"
        if denial in {
            ScreenCaptureDenial.PRIVATE_FOREGROUND,
            ScreenCaptureDenial.PRIVATE_VISIBLE,
            ScreenCaptureDenial.BROWSER_TITLE_UNKNOWN,
        }:
            return SkipReason.PRIVACY_DEFERRED, detail
        if denial is ScreenCaptureDenial.SESSION_LOCKED:
            return SkipReason.SESSION_LOCKED, detail
        if denial is ScreenCaptureDenial.RUNTIME_SETTING_DISABLED:
            return SkipReason.SCREEN_DISABLED, detail
        if denial is ScreenCaptureDenial.NOT_GRANTED:
            # Broken, and said once: she sees nothing until Bryan grants it.
            return SkipReason.NO_PERMISSION, detail
        return None

    async def _current_context(self) -> ScreenContext | None:
        self._context_lookup_failure = ""
        try:
            from core.capabilities.host_automation import get_host_automation

            receipt = await get_host_automation().get_frontmost_window_context()
        except NoSuchProcess:
            return None
        except (ImportError, AttributeError, RuntimeError, OSError, TypeError) as exc:
            self._context_lookup_failure = f"context lookup raised {type(exc).__name__}: {exc}"
            record_degradation(
                "ambient_presence", exc, severity="debug",
                action="ambient tick could not read the frontmost window",
            )
            return None
        if not getattr(receipt, "success", False):
            self._context_lookup_failure = str(
                getattr(receipt, "error", "") or "frontmost-window provider failed"
            )[:300]
            return None
        raw = str(getattr(receipt, "result", "") or "")
        app, separator, title = raw.partition("|")
        if not separator:
            # A legacy injected provider may still return only the title. It is
            # usable for freshness, but app-based privacy must remain unknown.
            title = app
            app = ""
        if not app.strip() and not title.strip():
            return None
        return ScreenContext(
            app=app.strip(),
            title=title.strip(),
            owner_pid=int((getattr(receipt, "evidence", None) or {}).get("owner_pid") or 0),
            adapter=str(getattr(receipt, "adapter", "") or ""),
            receipt_id=str(getattr(receipt, "receipt_id", "") or ""),
            duration_ms=_nonnegative_finite_float(
                getattr(receipt, "duration_ms", 0.0)
            ),
        )

    async def _read_screen_text(self) -> Any:
        from core.capabilities.host_automation import get_host_automation

        return await get_host_automation().get_screen_text(retain_screenshot=False)

    @staticmethod
    def _compute_budget(interval_s: float):
        from core.runtime.background_policy import constitutive_compute_budget

        requested = max(2.0, float(interval_s))
        base_hz = max(0.1, min(0.5, 1.0 / requested))
        return constitutive_compute_budget(
            "ambient_presence",
            base_hz,
            min_hz=0.1,
            foreground_hz=0.1,
            memory_high_hz=0.1,
            memory_critical_hz=0.1,
            compute_pressure_hz=0.1,
            failure_pressure_hz=0.1,
        )

    def _skip(
        self,
        reason: SkipReason,
        *,
        context: ScreenContext | None = None,
        detail: str = "",
    ) -> TickResult:
        """Count the skip, keep WHY, and escalate once it is total.

        LIVE DEFECT, 2026-08-10. The live organ reported ticks=794,
        observations=0, skips={"capture_failed": 791}. Four different branches
        raise CAPTURE_FAILED — no frontmost window, the read raising, the
        receipt reporting failure, and an empty capture — and all four landed
        in that single integer. Two of them recorded no degradation at all, so
        791 consecutive total failures produced no log line, no health entry
        and no way to tell which branch was firing. The organ had never
        observed anything once, and nothing anywhere said so.

        So: retain the last detail per reason, and escalate a run of failures
        exactly once. Once, because this fires every few seconds and a
        degradation per tick is its own outage; and only for the reasons that
        mean something is broken — PRIVATE_WINDOW and UNCHANGED are the organ
        working correctly and must never escalate.
        """
        escalate = False
        with self._lock:
            self._skips[reason.value] = self._skips.get(reason.value, 0) + 1
            if detail:
                self._skip_details[reason.value] = detail[:300]
            self._last_skip = (reason.value, detail[:300], time.time())
            if reason in _BROKEN_SKIP_REASONS:
                self._consecutive_broken_skips += 1
                self._observation_deferred_reason = ""
                # Total, not merely frequent: nothing has ever been observed,
                # or nothing has been observed for a long run of ticks.
                if self._consecutive_broken_skips == _BROKEN_SKIP_ESCALATION:
                    escalate = True
            else:
                self._consecutive_broken_skips = 0
                self._observation_deferred_reason = (
                    reason.value if reason in _DEFERRED_SKIP_REASONS else ""
                )

        if escalate:
            record_degradation(
                "ambient_presence",
                RuntimeError(
                    f"{_BROKEN_SKIP_ESCALATION} consecutive ambient ticks failed "
                    f"({reason.value}): {detail or 'no detail reported'}"
                ),
                severity="warning",
                action=(
                    "companion mode is blind: she observes nothing and can say "
                    "nothing unprompted until this clears"
                ),
            )
        return TickResult(
            observed=False, skip_reason=reason, context=context, detail=detail
        )

    # ── the driver ───────────────────────────────────────────────────────

    async def run(self, *, interval_s: float = 6.0) -> None:
        """Drive ticks until stopped. Bounded, back-off on failure.

        The cadence is not the observation rate: most ticks are a window-title
        query that skips. What this bounds is how quickly she notices you
        moved to a different window, which is the latency the whole organ
        exists to remove.
        """
        self._running = True
        consecutive_failures = 0
        while self._running:
            budget = None
            result = None
            try:
                budget = await asyncio.to_thread(self._compute_budget, interval_s)
                self._last_compute_budget = budget
                result = await asyncio.wait_for(self.tick(), timeout=20.0)
                consecutive_failures = 0
                if result.observed:
                    await self._consider_speaking(result)
            except asyncio.CancelledError:
                raise
            except NoSuchProcess:
                # Even pressure reads and the companion callback can sample
                # a process while it exits. Reacquire the foreground on the
                # next cycle and stop offering the last frame as current.
                consecutive_failures = 0
                self._invalidate_foreground()
                self._skip(SkipReason.NO_FOREGROUND, detail="a process exited during ambient observation")
            except (TimeoutError, RuntimeError, OSError, TypeError, ValueError) as exc:
                consecutive_failures += 1
                if result is None:
                    self._invalidate_foreground()
                    self._skip(SkipReason.CAPTURE_FAILED, detail=type(exc).__name__)
                record_degradation(
                    "ambient_presence",
                    exc,
                    severity="warning" if consecutive_failures > 3 else "debug",
                    action=(
                        "ambient tick failed; she will fall back to looking when asked"
                        if result is None else "ambient follow-up failed; her screen observation remains available"
                    ),
                )
            # Back off on repeated failure rather than hammering a broken
            # capture path — an accessibility permission that was revoked
            # would otherwise spin at the full cadence forever.
            delay = min(
                interval_s * (2 ** min(consecutive_failures, 4)), 300.0
            )
            budget_interval = _nonnegative_finite_float(
                getattr(budget, "interval_s", interval_s)
            )
            await asyncio.sleep(max(1.0, delay, budget_interval))

    def stop(self) -> None:
        self._running = False

    async def _consider_speaking(self, result: TickResult) -> None:
        """Does she have something worth saying about what she just saw?

        The default is silence, and it is enforced in three places rather
        than one, because a companion that comments on everything is a
        companion you turn off:

          * the judgment itself must return something;
          * ``offer_utterance`` re-checks suppression and hidden state;
          * a message already waiting is not replaced, so a person who has
            not read the last one does not get a stream.

        Unless she is hidden she is keeping the person company, and that is a
        with (``_keeping_company``): what is on screen interests her or not by
        her own record, and whether to say something now is the with's
        expected utility, learned from whether her remarks are taken up.
        Bryan, 15 November 2026: "a companion is actually watching and
        thinking about what's going on with the screen too ... the idea
        ultimately is for aura to always have presence". With her window up
        her remark was gated on a list of fault words, and on 17 November
        "failed:" twice in her own window, her own earlier replies, made her
        describe her own window. What she drew herself is not something to
        remark on.
        """
        from core.conversation.sitting import bind_desk_conversation, current_desk_conversation
        from core.together.a_with import get_together

        conversation = current_desk_conversation()
        held = get_together().current(session_id=conversation.session_id if conversation else None)
        if held is None and self.mode is not PresenceMode.HIDDEN:
            held = _keeping_company()
        if held is None:
            return  # nobody she is with, so nobody to say it to
        self._validated_utterance_id()
        with self._lock:
            if self._pending_utterance:
                return
        try:
            from core.perception.ambient_utterance import compose_at_the_desk
            from core.together.remarks import remark_in_a_with

            seen = self._current_screen_observation()
            if seen is None or (seen.detail or {}).get("drawn_by_her"):
                return
            with self._lock:
                observed_window = self._last_context.key if self._last_context else None

            def offer(thought: str, displayed: Callable[[float], None]) -> bool:
                def can_present() -> bool:
                    if not held.open or conversation != current_desk_conversation() or _proactivity_suppressed():
                        return False
                    current = self._current_screen_observation()
                    with self._lock:
                        current_window = self._last_context.key if self._last_context else None
                    return (current is not None and current_window == observed_window
                            and (current.source, current.capture) == (seen.source, seen.capture))

                display_recorded = False

                async def on_display(text: str, receipt_id: str, at: float) -> bool:
                    nonlocal display_recorded
                    if not display_recorded:
                        display_recorded = True
                        displayed(at)
                    with bind_desk_conversation(conversation):
                        return await _keep_it_in_her_conversation(text, receipt_id=receipt_id, at=at)

                return (
                    conversation == current_desk_conversation()
                    and self._current_screen_observation() is seen
                    and self.offer_utterance(thought, on_display=on_display, can_present=can_present)
                )

            with bind_desk_conversation(conversation):
                if held.what == KEEPING_COMPANY:
                    await remark_in_a_with(
                        held, seen, against_usual=True, compose=compose_at_the_desk, offer=offer,
                    )
                else:
                    await remark_in_a_with(held, seen, offer=offer)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "ambient_presence", exc, severity="debug",
                action="ambient tick observed but did not consider speaking",
            )
            return
    # ── what the UI reads ────────────────────────────────────────────────

    def state(self, *, surface: str = "") -> dict[str, Any]:
        """What the surface should render.

        ``surface`` names who is asking. Only the bubble collects a queued
        highlight, because only the bubble has a host that can draw one — and
        a rectangle handed to the wrong reader is a rectangle nobody draws.
        """
        self.note_surface_poll(surface)
        normalized_surface = str(surface).strip().lower()
        native_bubble = normalized_surface == "native-bubble"
        highlight = self.take_highlight() if normalized_surface in DRAWING_SURFACES else None
        bubble_move = self.take_bubble_move() if native_bubble else None
        validated_id = self._validated_utterance_id()
        with self._lock:
            self._promote_next_narration()
            show_utterance = bool(self._pending_utterance) and (
                self._utterance_can_present is None or self._utterance_id == validated_id
            )
            return {
                "highlight": highlight,
                "bubble_move": bubble_move,
                "schema": AMBIENT_SCHEMA,
                "mode": self._mode.value,
                "has_utterance": show_utterance,
                "utterance": self._pending_utterance if show_utterance else "",
                "utterance_id": self._utterance_id if show_utterance else "",
                # Bounded, because a turn whose completion never arrives — a
                # crashed window, a dropped fetch — must not leave the bubble
                # claiming she is still working forever.
                "companion_working": bool(
                    self._companion_working
                    and (time.time() - self._companion_working_at)
                    < _COMPANION_WORKING_TTL_S
                ),
                "companion_reply_waiting": bool(self._companion_reply_waiting),
                "companion_reply_age_s": (
                    round(time.time() - self._companion_reply_at, 1)
                    if self._companion_reply_waiting
                    else None
                ),
                "utterance_age_s": (
                    round(time.time() - self._utterance_at, 1)
                    if show_utterance
                    else None
                ),
                "bubble_position": list(self._bubble_position),
                "ticks": self._ticks,
                "observations": self._observations,
                "skips": dict(self._skips),
                # The counters say how often; these say why. Without them a
                # reader of this endpoint can see that observation is dead and
                # cannot see what killed it.
                "skip_details": dict(self._skip_details),
                "last_skip": (
                    {
                        "reason": self._last_skip[0],
                        "detail": self._last_skip[1],
                        "age_s": round(time.time() - self._last_skip[2], 1),
                    }
                    if self._last_skip
                    else None
                ),
                "consecutive_broken_skips": self._consecutive_broken_skips,
                "blind": (
                    self._consecutive_broken_skips >= _BROKEN_SKIP_ESCALATION
                ),
                "observation_deferred": bool(self._observation_deferred_reason),
                "observation_deferred_reason": self._observation_deferred_reason,
                # Surfaced, because a person should be able to see that the
                # privacy rule is doing something rather than trusting that
                # it is.
                "private_windows_skipped": self._private_skips,
                "last_app": self._last_context.app if self._last_context else "",
                "foreground_context_current": bool(self._foreground_context),
                "foreground_private": bool(
                    self._foreground_context and self._foreground_context.is_private
                ),
                "running": self._running,
                "seconds_since_spoke": (
                    round(time.time() - self._last_spoke_at, 1)
                    if self._last_spoke_at
                    else None
                ),
                "seconds_since_observation": (
                    round(time.time() - self._last_observed_at, 1)
                    if self._last_observed_at
                    else None
                ),
                "observation_provenance": dict(self._last_observation_provenance),
                "cadence": (
                    {
                        "effective_hz": self._last_compute_budget.effective_hz,
                        "interval_s": self._last_compute_budget.interval_s,
                        "reason": self._last_compute_budget.reason,
                        "foreground_active": self._last_compute_budget.foreground_active,
                    }
                    if self._last_compute_budget is not None
                    else None
                ),
            }

    def _current_screen_observation(self, *, max_age_s: float = 45.0) -> Observation | None:
        """Read the exact current ambient capture if it still owns the foreground."""
        try:
            from core.perception.observation_evidence import (
                get_observation_memory,
            )

            with self._lock:
                mode = self._mode
                foreground = self._foreground_context
                foreground_at = self._foreground_context_at
                observed_context = self._last_context
                observation = self._last_observation() if self._last_observation is not None else None
            if mode is PresenceMode.HIDDEN:
                return None
            if foreground is None or foreground.is_private:
                return None
            if observed_context is None or observed_context.key != foreground.key:
                return None
            if observation is None or observation.is_empty:
                return None
            context_age = time.time() - min(foreground_at, observation.at)
            if context_age > max(0.0, float(max_age_s)):
                return None

            # Other lanes and privacy denials also publish screen events.
            # A matching foreground identity only authorizes this cycle's
            # captured observation, never a newer read by another lane.
            if get_observation_memory().latest_screen() is not observation:
                return None
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "ambient_presence", exc, severity="debug",
                action="ambient fast path unavailable; the caller captures fresh",
            )
            return None
        return observation

    def fresh_observation_for(self, question: str, *, max_age_s: float = 45.0) -> Observation | None:
        """Reframe a current ambient observation for a new question."""
        observation = self._current_screen_observation(max_age_s=max_age_s)
        return replace(observation, request=str(question or "")) if observation is not None else None

    def recall_for(self, question: str) -> str:
        """What she already saw that bears on this question.

        The latency payoff: the answer comes from ObservationMemory rather
        than from a capture that starts now. Empty when she has nothing —
        which the caller must treat as "look now", not as "nothing is there".
        """
        try:
            from core.perception.observation_evidence import get_observation_memory

            return get_observation_memory().recall_for(question)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "ambient_presence", exc, severity="debug",
                action="ambient recall unavailable; the caller must capture fresh",
            )
            return ""


def _proactivity_suppressed() -> bool:
    """Is she currently barred from acting unprompted?

    Fails CLOSED: if the check cannot run, she does not observe. An
    unavailable permission system is not permission.

    The failure is RECORDED rather than swallowed. This function used to
    import the gate from a module that does not define it, so it returned
    True on every call and the ambient loop skipped every tick for its whole
    life — silently, because a bare ``return True`` here is indistinguishable
    from a quiet window that is legitimately in force. Fail-closed is the
    right default and a silent fail-closed is still a dead subsystem, so the
    two cases are now told apart in the record.
    """
    try:
        from core.brain.initiative_engine import proactivity_suppressed_now

        return bool(proactivity_suppressed_now())
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(
            "ambient_presence",
            exc,
            severity="warning",
            action=(
                "ambient observation suppressed because the proactivity gate "
                "could not be reached — this is a wiring fault, not a quiet "
                "window; she will look only when asked"
            ),
        )
        return True


_PRESENCE: AmbientPresence | None = None
_PRESENCE_LOCK = checked_lock("ambient_presence.singleton")


def get_ambient_presence() -> AmbientPresence:
    global _PRESENCE
    if _PRESENCE is None:
        with _PRESENCE_LOCK:
            if _PRESENCE is None:
                _PRESENCE = AmbientPresence()
    return _PRESENCE


def is_private_context(app: str, title: str) -> bool:
    """Public so any other surface can apply the same rule."""
    return ScreenContext(app=app, title=title).is_private


__all__ = [
    "AMBIENT_SCHEMA",
    "AmbientPresence",
    "PresenceMode",
    "ScreenContext",
    "SkipReason",
    "TickResult",
    "get_ambient_presence",
    "is_private_context",
]
