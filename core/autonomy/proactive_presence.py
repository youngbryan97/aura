"""core/autonomy/proactive_presence.py
─────────────────────────────
Delivers what other parts of her queue to be said unasked, when nobody is
speaking and the background policy allows it.

It writes nothing of its own. Until 9 December 2026 it did: every ten seconds
of quiet it tossed a weighted coin between two instructions to her model
("Share an unprompted internal update in your own voice... 1-2 sentences"),
and posted the reply to her neural feed as a reflection. Of the 160 it posted
from 6 to 9 December, 94 narrated "the self-integrity scan" that was its goal
("Just finished the self-integrity scan and everything checks out"), though no
scan ran, and 42 more read the energy figure it was handed back as tiredness.
Its check-in fell back to one of five fixed lines. What she has to tell somebody on her own comes from
her own time (``things_to_tell`` in core/agency/what_she_could_do.py): what
she found, told when it is fresh and somebody is near. A check-in after a
silence has no system of hers yet, and is left out rather than scripted.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import deque
from contextlib import nullcontext
from typing import Any

from core.conversation.sitting import (
    bind_desk_conversation,
    current_desk_conversation,
    desk_context,
)
from core.runtime.errors import FallbackClassification, Severity, record_degradation
from core.runtime.lockdep import LockRank, checked_lock
from core.utils.concurrency import cancel_and_join
from core.utils.queues import USER_FACING_ORIGINS
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.ProactivePresence")


# What her initiative has ACTUALLY done, so she can answer for it.
#
# Asked outright whether she can start a conversation, she said "I respond to
# user inputs — that's my primary function... not independent thought
# generation", and emitted a JSON block reading {"initiative": false}. None of
# that was read from anywhere; it was asserted.
#
# At the same time the log carried
#   [AUTONOMOUS] proactive_presence:goal_update: "I'm hitting a bit of a wall
#   with the user privacy research..."
# and, unprompted an hour earlier, "I noticed you went quiet. Everything
# alright?" — which Bryan received. The faculty is real and firing; only her
# self-model disagreed. This is the counter it disagreed with.
_INITIATIVE_LOG: dict = {"count": 0, "last_at": 0.0, "last_text": ""}


def note_unprompted_message(content) -> None:
    """Record that she spoke without being asked."""
    body = str(content or "").strip()
    if not body:
        return
    _INITIATIVE_LOG["count"] = int(_INITIATIVE_LOG.get("count", 0)) + 1
    _INITIATIVE_LOG["last_at"] = time.time()
    _INITIATIVE_LOG["last_text"] = body[:200]


def initiative_record() -> dict:
    """Live facts about her own initiative, for grounding a self-report."""
    record = dict(_INITIATIVE_LOG)
    last_at = float(record.get("last_at") or 0.0)
    record["seconds_since_last"] = (time.time() - last_at) if last_at > 0 else None
    record["has_spoken_unprompted"] = int(record.get("count", 0)) > 0
    return record

# ── Tuning Constants ──────────────────────────────────────────────────────
SOCIAL_COOLDOWN_SECONDS = 120    # [RELAXED] Minimum user idle before unsolicited visible contact
IDLE_THRESHOLD_SECONDS  = 60     # [RELAXED] Minimum quiet before autonomous updates are considered
MIN_GAP_BETWEEN_OUTPUTS = 60     # [RELAXED] Minimum gap between spontaneous outputs
MAX_SPONTANEOUS_PER_HOUR = 20    # [RELAXED] Hard cap on unsolicited outputs per hour
PRESENCE_LOOP_INTERVAL_SECONDS = 10.0
CHECKIN_IDLE_SECONDS = 300.0     # Quiet before a queued update is delivered
AWAY_EXPIRY_SECONDS = 8 * 3600
MAX_PENDING_MESSAGES = 12

_PROACTIVE_PRESENCE_ERRORS = (
    AttributeError,
    ConnectionError,
    ImportError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _record_presence_degradation(
    error: BaseException,
    *,
    action: str,
    severity: Severity = "warning",
    extra: dict[str, Any] | None = None,
) -> None:
    record_degradation(
        "proactive_presence",
        error,
        severity=severity,
        action=action,
        classification=FallbackClassification.SAFE_FALLBACK,
        receipt_required=True,
        extra=extra,
    )


class ProactivePresence:
    """
    The spontaneous presence engine.
    """

    # Patterns that signal the user is stepping away from the keyboard.
    # Covers common phrasings + typo-resilient alternatives.
    _AWAY_PATTERNS = re.compile(
        r'\b(?:'
        # "heading/going/leaving to [destination]"
        r'(?:heading|going|leaving|off)\s+(?:to\s+)?(?:the\s+)?'
        r'(?:gym|work|office|school|class|store|meeting|airport|bed|sleep|outside|training|church|hospital)'
        r'|'
        # "head to [destination]" — catches "about to head to work" and similar
        r'head\s+to\s+(?:the\s+)?'
        r'(?:gym|work|office|school|class|store|meeting|airport|bed|sleep|outside|training|church|hospital)'
        r'|'
        # "I'll/I will be back [later/soon/in X]"
        r'(?:i\'?ll|i\s+will|be)\s+back\s+(?:later|soon|in\s+\w+)'
        r'|'
        # Internet shorthand
        r'(?:brb|bbl|afk|gtg|gotta\s+go|got\s+to\s+go|gotta\s+head\s+out)'
        r'|'
        # "heading/stepping/signing/logging out/away/off"
        r'(?:heading|stepping|signing|logging|bouncing)\s+(?:out|away|off)'
        r'|'
        # "I'm leaving / heading out / heading off / heading to [place]"
        r'(?:i\'?m|i\s+am)\s+(?:leaving|going\s+out|heading\s+out|heading\s+off|heading\s+to\s+\w+)'
        r'|'
        # "time to go", "gotta run", "catch you later"
        r'(?:time\s+to\s+(?:go|head\s+out)|gotta\s+run|catch\s+you\s+later)'
        r'|'
        # "about to head/leave/go out"
        r'(?:about\s+to\s+(?:head|leave|go|run|step)\s*(?:out|away)?)'
        r')\b',
        re.IGNORECASE
    )

    def __init__(self, orchestrator=None):
        self.orchestrator = orchestrator
        self._task: asyncio.Task | None = None
        self._running = False
        self._last_output_time: float = 0.0
        self._last_visible_output_time: float = 0.0
        self._outputs_this_hour: int = 0
        self._hour_start: float = time.time()
        self._user_speaking = False   # Set by VAD / message handler
        # Track consecutive spontaneous emissions without a user reply (monologue guard)
        self._consecutive_unprompted: int = 0
        # Away-mode: suppress all autonomous messaging when user has stepped out
        self._user_away: bool = False
        self._user_away_since: float = 0.0
        self._queued_messages: deque[dict[str, Any]] = deque()
        self._queue_lock = checked_lock("proactive_presence_queue", rank=LockRank.LEAF)
        self._inflight_message: dict[str, Any] | None = None
        self._last_user_message_at: float = 0.0
        self._loop_failures: int = 0
        self._next_loop_attempt_at: float = 0.0

    async def start(self):
        self._running = True
        self._task = get_task_tracker().create_task(
            self._presence_loop(),
            name="proactive_presence",
        )
        logger.info(
            "[ProactivePresence] Online. Thresholds: idle=%.0fs, cooldown=%.0fs, queued=%.0fs",
            IDLE_THRESHOLD_SECONDS,
            SOCIAL_COOLDOWN_SECONDS,
            CHECKIN_IDLE_SECONDS,
        )

    async def stop(self):
        self._running = False
        if self._task:
            await cancel_and_join(self._task, owner="core.autonomy.proactive_presence")

    def mark_user_spoke(self):
        """Call this every time the user sends a message."""
        now = time.time()
        self._consecutive_unprompted = 0
        self._user_away = False  # User is present again
        self._last_user_message_at = now
        if self.orchestrator:
            self.orchestrator._last_user_interaction_time = now
        # Notify SubstrateVoiceEngine — cancel pending follow-ups
        try:
            from core.voice.substrate_voice_engine import get_substrate_voice_engine
            get_substrate_voice_engine().on_user_spoke()
        except ImportError as exc:
            logger.debug("Substrate voice engine unavailable for user-spoke notification: %s", exc)
        except (AttributeError, RuntimeError) as exc:
            record_degradation("proactive_presence", exc)
            logger.debug("Substrate voice user-spoke notification failed: %s", exc)
        # Record user response for adaptive backoff
        try:
            from core.autonomy.user_response_tracker import get_user_response_tracker
            get_user_response_tracker().record_user_response()
        except ImportError as exc:
            logger.debug("User response tracker unavailable for user response record: %s", exc)
        except (AttributeError, RuntimeError) as exc:
            record_degradation("proactive_presence", exc)
            logger.debug("User response tracker failed to record response: %s", exc)

    def mark_user_spoke_with_message(self, message: str):
        """Call with message content to detect away signals and update state.

        Resets away state first (user is speaking NOW), then checks if this
        message signals an upcoming departure so we can silence ourselves.
        """
        self.mark_user_spoke()  # User is present RIGHT NOW → clear away flag
        if message and self._AWAY_PATTERNS.search(message):
            self._user_away = True
            self._user_away_since = time.time()
            logger.info(
                "[ProactivePresence] Away signal detected in user message. "
                "Suppressing autonomous chat until user returns."
            )

    def mark_user_speaking(self, is_speaking: bool):
        """Call this from VAD to prevent interruption during active speech."""
        self._user_speaking = is_speaking

    def queue_autonomous_message(
        self,
        content: str,
        *,
        source: str = "queued_autonomy",
        initiative_activity: bool = True,
        allow_during_away: bool = False,
        not_before: float = 0.0,
        retries: int = 0,
    ) -> bool:
        """Queue a concrete autonomous update for visible delivery."""
        text = str(content or "").strip()
        if len(text) < 5:
            return False
        with self._queue_lock:
            if len(self._queued_messages) + (self._inflight_message is not None) >= MAX_PENDING_MESSAGES:
                return False
            self._queued_messages.append(
                {
                    "content": text,
                    "source": source,
                    "initiative_activity": bool(initiative_activity),
                    "allow_during_away": bool(allow_during_away),
                    "not_before": float(not_before or 0.0),
                    "retries": max(0, int(retries or 0)),
                    "desk_scope": desk_context(),
                }
            )
        return True

    # ── Main Loop ─────────────────────────────────────────────────────────

    async def _presence_loop(self):
        while self._running:
            try:
                await asyncio.sleep(PRESENCE_LOOP_INTERVAL_SECONDS)
                now = time.time()
                if self._next_loop_attempt_at > now:
                    continue

                # Reset hourly counter
                if now - self._hour_start > 3600:
                    self._outputs_this_hour = 0
                    self._hour_start = now

                queued = self._next_ready_queued_message()
                if queued is not None:
                    outcome = None
                    try:
                        outcome = await self._emit(
                            queued["content"],
                            source=str(queued.get("source") or "queued_autonomy"),
                            initiative_activity=bool(queued.get("initiative_activity", False)),
                            allow_during_away=bool(queued.get("allow_during_away", False)),
                            retries=int(queued.get("retries", 0) or 0),
                            queued_message=queued,
                            visible_presence=bool(
                                queued.get("initiative_activity", False)
                                or str(queued.get("source") or "").strip().lower() != "queued_autonomy"
                            ),
                        )
                    finally:
                        self._finish_queued_message(queued, held=outcome is False)
                    continue

                self._loop_failures = 0
                self._next_loop_attempt_at = 0.0
            except _PROACTIVE_PRESENCE_ERRORS as e:
                self._loop_failures += 1
                backoff_s = min(120.0, 10.0 * (2 ** min(self._loop_failures - 1, 4)))
                self._next_loop_attempt_at = time.time() + backoff_s
                _record_presence_degradation(
                    e,
                    action="backed off proactive presence loop and retained messages still awaiting admission",
                    severity="warning",
                    extra={
                        "stage": "presence_loop",
                        "consecutive_errors": self._loop_failures,
                        "backoff_s": backoff_s,
                        "queued_messages": len(self._queued_messages),
                    },
                )
                logger.debug("[ProactivePresence] Loop error: %s", e)

    def _should_speak_now(self, *, queued: bool = False, allow_during_away: bool = False) -> bool:
        """Gate: should Aura consider speaking right now?"""
        now = time.time()

        try:
            from core.runtime.background_policy import background_activity_reason

            reason = background_activity_reason(
                self.orchestrator,
                min_idle_seconds=CHECKIN_IDLE_SECONDS if queued else IDLE_THRESHOLD_SECONDS,
                max_memory_percent=80.0,
                max_failure_pressure=0.18,
                require_conversation_ready=False,
                allow_no_user_anchor=queued or allow_during_away,
            )
            if reason:
                logger.debug("[ProactivePresence] Held by background policy: %s", reason)
                return False
        except (AttributeError, RuntimeError) as exc:
            # Fail CLOSED. This recorded the failure and fell through to the
            # rest of the checks, so a policy engine that could not be
            # consulted permitted unsolicited speech — the idle window,
            # memory ceiling, failure-pressure ceiling and user-anchor rule
            # all silently not applying. Staying quiet for one cycle is the
            # cost; speaking because the rule was unreachable is the defect.
            record_degradation(
                "proactive_presence",
                exc,
                severity="warning",
                action="stayed silent because the background policy could not be evaluated",
            )
            logger.debug("[ProactivePresence] Background policy check failed: %s", exc)
            return False

        quiet_until = float(getattr(self.orchestrator, "_suppress_unsolicited_proactivity_until", 0.0) or 0.0)
        if quiet_until > now:
            return False

        # User stepped away — stay silent until they return.
        # Auto-clear after 8 hours in case they forgot to say they're back.
        if self._user_away and now - self._user_away_since > AWAY_EXPIRY_SECONDS:
            self._user_away = False
            logger.info("[ProactivePresence] Away mode auto-cleared after 8 hours.")
        if self._user_away and not (queued and allow_during_away):
            return False

        # Never interrupt active user speech
        if self._user_speaking:
            return False

        # Visible monologue guard: relaxed for goal-driven activity
        if not queued and self._consecutive_unprompted >= 5: # [RELAXED] 2 -> 5
            return False

        if self._foreground_lane_reserved(now):
            return False

        # Hard cap per hour
        if self._outputs_this_hour >= MAX_SPONTANEOUS_PER_HOUR:
            return False

        # Minimum gap between spontaneous outputs (with adaptive backoff)
        effective_gap = MIN_GAP_BETWEEN_OUTPUTS
        try:
            from core.autonomy.user_response_tracker import get_user_response_tracker
            effective_gap *= get_user_response_tracker().get_backoff_multiplier()
        except ImportError as exc:
            logger.debug("User response tracker unavailable for proactive backoff: %s", exc)
        except (AttributeError, RuntimeError) as exc:
            record_degradation("proactive_presence", exc)
            logger.debug("User response tracker backoff lookup failed: %s", exc)
        if now - self._last_output_time < effective_gap:
            return False

        # --- Phase 30.1: Scalable Thresholds ---
        # Get initiative energy from AgencyCore if available
        energy = 0.5
        if self.orchestrator:
            agency = getattr(self.orchestrator, "_agency_core", None)
            if agency:
                energy = agency.state.initiative_energy

        # Scale thresholds: High energy = lower (faster) thresholds
        # energy 1.0 -> multiplier 0.5 (fast)
        # energy 0.0 -> multiplier 2.0 (slow/low initiative)
        energy = max(0.0, min(1.0, energy))  # Fix Issue 91: Clamp energy to [0, 1]
        threshold_multiplier = max(0.1, 1.5 - energy)  # Ensure multiplier is always positive
        
        scaled_cooldown = max(2.0, SOCIAL_COOLDOWN_SECONDS * threshold_multiplier)
        scaled_idle = max(2.0, IDLE_THRESHOLD_SECONDS * threshold_multiplier)

        # Social cooldown after user message
        last_user = getattr(self.orchestrator, "_last_user_interaction_time", 0)
        if now - last_user < scaled_cooldown:
            return False

        # Idle threshold
        if queued:
            return True

        last_thought = getattr(self.orchestrator, "_last_thought_time", 0)
        if now - last_thought < scaled_idle:
            return False

        return True

    def _next_ready_queued_message(self) -> dict[str, Any] | None:
        if not self._queued_messages:
            return None
        now = time.time()
        if not self._should_speak_now(queued=True, allow_during_away=True):
            return None
        with self._queue_lock:
            if self._inflight_message is not None:
                return None
            for _ in range(len(self._queued_messages)):
                queued = self._queued_messages[0]
                if (float(queued.get("not_before", 0.0) or 0.0) > now
                        or (self._user_away and not queued.get("allow_during_away"))):
                    self._queued_messages.rotate(-1)
                    continue
                self._inflight_message = self._queued_messages.popleft()
                return self._inflight_message
        return None

    def _finish_queued_message(self, queued: dict[str, Any], *, held: bool) -> None:
        with self._queue_lock:
            if self._inflight_message is not queued:
                return
            if held:
                self._queued_messages.appendleft(queued)
            self._inflight_message = None

    def _foreground_lane_reserved(self, now: float | None = None) -> bool:
        """True when foreground conversation should not be interrupted."""
        # The API acquires this process-wide lease before it waits for the
        # inference lane. Orchestrator-local flags begin later and can lag the
        # request, which let a queued spontaneous message publish beside a
        # person's active turn. The canonical lease is the publication fact.
        try:
            from core.runtime.foreground_guard import foreground_activity_reason

            if foreground_activity_reason():
                return True
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation(
                "proactive_presence.foreground_guard",
                exc,
                severity="warning",
                action="withheld spontaneous speech because foreground ownership was unreadable",
            )
            return True

        if not self.orchestrator:
            return False

        now = time.time() if now is None else now

        quiet_until = float(getattr(self.orchestrator, "_foreground_user_quiet_until", 0.0) or 0.0)
        if quiet_until > now:
            return True

        status = getattr(self.orchestrator, "status", None)
        current_origin = str(getattr(self.orchestrator, "_current_origin", "") or "").strip().lower()
        current_is_autonomous = bool(getattr(self.orchestrator, "_current_task_is_autonomous", False))
        if getattr(status, "is_processing", False) and current_origin in USER_FACING_ORIGINS and not current_is_autonomous:
            return True

        return False

    # ── Output Generation ─────────────────────────────────────────────────

    # ── Output Quality Gate ────────────────────────────────────────────

    _LEAKAGE_PATTERNS = re.compile(
        r'(?:'
        r'<thought>.*?</thought>'
        r'|<thinking>.*?</thinking>'
        r'|^(?:Step|Phase)\s*\d+[:\.]'                  # "Step 1:" / "Phase 2."
        r'|^\s*\d+\.\s+\w'                              # Numbered list items
        r'|Novel Stimulation'
        r'|Internal Simulation'
        r'|In the quiet expanse'
        r'|Imagine (?:we are|you are standing|a world)'
        r"|Here's what we can do"
        r'|Let us explore the depths'
        r'|Let\'s (?:begin|dive|embark)'
        r'|Let me (?:begin|dive|embark)'
        r'|In this (?:simulation|scenario|virtual)'
        r'|What draws your curiosity'
        r'|^Scenario:'
        r'|^Context:'
        r'|Internal Monologue:'
        r'|^Execute Goal:'
        r'|Sometimes quiet means'
        r'|Would you like to dive'
        r'|I could not produce a reliable answer'
        r'|reasoning backend failed'
        r'|backend failed before returning usable text'
        r'|failed before returning usable text'
        r'|Cortex route blocked'
        r'|Cortex unavailable'
        r')',
        re.IGNORECASE | re.DOTALL
    )

    #: A reading of her own instruments: a bare fraction with no unit, a norm, a phi. LIVE 2026-10-06, unprompted
    #: after a demo: "My focus is stuck on chasing a qualia intensity that's hovering around 0.52".
    _A_READING = re.compile(
        r"(?<![\d$£€.])\b0\.\d{2,}\b(?!\s*(?:%|percent|seconds?|secs?|s\b|ms\b|minutes?|hours?|days?|mm|cm|m\b|km|kg|g\b|lbs?|miles?|inch\w*|"
        r"litres?|liters?|dollars?|euros?|pounds?))|\|\|\s*\w+\s*\|\||[φΦ]\s*[=:≈]",
        re.IGNORECASE,
    )

    def _is_valid_spontaneous_output(self, content: str) -> bool:
        """Reject outputs that don't sound like Aura speaking naturally."""
        # A person says how they feel, not what their instruments read.
        if self._A_READING.search(content):
            logger.debug("[ProactivePresence] Rejected: an instrument reading in what she would say")
            return False
        # Too long — spontaneous speech should be punchy, not an essay
        if len(content) > 350:
            logger.debug("[ProactivePresence] Rejected: output too long (%d chars)", len(content))
            return False

        # Contains numbered lists or structured thinking artifacts
        if self._LEAKAGE_PATTERNS.search(content):
            logger.debug("[ProactivePresence] Rejected: leakage pattern detected")
            return False

        # Multiple paragraphs = internal reasoning, not speech
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
        if len(paragraphs) > 2:
            logger.debug("[ProactivePresence] Rejected: too many paragraphs (%d)", len(paragraphs))
            return False

        # Contains more than 3 newlines = structured output, not casual speech
        if content.count('\n') > 3:
            logger.debug("[ProactivePresence] Rejected: too many line breaks")
            return False

        return True

    # ── Emission ──────────────────────────────────────────────────────────

    def _record_output_attempt(self) -> None:
        now = time.time()
        self._last_output_time = now
        if self.orchestrator:
            self.orchestrator._last_thought_time = now

    def _record_output_delivery(
        self,
        *,
        visible_presence: bool,
        content: str = "",
    ) -> None:
        # `content` is a PARAMETER. It used to be read as a free name here,
        # which is a NameError the moment she speaks unprompted — the exact
        # path this method exists to record. Both call sites already had the
        # text in scope and simply never passed it.
        self._record_output_attempt()
        self._outputs_this_hour += 1
        if visible_presence:
            self._consecutive_unprompted += 1
            note_unprompted_message(content)
            self._last_visible_output_time = time.time()
            # Record proactive send for adaptive backoff
            try:
                from core.autonomy.user_response_tracker import get_user_response_tracker
                get_user_response_tracker().record_proactive_sent(source="proactive_presence")
            except ImportError as exc:
                logger.debug("User response tracker unavailable for proactive send record: %s", exc)
            except (AttributeError, RuntimeError) as exc:
                record_degradation("proactive_presence", exc)
                logger.debug("User response tracker failed to record proactive send: %s", exc)

    def _requeue_visible_retry(
        self,
        content: str,
        *,
        source: str,
        initiative_activity: bool,
        allow_during_away: bool,
        retries: int,
        delay_s: float,
        queued_message: dict[str, Any] | None,
    ) -> bool:
        retry_at = time.time() + max(1.0, delay_s)
        with self._queue_lock:
            if queued_message is not None and self._inflight_message is queued_message:
                self._queued_messages.append({
                    **queued_message, "content": content, "not_before": retry_at, "retries": retries + 1,
                })
                self._inflight_message = None
                return True
        return self.queue_autonomous_message(
            content,
            source=source,
            initiative_activity=initiative_activity,
            allow_during_away=allow_during_away,
            not_before=retry_at,
            retries=retries + 1,
        )

    async def _emit(
        self,
        content: str,
        *,
        source: str = "proactive_presence",
        initiative_activity: bool = False,
        allow_during_away: bool = False,
        retries: int = 0,
        visible_presence: bool = True,
        queued_message: dict[str, Any] | None = None,
    ) -> bool | None:
        """Deliver spontaneous presence. Return false for a temporary admission hold."""
        if not content:
            return

        scope = queued_message.get("desk_scope") if queued_message is not None else desk_context()
        if scope is not None:
            if scope.conversation is None or current_desk_conversation() != scope.conversation:
                logger.debug("[ProactivePresence] The source exchange is no longer current")
                return

        # Leakage scrubber
        content = re.sub(r'<thought>.*?</thought>', '', content, flags=re.DOTALL)
        content = re.sub(r'<thinking>.*?</thinking>', '', content, flags=re.DOTALL)
        content = re.sub(r'^(?:Step|Phase)\s*\d+[:\.]\s*', '', content, flags=re.IGNORECASE | re.MULTILINE)
        content = content.strip()

        if len(content) < 5:
            return

        if visible_presence:
            # Recheck at publication, after generation and quality screening.
            # Admission can be idle while the message is composed and a user
            # turn can acquire the foreground lease before this await.
            if (self._user_speaking or (self._user_away and not allow_during_away)
                    or self._foreground_lane_reserved()):
                logger.debug("[ProactivePresence] Visible emission held by foreground ownership")
                return False
            try:
                from core.runtime.background_policy import background_activity_reason

                reason = background_activity_reason(
                    self.orchestrator,
                    min_idle_seconds=IDLE_THRESHOLD_SECONDS,
                    max_memory_percent=80.0,
                    max_failure_pressure=0.18,
                    require_conversation_ready=False,
                    allow_no_user_anchor=True,
                )
                if reason:
                    logger.debug("[ProactivePresence] Visible emission held by background policy: %s", reason)
                    return False
            except (ImportError, AttributeError, RuntimeError) as exc:
                # Fail CLOSED, same reason as the admission probe above. This
                # is the last gate before an unsolicited message appears on
                # the owner's screen.
                record_degradation(
                    "proactive_presence",
                    exc,
                    severity="warning",
                    action="withheld a visible emission because its policy check failed",
                )
                logger.debug("[ProactivePresence] Visible emission policy check failed: %s", exc)
                return False

        # Quality gate — reject anything that doesn't sound like natural speech
        if not self._is_valid_spontaneous_output(content):
            return

        if visible_presence and self.orchestrator and hasattr(self.orchestrator, "emit_spontaneous_message"):
            try:
                with bind_desk_conversation(scope.conversation) if scope is not None else nullcontext():
                    decision = await self.orchestrator.emit_spontaneous_message(
                        content,
                        origin=source,
                        urgency=0.78 if initiative_activity else 0.72,
                        metadata={
                            "visible_presence": True,
                            "overt_presence": True,
                            "initiative_activity": initiative_activity,
                            "keep_in_transcript": True,
                            "trigger": "proactive_presence",
                        },
                    )
                from core.conversation.said_unasked import primary_remark_delivered

                if primary_remark_delivered(decision):
                    self._record_output_delivery(
                        visible_presence=True,
                        content=content,
                    )
                    logger.info(
                        "[ProactivePresence] Visible spontaneous expression (#%d): %s",
                        self._consecutive_unprompted,
                        content[:80],
                    )
                    return
                if (
                    isinstance(decision, dict)
                    and decision.get("action") == "released"
                    and decision.get("target") == "secondary"
                    and visible_presence
                    and (initiative_activity or retries > 0 or allow_during_away)
                    and retries < 6
                ):
                    queued = self._requeue_visible_retry(
                        content,
                        source=source,
                        initiative_activity=initiative_activity,
                        allow_during_away=allow_during_away,
                        retries=retries,
                        delay_s=6.0 + min(retries, 3) * 2.0,
                        queued_message=queued_message,
                    )
                    if not queued:
                        return False
                    logger.debug(
                        "[ProactivePresence] Re-queued visible update after temporary hold: %s",
                        decision.get("reason", decision.get("target", "secondary")),
                    )
                    return
                if isinstance(decision, dict) and (decision.get("action") != "released" or decision.get("target") == "primary"):
                    self._record_output_attempt()
                    logger.debug(
                        "[ProactivePresence] Visible route held: %s",
                        decision.get("reason", "suppressed"),
                    )
                    return
            except (OSError, ConnectionError, TimeoutError) as e:
                record_degradation('proactive_presence', e)
                logger.debug("[ProactivePresence] Visible emission failed: %s", e)

        if scope is not None:
            return

        try:
            from core.thought_stream import get_emitter
            get_emitter().emit(
                "Reflection",
                content,
                level="info",
                category="ProactivePresence",
            )
            self._record_output_delivery(visible_presence=False, content=content)
            logger.info(
                "[ProactivePresence] Fallback thought → neural feed (#%d): %s",
                self._consecutive_unprompted, content[:80],
            )
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('proactive_presence', e)
            logger.debug("[ProactivePresence] Neural feed emit failed: %s", e)

        # Also queue for terminal fallback in case UI is gone.
        # The TerminalWatchdog will only deliver this if the UI stays gone
        # for UI_GONE_CONFIRMATION_SECS — so no spurious terminal pop-ups.
        try:
            from core.conversation.terminal_chat import get_terminal_fallback
            get_terminal_fallback().queue_autonomous_message(content)
        except (ImportError, AttributeError, RuntimeError) as _exc:
            record_degradation('proactive_presence', _exc)
            logger.debug("Suppressed Exception: %s", _exc)

