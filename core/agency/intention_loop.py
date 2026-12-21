"""core/agency/intention_loop.py
Intention Loop — Say / Do / Observe / Revise
==============================================
Closed-loop intentional action cycle.  Every autonomous action Aura
takes passes through this loop:

  1. **Say**   (intend)   — declare what will be done and why.
  2. **Do**    (record_action) — execute and record each tool invocation.
  3. **Observe** (observe) — compare actual outcome against expectation.
  4. **Revise**  (revise)  — update beliefs and self-model from surprise.

The loop provides:
  - Full provenance of every autonomous action.
  - Surprise-based belief revision triggers.
  - Tension creation / resolution tracking.
  - Persistent SQLite storage (WAL mode, matching CognitiveLedger pattern).
  - Registration as ``intention_loop`` in ServiceContainer.
"""
from __future__ import annotations
from core.runtime.errors import record_degradation
from core.runtime.tool_result_contracts import (
    observed_input_dispatch,
    tool_receipt_is_unconfirmed,
    tool_result_is_deferred,
)
from core.utils.task_tracker import get_task_tracker


import ast
import hashlib
import json
import logging
import sqlite3
import threading
import time
import uuid
from collections import deque
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("Aura.IntentionLoop")


# ── Enums ───────────────────────────────────────────────────────────────────

class IntentionStatus(str, Enum):
    INTENDED = "intended"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    DEFERRED = "deferred"
    FAILED = "failed"
    ABANDONED = "abandoned"


# ── Data classes ────────────────────────────────────────────────────────────

@dataclass
class ActionRecord:
    """One tool invocation within an intention."""
    tool_name: str
    args: dict
    result: Any
    success: bool
    executed_at: float
    duration_ms: float

    @property
    def outcome_measured(self) -> bool:
        return not (
            isinstance(self.result, dict)
            and (tool_receipt_is_unconfirmed(self.result) or tool_result_is_deferred(self.result))
        )


@dataclass(frozen=True)
class Occasion:
    """One time she carried a thing out, as her record holds it."""
    #: When it was begun and when its last step acting on it was recorded, in seconds since the epoch; 0.0 where unknown.
    began_at: float
    ended_at: float
    #: What she said it came to that time, where a step said.
    said: str = ""


@dataclass(frozen=True)
class CarriedOut:
    """A thing she was asked to do and acted on."""
    #: The words it was asked in.
    asked: str
    #: The tools whose steps acted on it.
    tools: tuple[str, ...]
    #: What she said it came to, where a step said.
    said: str = ""
    #: How many times it was carried out, asked in these words.
    times: int = 1
    #: When it was last begun, in seconds since the epoch.
    last_at: float = 0.0
    #: Each time it was carried out, newest first.
    occasions: tuple[Occasion, ...] = ()


def _recorded_result(result: Any) -> dict[str, Any] | None:
    """A step's result as it was recorded: kept as itself, or as the text Python writes for it."""
    if isinstance(result, dict):
        return result
    if not isinstance(result, str) or not result.startswith("{"):
        return None
    try:
        read = ast.literal_eval(result)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    return read if isinstance(read, dict) else None


@dataclass
class BeliefUpdate:
    """A single belief change triggered by observation."""
    belief: str
    old_confidence: float
    new_confidence: float
    reason: str


@dataclass
class IntentionRecord:
    """Full lifecycle record for one Say-Do-Observe-Revise cycle."""
    id: str
    intention: str                              # "I intend to ..."
    drive: str                                  # Which drive / motivation
    intended_at: float                          # Timestamp
    plan: Optional[List[str]] = None            # Planned steps (natural language)
    actions_taken: List[ActionRecord] = field(default_factory=list)
    observation: Optional[str] = None           # Result summary
    expected_outcome: Optional[str] = None
    actual_outcome: Optional[str] = None
    surprise: float = 0.0                       # Divergence 0-1
    belief_updates: List[BeliefUpdate] = field(default_factory=list)
    self_model_updates: List[str] = field(default_factory=list)
    tension_created: Optional[str] = None
    tension_resolved: Optional[str] = None
    status: IntentionStatus = IntentionStatus.INTENDED
    completed_at: Optional[float] = None
    #: The runtime that set it in motion.
    runtime: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


#: The runtime this process is: an intention is on its way only in the runtime that set it in motion.
_THIS_RUNTIME = uuid.uuid4().hex[:12]
#: The intention open in this line of work, if any: a call made while it runs is part of it.
_IN_MOTION: ContextVar[str | None] = ContextVar("intention_in_motion", default=None)
def _this_task() -> int | None:
    """The asyncio task this call runs in, by identity; None outside one."""
    import asyncio

    try:
        task = asyncio.current_task()
    except RuntimeError:
        return None
    return id(task) if task is not None else None


#: What an intention left open by a runtime that has stopped comes to.
NEVER_LANDED = "ABANDONED: set in motion by a runtime that stopped before it landed"

# ── SQLite schema ───────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS intentions (
    id TEXT PRIMARY KEY,
    intention TEXT NOT NULL,
    drive TEXT NOT NULL,
    intended_at REAL NOT NULL,
    plan_json TEXT DEFAULT '[]',
    actions_json TEXT DEFAULT '[]',
    observation TEXT DEFAULT '',
    expected_outcome TEXT DEFAULT '',
    actual_outcome TEXT DEFAULT '',
    surprise REAL DEFAULT 0.0,
    belief_updates_json TEXT DEFAULT '[]',
    self_model_updates_json TEXT DEFAULT '[]',
    tension_created TEXT DEFAULT '',
    tension_resolved TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'intended',
    completed_at REAL
);

CREATE INDEX IF NOT EXISTS idx_intentions_status ON intentions(status);
CREATE INDEX IF NOT EXISTS idx_intentions_intended_at ON intentions(intended_at);
CREATE INDEX IF NOT EXISTS idx_intentions_surprise ON intentions(surprise);
CREATE INDEX IF NOT EXISTS idx_intentions_completed_at ON intentions(completed_at);
"""


# ── Intention Loop ──────────────────────────────────────────────────────────

#: How many intentions' last outcomes are kept. Her standing intentions are a
#: few dozen; this is room for all of them and a bound on everything else.
_OUTCOMES_REMEMBERED = 256


def _selfhood_started() -> str | None:
    """Tag this intention in her minimal selfhood as a tool use; None where there is no selfhood reading yet."""
    try:
        from core.consciousness.minimal_selfhood import get_minimal_selfhood

        return get_minimal_selfhood().action_started("tool_use")
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("selfhood not tagged: %s", exc)
        return None


def _selfhood_finished(token: str | None) -> dict[str, float] | None:
    """End the tagged action; what it taught when a tick has read her since it ended."""
    if not token:
        return None
    try:
        from core.consciousness.minimal_selfhood import get_minimal_selfhood

        return get_minimal_selfhood().action_finished(token)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("selfhood not reinforced: %s", exc)
        return None


class IntentionLoop:
    """Manages the full Say-Do-Observe-Revise cycle.

    Thread-safe.  Persists to SQLite in WAL mode (same pattern as
    CognitiveLedger).  Keeps the last 100 completed intentions in memory
    for fast introspective queries.
    """

    COMPLETED_HISTORY = 100
    # Hard cap on persisted completed intentions. prune_old() only removes
    # 30-day-old rows, so under continuous operation (a 72h+ soak) the table
    # grows unbounded within the window — DB ops slow and the runtime degrades.
    # This count bound keeps the table small over arbitrarily long runs.
    MAX_DB_INTENTIONS = 2000
    # Run the count-bound prune every Nth persist (cheap amortization).
    _PRUNE_EVERY_N_PERSISTS = 200

    def __init__(self, db_path: Optional[str] = None):
        if db_path:
            self._db_path = Path(db_path)
        else:
            from core.config import config
            self._db_path = config.paths.data_dir / "memory" / "intention_loop.db"
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._active_intentions: Dict[str, IntentionRecord] = {}
        #: What each intention came to the last time, oldest first.
        self._last_outcome_of: Dict[str, str] = {}
        # Each open intention's tag in her minimal selfhood, so its end can teach it.
        self._selfhood_tokens: dict[str, str | None] = {}
        self._completed_intentions: deque[IntentionRecord] = deque(maxlen=self.COMPLETED_HISTORY)
        self._persist_count: int = 0
        #: What she has carried out, as last read, and the count of writes it was read at.
        self._carried_out: tuple[int, tuple[CarriedOut, ...]] | None = None
        # What she has set in motion and not seen land (core/cognition/what_she_has_set_in_motion.py), and for an open
        # intention, how many calls made inside it have joined it rather than starting it again, and what was in
        # motion when it began.
        from core.cognition.what_she_has_set_in_motion import WhatIsComing

        self._coming = WhatIsComing()
        self._joined: Dict[str, int] = {}
        self._within: Dict[str, Optional[str]] = {}
        self._declared_in: Dict[str, Optional[int]] = {}

        # Lazy service references (resolved on first use)
        self._ledger = None
        self._belief_engine = None

        self._initialize()

    # ── Initialization ──────────────────────────────────────────────────

    def _initialize(self) -> None:
        try:
            self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(_SCHEMA)
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(intentions)")}
            if "runtime" not in columns:
                self._conn.execute("ALTER TABLE intentions ADD COLUMN runtime TEXT DEFAULT ''")
            self._conn.commit()
            self._hydrate_active()
            logger.info(
                "IntentionLoop online — %d active, %d completed in history. DB: %s",
                len(self._active_intentions),
                len(self._completed_intentions),
                self._db_path,
            )
        except (sqlite3.Error, OSError) as e:
            record_degradation('intention_loop', e)
            logger.error("IntentionLoop initialization failed: %s", e)
            self._conn = None

    def _hydrate_active(self) -> None:
        """Reload in-progress intentions from disk on restart.

        An intention left open by a runtime that has stopped is not on its way: what was carrying it out stopped with
        that runtime. It is closed as abandoned, saying so, rather than held open for ever. LIVE 21 November 2026 her
        loop held 1,176 intentions open, 1,053 of them "Use tool 'web_search'", with a median age of 138 days, and
        her coherence read her open intentions as hers to finish.
        """
        if self._conn is None:
            return
        try:
            closed = self._conn.execute(
                "UPDATE intentions SET status='abandoned', completed_at=?, observation=? "
                "WHERE status IN ('intended', 'in_progress') AND COALESCE(runtime, '') != ?",
                (time.time(), NEVER_LANDED, _THIS_RUNTIME),
            ).rowcount
            self._conn.commit()
            if closed:
                logger.info("IntentionLoop: %d intention(s) left open by a runtime that stopped were closed as "
                            "abandoned", closed)
            cur = self._conn.execute(
                "SELECT * FROM intentions WHERE status IN ('intended', 'in_progress') "
                "ORDER BY intended_at ASC"
            )
            cols = [d[0] for d in cur.description]
            for row in cur.fetchall():
                raw = dict(zip(cols, row))
                rec = self._row_to_record(raw)
                self._active_intentions[rec.id] = rec

            # Also load recent completed for history
            cur = self._conn.execute(
                "SELECT * FROM intentions WHERE status IN ('completed', 'deferred', 'failed', 'abandoned') "
                "ORDER BY completed_at DESC LIMIT ?",
                (self.COMPLETED_HISTORY,),
            )
            cols = [d[0] for d in cur.description]
            for row in cur.fetchall():
                raw = dict(zip(cols, row))
                rec = self._row_to_record(raw)
                self._completed_intentions.appendleft(rec)
        except (sqlite3.Error, OSError) as e:
            record_degradation('intention_loop', e)
            logger.error("IntentionLoop hydration failed: %s", e)

    # ── Service accessors (lazy) ────────────────────────────────────────

    def _get_ledger(self):
        if self._ledger is None:
            try:
                from core.runtime.service_registry import get_runtime_service

                self._ledger = get_runtime_service("cognitive_ledger", default=None)
            except (ImportError, AttributeError, RuntimeError) as _exc:
                record_degradation('intention_loop', _exc)
                logger.debug("Suppressed Exception: %s", _exc)
        return self._ledger

    def _get_belief_engine(self):
        if self._belief_engine is None:
            try:
                from core.runtime.service_registry import get_runtime_service

                self._belief_engine = get_runtime_service("belief_revision_engine", default=None)
            except (ImportError, AttributeError, RuntimeError) as _exc:
                record_degradation('intention_loop', _exc)
                logger.debug("Suppressed Exception: %s", _exc)
        return self._belief_engine

    # ── SAY: Declare intention ──────────────────────────────────────────

    def intend(
        self,
        intention: str,
        drive: str,
        expected_outcome: Optional[str] = None,
        plan: Optional[List[str]] = None,
    ) -> str:
        """Declare an intention. Returns the intention_id.

        A call made inside an open intention for the same thing is part of it, not a second intention: it joins the
        one in motion, and the intention is closed when the last part of it is. LIVE 21 November 2026 every desktop
        request was declared twice, once by the task and once by the computer-use call the task made for it.
        """
        within = _IN_MOTION.get()
        task = _this_task()
        with self._lock:
            open_one = self._active_intentions.get(within) if within else None
            # Inside it means in a task that carries it: the one that declared it, or one started while it was open,
            # which takes its context from there. A value left in a thread's context by an intention never closed
            # there is not a line of work this call is part of, and outside a task nothing joins. Held to the task
            # that declared it alone, nothing joined live: on 5 December 2026 at 14:26:40 UTC the computer-use call
            # ran in a task of its own, inside the desktop request, and the request was declared twice again.
            if (open_one is not None and task is not None
                    and open_one.intention == intention and self._coming.already_coming(intention)):
                self._joined[within] = self._joined.get(within, 0) + 1
                logger.info("Intention joined [%s]: a call made inside it for the same thing", within)
                return within
            same = [one.id for one in self._active_intentions.values() if one.intention == intention]
        if same:
            # The same thing is open and this call did not join it. LIVE 5 December 2026 at 11:57:37 UTC a desktop
            # request was declared twice again, 130 ms apart, both left open; which part of joining failed is said.
            logger.info(
                "Intention declared again beside %s: in motion here %s, task %s, declared in %s, on its way %s",
                same, within, task, [self._declared_in.get(one) for one in same], self._coming.already_coming(intention))
        intention_id = uuid.uuid4().hex[:12]
        rec = IntentionRecord(
            id=intention_id,
            intention=intention,
            drive=drive,
            intended_at=time.time(),
            plan=plan,
            expected_outcome=expected_outcome,
            status=IntentionStatus.INTENDED,
            runtime=_THIS_RUNTIME,
        )

        with self._lock:
            self._active_intentions[intention_id] = rec
            self._within[intention_id] = within
            self._declared_in[intention_id] = task
            now = time.time()
            self._coming.she_started(intention, at=now, lands_at=now, brings=expected_outcome or "")
        _IN_MOTION.set(intention_id)
        self._selfhood_tokens[intention_id] = _selfhood_started()

        # Emit the efference copy: what she expects this to do, recorded before
        # she does it. The comparator was built for exactly this moment — "call
        # this when an initiative is promoted, before execution" — and only the
        # executive authority path ever called it, so an intention formed
        # anywhere else was compared against nothing and produced no sense of
        # having caused its own outcome.
        self._emit_efference(rec)

        self._persist(rec)

        # Record to CognitiveLedger
        ledger = self._get_ledger()
        if ledger:
            from core.resilience.cognitive_ledger import Transition, TransitionType
            t = Transition.create(
                ttype=TransitionType.ACTION_PROPOSE,
                subsystem="intention_loop",
                cause=f"intend: {intention[:80]}",
                payload={
                    "intention_id": intention_id,
                    "intention": intention,
                    "drive": drive,
                    "expected_outcome": expected_outcome or "",
                    "plan": plan or [],
                },
                prior_hash=self._state_hash(rec),
            )
            ledger.append(t)

        logger.info("Intention declared [%s]: %s (drive=%s)", intention_id, intention[:60], drive)
        return intention_id

    # ── DO: Record action execution ─────────────────────────────────────

    def record_action(
        self,
        intention_id: str,
        tool_name: str,
        args: dict,
        result: Any,
        success: bool,
        duration_ms: float,
    ) -> None:
        """Record a tool invocation against an intention."""
        # And that it cost something. `UNIT_COST` in core/soma/effort.py prices
        # a tool call and divides the felt total by the number of kinds it
        # prices, and nothing in the tree reported one — so acting was free,
        # and the divisor counted a channel that could never be written. A
        # thing she does that reaches outside her is work, and the body is
        # where work is felt.
        try:
            from core.soma.effort import note_effort

            note_effort("tool_calls", 1.0)
        except (ImportError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); this tool call was not felt as effort; an unreported cost beats a broken action",
                "note_effort",
                type(exc).__name__,
                exc,
            )
        with self._lock:
            rec = self._active_intentions.get(intention_id)
            if rec is None:
                logger.warning("record_action: unknown intention_id %s", intention_id)
                return

            action = ActionRecord(
                tool_name=tool_name,
                args=args,
                result=result,
                success=success,
                executed_at=time.time(),
                duration_ms=duration_ms,
            )
            rec.actions_taken.append(action)
            rec.status = IntentionStatus.IN_PROGRESS

        self._persist(rec)

        # Record to CognitiveLedger
        ledger = self._get_ledger()
        if ledger:
            from core.resilience.cognitive_ledger import Transition, TransitionType
            t = Transition.create(
                ttype=TransitionType.ACTION_COMMIT,
                subsystem="intention_loop",
                cause=f"action: {tool_name} for intention {intention_id}",
                payload={
                    "intention_id": intention_id,
                    "tool_name": tool_name,
                    "args": _safe_serialize(args),
                    "success": success,
                    "duration_ms": duration_ms,
                },
                prior_hash=self._state_hash(rec),
            )
            ledger.append(t)

        logger.debug(
            "Action recorded [%s]: %s success=%s (%.1fms)",
            intention_id, tool_name, success, duration_ms,
        )

    # ── OBSERVE: Compare expected vs actual ─────────────────────────────

    @staticmethod
    def _actual_outcome_is_deferred(actual_outcome: str) -> bool:
        text = str(actual_outcome or "").lower()
        return (
            '"status": "deferred"' in text
            or "'status': 'deferred'" in text
            or "status=deferred" in text
            or "background_deferred:" in text
            or "deferred while" in text
        )

    @staticmethod
    def _actual_outcome_is_success(observation: str, actual_outcome: str) -> bool:
        """Whether the outcome text says the thing worked.

        Prose only. `_succeeded` prefers the flag the caller already recorded
        and falls back to this, because a caller that reports success in its
        own words was being recorded as a failure and the capability beliefs
        were learning from it.
        """
        text = str(actual_outcome or "").lower()
        return (
            str(observation or "").lower() == "tool_succeeded"
            or '"ok": true' in text
            or "'ok': true" in text
            or "status=ok" in text
            or "completed successfully" in text
        )

    def _succeeded(self, rec: IntentionRecord, actual_outcome: str) -> bool:
        """Did it work. The recorded flag first, the words only if there is none.

        `record_action` is given a boolean by the caller who ran the tool. Going
        back to the outcome string to rediscover it means an intention whose
        result is described in any other wording is a failure, which is how a
        run of successful writes taught the self model an efficacy of zero.
        """
        for action in reversed(rec.actions_taken or []):
            flag = getattr(action, "success", None)
            if isinstance(flag, bool):
                return flag
        return self._actual_outcome_is_success(rec.observation or "", actual_outcome)

    def observe(
        self,
        intention_id: str,
        observation: str,
        actual_outcome: str,
    ) -> float:
        """Record observation and calculate surprise. Returns surprise score."""
        with self._lock:
            rec = self._active_intentions.get(intention_id)
            if rec is None:
                logger.warning("observe: unknown intention_id %s", intention_id)
                return 0.0

            rec.observation = observation
            rec.actual_outcome = actual_outcome

            # Calculate surprise as semantic distance between expected and actual.
            # A governed deferral is not a contradiction of the intention; it means
            # runtime policy intentionally postponed the action to protect a higher
            # priority foreground lane.
            succeeded = self._actual_outcome_is_success(observation, actual_outcome)
            measured = not self._actual_outcome_is_deferred(actual_outcome) and (
                not rec.actions_taken or rec.actions_taken[-1].outcome_measured
            )
            if succeeded or not measured:
                rec.surprise = 0.0
            else:
                rec.surprise = self._calculate_surprise(rec.expected_outcome, actual_outcome)
                # Against the better of two expectations: what the caller said
                # would happen, and what this same intention did last time.
                #
                # The caller's is written before anything is tried and is
                # nearly always "it works". A failure that is a standing
                # condition — a login nobody has given her — then scored full
                # surprise every time it was met, and fed frustration on a
                # schedule: LIVE 2026-09-23, "Reddit inbox unavailable; login
                # required (surprise=1.00)" every forty-five minutes all day.
                # Her own record says what to expect, and meeting it again is
                # not news.
                before = self._last_outcome_of.get(rec.intention)
                if before is not None:
                    rec.surprise = min(
                        rec.surprise, self._calculate_surprise(before, actual_outcome)
                    )
            if measured:
                self._last_outcome_of[rec.intention] = actual_outcome
                while len(self._last_outcome_of) > _OUTCOMES_REMEMBERED:
                    self._last_outcome_of.pop(next(iter(self._last_outcome_of)))

        self._persist(rec)

        # Record to CognitiveLedger
        ledger = self._get_ledger()
        if ledger:
            from core.resilience.cognitive_ledger import Transition, TransitionType
            t = Transition.create(
                ttype=TransitionType.PERCEPT,
                subsystem="intention_loop",
                cause=f"observe: intention {intention_id} surprise={rec.surprise:.2f}",
                payload={
                    "intention_id": intention_id,
                    "observation": observation[:500],
                    "actual_outcome": actual_outcome[:500],
                    "expected_outcome": (rec.expected_outcome or "")[:500],
                    "surprise": rec.surprise,
                },
                prior_hash=self._state_hash(rec),
            )
            ledger.append(t)

        if rec.surprise > 0.5:
            logger.info(
                "HIGH SURPRISE [%s]: expected=%s actual=%s (surprise=%.2f)",
                intention_id,
                (rec.expected_outcome or "?")[:40],
                actual_outcome[:40],
                rec.surprise,
            )

        # An intention she formed and acted on is hers by construction, so this
        # is where the agency ledger learns what she actually did. Outcomes she
        # only watched arrive through the perception path instead, and never
        # touch her capability beliefs — see core/agency/authorship.py.
        if measured:
            self._record_authorship(rec, actual_outcome)
        return rec.surprise

    def _emit_efference(self, rec: IntentionRecord) -> None:
        """Predict the outcome before acting. Never raises into intend()."""
        try:
            from core.consciousness.agency_comparator import get_agency_comparator

            get_agency_comparator().emit_efference(
                layer="intention_loop",
                # An intention is formed because she expects it to work. That
                # is the prediction, and recording it as anything else would be
                # recording a hedge she did not have.
                predicted_state={"goal_completed": 1.0, "surprise": 0.0},
                action_goal=rec.intention, action_id=rec.id,
                action_source=rec.drive,
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("efference not emitted: %s", exc)

    def _retire_prediction(self, rec: IntentionRecord) -> None:
        try:
            from core.consciousness.agency_comparator import peek_agency_comparator

            comparator = peek_agency_comparator()
            if comparator is not None:
                comparator.retire_prediction(layer="intention_loop", action_goal=rec.intention, action_id=rec.id)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Intention prediction could not be retired: %s", exc)

    def _compare_outcome(self, rec: IntentionRecord, succeeded: bool) -> str:
        """Compare what happened to what she expected. Returns the attribution."""
        try:
            from core.consciousness.agency_comparator import get_agency_comparator

            trace = get_agency_comparator().compare_and_attribute(
                None,
                {"goal_completed": 1.0 if succeeded else 0.0, "surprise": float(rec.surprise)},
                action_goal=rec.intention, layer="intention_loop", action_id=rec.id,
            )
            return str(getattr(trace, "attribution_label", ""))
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("outcome not compared: %s", exc)
            return ""

    def _record_authorship(self, rec: IntentionRecord, actual_outcome: str) -> None:
        """Tell the agency ledger she caused this. Never raises into observe().

        What she did is hers and the tool she did it with is not. Bryan, on
        where he stops: a calculator is not him and the page he writes is,
        because he chose what went on it. A tool whose name carries the act
        she meant is her own hand, as `write_file` is for "write the notes":
        the event is hers, named for the tool, as it always was. Any other
        tool is an instrument, as `web_search` is for "research sleep": her
        event is the act she meant, named from her intention, and succeeds when
        the intention did, and the tool's own run is a second event with the
        tool as its actor, evidence about the tool and never about her.
        """
        try:
            from core.agency.authorship import SELF, Event, get_agency_ledger
            from core.container import ServiceContainer

            tool = ""
            tool_worked = False
            if rec.actions_taken:
                tool = str(getattr(rec.actions_taken[-1], "tool_name", "") or "")
                tool_worked = bool(getattr(rec.actions_taken[-1], "success", False))
            words = str(rec.intention or "").split()
            act = words[0].strip(".,:;!?'\"()").lower() if words else ""
            succeeded = self._succeeded(rec, actual_outcome)
            ledger = get_agency_ledger()
            own_hand = not tool or tool == "unknown" or act in (tool.lower(), *tool.lower().split("_"))
            if not own_hand and act:
                ledger.observe(
                    Event(
                        what=tool,
                        actor=f"tool:{tool}",
                        verified=tool_worked,
                        detail={"went_well": tool_worked, "used_for": act, "intention_id": rec.id},
                    )
                )
            ledger.observe(
                Event(
                    what=(tool if own_hand else act) or act or "intention",
                    actor=SELF,
                    verified=succeeded,
                    detail={
                        "intention_id": rec.id,
                        "with": tool,
                        "surprise": rec.surprise,
                        # What the forward model made of it, beside what she
                        # declared. The ledger records who acted; the comparator
                        # measures how much of the outcome that action explains.
                        # Keeping both is what makes a mismatch visible instead
                        # of arriving as a confident number.
                        "attribution": self._compare_outcome(rec, succeeded),
                    },
                ),
                self_model=ServiceContainer.get("self_model", default=None),
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, KeyError) as exc:
            logger.debug("agency ledger not updated: %s", exc)

    # ── REVISE: Update beliefs and self-model ───────────────────────────

    def _capability_confidence(self, tool_name: str) -> tuple[float, int]:
        """How often this capability has done what it was asked, and on how many.

        Laplace-smoothed, so one success is not certainty and a capability
        nobody has used yet starts at even odds rather than at a number
        somebody picked.
        """

        successes = 0
        attempts = 0
        for record in self._completed_intentions:
            for action in record.actions_taken:
                if action.tool_name != tool_name or not action.outcome_measured:
                    continue
                attempts += 1
                successes += 1 if action.success else 0
        return (successes + 1) / (attempts + 2), attempts

    def _beliefs_this_cycle_established(
        self, rec: "IntentionRecord"
    ) -> List[BeliefUpdate]:
        """What the cycle learned, read off the record it already holds.

        The REVISE stage had exactly one caller and it passed
        ``belief_updates=[]``, hardcoded — so the belief-revision edge, the
        ledger transition and the push into BeliefRevisionEngine could never
        fire. The whole stage was correct, complete, and fed nothing.

        A cycle that used a capability establishes something about that
        capability: whether it does what she intends. The confidence is the
        measured success rate over completed intentions, not a number chosen
        here, and the observation is this cycle's own outcome.
        """

        seen: dict[str, bool] = {}
        for action in rec.actions_taken:
            name = str(action.tool_name or "").strip()
            if not name or name == "unknown" or not action.outcome_measured:
                continue
            # A capability used twice in one cycle is one observation of it.
            seen[name] = seen.get(name, True) and bool(action.success)
        updates: List[BeliefUpdate] = []
        for name, worked in seen.items():
            before, attempts = self._capability_confidence(name)
            after = (
                (before * (attempts + 2) + (1 if worked else 0)) / (attempts + 3)
            )
            updates.append(
                BeliefUpdate(
                    belief=f"{name} does what I intend when I use it",
                    old_confidence=round(before, 4),
                    new_confidence=round(after, 4),
                    reason=(
                        f"{'succeeded' if worked else 'failed'} on "
                        f"{rec.intention[:80]!r}; surprise {rec.surprise:.2f} "
                        f"over {attempts} earlier attempt(s)"
                    ),
                )
            )
        return updates

    def revise(
        self,
        intention_id: str,
        belief_updates: Optional[List[BeliefUpdate]] = None,
        self_model_updates: Optional[List[str]] = None,
        tension_created: Optional[str] = None,
        tension_resolved: Optional[str] = None,
        success: bool = True,
        status: Optional[str | IntentionStatus] = None,
    ) -> None:
        """Close the loop: record revisions and finalize the intention.

        ``belief_updates=None`` means "you worked it out, tell me" and the loop
        derives them from the record. An explicit empty list still means none,
        so a caller that has decided there is nothing to revise keeps saying so.
        """
        with self._lock:
            rec = self._active_intentions.get(intention_id)
            if rec is None:
                logger.warning("revise: unknown intention_id %s", intention_id)
                return
            if self._joined.get(intention_id, 0) > 0:
                # A part of it, made inside it, has landed; the intention lands with its last part.
                self._joined[intention_id] -= 1
                return
            self._joined.pop(intention_id, None)

            rec.belief_updates = (
                list(belief_updates)
                if belief_updates is not None
                else self._beliefs_this_cycle_established(rec)
            )
            rec.self_model_updates = list(self_model_updates or [])
            rec.tension_created = tension_created
            rec.tension_resolved = tension_resolved
            if status is not None:
                rec.status = status if isinstance(status, IntentionStatus) else IntentionStatus(str(status))
            else:
                rec.status = IntentionStatus.COMPLETED if success else IntentionStatus.FAILED
            rec.completed_at = time.time()

            # Move from active to completed
            del self._active_intentions[intention_id]
            self._completed_intentions.append(rec)
            self._landed(rec)

        self._retire_prediction(rec)

        # What this intention taught her selfhood: which of her deficits fell while she did it. The loop logged "0
        # self-model updates" on all 1,295 intentions of 20 October to 10 November because nothing ever told it.
        taught = _selfhood_finished(self._selfhood_tokens.pop(intention_id, None))
        if taught:
            rec.self_model_updates.append(
                "minimal_selfhood tool_use reduced " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(taught.items()))
            )

        self._persist(rec)

        # Push belief updates to BeliefRevisionEngine
        belief_engine = self._get_belief_engine()
        if belief_engine and rec.belief_updates:
            for bu in rec.belief_updates:
                try:
                    import asyncio
                    loop = asyncio.get_event_loop()
                    claim_coro = belief_engine.process_new_claim(
                        claim=bu.belief,
                        domain="self",
                        source="intention_loop",
                        confidence=bu.new_confidence,
                    )
                    if loop.is_running():
                        get_task_tracker().create_task(
                            claim_coro,
                            name="intention_loop.belief_revision",
                        )
                    else:
                        asyncio.run_coroutine_threadsafe(
                            claim_coro,
                            loop,
                        )
                except (ImportError, AttributeError, RuntimeError) as e:
                    record_degradation('intention_loop', e)
                    logger.debug("Belief push deferred: %s", e)

        # Record to CognitiveLedger
        ledger = self._get_ledger()
        if ledger:
            from core.resilience.cognitive_ledger import Transition, TransitionType
            t = Transition.create(
                ttype=TransitionType.SELF_MODEL_UPDATE,
                subsystem="intention_loop",
                cause=f"revise: intention {intention_id} status={rec.status.value}",
                payload={
                    "intention_id": intention_id,
                    "belief_updates": [asdict(bu) for bu in rec.belief_updates],
                    "self_model_updates": rec.self_model_updates,
                    "tension_created": tension_created or "",
                    "tension_resolved": tension_resolved or "",
                    "final_status": rec.status.value,
                },
                prior_hash=self._state_hash(rec),
            )
            ledger.append(t)

        logger.info(
            "Intention %s [%s]: %d belief updates, %d self-model updates",
            rec.status.value, intention_id,
            len(rec.belief_updates), len(rec.self_model_updates),
        )

    # ── ABANDON ─────────────────────────────────────────────────────────

    def _landed(self, rec: IntentionRecord) -> None:
        """An intention no longer in motion (held under the lock): what was in motion before it is again."""
        if not any(other.intention == rec.intention for other in self._active_intentions.values()):
            self._coming.it_landed(rec.intention)
        within = self._within.pop(rec.id, None)
        self._declared_in.pop(rec.id, None)
        if _IN_MOTION.get() == rec.id:
            _IN_MOTION.set(within)

    def abandon(self, intention_id: str, reason: str) -> None:
        """Mark an intention as abandoned."""
        with self._lock:
            rec = self._active_intentions.get(intention_id)
            if rec is None:
                logger.warning("abandon: unknown intention_id %s", intention_id)
                return

            rec.status = IntentionStatus.ABANDONED
            rec.completed_at = time.time()
            rec.observation = f"ABANDONED: {reason}"

            del self._active_intentions[intention_id]
            self._completed_intentions.append(rec)
            self._joined.pop(intention_id, None)
            self._landed(rec)

        self._retire_prediction(rec)

        token = self._selfhood_tokens.pop(intention_id, None)
        if token:
            try:
                from core.consciousness.minimal_selfhood import get_minimal_selfhood

                get_minimal_selfhood().action_abandoned(token)
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("selfhood tag not released: %s", exc)

        self._persist(rec)

        # Record to CognitiveLedger
        ledger = self._get_ledger()
        if ledger:
            from core.resilience.cognitive_ledger import Transition, TransitionType
            t = Transition.create(
                ttype=TransitionType.ACTION_COMMIT,
                subsystem="intention_loop",
                cause=f"abandon: intention {intention_id} — {reason[:80]}",
                payload={
                    "intention_id": intention_id,
                    "reason": reason,
                    "final_status": IntentionStatus.ABANDONED.value,
                },
                prior_hash=self._state_hash(rec),
            )
            ledger.append(t)

        logger.info("Intention ABANDONED [%s]: %s", intention_id, reason[:80])

    # ── Query methods ───────────────────────────────────────────────────

    def get_open_intentions(self) -> List[IntentionRecord]:
        """Return all active (intended or in-progress) intentions."""
        with self._lock:
            return list(self._active_intentions.values())

    def get_recent_surprises(self, threshold: float = 0.5) -> List[IntentionRecord]:
        """Return completed intentions with surprise above threshold."""
        return [
            rec for rec in self._completed_intentions
            if rec.surprise >= threshold
        ]

    def get_revision_history(self) -> List[IntentionRecord]:
        """Return completed intentions that produced belief or self-model updates."""
        return [
            rec for rec in self._completed_intentions
            if rec.belief_updates or rec.self_model_updates
        ]

    def carried_out(self) -> tuple[CarriedOut, ...]:
        """Each thing she was asked to do and carried out, newest first, once for each way it was asked.

        Carried out is acted on: a step of it reached what it acts on (its input was sent) or reported that it was done,
        whatever the request's own end came to. LIVE 20 December 2026 every game she had played against Stockfish was
        recorded as failed, one of them with "it was drawn (after 141 move(s))", while its own step said "Played a game:
        141 move(s)" and that its input was sent. Read again only once something new has been written."""
        if self._conn is None:
            return ()
        with self._lock:
            kept = self._carried_out
            if kept is not None and kept[0] == self._persist_count:
                return kept[1]
            try:
                rows = self._conn.execute(
                    "SELECT intention, actions_json, intended_at FROM intentions ORDER BY intended_at DESC"
                ).fetchall()
            except (sqlite3.Error, OSError) as exc:
                record_degradation("intention_loop", exc, severity="info", action="what she carried out was not read")
                return ()
            written = self._persist_count
        seen: dict[str, CarriedOut] = {}
        for intention, actions_json, intended_at in rows:
            asked = " ".join(str(intention or "").split())
            if not asked:
                continue
            try:
                actions = json.loads(actions_json or "[]")
            except (TypeError, ValueError):
                continue
            acted = [(str(action.get("tool_name") or ""), result) for action in actions if isinstance(action, dict)
                     if (result := _recorded_result(action.get("result"))) is not None
                     and (result.get("ok") is True or observed_input_dispatch(result) is True)]
            if not acted:
                continue
            said = next((str(result.get("said")) for _tool, result in acted if result.get("said")), "")
            ended = max((float(action.get("executed_at") or 0.0) for action in actions if isinstance(action, dict)
                         and _recorded_result(action.get("result")) in [result for _tool, result in acted]), default=0.0)
            occasion = Occasion(float(intended_at or 0.0), ended, said)
            if asked in seen:
                seen[asked] = replace(seen[asked], times=seen[asked].times + 1,
                                      occasions=(*seen[asked].occasions, occasion))
                continue
            seen[asked] = CarriedOut(asked, tuple(dict.fromkeys(tool for tool, _result in acted if tool)), said,
                                     last_at=float(intended_at or 0.0), occasions=(occasion,))
        found = tuple(seen.values())
        with self._lock:
            self._carried_out = (written, found)
        return found

    def get_intention(self, intention_id: str) -> Optional[IntentionRecord]:
        """Look up a specific intention by ID (active or completed)."""
        with self._lock:
            rec = self._active_intentions.get(intention_id)
            if rec:
                return rec
        for rec in self._completed_intentions:
            if rec.id == intention_id:
                return rec
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Return loop statistics."""
        with self._lock:
            active_count = len(self._active_intentions)
        completed_count = len(self._completed_intentions)
        high_surprise = len(self.get_recent_surprises())
        revision_count = len(self.get_revision_history())

        total_from_db = 0
        if self._conn:
            try:
                cur = self._conn.execute("SELECT COUNT(*) FROM intentions")
                total_from_db = cur.fetchone()[0]
            except (sqlite3.Error, OSError) as _exc:
                record_degradation('intention_loop', _exc)
                logger.debug("Suppressed Exception: %s", _exc)

        return {
            "active_intentions": active_count,
            "completed_in_memory": completed_count,
            "total_persisted": total_from_db,
            "high_surprise_recent": high_surprise,
            "revisions_recent": revision_count,
            "db_path": str(self._db_path),
        }

    # ── Surprise calculation ────────────────────────────────────────────

    def _calculate_surprise(
        self,
        expected: Optional[str],
        actual: str,
    ) -> float:
        """Compute surprise as semantic distance between expected and actual.

        Uses a lightweight token-overlap heuristic.  When an embedding
        service is available in the container, it falls back to cosine
        distance for richer comparison.
        """
        if not expected:
            return 0.3  # Mild surprise when no expectation was set

        # Try embedding-based comparison first
        try:
            from core.runtime.service_registry import get_runtime_service

            embedder = get_runtime_service("embedding_engine", default=None)
            if embedder and hasattr(embedder, "similarity"):
                sim = embedder.similarity(expected, actual)
                return round(max(0.0, min(1.0, 1.0 - sim)), 3)
        except (ImportError, AttributeError, RuntimeError) as _exc:
            record_degradation('intention_loop', _exc)
            logger.debug("Suppressed Exception: %s", _exc)

        # Fallback: normalised token overlap (Jaccard distance)
        expected_tokens = set(expected.lower().split())
        actual_tokens = set(actual.lower().split())
        if not expected_tokens and not actual_tokens:
            return 0.0
        union = expected_tokens | actual_tokens
        intersection = expected_tokens & actual_tokens
        jaccard_sim = len(intersection) / len(union) if union else 0.0
        return round(max(0.0, min(1.0, 1.0 - jaccard_sim)), 3)

    # ── Persistence ─────────────────────────────────────────────────────

    def _persist(self, rec: IntentionRecord) -> bool:
        """Upsert an IntentionRecord to SQLite."""
        if self._conn is None:
            return False
        with self._lock:
            try:
                self._conn.execute(
                    """INSERT OR REPLACE INTO intentions
                    (id, intention, drive, intended_at, plan_json, actions_json,
                     observation, expected_outcome, actual_outcome, surprise,
                     belief_updates_json, self_model_updates_json,
                     tension_created, tension_resolved, status, completed_at, runtime)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        rec.id,
                        rec.intention,
                        rec.drive,
                        rec.intended_at,
                        json.dumps(rec.plan or [], default=str),
                        json.dumps(
                            [asdict(a) for a in rec.actions_taken],
                            default=str,
                        ),
                        rec.observation or "",
                        rec.expected_outcome or "",
                        rec.actual_outcome or "",
                        rec.surprise,
                        json.dumps(
                            [asdict(bu) for bu in rec.belief_updates],
                            default=str,
                        ),
                        json.dumps(rec.self_model_updates, default=str),
                        rec.tension_created or "",
                        rec.tension_resolved or "",
                        rec.status.value,
                        rec.completed_at,
                        rec.runtime,
                    ),
                )
                self._conn.commit()
                self._persist_count += 1
                should_prune = (
                    self._persist_count % self._PRUNE_EVERY_N_PERSISTS == 0
                )
            except (sqlite3.Error, OSError) as e:
                record_degradation('intention_loop', e)
                logger.error("IntentionLoop persist failed: %s", e)
                return False
        # Amortized count-bound prune OUTSIDE the lock-held write (prune_excess
        # re-acquires the lock); keeps the table bounded over long-horizon runs.
        if should_prune:
            self.prune_excess()
        return True

    def _row_to_record(self, raw: Dict[str, Any]) -> IntentionRecord:
        """Deserialize a database row into an IntentionRecord."""
        actions_data = json.loads(raw.get("actions_json", "[]"))
        actions = [
            ActionRecord(
                tool_name=a["tool_name"],
                args=a.get("args", {}),
                result=a.get("result"),
                success=a.get("success", False),
                executed_at=a.get("executed_at", 0.0),
                duration_ms=a.get("duration_ms", 0.0),
            )
            for a in actions_data
        ]

        bu_data = json.loads(raw.get("belief_updates_json", "[]"))
        belief_updates = [
            BeliefUpdate(
                belief=b["belief"],
                old_confidence=b.get("old_confidence", 0.0),
                new_confidence=b.get("new_confidence", 0.0),
                reason=b.get("reason", ""),
            )
            for b in bu_data
        ]

        plan_data = json.loads(raw.get("plan_json", "[]"))

        return IntentionRecord(
            id=raw["id"],
            intention=raw["intention"],
            drive=raw["drive"],
            intended_at=raw["intended_at"],
            plan=plan_data if plan_data else None,
            actions_taken=actions,
            observation=raw.get("observation") or None,
            expected_outcome=raw.get("expected_outcome") or None,
            actual_outcome=raw.get("actual_outcome") or None,
            surprise=raw.get("surprise", 0.0),
            belief_updates=belief_updates,
            self_model_updates=json.loads(raw.get("self_model_updates_json", "[]")),
            tension_created=raw.get("tension_created") or None,
            tension_resolved=raw.get("tension_resolved") or None,
            status=IntentionStatus(raw.get("status", "intended")),
            completed_at=raw.get("completed_at"),
            runtime=raw.get("runtime") or "",
        )

    # ── Maintenance ─────────────────────────────────────────────────────

    def prune_excess(self, max_rows: int | None = None) -> int:
        """Bound the intentions table by COUNT, keeping the most recent rows.

        prune_old() only removes 30-day-old rows, so under continuous operation
        the table grows unbounded within the window — DB ops slow and the whole
        runtime degrades (observed: a session-bloated 79MB/9k-row table dragged
        a DNU run 7-10x slower). This keeps at most max_rows of the newest
        COMPLETED intentions; active (unfinished) intentions are always kept.
        Self-maintaining: called amortized from _persist. Returns rows deleted.
        """
        if self._conn is None:
            return 0
        cap = int(max_rows if max_rows is not None else self.MAX_DB_INTENTIONS)
        if cap <= 0:
            return 0
        with self._lock:
            try:
                total = int(self._conn.execute("SELECT COUNT(*) FROM intentions").fetchone()[0])
                if total <= cap:
                    return 0
                cur = self._conn.execute(
                    """DELETE FROM intentions
                       WHERE completed_at IS NOT NULL
                       AND id IN (
                           SELECT id FROM intentions
                           WHERE completed_at IS NOT NULL
                           ORDER BY completed_at DESC
                           LIMIT -1 OFFSET ?
                       )""",
                    (cap,),
                )
                deleted = cur.rowcount
                self._conn.commit()
                if deleted:
                    logger.info(
                        "IntentionLoop: pruned %d excess intentions (cap=%d, was %d).",
                        deleted, cap, total,
                    )
                return deleted
            except (sqlite3.Error, OSError) as e:
                record_degradation('intention_loop', e)
                logger.error("IntentionLoop prune_excess failed: %s", e)
                return 0

    def prune_old(self, max_age_days: int = 30) -> int:
        """Delete intentions older than max_age_days. Returns rows deleted."""
        if self._conn is None:
            return 0
        cutoff = time.time() - (max_age_days * 86400)
        with self._lock:
            try:
                cur = self._conn.execute(
                    "DELETE FROM intentions WHERE completed_at IS NOT NULL AND completed_at < ?",
                    (cutoff,),
                )
                deleted = cur.rowcount
                self._conn.commit()
                if deleted:
                    logger.info(
                        "IntentionLoop: pruned %d intentions older than %d days.",
                        deleted, max_age_days,
                    )
                return deleted
            except (sqlite3.Error, OSError) as e:
                record_degradation('intention_loop', e)
                logger.error("IntentionLoop prune failed: %s", e)
                return 0

    def close(self) -> None:
        """Shut down the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _state_hash(rec: IntentionRecord) -> str:
        """Quick hash for ledger prior_state_hash."""
        blob = f"{rec.id}:{rec.status.value}:{len(rec.actions_taken)}:{rec.surprise}"
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ── Helpers ─────────────────────────────────────────────────────────────────

def _safe_serialize(obj: Any) -> Any:
    """Make an object JSON-safe for ledger payloads."""
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)


# ── Singleton ───────────────────────────────────────────────────────────────

_instance: Optional[IntentionLoop] = None


def reset_intention_loop_for_test() -> None:
    """Close the singleton's sqlite handle and drop it.

    The connection is opened once and held for the life of the process, which
    is right for the runtime and wrong for a test suite: the handle outlives
    the test that created it, and the hermetic guard then blames whichever test
    happened to be running when it noticed the open file. Observed as
    intention_loop.db, -wal and -shm leaking across six tests in two files that
    never touched an intention.
    """

    global _instance
    instance, _instance = _instance, None
    if instance is None:
        return
    try:
        instance.close()
    except (sqlite3.Error, OSError, AttributeError) as exc:
        record_degradation("intention_loop", exc)
        logger.debug("IntentionLoop test reset close failed: %s", exc)


def open_intention_loop() -> IntentionLoop | None:
    """The IntentionLoop where it has been opened, and None where it has not: a reader of her record opens none."""
    return _instance


def get_intention_loop() -> IntentionLoop:
    """Return the global IntentionLoop singleton."""
    global _instance
    if _instance is None:
        _instance = IntentionLoop()
        # Publish through the low-level runtime registry when available.
        try:
            from core.runtime.service_registry import register_runtime_service

            register_runtime_service("intention_loop", _instance)
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('intention_loop', e)
            logger.debug("IntentionLoop: runtime service registration deferred: %s", e)
    return _instance
