from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from core.consciousness.workspace_candidate import (  # noqa: F401  (re-exported: they were defined here)
    CognitiveCandidate,
    ContentType,
)
from core.container import ServiceContainer
from core.memory.retention_policy import working_history_retention_policy
from core.runtime.errors import Severity, record_degradation
from core.runtime.flags import FlagKind, declare, env_str
from core.runtime.receipts import WorkspaceGateReceipt, get_receipt_store
from core.runtime.the_laboratory import seeded
from core.utils.task_tracker import get_task_tracker

if TYPE_CHECKING:
    from core.resilience.inhibition_manager import InhibitionManager
    from core.state.readings_of_her import DriveReserve

logger = logging.getLogger("Consciousness.GlobalWorkspace")


#: How much of her own recent competition an ignition bar is taken over, and
#: how many winners there must be before a rank is a rank. The same two the
#: pulse uses, for the same reason: a rank within a window cannot saturate at
#: any length, so the window sets how quickly the bar follows her rather than
#: what the reading can reach. See core/soma/pulse.py.
_WINNER_WINDOW: int = 256
_ENOUGH_WINNERS: int = 8


def _stood_out(priority: float, recent: Sequence[float], bar: float) -> bool:
    """Whether this winner was strong for her, against her own recent winners.

    The bar was six tenths of the priority scale, and over a 320-turn recording
    the winning priority never fell below 0.749, so `ignited` read True on every
    frame of every run. The qualia engine weights it, the phenomenal present
    branches on it and the broadcast record keeps content by it; each was handed
    a constant where it expected an event.

    Six tenths is still the bar. What it is six tenths of has changed: the
    winners she has actually been having, rather than a scale nothing sits at
    the bottom of. Below `_ENOUGH_WINNERS` there is nothing to rank against and
    the absolute bar answers, which is what it did before.
    """
    value = float(priority)
    if not recent or len(recent) < _ENOUGH_WINNERS:
        return value >= bar
    below = sum(1 for one in recent if one < value)
    ties = sum(1 for one in recent if one == value)
    return (below + ties / 2.0) / len(recent) >= bar


def _ignition_level(priority: float, threshold: float) -> float:
    """Where the winner sits relative to the ignition bar, in [0, 1].

    Half at the bar exactly, so the number keeps saying what it always said
    about whether the workspace ignited, and stays a reading on both sides of
    it instead of saturating the moment it is cleared.
    """
    value = max(0.0, min(1.0, float(priority)))
    bar = min(max(float(threshold), 1e-6), 1.0 - 1e-6)
    if value < bar:
        return 0.5 * value / bar
    return 0.5 + 0.5 * (value - bar) / (1.0 - bar)

_WORKSPACE_RECOVERABLE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    OSError,
    ConnectionError,
    TimeoutError,
    TypeError,
    ValueError,
)
_INHIBITION_GATE_DEGRADATION_PHASES = frozenset(
    {
        "global_inhibition_lookup",
        "global_inhibition_check",
        "global_inhibition_check_cancelled",
        "global_inhibition_revalidation_lookup",
        "global_inhibition_revalidation",
        "global_inhibition_revalidation_cancelled",
    }
)
_INHIBITION_GATE_TIMEOUT_FLAG = declare(
    "AURA_WORKSPACE_INHIBITION_GATE_TIMEOUT_S",
    kind=FlagKind.FLOAT,
    default=0.5,
    description="Maximum time allowed for the workspace global-inhibition safety gate",
    owner="core.consciousness.global_workspace",
)
_MAX_STRUCTURED_SIGNAL_BYTES = 64 * 1024
_MAX_STRUCTURED_SIGNAL_PREVIEW_CHARS = 4096


def _record_workspace_degradation(
    error: BaseException,
    *,
    phase: str,
    action: str,
    severity: Severity = "warning",
) -> None:
    record_degradation(
        "global_workspace",
        error,
        severity=severity,
        action=action,
        extra={"phase": phase},
        enforce_failure_policy=False,
    )


def _error_summary(error: BaseException) -> str:
    return f"{type(error).__qualname__}: {error}"[:240]


def _emit_workspace_gate_receipt(receipt: WorkspaceGateReceipt) -> WorkspaceGateReceipt:
    emitted = get_receipt_store().emit(receipt)
    if not isinstance(emitted, WorkspaceGateReceipt):
        raise TypeError("workspace gate receipt store returned the wrong receipt type")
    return emitted



# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

@dataclass(order=True)
class WorkItem:
    """Backward compatibility for earlier workspace readers."""
    priority: float
    ts: float = field(compare=False)
    id: str = field(compare=False)
    source: str = field(compare=False)
    payload: dict[str, Any] = field(compare=False)
    reason: str | None = field(compare=False)


class HistoryBuffer:
    """Fixed-size history with deque performance and list-like slices.

    Ported from the retired core/global_workspace.py, whose design was better
    than the canonical's here: the canonical kept a plain list and truncated it
    inside ``publish``, so the bound held only for the one path that remembered
    to enforce it. A buffer that cannot exceed its own limit is the difference
    between a bound and a convention — and an unbounded workspace history on a
    long autonomous run is a slow leak, which is the failure mode Aura is least
    able to notice about itself.
    """

    def __init__(self, maxlen: int, items: Iterable[Any] | None = None):
        self.maxlen = maxlen
        self._items: deque[Any] = deque(items or [], maxlen=maxlen)

    def append(self, item: Any) -> None:
        self._items.append(item)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._items)

    def __getitem__(self, index):
        return list(self._items)[index]

    def __bool__(self) -> bool:
        return bool(self._items)


def _reading_herself() -> float:
    """How sure her self-model is of its own prediction, in [0, 1].

    One when there is no reading, so a workspace with no self-prediction behaves
    as it did before this existed. The confidence is the organ's own, published
    beside the prediction it belongs to; nothing here computes one.
    """
    try:
        from core.runtime.service_registry import get_runtime_service

        loop = get_runtime_service("self_prediction", default=None)
        if loop is None:
            return 1.0
        prediction = getattr(loop, "_current_prediction", None)
        if prediction is None:
            return 1.0
        confidence = float(getattr(prediction, "confidence", 1.0) or 1.0)
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug(
            "self-prediction confidence unavailable (%s: %s); affect lends in full",
            type(exc).__name__,
            exc,
        )
        return 1.0
    if confidence != confidence:  # NaN
        return 1.0
    return max(0.0, min(1.0, confidence))


def _relief_for(source: str) -> float:
    """How much of this material's pressure saying it has already taken off.

    Catharsis measures how many times she has said a thing and how much of the
    urge that drained. Nothing read it, so a thing said five times pressed
    exactly as hard as a thing never said.
    """
    try:
        from core.affect.catharsis import get_catharsis_ledger

        reading = get_catharsis_ledger().read(str(source or ""))
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        # The docstring above is about this reading having had no reader at
        # all, so a thing said five times pressed as hard as one never said.
        logger.debug(
            "catharsis reading unavailable (%s: %s); no drain applied", type(exc).__name__, exc
        )
        return 0.0
    drained = float(getattr(reading, "drain", 1.0) or 1.0)
    return max(0.0, min(1.0, 1.0 - drained))


def _held_pressure(content_type: Any) -> float:
    """What she noticed and declined to record, pressing to be looked at.

    A refusal that keeps coming round is a live signal under a hand; the
    averted ledger measures how many of those she is carrying against how
    often the things she keeps come round. It presses on social content,
    which is the kind it is about.
    """
    if content_type not in (ContentType.SOCIAL, ContentType.LINGUISTIC):
        return 0.0
    try:
        from core.social.averted import get_averted_ledger

        reading = get_averted_ledger().read()
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug(
            "averted reading unavailable (%s: %s); no bias applied", type(exc).__name__, exc
        )
        return 0.0
    if not reading.measured or not reading.looking_away:
        return 0.0
    return max(0.0, min(1.0, float(reading.share_declined)))


def _civility_debt(content_type: Any) -> float:
    """How far past her own runs the surface has been ahead of the state.

    Lent to her interior state and to nothing else: a run of politeness is a
    reason for what is under it to compete, not a reason for a percept or a
    memory to win. See core/social/civility.py.
    """
    if content_type not in (ContentType.AFFECTIVE, ContentType.SOMATIC):
        return 0.0
    try:
        from core.social.civility import get_civility_ledger

        reading = get_civility_ledger().read()
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug(
            "civility reading unavailable (%s: %s); no bias applied", type(exc).__name__, exc
        )
        return 0.0
    if not reading.measured or not reading.covering:
        return 0.0
    return max(0.0, min(1.0, float(reading.lends)))


#: How close two bids have to be before nothing distinguishes them.
#:
#: Float arithmetic over a handful of added terms, not a tunable. A tie is
#: two bids the workspace genuinely cannot separate, and anything wider than
#: the arithmetic's own resolution would be a policy about how similar is
#: too similar — which is a different claim and would need its own evidence.
_TIE_RESOLUTION = 1e-9


@dataclass
class BroadcastEvent:
    """The formal event emitted on a workspace competition win.
    Compatible with PhenomenologicalExperiencer.
    """
    winners: list[CognitiveCandidate]
    timestamp: float = field(default_factory=lambda: time.time())


@dataclass(frozen=True)
class BroadcastEffect:
    """A processor's report of whether it wrote to its destination."""

    consumer: str
    wrote: bool


@dataclass(frozen=True)
class BroadcastReach:
    """Receipt for the state writes reported for one completed broadcast."""

    sequence: int
    timestamp: float
    ignition: float
    processors: int
    effects: tuple[BroadcastEffect, ...]

    @property
    def breadth(self) -> float | None:
        if not self.processors or len(self.effects) != self.processors:
            return None
        return sum(effect.wrote for effect in self.effects) / self.processors


@dataclass
class BroadcastRecord:
    winner: CognitiveCandidate
    losers: list[str]          # source names of losers
    timestamp: float = field(default_factory=lambda: time.time())


@dataclass(frozen=True)
class SomaticImpulse:
    """A bounded non-optimal workspace bid produced by bodily noise.

    This is not a bypass around governance. It only creates a candidate for the
    same workspace competition as every other subsystem. Downstream action still
    has to pass Will/Authority/tool gates.
    """

    content: str
    priority: float
    reason: str
    content_type: ContentType = ContentType.SOMATIC


class SomaticNoiseInjector:
    """Injects rare, bounded, non-goal-maximizing candidates into workspace."""

    DEFAULT_IMPULSES: tuple[tuple[str, str, ContentType], ...] = (
        ("look again at a recent percept before assuming the world is stable", "perceptual_recheck", ContentType.PERCEPTUAL),
        ("write a brief private reflection about the current internal texture", "reflection_whim", ContentType.META),
        ("inspect one recent file or log because it feels slightly salient", "environmental_curiosity", ContentType.INTENTIONAL),
        ("hold a strange analogy and see whether it connects two unrelated ideas", "creative_association", ContentType.META),
        ("notice whether the current plan is becoming too optimized and brittle", "anti_brittleness_impulse", ContentType.META),
    )

    def __init__(
        self,
        *,
        rng: random.Random | None = None,
        rate: float | None = None,
        max_priority: float | None = None,
        min_ticks_between: int | None = None,
    ) -> None:
        self.rng = rng or seeded("global_workspace")
        self.rate = self._bounded_float(
            env_str("AURA_SOMATIC_NOISE_RATE", description="Chance of a somatic impulse a tick.", owner=__name__),
            0.035 if rate is None else rate,
            minimum=0.0,
            maximum=0.35,
        )
        self.max_priority = self._bounded_float(
            env_str("AURA_SOMATIC_NOISE_MAX_PRIORITY", description="Top somatic bid.", owner=__name__),
            0.72 if max_priority is None else max_priority,
            minimum=0.05,
            maximum=0.9,
        )
        self.min_ticks_between = int(
            self._bounded_float(
                env_str("AURA_SOMATIC_NOISE_MIN_TICKS", description="Ticks between impulses.", owner=__name__),
                30 if min_ticks_between is None else min_ticks_between,
                minimum=1,
                maximum=10_000,
            )
        )
        enabled = env_str("AURA_SOMATIC_NOISE", default="1", description="0 stops somatic impulses.", owner=__name__)
        self.enabled = enabled.strip().lower() not in {"0", "false", "off", "no"}
        self.last_impulse: SomaticImpulse | None = None
        self.injected_count = 0
        self._last_injected_tick = 0

    @staticmethod
    def _bounded_float(value: Any, default: float, *, minimum: float, maximum: float) -> float:
        try:
            parsed = float(value if value is not None else default)
        except (TypeError, ValueError, OverflowError):
            parsed = default
        return max(minimum, min(maximum, parsed))

    def maybe_generate(self, *, tick: int, candidate_count: int, inhibited_sources: set[str]) -> SomaticImpulse | None:
        if not self.enabled or candidate_count >= GlobalWorkspace._MAX_CANDIDATES:
            return None
        if "somatic_noise" in inhibited_sources:
            return None
        force = env_str("AURA_SOMATIC_NOISE_FORCE", default="0", description="1 forces an impulse.", owner=__name__)
        force = force.strip().lower() in {"1", "true", "on", "yes"}
        if not force and tick - self._last_injected_tick < self.min_ticks_between:
            return None
        if not force and self.rng.random() > self.rate:
            return None
        content, reason, content_type = self.rng.choice(self.DEFAULT_IMPULSES)
        jitter = self.rng.uniform(-0.08, 0.08)
        priority = max(0.18, min(self.max_priority, 0.48 + jitter))
        impulse = SomaticImpulse(
            content=f"somatic impulse t{tick}: {content}",
            priority=round(priority, 4),
            reason=reason,
            content_type=content_type,
        )
        self.last_impulse = impulse
        self.injected_count += 1
        self._last_injected_tick = tick
        return impulse


# ---------------------------------------------------------------------------
# Processor registration type
# ---------------------------------------------------------------------------

ProcessorFn = Callable[
    [BroadcastEvent | CognitiveCandidate],
    Awaitable[Any] | Any,
]


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

def _bids(
    candidates: list[CognitiveCandidate],
    fatigue: dict[str, float],
    decided_at: float,
) -> dict[int, float]:
    """Each candidate's bid as the sort reads it, by the candidate's id.

    Its priority at the moment of deciding, drawn toward or away by what she
    has come to feel about its source (core/affect/feelings_about.py) and
    weighed by what winning has earned it (core/affect/what_winning_earned.py),
    less the fatigue of whoever bid, plus what she is holding back pressing to
    get out, as far as her body runs hot with it (core/soma/held_in.py).

    Each bid was also scaled by a gain the conjunctive codes set for its source,
    in a direction drawn from the source's name. On her organism at
    `8ab37ad68` that multiplied memory's bid two to four times over its
    priority while the rest moved by whatever their hash gave them, so what
    won turned on the hash and setting feeling and self together sent the
    competition somewhere different every time. Feeling and self now meet in a
    bid of their own (core/consciousness/self_conscious.py).
    """
    try:
        from core.affect.containment import get_containment_ledger
        from core.soma.held_in import get_held_in_ledger

        contained = get_containment_ledger()
        held_in = get_held_in_ledger()

        def pressing(source: str) -> float:
            return held_in.push(source, contained.gap(source))
    except (ImportError, AttributeError) as exc:
        logger.debug("what she holds back cannot press this competition: %s", exc)

        def pressing(source: str) -> float:
            return 0.0

    try:
        from core.affect.feelings_about import get_feelings_about

        feelings = get_feelings_about()

        def drawn(source: str) -> float:
            return 1.0 + feelings.pull(f"attended:{source}")
    except (ImportError, AttributeError) as exc:
        logger.debug("what she feels about a source cannot reach this competition: %s", exc)

        def drawn(source: str) -> float:
            return 1.0

    try:
        from core.affect.what_winning_earned import get_credit_ledger

        credit = get_credit_ledger()

        def earned(source: str) -> float:
            return 1.0 + credit.earned(source)
    except (ImportError, AttributeError) as exc:
        logger.debug("what winning has earned a source cannot reach this competition: %s", exc)

        def earned(source: str) -> float:
            return 1.0

    raw = {
        id(candidate): candidate.priority_at(decided_at)
        * drawn(candidate.source)
        * earned(candidate.source)
        - fatigue.get(candidate.bidder, 0.0)
        + pressing(candidate.source)
        for candidate in candidates
    }
    return _normalised_by_the_pool(raw)


def _pool_is_on() -> bool:
    """Whether the competition divides by its pool. Off unless a run asks.

    The arm table in the preregistration of 28 September needs a switch per
    mechanism, or a campaign that moves a criterion cannot say which change
    moved it.
    """
    raw = env_str("AURA_WORKSPACE_POOL", description="On divides each bid by its pool.", owner=__name__).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _normalised_by_the_pool(raw: dict[int, float]) -> dict[int, float]:
    """Each bid against the pool it is competing in, as sharply as she reads herself.

    The scores above are a weighted sum of what each bid is made of, so two
    domains that both feed a bid add and never interact: on
    whole-s7-27dc1dda9 the held-out interaction gain of affect and self-state
    about the workspace was exactly 0.0, with a lower bound of -0.00851, which
    is what a sum looks like to an estimator asking for a product.

    Divisive normalisation is the canonical cortical alternative and it is a
    product by construction: a bid is divided by the pool it sits in, and how
    much the pool suppresses is a gain the circuit sets from elsewhere. Here
    that gain is how well she is reading herself — the confidence her self-model
    publishes beside its own prediction.

    Dividing by the pool compresses the loud bids towards the pool's mean and
    leaves the quiet ones where they are, so it flattens the field rather than
    sharpening it. It applies in proportion to how little she can read herself:
    sure of her own state, the scores stand as they were summed and the sharpest
    bid takes the workspace; unsure of it, the pool bites and nothing dominates.
    What wins then depends on her feeling and her self-state together and on
    neither alone, which is what a held-out interaction gain of exactly 0.0
    says is missing today.

    With no self-reading at all `_reading_herself` is 1.0, the pool's share is
    zero and every score is returned as it came, which is the competition she
    had before this existed. A field of one bid is never touched.

    `AURA_WORKSPACE_POOL` switches it, because the campaign that reads it runs
    an arm with and an arm without, and two changes in one run attribute
    nothing.
    """
    if len(raw) < 2 or not _pool_is_on():
        return raw
    herself = _reading_herself()
    share = max(0.0, min(1.0, 1.0 - herself))
    if share <= 0.0:
        return raw
    pool = sum(max(0.0, value) for value in raw.values())
    if pool <= 0.0:
        return raw
    # The semi-saturation is the pool's own mean, so nothing is chosen here: a
    # bid at the mean is halved and the spread around it is what survives.
    mean = pool / len(raw)
    return {
        key: value * (1.0 - share) + share * (value * mean / (mean + max(0.0, value)))
        for key, value in raw.items()
    }


def _pulse_the_mycelium(
    *,
    self: Any,
) -> None:
    """The workspace's proof-of-life pulse to the mycelial network, skipped when it is not there.

    Moved out of ``run_competition`` by tools/extract_seam.py, which
    checks the body against the original token for token before
    writing. It reads 1 name(s) from the turn and hands back
    0.
    """
    try:
        mycelium = ServiceContainer.get("mycelial_network", default=None)
        if mycelium:
            mycelium.pulse_hypha("consciousness", "workspace", success=True)
    except _WORKSPACE_RECOVERABLE_ERRORS as _e:
        self._record_degradation(
            _e,
            phase="workspace_pulse",
            action="Skipped mycelial proof-of-life pulse and continued workspace competition",
            severity="debug",
        )
        logger.debug("GW mycelial proof-of-life pulse skipped: %s", _e)


class GlobalWorkspace:
    """The competitive bottleneck. One winner per cognitive tick.

    Rotation model:
      - Winning costs the winner: `_fatigue` reduces its next effective
        priority by `_WINNER_FATIGUE`, recovering over subsequent ticks.
      - Losing costs the loser nothing. It may bid again on the next tick.
      - So the same subsystem cannot hold the broadcast indefinitely, and a
        genuine priority gap still wins outright.

    This docstring described the previous model — losers placed in a cooldown
    dict, barred from re-submitting for `_INHIBIT_TICKS` — which 259cb2aec
    replaced. Banning the loser is a ban on whoever happened to come second,
    which is arrival order wearing a policy's clothes; three tests were still
    asserting against `_inhibited` and reading an always-empty dict.
    `_inhibited` remains, used only by the safety-inhibition path.
    """

    _INHIBIT_TICKS: int = 1       # Retained for the safety-inhibition path; see _fatigue for the refractory
    #: How much a win reduces that source's next effective priority. 0.15 is
    #: large enough to let a 0.02 priority gap rotate and small enough that a
    #: 0.79 gap (urgent vs idle) still dominates.
    _WINNER_FATIGUE: float = 0.15
    #: Safety bound on accumulated adaptation: two wins' worth. Adaptation is
    #: self-limiting (see _fatigue_recovery), so this only caps a pathological
    #: run; it is not the mechanism.
    _MAX_FATIGUE: float = 0.30
    _MAX_CANDIDATES: int = 20     # Hard cap — prevents memory leak if submissions pile up
    _IGNITION_THRESHOLD: float = 0.6  # Priority above which workspace "ignites"
    _PHI_PRIORITY_BOOST: float = 0.15  # Max priority bonus for high-Φ sources
    _SEIZURE_REPLACEMENT_MARGIN: float = 0.05  # Avoid recency-only churn under floods.

    def __init__(self, attention_schema: Any = None):
        self._lock: asyncio.Lock | None = None
        self._candidates: list[CognitiveCandidate] = []
        self._inhibited: dict[str, int] = {}   # source -> ticks_remaining
        #: source -> current adaptation penalty on effective priority.
        self._fatigue: dict[str, float] = {}
        #: The cognitive priorities compared the last time a tie was declared.
        self._last_tie_values: dict[str, float] = {}
        #: Decisions settled by list order because nothing discriminated. A
        #: rising count means the priority scheme has stopped separating its
        #: producers, which is invisible from the winners alone.
        self._tie_impasses: int = 0
        self._last_tie: tuple[str, ...] = ()
        self._processors: list[ProcessorFn] = []
        self._broadcast_sequence = 0
        self._last_broadcast_reach: BroadcastReach | None = None
        # Retention comes from the shared working-history policy rather than a
        # hardcoded 100, and lives in a self-bounding buffer. Both were the
        # superseded core/global_workspace.py's design; absorbing them here is
        # what makes retiring that module a merge rather than a loss.
        self.max_history: int = working_history_retention_policy(
            "AURA_GLOBAL_WORKSPACE_HISTORY_MAX",
        ).max_items
        self._history: HistoryBuffer = HistoryBuffer(self.max_history)
        self._tick: int = 0
        self.attention_schema: Any = attention_schema
        self.last_winner: CognitiveCandidate | None = None
        #: How hard the broadcasts since the last affect phase landed, until that phase takes it.
        self.last_broadcast_arousal: dict[str, float] | None = None
        self._attended_reserves: dict[str, DriveReserve] = {}
        self._reserve_observations: dict[str, tuple[DriveReserve, int]] = {}
        #: The priority the last winner won with, at the competition's own
        #: instant. Reported instead of the winner's priority now: a bid ages,
        #: so re-scoring the same winner against a later clock moved
        #: `G.winner_priority` by 0.267 while the workspace was held still.
        self.last_winner_priority: float = 0.0
        #: How often each source has bid and how often it has won, for the life
        #: of this workspace. A bid type that never wins is a channel into
        #: attention that cannot fire, and the winner alone cannot show it:
        #: every source that lost looks the same as a source that never spoke.
        self._bids_by_source: dict[str, int] = {}
        self._wins_by_source: dict[str, int] = {}
        #: How much of the winning bids each organ has supplied, summed over
        #: every win: see core/consciousness/global_workspace_supply.py.
        self._supplied_by_organ: dict[str, float] = {}
        
        # [UNITY] Global Inhibition Link
        self._global_inhibition: InhibitionManager | None = None
        
        # --- Ignition Detection (GWT) ---
        self.ignition_level: float = 0.0    # 0.0-1.0 current ignition intensity
        self.ignited: bool = False          # True when the winner stood out from her own recent ones
        #: Her own recent winners, which the ignition bar is taken against.
        self._recent_winner_priorities: deque[float] = deque(maxlen=_WINNER_WINDOW)
        self._ignition_count: int = 0       # Total ignition events
        self._current_phi: float = 0.0      # Φ from substrate (updated externally)
        self._degraded_channels: dict[str, str] = {}
        self._degradation_events: list[dict[str, Any]] = []
        self._processor_failures: dict[str, int] = {}
        self._somatic_noise = SomaticNoiseInjector()
        self._inhibition_gate_ready = False
        self._last_inhibition_gate_reason = "not_checked"
        self._gate_rejections: list[dict[str, Any]] = []
        
        logger.info("GlobalWorkspace initialized (ignition_threshold=%.2f).", self._IGNITION_THRESHOLD)

    def _resolve_tie(self, tied: tuple[str, ...]) -> CognitiveCandidate:
        """Choose among candidates that nothing distinguishes, without using arrival order.

        Sorting and taking ``[0]`` settled these by whoever submitted first,
        which is not arbitration — and worse, it did not *look* like arrival
        order, because ``effective_priority`` scales salience by
        ``(1 - 0.03·age)`` and so turned submission microseconds into a
        priority difference. Four sources bidding an identical 0.70 came out
        ~2e-6 apart. The decision was being made by the scheduler and reported
        as a judgement.

        Two rules, in order, and neither can see when a bid arrived:

        1. **Least fatigued wins.** Fatigue already encodes how recently and
           how often a source held the broadcast, so among equals this hands it
           to whoever has waited longest. It is the same quantity the
           competition already uses, so tie-breaking cannot pull against
           arbitration.
        2. **Rotate on the tick.** When fatigue is level too — the common case
           at startup, when everything is zero — the tick index selects from
           the sources in a stable order. Deterministic, reproducible, and fair
           over time, where a fixed order would hand every genuine tie to
           whichever source sorts first, forever.
        """
        by_source = {c.source: c for c in self._candidates}
        contenders = [by_source[s] for s in tied if s in by_source]
        if not contenders:
            return self._candidates[0]

        # Report the deadlock before settling it. Detecting a tie and breaking
        # it locally leaves the architecture no wiser: the two rules below are
        # fair, and fair is not the same as learned. The bus opens a substate
        # and gives whatever can actually discriminate these candidates a
        # chance to say so; when nothing can, the rules run exactly as before.
        chosen = self._tie_through_impasse_bus(tied, by_source)
        if chosen is not None:
            return chosen

        least = min(self._fatigue.get(c.bidder, 0.0) for c in contenders)
        # Float fatigue values are produced by repeated subtraction, so compare
        # against the noise they accumulate rather than for exact equality.
        freshest = [
            c for c in contenders if self._fatigue.get(c.bidder, 0.0) - least <= 1e-9
        ]
        if len(freshest) == 1:
            return freshest[0]
        return freshest[self._tick % len(freshest)]

    def _tie_through_impasse_bus(
        self, tied: tuple[str, ...], by_source: dict
    ) -> CognitiveCandidate | None:
        """Offer the tie to the architecture-wide impasse mechanism.

        Returns the candidate a handler chose, or ``None`` when nothing
        resolved it — in which case the local rules settle it. The workspace
        never blocks on this: a bus that is missing, misconfigured or slow
        must not cost a cognitive tick.
        """
        try:
            from core.cognition.impasse import Impasse, ImpasseType
            from core.cognition.substate import SubstateOutcome, get_impasse_bus

            substate = get_impasse_bus().raise_impasse(
                Impasse(ImpasseType.TIE, f"gw:{self._tick}", tied),
                organ="global_workspace",
                goal="broadcast one candidate",
                context={
                    "tick": self._tick,
                    "fatigue": {s: self._fatigue.get(s, 0.0) for s in tied},
                },
            )
        except Exception as exc:  # noqa: BLE001 - a tick is never worth a crash
            logger.debug("impasse bus unavailable for GW tie: %s", exc)
            return None
        resolution = substate.resolution
        if resolution is None or resolution.outcome is not SubstateOutcome.RESOLVED:
            return None
        return by_source.get(resolution.choice)

    def _fatigue_recovery(self) -> float:
        """Per-tick adaptation recovery, derived from the size of the field.

        This rate is not a tuning knob, and getting it wrong does not degrade
        the competition gracefully — it caps how many sources can share the
        broadcast *at all*.

        Adaptation here is a leaky integrator: a win adds ``g``
        (``_WINNER_FATIGUE``) and every tick sheds ``r``. A source is in
        equilibrium when what it accrues equals what it sheds, so if it wins a
        fraction ``f`` of ticks, ``g·f = r`` and its steady-state share is::

            f* = r / g

        A FIXED ``r`` therefore fixes the sustainable share of every source in
        the running, and the number of sources that can rotate is ``g/r`` no
        matter how many are actually bidding. With the constants this replaced
        (g=0.15, r=0.075) that number was exactly two.

        Measured, four sources bidding every tick at 0.90/0.88/0.86/0.84: the
        top two split the broadcast 12/12 in a strict a-b-a-b alternation and
        the other two won nothing in 24 ticks. The monopoly the previous fix
        removed had come back as a cartel of two, and it passed that fix's own
        regression test, which asked only for ``top_share < 0.75`` and two
        distinct winners — both true of a perfect duopoly. The top two leapfrog
        because while one is fatigued the other is fresh, and the fresh one
        still outbids everyone below it.

        Deriving ``r = g/n`` makes ``f* = 1/n``: the rotation widens to exactly
        as many sources as are genuinely competing, and the two boundary cases
        fall out rather than needing special cases. A lone source (n=1) recovers
        a full win's worth every tick and so is never silenced, and a large gap
        (urgent 0.99 vs idle 0.20) is untouched because 0.79 exceeds
        ``_MAX_FATIGUE``.

        ``n`` counts the sources bidding now, plus any still carrying
        adaptation from a recent win, so a source that skips a single tick is
        not written out of the field.
        """
        competitors = {c.bidder for c in self._candidates} | set(self._fatigue)
        return self._WINNER_FATIGUE / max(1, len(competitors))

    def _record_degradation(
        self,
        error: BaseException,
        *,
        phase: str,
        action: str,
        severity: Severity = "warning",
    ) -> None:
        summary = _error_summary(error)
        self._degraded_channels[phase] = summary
        self._degradation_events.append(
            {
                "tick": self._tick,
                "phase": phase,
                "severity": severity,
                "error": summary,
                "action": action,
            }
        )
        if len(self._degradation_events) > 50:
            self._degradation_events = self._degradation_events[-50:]
        _record_workspace_degradation(error, phase=phase, action=action, severity=severity)

    @property
    def history(self) -> HistoryBuffer:
        """Broadcast history. Bounded by construction — see HistoryBuffer.

        Callers can iterate and slice the retained broadcasts.
        """
        return self._history

    @history.setter
    def history(self, value: Iterable[Any]) -> None:
        # Assigning a plain list must not silently unbound the buffer.
        self._history = (
            value
            if isinstance(value, HistoryBuffer)
            else HistoryBuffer(self.max_history, value)
        )

    # ------------------------------------------------------------------
    # Submission API — called by subsystems every heartbeat tick
    # ------------------------------------------------------------------

    def observe_reserve_need(self, reserve: DriveReserve, *, resolution: float) -> tuple[float, int]:
        """Need accumulated since the last broadcast or an observed recovery."""
        observation, revision = self._reserve_observations.get(reserve.name, (None, 0))
        if reserve != observation:
            revision += 1
            self._reserve_observations[reserve.name] = (reserve, revision)
        baseline = self._attended_reserves.get(reserve.name)
        if baseline is None or baseline.capacity != reserve.capacity:
            return reserve.unmet, revision

        if reserve.level > baseline.level:
            # At exhaustion, rearm once the restored share itself could bid.
            # Smaller fluctuations remain part of the same depletion episode.
            if baseline.level > 0.0 or reserve.filled > resolution:
                self._attended_reserves[reserve.name] = reserve
            return 0.0, revision

        if reserve.level == 0.0 and baseline.level > 0.0:
            return 1.0, revision
        return (baseline.level - reserve.level) / reserve.capacity, revision

    def _unheard_reserve_bid(self, candidate: CognitiveCandidate) -> bool:
        reserve = candidate.drive_reserve
        if reserve is None:
            return True
        if self._reserve_observations.get(reserve.name) != (reserve, candidate.drive_reserve_revision):
            return False
        baseline = self._attended_reserves.get(reserve.name)
        return baseline is None or baseline.capacity != reserve.capacity or baseline.level > reserve.level

    async def publish(
        self,
        *,
        priority: float,
        source: str,
        payload: dict[str, Any],
        reason: str = "",
        content_type: ContentType = ContentType.UNKNOWN,
    ) -> bool:
        """Admit a structured signal through the canonical workspace gate.

        Older infrastructure producers publish structured work items. This
        adapter preserves that payload while routing the signal through the
        same inhibition and competition path as every native candidate.
        """
        normalized_source = " ".join(str(source or "").strip().split())[:160]
        if not normalized_source:
            raise ValueError("workspace signal source must be non-empty")
        if not isinstance(payload, dict):
            raise TypeError("workspace signal payload must be a dictionary")
        try:
            normalized_priority = float(priority)
        except (TypeError, ValueError) as exc:
            raise ValueError("workspace signal priority must be numeric") from exc
        if not math.isfinite(normalized_priority):
            raise ValueError("workspace signal priority must be finite")
        normalized_priority = max(0.0, min(1.0, normalized_priority))
        normalized_reason = " ".join(str(reason or "").strip().split())[:500]
        content = normalized_reason or f"Structured workspace signal from {normalized_source}"
        payload_json = json.dumps(payload, ensure_ascii=True, default=str, sort_keys=True)
        payload_bytes = payload_json.encode("utf-8")
        if len(payload_bytes) <= _MAX_STRUCTURED_SIGNAL_BYTES:
            preserved_payload: dict[str, Any] = json.loads(payload_json)
        else:
            preserved_payload = {
                "truncated": True,
                "original_bytes": len(payload_bytes),
                "sha256": hashlib.sha256(payload_bytes).hexdigest(),
                "preview": payload_json[:_MAX_STRUCTURED_SIGNAL_PREVIEW_CHARS],
            }
        metadata = {
            "schema": "aura.workspace.signal.v1",
            "reason": normalized_reason,
            "payload": preserved_payload,
        }
        return await self.submit(
            CognitiveCandidate(
                content=content,
                source=normalized_source,
                priority=normalized_priority,
                content_type=content_type,
                metadata=metadata,
            )
        )

    def _resolve_global_inhibition(self) -> InhibitionManager:
        manager = ServiceContainer.get("inhibition_manager", default=None)
        if manager is None:
            from core.resilience.inhibition_manager import get_inhibition_manager

            manager = get_inhibition_manager()
            ServiceContainer.register_instance(
                "inhibition_manager",
                manager,
                required=True,
                owner="core.resilience.inhibition_manager",
                registered_by="core.consciousness.global_workspace",
                required_for="workspace_candidate_admission",
                failure_policy="fail_closed",
            )
        check = getattr(manager, "is_inhibited", None)
        if not callable(check):
            raise TypeError("inhibition manager lacks callable is_inhibited")
        return cast("InhibitionManager", manager)

    async def _reject_for_inhibition_gate(
        self,
        candidate: CognitiveCandidate,
        *,
        phase: str,
        reason: str,
        error: BaseException | None = None,
        gate: str = "global_inhibition",
        retryable: bool = True,
        gate_instance_id: str | None = None,
    ) -> bool:
        if gate == "global_inhibition" and error is not None:
            self._inhibition_gate_ready = False
            self._last_inhibition_gate_reason = reason[:240]
        if error is not None:
            self._record_degradation(
                error,
                phase=phase,
                action="Rejected workspace candidate because global inhibition authority was unavailable",
                severity="degraded",
            )
        event = {
            "tick": self._tick,
            "candidate_source": candidate.source[:160],
            "gate": gate,
            "phase": phase,
            "reason": reason[:240],
            "retryable": retryable,
        }
        receipt = WorkspaceGateReceipt(
            cause="workspace_candidate_submission",
            candidate_source=candidate.source[:160],
            gate=gate,
            decision="rejected",
            reason=reason[:240],
            retryable=retryable,
            gate_instance_id=str(
                gate_instance_id
                if gate_instance_id is not None
                else getattr(self._global_inhibition, "instance_id", "") or ""
            )[:160],
            metadata={
                "tick": self._tick,
                "phase": phase,
                "lane": "workspace_candidate_admission",
                "content_type": candidate.content_type.name,
                "candidate_age_s": round(max(0.0, time.time() - candidate.submitted_at), 6),
            },
        )
        try:
            emitted = await asyncio.to_thread(_emit_workspace_gate_receipt, receipt)
            event["receipt_id"] = emitted.receipt_id
        except _WORKSPACE_RECOVERABLE_ERRORS as receipt_error:
            self._record_degradation(
                receipt_error,
                phase="global_inhibition_receipt",
                action="Rejected workspace candidate but gate receipt persistence failed",
                severity="critical",
            )
            event["receipt_error"] = _error_summary(receipt_error)
        self._gate_rejections.append(event)
        self._gate_rejections = self._gate_rejections[-50:]
        return False

    @staticmethod
    def _manager_instance_id(manager: Any) -> str:
        return str(getattr(manager, "instance_id", "") or "")[:160]

    @staticmethod
    async def _read_inhibition(
        check: Callable[[str], Awaitable[bool]], source: str, within_s: float
    ) -> bool:
        loop = asyncio.get_running_loop()
        expires_at = loop.time() + within_s
        async with asyncio.timeout_at(expires_at):
            inhibited = await check(source)
        if loop.time() >= expires_at:
            raise TimeoutError("inhibition decision arrived after its deadline")
        return inhibited

    async def _check_candidates_for_competition(
        self,
        candidates: list[CognitiveCandidate],
    ) -> list[CognitiveCandidate]:
        """Revalidate every bid immediately before selection.

        Submission approval is deliberately not a bearer token. Inhibition can
        change or the canonical manager can be replaced between submission and
        broadcast, so every pending candidate must pass the current instance.
        """

        if not candidates:
            return []
        try:
            manager = self._resolve_global_inhibition()
            check = getattr(manager, "is_inhibited", None)
            if not callable(check):
                raise TypeError("inhibition manager lacks callable is_inhibited")
            self._global_inhibition = manager
        except _WORKSPACE_RECOVERABLE_ERRORS as exc:
            for candidate in candidates:
                await self._reject_for_inhibition_gate(
                    candidate,
                    phase="global_inhibition_revalidation_lookup",
                    reason=f"gate_revalidation_lookup_failed:{type(exc).__qualname__}",
                    error=exc,
                )
            self._global_inhibition = None
            return []

        timeout = max(0.01, float(_INHIBITION_GATE_TIMEOUT_FLAG.value()))
        checks = [self._read_inhibition(check, candidate.source, timeout) for candidate in candidates]
        try:
            results = await asyncio.gather(*checks, return_exceptions=True)
        except asyncio.CancelledError as exc:
            for candidate in candidates:
                await asyncio.shield(
                    self._reject_for_inhibition_gate(
                        candidate,
                        phase="global_inhibition_revalidation_cancelled",
                        reason="gate_revalidation_cancelled:CancelledError",
                        error=exc,
                    )
                )
            self._candidates = []
            self._global_inhibition = None
            raise
        finally:
            # If scheduling failed, the untouched wrappers own no provider
            # coroutines. Scheduled checks unwind in their own tasks.
            for coroutine in checks:
                if inspect.getcoroutinestate(coroutine) == inspect.CORO_CREATED:
                    coroutine.close()

        accepted: list[CognitiveCandidate] = []
        gate_fault = False
        current_instance_id = self._manager_instance_id(manager)
        for candidate, result in zip(candidates, results, strict=True):
            if isinstance(result, BaseException):
                gate_fault = True
                await self._reject_for_inhibition_gate(
                    candidate,
                    phase="global_inhibition_revalidation",
                    reason=f"gate_revalidation_failed:{type(result).__qualname__}",
                    error=result,
                    gate_instance_id=current_instance_id,
                )
                continue
            if not isinstance(result, bool):
                gate_fault = True
                error = TypeError("inhibition manager returned a non-boolean decision")
                await self._reject_for_inhibition_gate(
                    candidate,
                    phase="global_inhibition_revalidation",
                    reason="gate_revalidation_failed:TypeError",
                    error=error,
                    gate_instance_id=current_instance_id,
                )
                continue
            if result:
                await self._reject_for_inhibition_gate(
                    candidate,
                    phase="global_inhibition_revalidation_policy",
                    reason="source_inhibited_before_competition",
                    gate_instance_id=current_instance_id,
                )
                continue
            candidate.gate_instance_id = current_instance_id
            candidate.gate_checked_at = time.time()
            accepted.append(candidate)

        if len(accepted) == len(candidates):
            self._inhibition_gate_ready = True
            self._last_inhibition_gate_reason = "healthy"
            for phase in _INHIBITION_GATE_DEGRADATION_PHASES:
                self._degraded_channels.pop(phase, None)
        elif gate_fault:
            self._global_inhibition = None
        return accepted

    async def submit(self, candidate: CognitiveCandidate) -> bool:
        """Submit a candidate for the next broadcast competition.
        Returns False if the source is currently inhibited.
        """
        if self._lock is None:
            self._lock = asyncio.Lock()
            
        async with self._lock:
            # Counted before any gate, because a source refused every time is
            # as dead a channel as one that never wins, and the two are told
            # apart by whether it ever got in.
            offered = str(getattr(candidate, "source", "") or "")
            self._bids_by_source[offered] = self._bids_by_source.get(offered, 0) + 1
            if not self._unheard_reserve_bid(candidate):
                return False

            # Check internal inhibition
            if candidate.source in self._inhibited and self._inhibited[candidate.source] > 0:
                logger.debug("GW: %s is internal-inhibited (%d ticks)", candidate.source, self._inhibited[candidate.source])
                return await self._reject_for_inhibition_gate(
                    candidate,
                    phase="workspace_refractory_policy",
                    reason="source_in_refractory_period",
                    gate="workspace_refractory",
                    gate_instance_id="global_workspace",
                )
                
            # Check global inhibition
            if self._global_inhibition is None:
                try:
                    self._global_inhibition = self._resolve_global_inhibition()
                except _WORKSPACE_RECOVERABLE_ERRORS as exc:
                    return await self._reject_for_inhibition_gate(
                        candidate,
                        phase="global_inhibition_lookup",
                        reason=f"gate_lookup_failed:{type(exc).__qualname__}",
                        error=exc,
                    )
            try:
                gate_timeout = max(0.01, float(_INHIBITION_GATE_TIMEOUT_FLAG.value()))
                inhibited = await self._read_inhibition(
                    self._global_inhibition.is_inhibited, candidate.source, gate_timeout
                )
            except asyncio.CancelledError as exc:
                await asyncio.shield(
                    self._reject_for_inhibition_gate(
                        candidate,
                        phase="global_inhibition_check_cancelled",
                        reason="gate_check_cancelled:CancelledError",
                        error=exc,
                    )
                )
                self._global_inhibition = None
                raise
            except _WORKSPACE_RECOVERABLE_ERRORS as exc:
                rejected = await self._reject_for_inhibition_gate(
                    candidate,
                    phase="global_inhibition_check",
                    reason=f"gate_check_failed:{type(exc).__qualname__}",
                    error=exc,
                )
                self._global_inhibition = None
                return rejected
            if not isinstance(inhibited, bool):
                decision_error = TypeError(
                    "inhibition manager returned a non-boolean decision"
                )
                rejected = await self._reject_for_inhibition_gate(
                    candidate,
                    phase="global_inhibition_check",
                    reason="gate_check_failed:TypeError",
                    error=decision_error,
                )
                self._global_inhibition = None
                return rejected
            if inhibited:
                logger.debug("GW: %s is GLOBAL-inhibited", candidate.source)
                return await self._reject_for_inhibition_gate(
                    candidate,
                    phase="global_inhibition_policy",
                    reason="source_inhibited",
                )
            if not self._unheard_reserve_bid(candidate):
                return False
            self._inhibition_gate_ready = True
            self._last_inhibition_gate_reason = "healthy"
            for phase in _INHIBITION_GATE_DEGRADATION_PHASES:
                self._degraded_channels.pop(phase, None)
            candidate.gate_instance_id = self._manager_instance_id(self._global_inhibition)
            candidate.gate_checked_at = time.time()
            
            # Φ-aware priority boost: high integration → higher salience
            if self._current_phi > 0.1:
                phi_boost = min(self._PHI_PRIORITY_BOOST, self._current_phi * 0.1)
                # Fix Issue 68: Don't mutate candidate.priority; use focus_bias instead
                candidate.focus_bias = min(1.0, candidate.focus_bias + phi_boost)
            
            # Replace any existing candidate from same source (only one bid per source).
            # Done BEFORE the flood check so a source updating its own bid never counts
            # as new pressure and never gets spuriously dropped.
            self._candidates = [c for c in self._candidates if c.source != candidate.source]

            # --- Seizure Guard (Phase 23.5) + salience-ranked backpressure ---
            if len(self._candidates) >= self._MAX_CANDIDATES:
                # The workspace is full. Rather than blanket-drop every new bid (which
                # let a flood of low-salience submissions lock out a genuinely urgent
                # one that arrives later), keep the N *most salient* bids: evict the
                # weakest queued candidate iff the incoming one outranks it. A valid,
                # high-priority candidate is never dropped just for arriving late.
                weakest = min(self._candidates, key=lambda c: c.effective_priority)
                incoming = candidate.effective_priority

                replacement_threshold = (
                    weakest.effective_priority + self._SEIZURE_REPLACEMENT_MARGIN
                )
                if incoming <= replacement_threshold:
                    # Incoming really is the least important — drop it and signal flood.
                    logger.warning(
                        "[SEIZURE GUARD] GlobalWorkspace FLOODED (%d); dropping lowest bid %s "
                        "(%.3f ≤ replacement threshold %.3f).",
                        len(self._candidates), candidate.source, incoming, replacement_threshold,
                    )
                    self._signal_neural_flood(candidate.source)
                    return await self._reject_for_inhibition_gate(
                        candidate,
                        phase="workspace_capacity_policy",
                        reason="workspace_capacity_rejected",
                        gate="workspace_capacity",
                        gate_instance_id="global_workspace",
                    )

                # Incoming outranks the weakest → evict the weakest, admit the incoming.
                logger.warning(
                    "[SEIZURE GUARD] GlobalWorkspace FLOODED (%d); evicting weakest %s (%.3f) for %s (%.3f).",
                    len(self._candidates), weakest.source, weakest.effective_priority,
                    candidate.source, incoming,
                )
                self._candidates = [c for c in self._candidates if c is not weakest]
                self._signal_neural_flood(weakest.source)
                await self._reject_for_inhibition_gate(
                    weakest,
                    phase="workspace_capacity_policy",
                    reason="workspace_capacity_evicted",
                    gate="workspace_capacity",
                    gate_instance_id="global_workspace",
                )

            self._candidates.append(candidate)
            return True

    def _signal_neural_flood(self, dropped_source: str) -> None:
        """Broadcast a workspace-flood tension reflex via the mycelial network.

        Fired whenever backpressure has to drop a bid (the incoming one or an evicted
        weakest one). Best-effort: a missing/erroring mycelium never blocks competition.
        """
        try:
            mycelium = ServiceContainer.get("mycelial_network", default=None)
            if mycelium:
                # Thicken the visual noise while preserving network ownership.
                mycelium.set_hypha_strength("consciousness", "workspace", 10.0)
                get_task_tracker().create_task(
                    mycelium.emit_reflex("NEURAL_FLOOD", {"source": dropped_source})
                )
        except _WORKSPACE_RECOVERABLE_ERRORS as _e:
            self._record_degradation(
                _e,
                phase="seizure_guard_reflex",
                action="Dropped flooded workspace bid and skipped mycelial flood reflex",
                severity="warning",
            )
            logger.debug("GW seizure guard reflex failed after dropping bid: %s", _e)

    # ------------------------------------------------------------------
    # Processor registration — subsystems register to receive broadcasts
    # ------------------------------------------------------------------

    def register_processor(self, fn: ProcessorFn) -> None:
        """Register a coroutine function to be called when a winner is broadcast."""
        self._processors.append(fn)

    def subscribe(self, fn: ProcessorFn) -> None:
        """Alias for register_processor to support AgencyCore subscriptions."""
        self.register_processor(fn)

    # ------------------------------------------------------------------
    # Competition — called once per heartbeat tick
    # ------------------------------------------------------------------

    async def run_competition(self) -> CognitiveCandidate | None:
        """Run the competitive selection. Returns the winner (or None if no candidates).
        Inhibits losers and broadcasts winner to all registered processors.
        """
        self._tick += 1

        if self._lock is None:
            self._lock = asyncio.Lock()

        # Mycelial Pulse (Proof of Life for Workspace)
        _pulse_the_mycelium(
            self=self,
        )

        async with self._lock:
            # Decay inhibition counters before a possible somatic submission so
            # the synthetic source follows the same refractory policy as every
            # other producer.
            self._inhibited = {
                src: count - 1
                for src, count in self._inhibited.items()
                if count > 1
            }
            # Adaptation recovers whether or not the source bid this tick.
            recovery = self._fatigue_recovery()
            self._fatigue = {
                src: value - recovery
                for src, value in self._fatigue.items()
                if value - recovery > 1e-9
            }
            pending_count = len(self._candidates)
            inhibited_sources = set(self._inhibited)

        try:
            impulse = self._somatic_noise.maybe_generate(
                tick=self._tick,
                candidate_count=pending_count,
                inhibited_sources=inhibited_sources,
            )
            if impulse is not None:
                await self.submit(
                    CognitiveCandidate(
                        content=impulse.content,
                        source="somatic_noise",
                        priority=impulse.priority,
                        content_type=impulse.content_type,
                        affect_weight=0.05,
                        focus_bias=0.0,
                    )
                )
        except asyncio.CancelledError:
            raise
        except _WORKSPACE_RECOVERABLE_ERRORS as exc:
            self._record_degradation(
                exc,
                phase="somatic_noise",
                action="Skipped stochastic somatic impulse and continued workspace competition",
                severity="warning",
            )

        async with self._lock:
            if not self._candidates:
                return None

            eligible = await self._check_candidates_for_competition(
                list(self._candidates)
            )
            self._candidates = [candidate for candidate in eligible if self._unheard_reserve_bid(candidate)]
            if not self._candidates:
                return None

            # Sort by effective priority MINUS adaptation, so the coalition
            # that just held the workspace has to out-bid the field by more
            # than its fatigue to hold it again.
            # One instant for the whole competition. Read once, before any
            # comparison, so every candidate is aged against the same moment
            # and the sort key cannot change while the sort is running.
            decided_at = time.time()

            # Frozen before sorting, and the sort reads the frozen value. A
            # key function that calls the clock is not a key function.
            scores = _bids(self._candidates, self._fatigue, decided_at)
            self._candidates.sort(key=lambda c: scores[id(c)], reverse=True)
            winner = self._candidates[0]
            losers = self._candidates[1:]

            # What nearly won, kept rather than thrown away. The record below
            # keeps the losers' source names and nothing about how close they
            # came, so a source that came within a hair fifty times looked
            # exactly like one that was never in it — and nothing could know
            # she had been holding something.
            # See core/affect/containment.py.
            try:
                from core.affect.containment import get_containment_ledger

                get_containment_ledger().competition(
                    winner.source, {c.source: scores[id(c)] for c in self._candidates}
                )
            except (ImportError, AttributeError, KeyError, TypeError, ValueError) as exc:
                # A missing reader keeps no pressure, which is the same
                # outcome as her never having held anything back.
                logger.debug(
                    "containment did not record this competition (%s: %s)", type(exc).__name__, exc
                )

            # Soar's tie impasse: several candidates that nothing actually
            # discriminates. Taking [0] resolves it silently, and until now
            # nothing recorded that the choice had been arbitrary.
            #
            # Testing for EXACT equality finds nothing, and the reason matters
            # more than the tie would have. effective_priority multiplies base
            # salience by (1 - 0.03·age) inside the recency window, so four
            # sources bidding an identical 0.70 came out ~2e-6 apart purely
            # from being submitted microseconds apart: measured over 12 ticks
            # of four identical bids, exact ties were 0 of 12. The workspace
            # was settling those decisions by sub-microsecond arrival time
            # while presenting it as a priority difference, which is strictly
            # worse than a visible tie because it looks principled.
            #
            # So the comparison is against the noise floor that mechanism
            # creates rather than against zero. Two candidates of identical
            # salience submitted `spread` seconds apart differ by at most
            # 0.03·spread, and base salience is clamped to 1.0, so that bounds
            # the whole timing artefact. Anything closer than that is a tie in
            # substance whatever the float says.
            if losers:
                # A tie is a fact about the BIDS, not about the scheduler.
                #
                # The floor used to be 0.03 x the wall-clock span between the
                # first and last submission, so how far apart two priorities
                # had to be before they counted as different was set by
                # whatever else the OS had been doing. A garbage collection
                # between two submits widened it; a quiet moment narrowed it.
                # Measured: the "three genuinely different bids" regression
                # passed about half the time, and which half depended on
                # thread timing rather than on anything cognitive.
                #
                # So the comparison is on cognitive priority — salience,
                # affect, focus, alignment, fatigue — with recency left out.
                # Recency is a real factor and it still decides the winner
                # above; what it must not do is decide whether a difference
                # EXISTS. The floor is the float resolution of that
                # comparison and nothing else.
                def _cognitive(candidate: CognitiveCandidate) -> float:
                    return candidate.cognitive_priority - self._fatigue.get(
                        candidate.bidder, 0.0
                    )

                cognitive = {id(c): _cognitive(c) for c in self._candidates}
                top_cognitive = max(cognitive.values())
                tied = tuple(
                    sorted(
                        c.source
                        for c in self._candidates
                        if top_cognitive - cognitive[id(c)] <= _TIE_RESOLUTION
                    )
                )
                if len(tied) > 1:
                    self._tie_impasses += 1
                    self._last_tie = tied
                    # What the tie was decided on, kept so a reader does not
                    # have to reconstruct it. Reconstruction was wrong: the
                    # fatigue map recovers earlier in this same call, so a
                    # snapshot taken before run_competition names different
                    # numbers than the ones actually compared.
                    self._last_tie_values = {
                        c.source: round(cognitive[id(c)], 12)
                        for c in self._candidates
                    }
                    logger.debug(
                        "GW tie impasse: %d sources within %.3g of each other on "
                        "cognitive priority %s",
                        len(tied),
                        _TIE_RESOLUTION,
                        tied,
                    )
                    winner = self._resolve_tie(tied)
                    losers = [c for c in self._candidates if c is not winner]

            # Adaptation on the winner, not exclusion of the losers.
            #
            # This used to inhibit every LOSER for a tick, and inhibition is
            # checked in submit(), so the sources that had just lost could not
            # bid on the next tick — leaving the winner unopposed, winning
            # again, and inhibiting them again. Measured: four sources bidding
            # every tick at 0.90 / 0.88 / 0.86 / 0.84 gave the top source 24
            # wins out of 24 while the other three were refused half their
            # submissions. A two-point priority difference bought a permanent
            # monopoly of the broadcast — the exact thing the class docstring
            # says this prevents ("stops the same subsystem from dominating
            # every cycle and forces genuine competition").
            #
            # Hard-inhibiting the WINNER instead is worse in a subtler way. It
            # was tried and measured: an urgent source at 0.99 and an idle one
            # at 0.20 then alternated 50/50, because a hard block ignores how
            # much stronger the bid was, and a source bidding ALONE won only
            # half its ticks — silence with nothing else to attend to.
            #
            # So the recent winner is FATIGUED rather than excluded: its
            # effective priority is reduced for a few ticks and recovers. This
            # is spike-frequency adaptation, the mechanism the biology actually
            # uses for the same job. Near-equal sources rotate, a genuinely
            # urgent source still outbids a weak one through the penalty, and a
            # lone source keeps the workspace because nothing outbids it.
            self._fatigue[winner.bidder] = min(
                self._MAX_FATIGUE,
                self._fatigue.get(winner.bidder, 0.0) + self._WINNER_FATIGUE,
            )

            # Clear candidate pool
            self._candidates = []

            # Record
            record = BroadcastRecord(
                winner=winner,
                losers=[loser.source for loser in losers]
            )
            # No manual truncation: the buffer enforces its own bound, so it
            # holds for every writer rather than only for the ones that
            # remember to check.
            self._history.append(record)
            self._broadcast_sequence += 1
            sequence = self._broadcast_sequence

            self.last_winner = winner
            if winner.drive_reserve is not None:
                self._attended_reserves[winner.drive_reserve.name] = winner.drive_reserve
            self.last_winner_priority = winner.priority_at(decided_at)
            if winner is not None:
                name = str(getattr(winner, "source", "") or "")
                self._wins_by_source[name] = self._wins_by_source.get(name, 0) + 1
                from .global_workspace_supply import bid_parts, supplied_shares

                for organ, share in supplied_shares(bid_parts(winner, decided_at)[0]).items():
                    self._supplied_by_organ[organ] = self._supplied_by_organ.get(organ, 0.0) + share
                # Her own state reaching the broadcast is the run ending, which
                # is what takes the lent priority back. A loan that survived
                # being spent would keep paying itself.
                # See core/social/civility.py.
                if getattr(winner, "content_type", None) in (
                    ContentType.AFFECTIVE, ContentType.SOMATIC
                ):
                    try:
                        from core.social.civility import get_civility_ledger

                        get_civility_ledger().said_it()
                    except (AttributeError, ImportError, TypeError, ValueError) as exc:
                        logger.debug(
                            "civility did not record that she said it (%s: %s)",
                            type(exc).__name__,
                            exc,
                        )

        # --- Peripheral Awareness (Attention/Consciousness Dissociation) ---
        # Feed losers into the peripheral field so content that didn't win
        # broadcast can still be phenomenally present at low intensity.
        try:
            from core.consciousness.peripheral_awareness import get_peripheral_awareness_engine
            all_candidates_data = [
                {"source": winner.source, "priority": winner.effective_priority, "content": str(winner.content)[:200]}
            ] + [
                {"source": loser.source, "priority": loser.effective_priority, "content": str(loser.content)[:200]}
                for loser in losers
            ]
            get_peripheral_awareness_engine().process_workspace_results(
                winner_source=winner.source,
                all_candidates=all_candidates_data,
            )
        except _WORKSPACE_RECOVERABLE_ERRORS as _pa_exc:
            self._record_degradation(
                _pa_exc,
                phase="peripheral_awareness",
                action="Retained broadcast winner and skipped peripheral awareness side-feed",
                severity="warning",
            )
            logger.debug("GW peripheral awareness feed skipped: %s", _pa_exc)

        try:
            from core.unity import get_unity_runtime

            get_unity_runtime().record_workspace_competition(winner, losers)
        except _WORKSPACE_RECOVERABLE_ERRORS as exc:
            self._record_degradation(
                exc,
                phase="unity_runtime",
                action="Retained broadcast record and skipped unity workspace frame",
                severity="warning",
            )
            logger.debug("GW unity workspace frame skipped: %s", exc)

        # --- Ignition Detection ---
        # How far the winner is from the threshold, in both directions. The
        # level was the priority divided by the threshold and clipped at one,
        # so every winner at or above six tenths read exactly one — and since
        # something usually bids above that, this was 1.0 on every turn of
        # every session and stopped being a reading of anything. Affect takes
        # it as arousal and the state schema reads it as a domain column;
        # both were handed a constant.
        #
        # Half at the threshold, one when the winner could not have been
        # stronger, zero when nothing was competing. `ignited` is unchanged: it
        # is still whether the winner cleared the bar.
        winner_priority = winner.effective_priority
        ignition = _ignition_level(winner_priority, self._IGNITION_THRESHOLD)
        self.ignition_level = ignition
        was_ignited = self.ignited
        self.ignited = _stood_out(
            winner_priority,
            list(self._recent_winner_priorities),
            self._IGNITION_THRESHOLD,
        )
        self._recent_winner_priorities.append(float(winner_priority))
        
        if self.ignited and not was_ignited:
            self._ignition_count += 1
            logger.info(
                "GW IGNITION #%d: source=%s, priority=%.3f, phi=%.4f",
                self._ignition_count, winner.source, winner_priority, self._current_phi,
            )

            # ── Theory Arbitration: GWT predicts broadcast improves accessibility ──
            try:
                from core.consciousness.theory_arbitration import get_theory_arbitration
                arb = get_theory_arbitration()
                event_id = f"gw_ignition_{self._ignition_count}"
                arb.log_prediction(
                    theory="gwt",
                    event_id=event_id,
                    prediction="broadcast_improves_coherence",
                    confidence=min(1.0, winner_priority),
                )
                # IIT counter-prediction: integration matters more than broadcast
                arb.log_prediction(
                    theory="iit_4_0",
                    event_id=event_id,
                    prediction="phi_determines_coherence_not_broadcast",
                    confidence=0.6,
                )
            except _WORKSPACE_RECOVERABLE_ERRORS as exc:
                self._record_degradation(
                    exc,
                    phase="theory_arbitration",
                    action="Recorded ignition locally and skipped theory arbitration prediction feed",
                    severity="warning",
                )
                logger.debug("GW theory arbitration feed skipped: %s", exc)

        # 4. Neural Feed Transparency (Phase 13)
        try:
            from core.thought_stream import get_emitter
            emitter = get_emitter()
            if emitter:
                reserve = winner.drive_reserve
                content = (
                    reserve.attention_report() if reserve is not None
                    else f"Winner: {winner.source} | Content: {winner.content[:100]}"
                )
                emitter.emit(
                    title="Neural Competition",
                    content=content,
                    level="info",
                    metadata={
                        "tick": self._tick,
                        "winner_priority": round(winner.effective_priority, 3),
                        "losers": [loser.source for loser in losers[:3]]
                    }
                )
        except _WORKSPACE_RECOVERABLE_ERRORS as e:
            self._record_degradation(
                e,
                phase="thought_stream",
                action="Retained winner and skipped Neural Feed transparency event",
                severity="warning",
            )
            logger.debug("Failed to emit Neural Feed match: %s", e)

        # Update attention schema with winner (outside lock)
        if self.attention_schema:
            try:
                await self.attention_schema.set_focus(
                    content=winner.content,
                    source=winner.source,
                    priority=winner.effective_priority,
                )
            except _WORKSPACE_RECOVERABLE_ERRORS as exc:
                self._record_degradation(
                    exc,
                    phase="attention_schema",
                    action="Retained broadcast winner and skipped attention-schema focus update",
                    severity="warning",
                )

        # Broadcast to all registered processors (outside lock, concurrent)
        processors = tuple(self._processors)
        if processors:
            event = BroadcastEvent(winners=[winner], timestamp=time.time())
            results = await asyncio.gather(
                *(self._safe_call(proc, event) for proc in processors),
                return_exceptions=True,
            )
            reach = BroadcastReach(
                sequence, event.timestamp, ignition, len(processors),
                tuple(result for result in results if isinstance(result, BroadcastEffect)),
            )
            if self._last_broadcast_reach is None or self._last_broadcast_reach.sequence < sequence:
                self._last_broadcast_reach = reach

        logger.debug(
            "GW tick %d: winner='%s' (pri=%.2f), inhibited=%s",
            self._tick, winner.source, winner.effective_priority, list(self._inhibited.keys())
        )
        return winner

    async def _safe_call(
        self,
        fn: ProcessorFn,
        event: BroadcastEvent | CognitiveCandidate,
    ) -> Any:
        try:
            # Handle both legacy single-candidate and new broadcast-event formats
            result = fn(event)
            return await result if inspect.isawaitable(result) else result
        except _WORKSPACE_RECOVERABLE_ERRORS as e:
            processor_name = getattr(fn, "__qualname__", getattr(fn, "__name__", fn.__class__.__name__))
            self._processor_failures[processor_name] = self._processor_failures.get(processor_name, 0) + 1
            self._record_degradation(
                e,
                phase="processor_broadcast",
                action=f"Isolated processor {processor_name} failure and continued remaining broadcasts",
                severity="warning",
            )
            logger.error("GW processor error: %s", e)

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def wins_by_source(self) -> dict[str, int]:
        """How many broadcasts each source has won since boot."""
        return dict(self._wins_by_source)

    def supplied_by_organ(self) -> dict[str, float]:
        """How much of the winning bids each organ has supplied since boot, in wins' worth."""
        return dict(getattr(self, "_supplied_by_organ", {}))

    def get_snapshot(self) -> dict[str, Any]:
        last = self.last_winner
        return {
            "tick": self._tick,
            "last_winner": last.source if last else None,
            "last_content": last.content[:80] if last else None,
            "last_content_type": getattr(getattr(last, "content_type", None), "name", None) if last else None,
            "last_priority": round(self.last_winner_priority, 3) if last else 0.0,
            "pending_candidates": len(self._candidates),
            "inhibited_sources": list(self._inhibited.keys()),
            # Decisions that were settled by list order rather than by any
            # preference. Reported because the rate is the diagnostic: winners
            # alone cannot show that the choice was arbitrary.
            "tie_impasses": self._tie_impasses,
            "last_tie_values": dict(self._last_tie_values),
            "last_tie": list(self._last_tie),
            "fatigue_recovery_rate": round(self._fatigue_recovery(), 5),
            "broadcast_history_len": len(self._history),
            "bids_by_source": dict(sorted(self._bids_by_source.items())),
            "wins_by_source": dict(sorted(self._wins_by_source.items())),
            "sources_that_never_won": sorted(
                name for name in self._bids_by_source if name not in self._wins_by_source
            ),
            "ignition_level": round(self.ignition_level, 3),
            "ignited": self.ignited,
            "ignition_count": self._ignition_count,
            "phi": round(self._current_phi, 4),
            "degraded_channels": dict(self._degraded_channels),
            "recent_degradations": list(self._degradation_events[-5:]),
            "processor_failures": dict(self._processor_failures),
            "inhibition_gate": {
                "ready": self._inhibition_gate_ready,
                "reason": self._last_inhibition_gate_reason,
                "instance_id": str(
                    getattr(self._global_inhibition, "instance_id", "") or ""
                ),
                "rejection_count": len(self._gate_rejections),
                "recent_rejections": list(self._gate_rejections[-5:]),
            },
            "somatic_noise": {
                "enabled": self._somatic_noise.enabled,
                "rate": self._somatic_noise.rate,
                "injected_count": self._somatic_noise.injected_count,
                "last_reason": self._somatic_noise.last_impulse.reason if self._somatic_noise.last_impulse else None,
            },
        }

    def is_alive(self) -> bool:
        return True

    def is_ready(self) -> bool:
        from core.runtime.service_access import optional_service

        manager = self._global_inhibition or optional_service(
            "inhibition_manager", default=None
        )
        if manager is None or not callable(getattr(manager, "is_inhibited", None)):
            return False
        manager_ready = getattr(manager, "is_ready", None)
        if callable(manager_ready):
            try:
                if not bool(manager_ready()):
                    return False
            # not a failure: an inhibition manager that will not answer is not inhibiting.
            except _WORKSPACE_RECOVERABLE_ERRORS:
                return False
        return bool(
            self._last_inhibition_gate_reason in {"not_checked", "healthy"}
            and not (_INHIBITION_GATE_DEGRADATION_PHASES & self._degraded_channels.keys())
            and "global_inhibition_receipt" not in self._degraded_channels
        )

    def get_status(self) -> dict[str, Any]:
        snapshot = self.get_snapshot()
        snapshot["alive"] = self.is_alive()
        snapshot["ready"] = self.is_ready()
        snapshot["lane"] = "workspace_candidate_admission"
        return snapshot

    def update_phi(self, phi: float) -> None:
        """Update the current Φ value from the LiquidSubstrate.
        Called by the heartbeat or consciousness system each tick.
        """
        self._current_phi = max(0.0, float(phi))

    def is_ignited(self) -> bool:
        """Whether the workspace is currently in an ignited state."""
        return self.ignited

    def latest_broadcast_reach(self) -> BroadcastReach | None:
        """Read the latest completed broadcast and its per-event evidence."""
        return self._last_broadcast_reach

    def get_ignition_level(self) -> float:
        """Current ignition intensity (0.0-1.0)."""
        return self.ignition_level

    def get_last_n_winners(self, n: int = 5) -> list[dict[str, Any]]:
        return [
            {
                "winner": r.winner.source,
                "content": r.winner.content[:60],
                "losers": r.losers,
                "timestamp": r.timestamp,
            }
            for r in self._history[-n:]
        ]

    def get_competing_coalitions(self, n: int = 3) -> list[dict[str, Any]]:
        """The live competition, strongest first — read-only and bounded.

        This is the GWT→RLC coupling surface: pending candidates (not yet
        broadcast) rendered so deep deliberation can take the mind's actual
        competing coalitions as typed thought-slot seeds.
        """
        rows: list[dict[str, Any]] = []
        for candidate in sorted(
            list(self._candidates),
            key=lambda c: c.effective_priority,
            reverse=True,
        )[: max(0, int(n))]:
            rows.append(
                {
                    "source": candidate.source,
                    "content": candidate.content[:400],
                    "priority": round(candidate.effective_priority, 4),
                    "content_type": getattr(
                        candidate.content_type, "name", str(candidate.content_type)
                    ),
                }
            )
        return rows

    def get_context_stream(self, n: int = 5) -> str:
        """Return a formatted string of the last N winners for prompt injection."""
        winners = self.get_last_n_winners(n)
        if not winners:
            return ""
        
        lines = []
        for w in winners:
            lines.append(f"- [{w['winner']}] {w['content']}")
        return "\n".join(lines)
