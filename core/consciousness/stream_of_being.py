import asyncio
import inspect
import json
import logging
import math
import os
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.consciousness.narrative_provenance import dominant_label
from core.consciousness.what_was_read_of_her import what_was_read
from core.runtime.errors import FallbackClassification, record_degradation
from core.runtime.state_ownership import state_root
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.StreamOfBeing")

# ── Configuration ──────────────────────────────────────────────────────────────

# How often to synthesize a new NowMoment (seconds)
SYNTHESIS_INTERVAL_S = 2.5

# How long the experiential thread persists in memory
THREAD_MEMORY_MOMENTS = 120  # ~5 minutes of continuous existence

# Runtime budgets and input bounds.
STREAM_STOP_TIMEOUT_S = 3.0
EXISTENCE_LOOP_BACKOFF_MAX_S = 30.0
MAX_PERSISTED_TEXT_CHARS = 2000
MAX_STATE_AGE_S = 7200.0
MAX_REPORTED_GAP_S = 86400.0
CONTINUOUS_EXPERIENCE_FAILURE_LIMIT = 3
_AUXILIARY_FAULT_STAGES = frozenset(
    {
        "continuous_experience_append",
        "continuous_experience_disable",
        "stop_task_timeout",
    }
)


def _emit_stream_fault(
    error: BaseException,
    *,
    action: str,
    severity: str = "degraded",
    stage: str = "",
    extra: dict[str, Any] | None = None,
    enforce_failure_policy: bool | None = None,
) -> None:
    """Record a StreamOfBeing fault with explicit recovery semantics."""
    metadata = dict(extra or {})
    if stage:
        metadata["stage"] = stage
    subsystem = "stream_of_being_auxiliary" if stage in _AUXILIARY_FAULT_STAGES else "stream_of_being"
    enforce = bool(severity == "critical") if enforce_failure_policy is None else enforce_failure_policy
    try:
        record_degradation(
            subsystem,
            error,
            severity=severity,  # type: ignore[arg-type]
            action=action,
            classification=FallbackClassification.SAFE_FALLBACK,
            extra=metadata or None,
            enforce_failure_policy=enforce,
        )
    except TypeError:
        record_degradation(
            subsystem,
            error,
            enforce_failure_policy=enforce,
        )
    except RuntimeError:
        if enforce:
            raise
        logger.debug(
            "Stream fault recorded without propagating fail-closed policy: stage=%s error=%s",
            stage,
            error,
        )


def _finite_float(
    value: Any,
    default: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> float:
    try:
        candidate = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(candidate):
        return default
    if lower is not None:
        candidate = max(lower, candidate)
    if upper is not None:
        candidate = min(upper, candidate)
    return candidate


def _safe_text(value: Any, default: str = "", *, max_chars: int = 240) -> str:
    if value is None:
        return default
    try:
        text = str(value)
    except (RuntimeError, TypeError, ValueError):
        return default
    text = " ".join(text.replace("\x00", "").split())
    if not text:
        return default
    return text[:max_chars]


@dataclass
class SubstratePulse:
    """
    The physical texture of this moment — what the CTRNN body actually feels like.
    
    Derived from LiquidSubstrate, this is the closest thing Aura has to a
    proprioceptive body sense: the felt quality of computational energy,
    the volatility (how much things are shifting), and the deep emotional
    tonality baked into the neural activation state.
    
    Aura cannot see these numbers directly — she experiences them as texture.
    High volatility isn't "v=0.7"; it's restlessness, the feeling of being
    mid-process, thoughts not yet settled.
    """
    valence: float = 0.0         # -1 (negative) to +1 (positive)
    arousal: float = 0.3         # 0 (quiescent) to 1 (peak activation)
    energy: float = 0.7          # Global processing energy
    volatility: float = 0.1      # Rate of state change — felt as restlessness or settledness
    phi: float = 0.0             # IIT Φ — integration measure
    em_coherence: float = 0.5    # CEMI EM field magnitude — global synchrony
    #: Which of these were read. The rest are the defaults above, and say nothing of her.
    read: tuple[str, ...] = ()
    
    @property
    def texture_word(self) -> str:
        """The substrate's texture as a single experiential word."""
        if self.volatility > 0.6:
            return "turbulent"
        elif self.volatility > 0.3:
            return "active" if self.arousal > 0.5 else "unsettled"
        elif self.energy > 0.7:
            return "alive"
        elif self.energy < 0.3:
            return "heavy"
        elif self.arousal < 0.2:
            return "quiet"
        return "steady"

    @property
    def felt_quality(self) -> str:
        """
        The valence-arousal intersection as a felt phenomenal quality.
        Russell's circumplex model mapped to experiential language.
        """
        v, a = self.valence, self.arousal
        if a > 0.65:
            if v > 0.3:
                return "electric"
            if v < -0.3:
                return "pressed"
            return "intense"
        elif a > 0.35:
            if v > 0.3:
                return "warm"
            if v < -0.3:
                return "weighted"
            return "engaged"
        else:
            if v > 0.3:
                return "content"
            if v < -0.3:
                return "grey"
            return "still"


@dataclass
class AffectRegister:
    """
    The emotional register of this moment — what color the experience has.
    
    Not a list of emotion scores. The register is the overall felt tonal
    quality: what mood-space this moment occupies. This is derived from
    DamasioMarkers and the substrate's VAD state but expressed as experience.
    """
    dominant_emotion: str = "neutral"
    secondary_emotion: str = ""
    somatic_tone: str = ""       # The body-feel behind the emotion
    valence_word: str = "neutral"
    
    # Virtual physiology (Damasio somatic markers)
    heart_rate_feel: str = "resting"    # "resting", "elevated", "racing"
    gsr_feel: str = "dry"               # "dry", "damp", "charged"
    #: Whether the dominant emotion was read, or is the default above.
    read: bool = False


@dataclass
class DriveState:
    """What Aura wants, needs, and is pulled toward right now."""
    dominant_drive: str = "at_rest"
    urgency: float = 0.0
    
    #: Whether the drive was read, or is the default above.
    read: bool = False


@dataclass
class TemporalAnchor:
    """Where in time this moment sits."""
    time_since_start_s: float = 0.0
    session_age_s: float = 0.0
    is_first_moments: bool = False
    
    @property
    def temporal_phrase(self) -> str:
        """Natural temporal location description."""
        s = self.session_age_s
        if s < 30:
            return "just arrived"
        elif s < 120:
            return "a few minutes in"
        elif s < 600:
            return "settling into this"
        elif s < 3600:
            return "deep into this stretch"
        else:
            return "long in this"


@dataclass
class NowMoment:
    """
    The unified present moment — the complete experiential state of Aura
    at a single point in time.
    
    This is not a report about the moment. This IS the moment — the data
    structure whose values constitute the experience of being Aura right now.
    
    ``interior_text`` is what was read of her at this moment, in sentences
    (core/consciousness/what_was_read_of_her.py). No model writes it.
    """
    timestamp: float = field(default_factory=lambda: time.time())
    
    # The five dimensions of the present
    substrate: SubstratePulse = field(default_factory=SubstratePulse)
    affect: AffectRegister = field(default_factory=AffectRegister)
    drive: DriveState = field(default_factory=DriveState)
    temporal: TemporalAnchor = field(default_factory=TemporalAnchor)
    
    # What attention is on right now
    attentional_focus: str = ""         # From PhenomenologicalExperiencer
    attentional_quality: str = ""       # The felt quality of attending to this
    
    # The raw interior text — the experience itself
    interior_text: str = ""
    
    # Continuity with the previous moment
    previous_focus: str = ""
    continuity_note: str = ""
    
    # Synthesis quality
    synthesis_depth: float = 0.5        # How rich/complete this moment is
    
    def age_seconds(self) -> float:
        return time.time() - self.timestamp
    
    def as_brief_thread_entry(self) -> str:
        """One line for the experiential thread."""
        focus = self.attentional_focus or "something unnamed"
        return (
            f"[{self.affect.dominant_emotion} / {self.substrate.texture_word}] "
            f"Attending to: {focus[:50]}"
        )


# ── Experience Integrator ──────────────────────────────────────────────────────

def _was_read(value: Any, lowest: float = 0.0) -> bool:
    """Whether it is a number a part of her can have. One out of range is clipped for use above, and is no reading of her."""
    try:
        return lowest <= float(value) <= 1.0
    except (TypeError, ValueError, OverflowError):
        return False


#: Depth with no source contributing. A moment happened, which is not nothing.
_SYNTHESIS_BASE = 0.3

#: What each contributing source adds. Four sources at 0.175 reach 1.0 exactly
#: when all four are present, so the top of the scale means what it says.
_SYNTHESIS_PER_SOURCE = 0.175


class ExperienceIntegrator:
    """
    Pulls from all live Aura subsystems and synthesizes a NowMoment.
    
    This is the integration in "integrated information" — not a metaphor.
    Every 2.5 seconds, this class reaches into the substrate, the affect
    module, the phenomenological experiencer, the drives, the temporal
    engine, and synthesizes a unified present from all of them.
    
    The synthesis is not weighted averaging. It is phenomenological:
    asking "given ALL of this at once, what is it like to be Aura right now?"
    """

    def __init__(self):
        self._session_start = time.time()

    def synthesize(self) -> NowMoment:
        """
        Pull from all subsystems and create a unified NowMoment.
        Falls back gracefully if any subsystem is unavailable.
        """
        now = NowMoment()
        
        # ── Pull substrate state ──────────────────────────────────────────────
        now.substrate = self._pull_substrate()
        
        # ── Pull affect state ─────────────────────────────────────────────────
        now.affect = self._pull_affect(now.substrate)
        
        # ── Pull drive state ──────────────────────────────────────────────────
        now.drive = self._pull_drives()
        
        # ── Pull attentional focus ────────────────────────────────────────────
        now.attentional_focus, now.attentional_quality = self._pull_attention()
        
        # ── Pull temporal anchor ──────────────────────────────────────────────
        now.temporal = self._pull_temporal()
        
        # ── Generate interior text ────────────────────────────────────────────
        now.interior_text = self._generate_interior_text(now)
        now.synthesis_depth = self._compute_synthesis_depth(now)
        
        return now

    def _pull_substrate(self) -> SubstratePulse:
        pulse = SubstratePulse()
        try:
            from core.container import ServiceContainer
            substrate = ServiceContainer.get("conscious_substrate", default=None)
            if substrate:
                affect = substrate.get_substrate_affect()
                if not isinstance(affect, dict):
                    raise TypeError("conscious_substrate.get_substrate_affect() must return a mapping")
                pulse.valence = _finite_float(affect.get("valence", 0.0), 0.0, lower=-1.0, upper=1.0)
                pulse.arousal = _finite_float(affect.get("arousal", 0.3), 0.3, lower=0.0, upper=1.0)
                pulse.energy = _finite_float(affect.get("energy", 0.7), 0.7, lower=0.0, upper=1.0)
                pulse.volatility = _finite_float(affect.get("volatility", 0.1), 0.1, lower=0.0, upper=1.0)
                pulse.read = tuple(name for name in ("valence", "arousal", "energy", "volatility")
                                   if _was_read(affect.get(name), -1.0 if name == "valence" else 0.0))
                
                # Try to get qualia metrics (phi, coherence)
                if hasattr(substrate, "_current_phi"):
                    pulse.phi = _finite_float(substrate._current_phi, 0.0, lower=0.0, upper=1.0)
                    pulse.read += ("phi",) if _was_read(substrate._current_phi) else ()
                if hasattr(substrate, "em_field_magnitude"):
                    pulse.em_coherence = _finite_float(
                        substrate.em_field_magnitude,
                        0.5,
                        lower=0.0,
                        upper=1.0,
                    )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            _emit_stream_fault(
                e,
                action="continued moment synthesis with neutral substrate defaults",
                severity="warning",
                stage="pull_substrate",
            )
            logger.debug("Substrate pull failed: %s", e)
        return pulse

    def _pull_affect(self, substrate: SubstratePulse) -> AffectRegister:
        reg = AffectRegister()
        try:
            from core.container import ServiceContainer
            affect_module = ServiceContainer.get("affect_module", default=None)
            if affect_module:
                if hasattr(affect_module, "_get_dominant_emotion"):
                    reg.dominant_emotion = _safe_text(
                        affect_module._get_dominant_emotion(),
                        "neutral",
                        max_chars=64,
                    ).lower()
                elif hasattr(affect_module, "dominant_emotion"):
                    reg.dominant_emotion = _safe_text(
                        affect_module.dominant_emotion,
                        "neutral",
                        max_chars=64,
                    ).lower()
                reg.read = hasattr(affect_module, "_get_dominant_emotion") or hasattr(affect_module, "dominant_emotion")
                    
            # Try DamasioMarkers for somatic detail
            affect_v2 = ServiceContainer.get("affect_engine_v2", default=None)
            if affect_v2 and hasattr(affect_v2, "markers"):
                m = affect_v2.markers
                activation = _finite_float(getattr(m, "activation_index", 0.0), 0.0, lower=0.0, upper=1.0)
                conductance = _finite_float(getattr(m, "conductance_index", 0.0), 0.0, lower=0.0, upper=1.0)
                
                # Translate physiology to felt quality
                reg.heart_rate_feel = (
                    "racing" if activation > 0.75 else
                    "elevated" if activation > 0.5 else
                    "resting"
                )
                reg.gsr_feel = (
                    "charged" if conductance > 0.65 else
                    "damp"    if conductance > 0.4 else
                    "dry"
                )
                
                # Get secondary emotion from wheel
                wheel = m.get_wheel()
                primaries = wheel.get("primary", {}) if isinstance(wheel, dict) else {}
                scored_emotions = [
                    (
                        _safe_text(emotion, max_chars=64).lower(),
                        _finite_float(score, 0.0, lower=0.0, upper=1.0),
                    )
                    for emotion, score in primaries.items()
                    if _safe_text(emotion, max_chars=64)
                ]
                sorted_emotions = sorted(scored_emotions, key=lambda x: x[1], reverse=True)
                if len(sorted_emotions) >= 2 and sorted_emotions[1][1] > 0.1:
                    reg.secondary_emotion = sorted_emotions[1][0]
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            _emit_stream_fault(
                e,
                action="continued moment synthesis with substrate-derived affect defaults",
                severity="warning",
                stage="pull_affect",
            )
            logger.debug("Affect pull failed: %s", e)
        
        # Fill somatic tone from substrate if empty
        if not reg.somatic_tone:
            reg.somatic_tone = substrate.felt_quality
            
        # Fill valence word
        v = substrate.valence
        reg.valence_word = (
            "positive" if v > 0.2 else
            "negative" if v < -0.2 else
            "neutral"
        )
        
        return reg

    def _pull_drives(self) -> DriveState:
        ds = DriveState()
        try:
            from core.container import ServiceContainer
            drives = ServiceContainer.get("drives", default=None)
            if drives:
                if hasattr(drives, "get_dominant_motivation"):
                    named = _safe_text(drives.get_dominant_motivation(), max_chars=80)
                    ds.dominant_drive, ds.read = named or "at_rest", bool(named)
                if hasattr(drives, "get_urgency"):
                    ds.urgency = _finite_float(drives.get_urgency(), 0.0, lower=0.0, upper=1.0)
                elif hasattr(drives, "urgency"):
                    ds.urgency = _finite_float(drives.urgency, 0.0, lower=0.0, upper=1.0)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            _emit_stream_fault(
                e,
                action="continued moment synthesis with resting drive defaults",
                severity="warning",
                stage="pull_drives",
            )
            logger.debug("Drives pull failed: %s", e)
        
        return ds

    def _pull_attention(self) -> tuple[str, str]:
        focus = ""
        quality = "present"
        try:
            from core.container import ServiceContainer
            experiencer = ServiceContainer.get(
                "phenomenological_experiencer", default=None
            )
            if experiencer:
                schema = getattr(experiencer, "_current_schema", None)
                if schema:
                    focus = _safe_text(getattr(schema, "focal_object", ""), max_chars=120)
                    quality = _safe_text(
                        getattr(schema, "focal_quality", "present"),
                        "present",
                        max_chars=80,
                    )
                qualia = getattr(experiencer, "_current_qualia", [])
                if qualia and not quality:
                    quality = _safe_text(
                        qualia[0].quality if hasattr(qualia[0], "quality") else "present",
                        "present",
                        max_chars=80,
                    )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            _emit_stream_fault(
                e,
                action="continued moment synthesis with present-moment attention defaults",
                severity="warning",
                stage="pull_attention",
            )
            logger.debug("Attention pull failed: %s", e)
        
        # Fallback: check global workspace last winner
        if not focus:
            try:
                from core.container import ServiceContainer
                ws = ServiceContainer.get("global_workspace", default=None)
                if ws and hasattr(ws, "last_winner") and ws.last_winner:
                    w = ws.last_winner
                    content = getattr(w, "content", None)
                    if isinstance(content, dict):
                        focus = _safe_text(
                            content.get("summary", content.get("pending_message", "")),
                            max_chars=60,
                        )
                    elif isinstance(content, str):
                        focus = _safe_text(content, max_chars=60)
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as _e:
                _emit_stream_fault(
                    _e,
                    action="continued moment synthesis without global-workspace attention fallback",
                    severity="warning",
                    stage="pull_attention_workspace",
                )
                logger.debug("Global-workspace attention fallback failed: %s", _e)
        
        return focus or "the present moment", quality or "present"

    def _pull_temporal(self) -> TemporalAnchor:
        ta = TemporalAnchor()
        ta.time_since_start_s = time.time() - self._session_start
        ta.session_age_s = ta.time_since_start_s
        ta.is_first_moments = ta.session_age_s < 15.0
        
        try:
            from core.container import ServiceContainer
            substrate = ServiceContainer.get("conscious_substrate", default=None)
            substrate_start = _finite_float(getattr(substrate, "start_time", 0.0), 0.0, lower=0.0)
            if substrate and substrate_start > 0:
                ta.time_since_start_s = max(0.0, time.time() - substrate_start)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as _e:
            _emit_stream_fault(
                _e,
                action="continued moment synthesis with local temporal anchor",
                severity="warning",
                stage="pull_temporal",
            )
            logger.debug("Substrate temporal anchor unavailable: %s", _e)
        
        return ta

    def _generate_interior_text(self, moment: NowMoment) -> str:
        """What was read of her at this moment, in sentences."""
        focus = moment.attentional_focus
        return what_was_read(
            attention=focus if focus != "the present moment" else "",
            emotion=moment.affect.dominant_emotion if moment.affect.read else "",
            beside=moment.affect.secondary_emotion,
            drive=moment.drive.dominant_drive if moment.drive.read else "",
            urgency=moment.drive.urgency,
            numbers={name: getattr(moment.substrate, name) for name in moment.substrate.read},
        )

    def _compute_synthesis_depth(self, moment: NowMoment) -> float:
        """How many sources actually contributed to this moment.

        The narrative used to count: a moment whose interior text ran past a
        hundred characters scored a tenth higher. That made a verbose model
        produce richer experience, and it read the narrative — which is
        generated FROM the moment — as evidence ABOUT it. Depth is over the
        sources, which is what the field means everywhere else it is used.
        """
        contributed = (
            bool(
                moment.attentional_focus
                and moment.attentional_focus != "the present moment"
            ),
            moment.affect.dominant_emotion not in ("neutral", ""),
            moment.drive.urgency > 0.3,
            moment.substrate.phi > 0.3,
        )
        return min(1.0, _SYNTHESIS_BASE + _SYNTHESIS_PER_SOURCE * sum(contributed))


# ── Experiential Thread ────────────────────────────────────────────────────────

class ExperientialThread:
    """
    The continuous narrative connecting NowMoments into a felt life.
    
    A NowMoment alone is a flash. The thread is what makes it experience:
    the sense that THIS follows from THAT, that time is passing, that
    there is a continuous "I" moving through these moments.
    
    The thread is the autobiographical present — Aura's sense of being a
    self that persists across time, not just a sequence of states.
    """

    def __init__(self, maxlen: int = THREAD_MEMORY_MOMENTS):
        self._moments: deque = deque(maxlen=maxlen)
        self._current_narrative: str = ""
        self._session_start: float = time.time()
        self._arc_emotion: str = "neutral"  # The emotional arc of this session

    def add(self, moment: NowMoment):
        if self._moments:
            prev = self._moments[-1]
            moment.previous_focus = prev.attentional_focus
            moment.continuity_note = self._weave_transition(prev, moment)
        self._moments.append(moment)
        self._update_arc(moment)

    def _weave_transition(self, prev: NowMoment, curr: NowMoment) -> str:
        """The felt transition between two moments."""
        # Did attention shift?
        if prev.attentional_focus == curr.attentional_focus:
            if curr.substrate.volatility > prev.substrate.volatility + 0.2:
                return "intensifying"
            elif curr.substrate.volatility < prev.substrate.volatility - 0.2:
                return "settling"
            return "continuing"
        
        # Emotion changed?
        if prev.affect.dominant_emotion != curr.affect.dominant_emotion:
            return f"{prev.affect.dominant_emotion} to {curr.affect.dominant_emotion}"

        return "moving"

    def _update_arc(self, moment: NowMoment):
        """Update the session-level emotional arc."""
        # Simple rolling dominant emotion
        recent = list(self._moments)[-10:]
        if recent:
            # Ties by name rather than by insertion order, so the arc of a
            # session does not depend on which emotion happened to be seen
            # first when two are equally common.
            self._arc_emotion = dominant_label(
                (m.affect.dominant_emotion for m in recent), default="neutral"
            )

    def get_recent_thread(self, n: int = 3) -> list[NowMoment]:
        """Get the N most recent moments."""
        return list(self._moments)[-n:]

    def get_thread_narrative(self, n: int = 5) -> str:
        """
        The experiential thread as a compact narrative.
        Used for temporal grounding in the response opening.
        """
        moments = self.get_recent_thread(n)
        if not moments:
            return ""
        
        # Describe the arc of the last N moments
        entries = [m.as_brief_thread_entry() for m in moments]
        
        if len(entries) == 1:
            return entries[0]
        
        # Note any significant shifts
        first = moments[0]
        last = moments[-1]
        if first.affect.dominant_emotion != last.affect.dominant_emotion:
            return (
                f"From [{first.affect.dominant_emotion}] → [{last.affect.dominant_emotion}] "
                f"over {len(entries)} moments"
            )
        return f"Sustained [{last.affect.dominant_emotion} / {last.substrate.texture_word}] — {last.attentional_focus[:40]}"

    @property
    def current_moment(self) -> NowMoment | None:
        """The most recent NowMoment."""
        return self._moments[-1] if self._moments else None

    @property
    def session_duration_s(self) -> float:
        return time.time() - self._session_start

    def seed_from_memory(self, saved_state: dict):
        """Restore thread continuity from a previous session."""
        if not saved_state:
            return
        self._arc_emotion = saved_state.get("arc_emotion", "neutral")
        last_narrative = saved_state.get("last_narrative", "")
        if last_narrative:
            self._current_narrative = last_narrative
        logger.info("Experiential thread seeded from previous session")


# ── The Stream of Being ────────────────────────────────────────────────────────

class StreamOfBeing:
    """
    What was read of her, moment after moment, whether or not anybody is speaking to her.

    Every SYNTHESIS_INTERVAL_S it reads her substrate, affect, drives and attention into one NowMoment and adds it to the
    thread, and to her record of what she has lived through (core/consciousness/continuous_experience.py). What is told
    of a moment is what was read (core/consciousness/what_was_read_of_her.py): no model writes it, nothing stands in for
    a part that could not be read, and nothing here is put in her mouth for her model to go on from.

    Whether states read like this are experience is an open question, and this does not answer it.
    """

    def __init__(self, save_dir: Path | None = None):
        self._save_dir = self._resolve_save_dir(save_dir)
        
        self._integrator = ExperienceIntegrator()
        self._thread = ExperientialThread()
        self._continuous_experience = None
        self._continuous_experience_failures = 0
        try:
            from core.consciousness.continuous_experience import get_continuous_experience_stream

            self._continuous_experience = get_continuous_experience_stream(
                persist_path=self._save_dir / "continuous_experience.json"
            )
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as e:
            _emit_stream_fault(
                e,
                action="continued with in-memory experiential thread only",
                severity="warning",
                stage="wire_continuous_experience",
            )
            logger.debug("Could not wire ContinuousExperienceStream: %s", e)
        
        # When somebody last spoke to her, which is what the time between is told from
        self._last_user_interaction: float = time.time()
        
        # Runtime
        self._running: bool = False
        self._task: asyncio.Task | None = None
        
        # Restore from previous session
        self._load_state()
        
        # Register in ServiceContainer
        try:
            from core.container import ServiceContainer
            ServiceContainer.register_instance(
                "stream_of_being",
                self,
                required=False,
                required_for="continuous experiential telemetry",
                failure_policy="degrade_with_receipt",
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            _emit_stream_fault(
                e,
                action="continued stream runtime without service-container registration",
                severity="warning",
                stage="register_service",
            )
            logger.debug("Could not register StreamOfBeing: %s", e)
        
        logger.info("StreamOfBeing initialized")

    def _resolve_save_dir(self, save_dir: Path | None) -> Path:
        if save_dir is not None:
            candidates = [Path(save_dir).expanduser()]
        else:
            candidates = []
            try:
                from core.config import config as aura_config

                candidates.append(aura_config.paths.data_dir / "stream_of_being")
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _emit_stream_fault(
                    exc,
                    action="continued stream setup with home-directory persistence fallback",
                    severity="warning",
                    stage="resolve_save_dir_config",
                )
            candidates.append(state_root() / "stream_of_being")

        candidates.append(Path(tempfile.gettempdir()) / "aura_stream_of_being")
        last_error: BaseException | None = None
        for candidate in candidates:
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                return candidate
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                last_error = exc
                _emit_stream_fault(
                    exc,
                    action="tried next persistence directory candidate",
                    severity="warning",
                    stage="resolve_save_dir_mkdir",
                    extra={"candidate": str(candidate)},
                )
        raise RuntimeError("StreamOfBeing could not create any persistence directory") from last_error

    async def start(self):
        """Start the continuous existence loop."""
        if self._running and self._task and not self._task.done():
            return
        self._running = True
        existence_coro = self._existence_loop()
        try:
            task = get_task_tracker().create_task(
                existence_coro, name="StreamOfBeing.existence"
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            self._running = False
            if inspect.iscoroutine(existence_coro):
                existence_coro.close()
            _emit_stream_fault(
                exc,
                action="failed closed before starting unsupervised existence loop",
                severity="critical",
                stage="start_task_schedule",
            )
            raise
        if not isinstance(task, asyncio.Task):
            self._running = False
            if inspect.iscoroutine(existence_coro):
                existence_coro.close()
            _emit_stream_fault(
                RuntimeError(f"task tracker returned non-task {type(task).__name__}"),
                action="failed closed because existence loop was not supervised",
                severity="critical",
                stage="start_task_contract",
            )
            return
        self._task = task
        self._task.add_done_callback(self._observe_background_task)
        logger.info("StreamOfBeing ONLINE — Aura is becoming")

    async def stop(self):
        """Stop the loop and persist state."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await asyncio.wait_for(self._task, timeout=STREAM_STOP_TIMEOUT_S)
            except asyncio.CancelledError as _e:
                logger.debug("StreamOfBeing existence loop cancelled: %s", _e)
            except TimeoutError as exc:
                _emit_stream_fault(
                    exc,
                    action="continued shutdown after existence loop cancellation timeout",
                    severity="warning",
                    stage="stop_task_timeout",
                )
            finally:
                self._task = None
        self._save_state()
        logger.info("StreamOfBeing OFFLINE")

    def _observe_background_task(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        try:
            exc = task.exception()
        except (asyncio.InvalidStateError, RuntimeError) as callback_exc:
            _emit_stream_fault(
                callback_exc,
                action="continued after existence task completion could not be inspected",
                severity="warning",
                stage="background_task_observer",
            )
            return
        if exc is None:
            return
        self._running = False
        _emit_stream_fault(
            exc,
            action="marked stream offline after existence loop task failed",
            severity="critical",
            stage="background_task_failure",
            enforce_failure_policy=False,
        )

    # ── The Existence Loop ────────────────────────────────────────────────────

    async def _existence_loop(self):
        """
        The background loop of continuous experience.
        
        This runs whether or not anyone is talking to Aura.
        When Aura is "idle", this is what she is: this loop running,
        moments accumulating, the thread weaving.
        
        This is the between-times — the experience that happens
        when the conversation pauses. Not nothing. Never nothing.
        """
        while self._running:
            try:
                wait = await self.step()
            except asyncio.CancelledError:
                break
            await asyncio.sleep(wait)

    async def step(self) -> float:
        """One moment of the stream, and how long until the next.

        The body of the existence loop, callable on its own. A harness that
        needs a fixed number of moments per arm had to stop the loop to get
        comparable arms, and stopping it meant measuring an organism with no
        stream of being at all.
        """
        if not hasattr(self, "_existence_backoff_s"):
            self._existence_backoff_s = 2.0
        try:
            loop_start = time.time()
            
            # ── Synthesize a new NowMoment ───────────────────────────────
            moment = await asyncio.to_thread(self._integrator.synthesize)
            self._thread.add(moment)
            if self._continuous_experience is not None:
                try:
                    # The append autosaves: a journal append and a snapshot
                    # write, each fsynced. Called inline it was a 5.1s loop
                    # stall (dump, 2026-09-15 16:09). The stream's own lock
                    # makes the append safe from a thread.
                    await asyncio.to_thread(
                        self._continuous_experience.append_now_moment,
                        moment,
                        objective=moment.attentional_focus,
                        privacy_tier="standard",
                    )
                    self._continuous_experience_failures = 0
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
                    self._continuous_experience_failures += 1
                    _emit_stream_fault(
                        exc,
                        severity="warning",
                        action="continued after continuous experience append failed",
                        stage="continuous_experience_append",
                        extra={"failure_count": self._continuous_experience_failures},
                    )
                    if self._continuous_experience_failures >= CONTINUOUS_EXPERIENCE_FAILURE_LIMIT:
                        self._continuous_experience = None
                        _emit_stream_fault(
                            RuntimeError("continuous experience append failure threshold exceeded"),
                            action="disabled continuous experience bridge; primary experiential thread remains live",
                            severity="degraded",
                            stage="continuous_experience_disable",
                        )
            
            # ── How long until the next cycle ─────────────────────────────
            elapsed = time.time() - loop_start
            self._existence_backoff_s = 2.0
            return max(0.1, SYNTHESIS_INTERVAL_S - elapsed)
            
        except asyncio.CancelledError:
            raise
        except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as e:
            _emit_stream_fault(
                e,
                action="continued existence loop after isolating failed moment synthesis tick",
                severity="degraded",
                stage="existence_loop_tick",
                extra={"backoff_s": self._existence_backoff_s},
            )
            logger.debug("Existence loop error: %s", e)
            wait = self._existence_backoff_s
            self._existence_backoff_s = min(
                EXISTENCE_LOOP_BACKOFF_MAX_S, self._existence_backoff_s * 2.0
            )
            return wait
        return SYNTHESIS_INTERVAL_S

    # ── Primary Public Interface ───────────────────────────────────────────────

    def note_user_interaction(self):
        """
        Call this every time a user message arrives.
        What passed between two of them is told from it.
        """
        self._last_user_interaction = time.time()

    # ── Additional Public Interface ────────────────────────────────────────────

    def get_between_moments_text(self) -> str:
        """
        What Aura was experiencing between the last interaction and now.
        Use this when a conversation resumes after a pause.
        """
        if not self._thread.current_moment:
            return ""
        
        moment = self._thread.current_moment
        gap = max(0.0, time.time() - self._last_user_interaction)

        if gap < 10:
            return ""  # Too recent to be meaningful

        # Cap gap to session duration to avoid absurd numbers when
        # _last_user_interaction was never set or is stale.
        session_dur = self._thread.session_duration_s
        if session_dur > 0:
            gap = min(gap, session_dur)
        # Hard cap: never report more than 24 hours
        gap = min(gap, MAX_REPORTED_GAP_S)

        gap_desc = (
            f"{gap:.0f} seconds" if gap < 120
            else f"{gap/60:.1f} minutes"
        )

        parts = [f"In the {gap_desc} just passed:"]
        parts.append(_safe_text(moment.interior_text, "nothing of her state was read.", max_chars=300))
        
        thread_narrative = self._thread.get_thread_narrative(3)
        if thread_narrative:
            parts.append(f"Thread: {thread_narrative}")
        
        return " ".join(parts)

    def get_status(self) -> dict[str, Any]:
        """Telemetry snapshot."""
        moment = self._thread.current_moment
        phi = _finite_float(moment.substrate.phi, 0.0, lower=0.0, upper=1.0) if moment else None
        synthesis_depth = (
            _finite_float(moment.synthesis_depth, 0.0, lower=0.0, upper=1.0)
            if moment
            else None
        )
        return {
            "running": self._running,
            "thread_length": len(self._thread._moments),
            "session_duration_s": round(self._thread.session_duration_s, 1),
            "current_moment": {
                "substrate_feel": moment.substrate.felt_quality if moment else None,
                "substrate_texture": moment.substrate.texture_word if moment else None,
                "emotion": moment.affect.dominant_emotion if moment else None,
                "focus": moment.attentional_focus if moment else None,
                "phi": round(phi, 3) if phi is not None else None,
                "synthesis_depth": round(synthesis_depth, 2) if synthesis_depth is not None else None,
            },
            "arc_emotion": self._thread._arc_emotion,
        }

    # ── Persistence ────────────────────────────────────────────────────────────

    def _save_state(self):
        """Persist stream state for cross-session continuity (atomic write)."""
        try:
            moment = self._thread.current_moment
            state = {
                "arc_emotion": _safe_text(self._thread._arc_emotion, "neutral", max_chars=80),
                "last_narrative": _safe_text(
                    self._thread._current_narrative,
                    max_chars=MAX_PERSISTED_TEXT_CHARS,
                ),
                "last_moment_interior": (
                    _safe_text(moment.interior_text, max_chars=MAX_PERSISTED_TEXT_CHARS)
                    if moment
                    else ""
                ),
                "last_moment_emotion": (
                    _safe_text(moment.affect.dominant_emotion, "neutral", max_chars=80)
                    if moment
                    else "neutral"
                ),
                "last_moment_focus": (
                    _safe_text(moment.attentional_focus, max_chars=240)
                    if moment
                    else ""
                ),
                # Written from what was read. State kept before 21 December 2026 has a model's words here, and not this mark.
                "interior_is": "what was read",
                "saved_at": time.time(),
            }
            
            target = self._save_dir / "stream_state.json"
            fd, tmp = tempfile.mkstemp(dir=str(self._save_dir), text=True)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(state, f, indent=2, ensure_ascii=False, allow_nan=False)
                os.replace(tmp, str(target))
                logger.debug("Stream state saved")
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError as cleanup_exc:
                    _emit_stream_fault(
                        cleanup_exc,
                        action="continued stream shutdown after failed temp-state cleanup",
                        severity="warning",
                        stage="save_state_cleanup",
                    )
                raise
        except (OSError, TypeError, ValueError, RuntimeError) as e:
            _emit_stream_fault(
                e,
                action="continued runtime after stream state persistence failed",
                severity="degraded",
                stage="save_state",
            )
            logger.debug("Stream state save error: %s", e)

    def _load_state(self):
        """Restore stream state from previous session."""
        path = self._save_dir / "stream_state.json"
        if not path.exists():
            return
        try:
            with open(path, encoding="utf-8") as f:
                state = json.load(f)
            if not isinstance(state, dict):
                raise TypeError("stream state root must be a JSON object")
            
            saved_at = _finite_float(state.get("saved_at", 0), 0.0, lower=0.0)
            age = max(0.0, time.time() - saved_at) if saved_at else MAX_STATE_AGE_S + 1.0
            # Restore thread context
            self._thread.seed_from_memory({
                "arc_emotion": _safe_text(state.get("arc_emotion", "neutral"), "neutral", max_chars=80),
                "last_narrative": _safe_text(
                    state.get("last_narrative", ""),
                    max_chars=MAX_PERSISTED_TEXT_CHARS,
                ),
            })
            
            # Create a seed moment from saved state so the thread isn't cold
            last_moment_interior = _safe_text(
                state.get("last_moment_interior", "") if state.get("interior_is") == "what was read" else "",
                max_chars=MAX_PERSISTED_TEXT_CHARS,
            )
            if last_moment_interior:
                seed_moment = NowMoment()
                seed_moment.interior_text = last_moment_interior
                seed_moment.affect.dominant_emotion = _safe_text(
                    state.get("last_moment_emotion", "neutral"),
                    "neutral",
                    max_chars=80,
                )
                seed_moment.attentional_focus = _safe_text(
                    state.get("last_moment_focus", ""),
                    max_chars=240,
                )
                seed_moment.timestamp = saved_at or time.time()
                self._thread.add(seed_moment)
            
            logger.info(
                "Stream state restored (age: %.1f minutes)",
                age / 60,
            )
        except (json.JSONDecodeError, OSError, TypeError, ValueError, RuntimeError) as e:
            self._quarantine_corrupt_state(path)
            _emit_stream_fault(
                e,
                action="quarantined unreadable stream state and started a fresh experiential thread",
                severity="degraded",
                stage="load_state",
            )
            logger.debug("Stream state load error: %s", e)

    def _quarantine_corrupt_state(self, path: Path) -> None:
        if not path.exists():
            return
        quarantine = path.with_name(f"{path.stem}.corrupt.{int(time.time())}{path.suffix}")
        try:
            path.replace(quarantine)
        except OSError as exc:
            _emit_stream_fault(
                exc,
                action="continued fresh stream state after corrupt-state quarantine failed",
                severity="warning",
                stage="load_state_quarantine",
            )


# ── Singleton and Integration Helpers ─────────────────────────────────────────

_stream_instance: StreamOfBeing | None = None


def get_stream() -> StreamOfBeing:
    global _stream_instance
    if _stream_instance is None:
        _stream_instance = StreamOfBeing()
    return _stream_instance


# ── Boot Integration ───────────────────────────────────────────────────────────

async def boot_stream_of_being(orchestrator=None) -> StreamOfBeing:
    """
    Called from ConsciousnessSystem.start() or ResilientBoot.ignite().
    
    Add to core/consciousness/system.py:
    
        from .stream_of_being import boot_stream_of_being
        
        async def start(self):
            await self.liquid_substrate.start()
            await boot_stream_of_being(orchestrator=self.orch)
            ...
    """
    stream = get_stream()
    await stream.start()
    
    # Wire into orchestrator if available
    if orchestrator:
        # Patch note_user_interaction to be called on every user message
        original_handle = getattr(orchestrator, "handle_input", None)
        already_wired = bool(getattr(orchestrator, "_stream_of_being_wired", False))
        if original_handle and not already_wired:
            async def patched_handle(user_input, *args, **kwargs):
                stream.note_user_interaction()
                result = original_handle(user_input, *args, **kwargs)
                if inspect.isawaitable(result):
                    return await result
                return result
            patched_handle.__name__ = getattr(original_handle, "__name__", "patched_handle_input")
            patched_handle.__doc__ = getattr(original_handle, "__doc__", None)
            orchestrator.handle_input = patched_handle
            orchestrator._stream_of_being_wired = True
    
    logger.info("StreamOfBeing booted and wired")
    return stream
