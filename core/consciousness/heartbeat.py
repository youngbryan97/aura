import asyncio
import inspect
import logging
import math
import time
from typing import TYPE_CHECKING, Any

from core.runtime.errors import FallbackClassification, Severity, record_degradation
from core.runtime.service_access import optional_service
from core.utils.exceptions import capture_and_log

if TYPE_CHECKING:
    from .attention_schema import AttentionSchema
    from .global_workspace import GlobalWorkspace
    from .homeostatic_coupling import HomeostaticCoupling
    from .self_prediction import SelfPredictionLoop
    from .temporal_binding import TemporalBindingEngine

from core.consciousness.workspace_feed import FLOOR as WORKSPACE_BID_FLOOR
from core.container import ServiceContainer  # noqa: F401 - tests patch heartbeat.ServiceContainer
from core.event_bus import get_event_bus
from core.schemas import TelemetryPayload
from core.state.readings_of_her import (
    DriveReserve,
    affect_reading,
    body_reading,
    drive_reading,
    surge_reading,
    surprise_reading,
)

from .global_workspace import CognitiveCandidate, ContentType

logger = logging.getLogger("Consciousness.Heartbeat")

#: Below this a bid is not worth the competition's time — the same floor the
#: cycle's own candidate builder uses, read from there rather than repeated as
#: a different number in each subsystem.
_BID_FLOOR: float = WORKSPACE_BID_FLOOR


# How much the existential threat must RISE before it is signalled as acute,
# and the level at which it is always signalled regardless of trend. A steady
# resting threat is a state; an acute signal is for a change or for real danger.
_THREAT_RISE_TO_SIGNAL = 0.10
_THREAT_ALWAYS_SIGNAL = 0.75

_RECOVERABLE_HEARTBEAT_ERRORS = (
    AttributeError,
    ImportError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)
_HEARTBEAT_KEEPALIVE_ERRORS = (
    OSError,
    RuntimeError,
    TimeoutError,
)


def _record_heartbeat_degradation(
    error: BaseException,
    *,
    action: str,
    severity: Severity = "degraded",
    extra: dict[str, Any] | None = None,
) -> None:
    try:
        record_degradation(
            "heartbeat",
            error,
            severity=severity,
            action=action,
            classification=FallbackClassification.SAFE_FALLBACK,
            receipt_required=True,
            extra=extra,
        )
    except TypeError:
        record_degradation("heartbeat", error)


class CognitiveHeartbeat:
    """The always-on 1Hz cognitive process.

    Each tick runs a full cognitive cycle:
    gather → compete → bind → predict → couple → emit

    Designed to be extremely fault-tolerant — a crash in any subsystem
    is caught and logged but never stops the heartbeat itself.
    """

    _TICK_RATE_HZ = 1.0  # Beats per second
    _NARRATIVE_EMIT_TICKS = 60  # Inject autobiographical narrative every 60s

    def __init__(
        self,
        orchestrator,
        attention_schema: "AttentionSchema",
        global_workspace: "GlobalWorkspace",
        temporal_binding: "TemporalBindingEngine",
        homeostatic_coupling: "HomeostaticCoupling",
        self_prediction: "SelfPredictionLoop",
    ):
        self.orch = orchestrator
        self.attention = attention_schema
        self.workspace = global_workspace
        self.temporal = temporal_binding
        self.homeostasis = homeostatic_coupling
        self.predictor = self_prediction

        self.tick_count: int = 0
        self._stop_event = asyncio.Event()
        self._start_time = time.time()
        self._consecutive_tick_failures: int = 0

        self._last_qualia_norm: float = 0.0
        self._device_prediction_seen_ns = time.monotonic_ns()

        # Phase II: CEL Bridge (lazy-loaded from ServiceContainer)
        self._cel_bridge = None
        self._CEL_TICK_INTERVAL = 5  # Constitute expression every 5th tick

        # Subsystem Audit Heartbeat (deferred)
        # Fix Issue 69: Lazy-load via _audit_service property

        logger.info("CognitiveHeartbeat initialized.")

    @property
    def _audit_service(self):
        if not hasattr(self, "_audit_cache"):
            self._audit_cache = optional_service("subsystem_audit", default=None)
        return self._audit_cache

    @property
    def _mycelium(self):
        if not hasattr(self, "_mycelium_cache"):
            self._mycelium_cache = optional_service("mycelial_network", default=None)
        return self._mycelium_cache

    @property
    def _homeostasis(self):
        if not hasattr(self, "_homeostasis_cache"):
            self._homeostasis_cache = optional_service("homeostasis", default=None)
        return self._homeostasis_cache

    @property
    def _mind_model(self):
        if not hasattr(self, "_mind_model_cache"):
            self._mind_model_cache = optional_service("mind_model", default=None)
        return self._mind_model_cache

    @property
    def _qualia_synthesizer(self):
        if not hasattr(self, "_qualia_cache"):
            self._qualia_cache = optional_service("qualia_synthesizer", default=None)
        return self._qualia_cache

    @property
    def _liquid_substrate(self):
        if not hasattr(self, "_liquid_cache"):
            self._liquid_cache = optional_service("liquid_substrate", default=None)
        return self._liquid_cache

    @property
    def _integrity_monitor(self):
        if not hasattr(self, "_integrity_cache"):
            self._integrity_cache = optional_service("integrity_monitor", default=None)
        return self._integrity_cache

    # ------------------------------------------------------------------
    # Time Dilation integration (lazy-loaded)
    # ------------------------------------------------------------------

    @property
    def _time_dilation(self):
        if not hasattr(self, "_time_dilation_cache"):
            self._time_dilation_cache = optional_service("time_dilation", default=None)
        return self._time_dilation_cache

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self):
        """The heartbeat loop. Never stops unless explicitly cancelled.
        Runs at _TICK_RATE_HZ (1Hz default), or dynamically via TimeDilationEngine.
        """
        # Issue 87: Ensure Event is initialized
        if self._stop_event is None:
            self._stop_event = asyncio.Event()

        logger.info("Cognitive Heartbeat STARTED")
        interval = 1.0 / max(self._TICK_RATE_HZ, 0.1)

        while not self._stop_event.is_set():
            tick_start = time.monotonic()
            
            # Watchdog Keep-Alive Emitter
            try:
                import socket
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    sock.sendto(b"AURA_HEARTBEAT", ("127.0.0.1", 9999))
            except _HEARTBEAT_KEEPALIVE_ERRORS as e:
                _record_heartbeat_degradation(
                    e,
                    action="continued heartbeat tick after watchdog keep-alive emit failed",
                    severity="debug",
                )
                logger.debug("Failed to emit keep-alive socket message to watchdog: %s", e)

            try:
                await self._tick()
                self._consecutive_tick_failures = 0
            except asyncio.CancelledError:
                break
            except _RECOVERABLE_HEARTBEAT_ERRORS as e:
                self._consecutive_tick_failures = getattr(self, "_consecutive_tick_failures", 0) + 1
                _record_heartbeat_degradation(
                    e,
                    action="kept heartbeat loop alive after recoverable tick failure",
                    extra={
                        "tick": self.tick_count,
                        "consecutive_tick_failures": self._consecutive_tick_failures,
                    },
                )
                logger.error(
                    "Heartbeat tick error (tick=%d): %s",
                    self.tick_count,
                    e,
                    exc_info=True,
                )
                # Never stop the heartbeat for a subsystem error

            # Dynamic interval from TimeDilationEngine (falls back to fixed 1Hz)
            interval = self._evaluate_tick_interval()

            # Sleep the remainder of the interval
            elapsed = time.monotonic() - tick_start
            sleep_time = max(0.0, interval - elapsed)
            try:
                await asyncio.sleep(sleep_time)
            except asyncio.CancelledError:
                break

        logger.info("Cognitive Heartbeat STOPPED (total ticks: %s)", self.tick_count)

    def stop(self):
        self._stop_event.set()

    def _evaluate_tick_interval(self) -> float:
        """Evaluate the next tick interval and surface recoverable failures."""
        fallback_interval = 1.0 / self._TICK_RATE_HZ
        try:
            td = self._time_dilation
            if td:
                interval = float(td.evaluate())
                if math.isfinite(interval) and interval > 0.0:
                    return interval
                raise ValueError(f"time dilation returned invalid interval: {interval!r}")
        except _RECOVERABLE_HEARTBEAT_ERRORS as e:
            _record_heartbeat_degradation(
                e,
                action="used fixed heartbeat interval after time-dilation failure",
                severity="warning",
            )
            logger.debug("Time dilation evaluation failed: %s", e)
        return fallback_interval

    async def _call_if_available(
        self,
        target: Any,
        method_name: str,
        *args: Any,
        offload_sync: bool = False,
        **kwargs: Any,
    ) -> bool:
        method = getattr(target, method_name, None)
        if not callable(method):
            return False
        if offload_sync and not inspect.iscoroutinefunction(method):
            result = await asyncio.to_thread(method, *args, **kwargs)
        else:
            result = method(*args, **kwargs)
        if inspect.isawaitable(result):
            await result
        return True

    async def _sync_mind_model(self, mind_model: Any, tick: int) -> None:
        """Keep the theory-of-mind layer participating in the heartbeat."""
        try:
            if await self._call_if_available(mind_model, "pulse"):
                return
            if await self._call_if_available(mind_model, "tick"):
                return
            if callable(getattr(mind_model, "get_context_for_brain", None)):
                mind_model.get_context_for_brain()
            if tick % self._NARRATIVE_EMIT_TICKS == 0:
                await self._call_if_available(mind_model, "save", offload_sync=True)
        except _RECOVERABLE_HEARTBEAT_ERRORS as e:
            _record_heartbeat_degradation(
                e,
                action="skipped mind-model sync for this tick",
                severity="warning",
            )
            logger.debug("Mind model heartbeat sync failed: %s", e)

    async def _send_predictive_feedback(
        self,
        predictive: Any,
        fe_state: Any,
        surprise: float,
    ) -> bool:
        """Feed free-energy outcome back into the predictive engine."""
        accept_feedback = getattr(predictive, "accept_feedback", None)
        if not callable(accept_feedback):
            return False

        try:
            feedback = {
                "free_energy": self._safe_float(
                    getattr(fe_state, "free_energy", None),
                    default=surprise,
                ),
                "dominant_action": str(getattr(fe_state, "dominant_action", "maintain")),
                "surprise": self._safe_float(surprise),
                "valence": self._safe_float(getattr(fe_state, "valence", None)),
            }
            result = accept_feedback(feedback)
            if inspect.isawaitable(result):
                await result
            return True
        except _RECOVERABLE_HEARTBEAT_ERRORS as e:
            _record_heartbeat_degradation(
                e,
                action="skipped predictive feedback while preserving heartbeat tick",
                severity="warning",
            )
            logger.debug("Predictive engine feedback failed: %s", e)
            return False

    def _resolve_live_phi(self) -> float:
        """Read live phi from PhiCore first, then substrate fallback."""
        try:
            phi_core = optional_service("phi_core", default=None)
            if phi_core is not None and hasattr(phi_core, "get_live_phi"):
                return max(0.0, float(phi_core.get_live_phi(include_surrogate=True)))
        except _RECOVERABLE_HEARTBEAT_ERRORS as e:
            _record_heartbeat_degradation(
                e,
                action="used substrate phi fallback after PhiCore read failure",
                severity="warning",
            )
            logger.debug("PhiCore live phi read failed: %s", e)

        try:
            substrate = self._liquid_substrate
            if substrate and hasattr(substrate, "_current_phi"):
                return max(0.0, float(getattr(substrate, "_current_phi", 0.0)))
        except _RECOVERABLE_HEARTBEAT_ERRORS as e:
            _record_heartbeat_degradation(
                e,
                action="used zero phi after substrate phi fallback failure",
                severity="warning",
            )
            logger.debug("Substrate phi fallback read failed: %s", e)

        return 0.0

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return default
        if math.isfinite(result):
            return result
        return default

    # ------------------------------------------------------------------
    # Single tick
    # ------------------------------------------------------------------

    async def _tick(self):
        self.tick_count += 1
        tick = self.tick_count

        # Proof of Life for Subsystem Audit
        if self._audit_service:
            self._audit_service.heartbeat("consciousness")

        # Mycelial Pulse (Proof of Life for Consciousness subsystems)
        try:
            mycelium = self._mycelium
            if mycelium:
                # 1. Main Consciousness Heartbeat
                mycelium.pulse_hypha("consciousness", "consciousness", success=True)

                # 2. Workspace Proof of Life
                mycelium.pulse_hypha("consciousness", "workspace", success=True)

                # 3. Attention Schema Proof of Life
                mycelium.pulse_hypha("consciousness", "attention", success=True)
        except (RuntimeError, AttributeError, TypeError, ValueError) as _e:
            _record_heartbeat_degradation(
                _e,
                action="skipped mycelial pulse for this heartbeat tick",
                severity="warning",
            )
            logger.debug("Ignored Exception in heartbeat.py: %s", _e)

        # ── 1. GATHER internal state ────────────────────────────────────
        homeostasis = self._homeostasis
        if homeostasis:
            await homeostasis.pulse()

        mind_model = self._mind_model
        if mind_model:
            await self._sync_mind_model(mind_model, tick)

        state = await self._gather_state()

        # Update existential stakes and trigger neurochemical response
        try:
            stakes = optional_service("existential_stakes", default=None)
            if stakes:
                threat = stakes.update()
                # Feed threat into the neurochemical system — but ACUTELY, on a
                # rise or at a genuinely dangerous level, not on every tick of a
                # steady state.
                #
                # A resident 32B holds ~20GB against a 40GB limit, so
                # memory_threat rests near 0.5 forever BY DESIGN. The old flat
                # `threat > 0.2` gate turned that resting level into a cortisol
                # surge on every heartbeat; surges outrun the tonic return, and
                # the 2026-07-25 verification run crossed the 0.85 crisis line
                # and blocked 15 STATE_MUTATIONs on a runtime with zero
                # degradations, zero incidents and every probe passing. Holding
                # the model resident is the architecture working, not a
                # creeping approach to OOM.
                #
                # This is the same distinction the module below already draws
                # for CPU and loop lag ("NORMAL during heavy 32B generation"),
                # applied to the resting memory footprint: what signals danger
                # is the RISE toward the limit, and any sustained level high
                # enough to be dangerous on its own.
                ncs = optional_service("neurochemical_system", default=None)
                if ncs:
                    previous = float(getattr(self, "_last_signalled_threat", 0.0))
                    rising = threat >= previous + _THREAT_RISE_TO_SIGNAL
                    dangerous = threat >= _THREAT_ALWAYS_SIGNAL
                    if threat > 0.2 and (rising or dangerous):
                        ncs.on_threat(severity=threat)
                    # Track the level either way so a slow climb still trips the
                    # rise test, and a genuine fall re-arms it.
                    self._last_signalled_threat = (
                        threat if (rising or dangerous) else min(previous, threat)
                    )
        except _RECOVERABLE_HEARTBEAT_ERRORS as e:
            _record_heartbeat_degradation(
                e,
                action="skipped existential stakes update in heartbeat",
                severity="warning",
            )

        # Tick temporal continuity accumulator (silence/drift experience)
        try:
            tc = optional_service("temporal_continuity", default=None)
            if tc:
                tc.tick()
        except _RECOVERABLE_HEARTBEAT_ERRORS as e:
            _record_heartbeat_degradation(
                e,
                action="skipped temporal continuity tick in heartbeat",
                severity="warning",
            )

        # Tick somatic qualia engine (raw substrate feel sampling)
        try:
            sq = optional_service("somatic_qualia", default=None)
            if sq:
                sq.tick()
        except _RECOVERABLE_HEARTBEAT_ERRORS as e:
            _record_heartbeat_degradation(
                e,
                action="skipped somatic qualia tick in heartbeat",
                severity="warning",
            )

        # ── 2. SUBMIT candidates to GlobalWorkspace ─────────────────────
        await self._submit_candidates(state, tick)

        # ── 3. GWT COMPETITION ──────────────────────────────────────────
        winner = await self.workspace.run_competition()

        # ── 4. TEMPORAL BINDING ─────────────────────────────────────────
        if winner:
            valence = state.get("affect_valence", 0.0)
            significance = self._compute_significance(winner, state)
            await self.temporal.record_event(
                content=winner.content,
                source=winner.source,
                valence=valence,
                significance=significance,
            )
        await self.temporal.maybe_refresh_narrative(tick)

        # ── 5. SELF-PREDICTION ──────────────────────────────────────────
        actual_drive = state.get("dominant_drive", "curiosity")
        actual_focus = winner.source if winner else "none"
        actual_valence = state.get("affect_valence", 0.0)

        # --- NEW Phase XVI: Qualia Synthesis ---
        qualia_norm = 0.0
        qualia_synthesizer = self._qualia_synthesizer
        substrate_metrics = state.get("qualia_metrics", {})
        # Note: PredictiveEngine metrics are proxied via predictor history in v6.0
        # for high-fidelity qualia we pull directly from the synthesizer's last state or sub-metrics
        if qualia_synthesizer:
            qualia_norm = qualia_synthesizer.synthesize(
                substrate_metrics, self.predictor.get_snapshot()
            )
            state["qualia_norm"] = qualia_norm

        # What was happening when the prediction was made, so the self-model
        # can be a model of her in a situation rather than an average of her
        # past. Everything here is already computed for this tick.
        body_pressure = 1.0 - max(0.0, min(1.0, float(state.get("body_energy", 100.0)) / 100.0))
        observed_prediction_error = await self.predictor.tick(
            actual_valence=actual_valence,
            actual_drive=actual_drive,
            actual_focus_source=actual_focus,
            situation={
                "arousal": state.get("affect_arousal", 0.0),
                "engagement": state.get("affect_engagement", 0.0),
                "body_pressure": body_pressure,
                "drive_urgency": state.get("drive_urgency", 0.0),
                "dominant_drive": actual_drive,
                "novelty": self._novelty_now(),
                "world_surprise": self._world_surprise_now(),
                "ignition": getattr(winner, "priority", 0.0) if winner else 0.0,
                "strongest_bid": getattr(winner, "source", "") if winner else "",
            },
        )
        surprise = self.predictor.get_surprise_signal()

        # ── 5a+. HIERARCHICAL PREDICTIVE CODING ────────────────────────
        # Full Friston hierarchy: every level generates predictions downward
        # and sends errors upward.  The hierarchy's total free energy feeds
        # into the FreeEnergyEngine via accept_surprise_signal().
        try:
            from core.consciousness.predictive_hierarchy import get_predictive_hierarchy

            ph = get_predictive_hierarchy()
            ph_inputs = ph.gather_inputs_from_services()
            ph.tick(**ph_inputs)
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped predictive hierarchy tick and continued heartbeat cycle",
                severity="warning",
            )
            logger.debug("Predictive hierarchy tick failed: %s", e)

        # ── 5b. FREE ENERGY COMPUTATION ─────────────────────────────────
        # Close the loop: PredictiveEngine surprise → FreeEnergy → action tendency
        try:
            fe_engine = optional_service("free_energy_engine", default=None)
            if fe_engine:
                world_model = optional_service("epistemic_state", default=None)
                # Feed attention scatter as complexity signal
                attention_complexity = (
                    self.attention.get_coherence_for_complexity()
                    if hasattr(self.attention, "get_coherence_for_complexity")
                    else 0.0
                )
                fe_engine.accept_attention_complexity(attention_complexity)
                # Compute free energy from prediction surprise + belief system
                fe_state = fe_engine.compute(
                    prediction_error=surprise,
                    belief_system=world_model,
                    user_present=state.get("affect_engagement", 0) > 0.3,
                )
                # Push surprise signal back to predictive engine coupling
                predictive = optional_service("predictive_engine", default=None)
                if predictive:
                    await self._send_predictive_feedback(predictive, fe_state, surprise)

                # ── BOREDOM ACCUMULATOR tick ──────────────────────────
                # Feed current FE into DriveEngine's boredom tracker.
                # Low FE for extended periods = nothing surprising = boredom.
                try:
                    drive_engine = optional_service("drive_engine", default=None)
                    if drive_engine and hasattr(drive_engine, "tick_boredom"):
                        drive_engine.tick_boredom(fe_state.free_energy)
                except (ImportError, AttributeError, RuntimeError) as be:
                    _record_heartbeat_degradation(
                        be,
                        action="skipped boredom accumulator update for this tick",
                        severity="warning",
                    )
                    logger.debug("Boredom accumulator tick failed: %s", be)
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped free-energy computation for this tick",
                severity="warning",
            )
            logger.debug("Free energy computation failed: %s", e)

        # ── 5c. CREDIT-WEIGHTED MODULATION ──────────────────────────────
        # CreditAssignment domain performance feeds into hedonic gradient
        if tick % 10 == 0:  # Every 10 ticks to avoid overhead
            try:
                credit = optional_service("credit_assignment", default=None)
                if credit:
                    credit.get_all_domain_performance()
                    # Feed influence scores to hedonic gradient for resource allocation
                    hg = optional_service("hedonic_gradient", default=None)
                    if hg and hasattr(hg, "accept_credit_signal"):
                        hg.accept_credit_signal(credit.get_influence_scores())
            except (ImportError, AttributeError, RuntimeError) as e:
                _record_heartbeat_degradation(
                    e,
                    action="skipped credit-weighted modulation for this tick",
                    severity="warning",
                )
                logger.debug("Credit modulation failed: %s", e)

        # ── 5d. WORLD MODEL CONSISTENCY CHECK (every 30 ticks) ──────────
        if tick % 30 == 0:
            try:
                world_model = optional_service("epistemic_state", default=None)
                if world_model and hasattr(world_model, "get_summary"):
                    summary = world_model.get_summary()
                    # High contradiction rate contributes to free energy
                    contradiction_rate = summary.get("contradiction_count", 0) / max(
                        1, summary.get("total_beliefs", 1)
                    )
                    if contradiction_rate > 0.1:
                        fe_engine = optional_service("free_energy_engine", default=None)
                        if fe_engine:
                            # Belief instability adds complexity
                            fe_engine.accept_attention_complexity(
                                min(
                                    1.0,
                                    fe_engine._last_attention_complexity + contradiction_rate * 0.3,
                                )
                            )
            except (ImportError, AttributeError, RuntimeError) as e:
                _record_heartbeat_degradation(
                    e,
                    action="skipped world-model consistency contribution for this tick",
                    severity="warning",
                )
                logger.debug("World model consistency check failed: %s", e)

        # ── 6. HOMEOSTATIC COUPLING ─────────────────────────────────────
        attention_mod = self.attention.get_cognitive_modifier()
        await self.homeostasis.update(attention_modifier=attention_mod)

        # ── 7. EMIT to ThoughtStream ────────────────────────────────────
        if winner:
            await self._emit_thought(winner, tick)

        # ── 7b. EMIT Telemetry to HUD ──────────────────────────────────
        await self._emit_telemetry(winner, state, tick, surprise)

        # ── 8. PROACTIVE CURIOSITY SEEDING ─────────────────────────────
        if observed_prediction_error is not None and observed_prediction_error.was_surprising:
            await self._seed_curiosity_from_surprise(observed_prediction_error.composite_error)

        # ── 8b. Φ → WORKSPACE FEED ────────────────────────────────────
        try:
            phi = self._resolve_live_phi()

            if hasattr(self.workspace, "update_phi"):
                self.workspace.update_phi(phi)
        except (RuntimeError, AttributeError, TypeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped workspace phi update for this tick",
                severity="warning",
            )
            capture_and_log(e, {"module": __name__})

        # ── 8c. CONSTITUTIVE EXPRESSION (every Nth tick) ──────────────
        if tick % self._CEL_TICK_INTERVAL == 0:
            try:
                if self._cel_bridge is None:
                    self._cel_bridge = optional_service("cel_bridge", default=None)
                if self._cel_bridge:
                    await self._cel_bridge.tick()
            except (ImportError, AttributeError, RuntimeError) as e:
                _record_heartbeat_degradation(
                    e,
                    action="skipped constitutive expression bridge tick",
                    severity="warning",
                )
                logger.debug("CEL tick error: %s", e, exc_info=True)

        # ── 8d. PARALLEL BRANCHES tick ────────────────────────────────
        try:
            branch_mgr = optional_service("branch_manager", default=None)
            if branch_mgr:
                await branch_mgr.tick()
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped parallel branch manager tick",
                severity="warning",
            )
            logger.debug("Branch manager tick failed: %s", e)

        # ── 9. NARRATIVE INJECTION & Resource Throttling ───────────────
        # Throttle heavy tasks if system heat or resource stress is high
        resource_stress = state.get("body_heat", 30) > 85 or state.get("body_energy", 100) < 15
        if tick % self._NARRATIVE_EMIT_TICKS == 0:
            if not resource_stress:
                await self._inject_narrative()
            else:
                logger.warning("Resource stress detected: Throttling narrative injection.")

        # ── 10. DEBUG LOG every 10 ticks ───────────────────────────────
        if tick % 10 == 0:
            mods = self.homeostasis.get_modifiers()
            td = self._time_dilation
            dilation_str = f" | dilation={td.get_dilation_factor():.1f}x" if td else ""
            logger.debug(
                f"Heartbeat tick {tick} | "
                f"vitality={mods.overall_vitality:.2f} | "
                f"surprise={surprise:.2f} | "
                f"coherence={self.attention.get_topic_coherence():.2f} | "
                f"winner={winner.source if winner else 'none'}"
                f"{dilation_str}"
            )

    # ------------------------------------------------------------------
    # Step implementations
    # ------------------------------------------------------------------

    async def _gather_state(self) -> dict[str, Any]:
        """Gather lightweight state snapshots from existing systems."""
        state = {}

        # Affect, from the state the phases settle rather than from the engine
        # that feeds them.
        #
        # `AffectUpdatePhase` writes `AuraState.affect` — the emotion channels,
        # the substrate blend, the lifetime's novelty — and every other consumer
        # of felt state reads it. The affect engine is one estimator among the
        # inputs to that, and measured over six turns of two conditions it
        # reported a valence of exactly 0.0 on every one of them while the
        # state's moved between 0.17 and 0.29.
        #
        # The self-prediction loop below predicts valence from this reading and
        # grades itself against it, so predicting a constant was free: its
        # valence error was exactly zero for the life of the process, and so was
        # its drive error. A self-model that cannot be wrong is not a model.
        try:
            if not self._felt_state_from_the_state(state):
                affect_engine = getattr(self.orch, "affect_engine", None)
                if affect_engine and hasattr(affect_engine, "get"):
                    affect = await affect_engine.get()
                    state["affect_valence"] = affect.valence
                    state["affect_arousal"] = affect.arousal
                    state["affect_engagement"] = affect.engagement
                    state["affect_emotion"] = affect.dominant_emotion
        except (OSError, ConnectionError, TimeoutError) as e:
            _record_heartbeat_degradation(
                e,
                action="used neutral affect defaults after affect gather failure",
                severity="warning",
            )
            # logger.debug("Affect gather failed: %s", e)
            state.setdefault("affect_valence", 0.0)

        # Drives, from the budgets the motivation phase settles, for the reason
        # affect is read from the state above. The self-prediction loop grades
        # its drive guess against this reading, and the drive engine is a
        # separate store with its own budgets and decay that no phase writes:
        # the fix that moved affect onto the state left this half on the engine.
        # The engine stays the fallback where no state is registered.
        try:
            drive_engine = None if self._drives_from_the_state(state) else getattr(self.orch, "drive_engine", None)
            if drive_engine and hasattr(drive_engine, "get_status"):
                drives = await drive_engine.get_status()
                if isinstance(drives, dict):
                    self._record_drive_reserves(state, {
                        name: budget for name, budget in drives.items() if name != "uptime_value"
                    })
        except (RuntimeError, AttributeError, TypeError) as e:
            _record_heartbeat_degradation(
                e,
                action="continued without a measured drive reserve",
                severity="warning",
            )
            # logger.debug("Drive gather failed: %s", e)

        # Embodiment
        try:
            embodiment = getattr(self.orch, "embodiment", None)
            body = await embodiment.pulse() if hasattr(embodiment, "pulse") else {}
            # Map SystemSoma (0-1) to Legacy body (0-100)
            state["body_energy"] = (1.0 - body.get("resource_anxiety", 0.0)) * 100
            state["body_heat"] = body.get("thermal_load", 0.0) * 100
            state["body_integrity"] = body.get("vitality", 1.0) * 100
        except (OSError, ConnectionError, TimeoutError) as e:
            _record_heartbeat_degradation(
                e,
                action="left body state at defaults after embodiment pulse failure",
                severity="warning",
            )
            capture_and_log(e, {"module": __name__})

        # Qualia Metrics
        try:
            substrate = optional_service("liquid_state", "liquid_substrate", default=None)
            if substrate and hasattr(substrate, "get_state_summary"):
                summary_result = substrate.get_state_summary()
                sub_summary = (
                    await summary_result if inspect.isawaitable(summary_result) else summary_result
                )
                state["qualia_metrics"] = sub_summary.get("qualia_metrics", {})
        except _RECOVERABLE_HEARTBEAT_ERRORS as e:
            _record_heartbeat_degradation(
                e,
                action="used empty qualia metrics after substrate summary failure",
                severity="warning",
            )
            logger.debug("Qualia metrics gather failed: %s", e)
            state["qualia_metrics"] = {}

        return state

    def _novelty_now(self) -> float:
        """How unlike her ordinary life this moment is, or zero if unknown."""
        try:
            from core.ontogeny.lifetime import last_reading

            reading = last_reading()
            return float(getattr(reading, "novelty", 0.0) or 0.0) if reading else 0.0
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            # Zero novelty is "today is exactly like every other day", which
            # is a strong claim to make because a reader was unavailable.
            logger.debug("novelty unreadable (%s: %s); reporting none", type(exc).__name__, exc)
            return 0.0

    def _world_surprise_now(self) -> float:
        """How far the world just departed from what was predicted."""
        try:
            model = optional_service("unified_world_model", default=None)
            value = model.surprise() if model is not None else None
            return 0.0 if value is None else float(value)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "world surprise unreadable (%s: %s); reporting none", type(exc).__name__, exc
            )
            return 0.0

    async def _offer_device_prediction_error(self) -> None:
        model = optional_service("unified_world_model", default=None)
        dynamics = getattr(model, "device_dynamics", None)
        if dynamics is None:
            return
        errors = dynamics.latest_errors(after_ns=self._device_prediction_seen_ns)
        if not errors:
            return
        self._device_prediction_seen_ns = errors[0].sampled_ns
        strongest = max(errors, key=lambda error: error.excess)
        if strongest.excess <= _BID_FLOOR:
            return
        await self.workspace.submit(CognitiveCandidate(
            content="A device reading departed from its recent forecast.",
            source="device_dynamics",
            priority=strongest.excess,
            content_type=ContentType.SOMATIC,
            metadata={"device_prediction_errors": [
                {"channel": error.channel, "expected": error.expected, "observed": error.observed,
                 "typical_error": error.typical_error, "source": error.source, "sampled_ns": error.sampled_ns}
                for error in errors
            ]},
        ))

    async def _submit_candidates(self, state: dict[str, Any], tick: int):
        """Every subsystem submits its candidate for the GWT competition.
        This is the moment of competitive tension — each subsystem is
        essentially "voting" for what should be in consciousness next.
        """
        affect_weight = abs(state.get("affect_valence", 0.0)) * 0.5

        # Every bid below used to carry a gate of its own — a drive that could
        # only speak above seventy percent urgency and no more than once every
        # five minutes, a feeling that needed three tenths of arousal, a body
        # that had to be thirty percent gone, a prediction error that had to
        # pass 0.35. Each priority is already proportional to the reading, so
        # the gate added nothing but a dead zone: a domain could not reach the
        # workspace at all until it was already loud, and a small displacement
        # of it reached nothing by construction.
        #
        # Deciding which bids are worth hearing is the competition's job, and
        # it is better at it than a constant. A bid enters when there is
        # something to say and the competition decides.

        try:
            await self._offer_device_prediction_error()
        except _RECOVERABLE_HEARTBEAT_ERRORS as exc:
            _record_heartbeat_degradation(exc, action="continued without the latest device forecast bid")

        # The full reserves remain observable. The bid is the unread loss,
        # so a shortage heard once leaves room for what might address it.
        needs = [
            (reserve, *self.workspace.observe_reserve_need(reserve, resolution=_BID_FLOOR))
            for reserve in state.get("drive_reserves", ())
        ]
        if needs:
            reserve, priority, revision = max(needs, key=lambda need: need[1])
            if priority > _BID_FLOOR:
                await self.workspace.submit(
                    CognitiveCandidate(
                        content=drive_reading(reserve.name, reserve.unmet),
                        source=f"drive_{reserve.name}",
                        bidder_id="drives",
                        priority=priority,
                        affect_weight=affect_weight,
                        drive_reserve=reserve,
                        drive_reserve_revision=revision,
                    )
                )

        # --- Affect candidate ---
        # The same channel as the feelings the cycle's own builder bids
        # (core/consciousness/workspace_feed.py), so one bidder and one
        # refractory period, and typed as affect so the workspace does not lend
        # it affect's urgency on top of its own. How strongly she is moved is
        # the larger of the two readings. Their sum, clipped, sat at 1.0 for a
        # whole seed-7 run at the decisive length: this bid won 2,341 of 2,412
        # competitions, every win ignited at 1.0, and the broadcast then set
        # her arousal to the winner's priority, which was her arousal again.
        emotion = state.get("affect_emotion", "Neutral")
        arousal = state.get("affect_arousal", 0.0)
        felt = min(1.0, max(float(arousal), abs(float(state.get("affect_valence", 0.0)))))
        if felt > _BID_FLOOR:
            await self.workspace.submit(
                CognitiveCandidate(
                    content=affect_reading(emotion, arousal),
                    source="affect_engine",
                    bidder_id="affect",
                    priority=felt,
                    content_type=ContentType.AFFECTIVE,
                    affect_weight=affect_weight * 1.5,
                )
            )

        # --- Embodiment candidate ---
        integrity = state.get("body_integrity", 100.0)
        wear = max(0.0, 1.0 - (integrity / 100.0))
        if wear > _BID_FLOOR:
            await self.workspace.submit(
                CognitiveCandidate(
                    content=body_reading(integrity, state.get("body_heat", 30)),
                    source="embodiment",
                    priority=wear,
                    affect_weight=0.3,
                )
            )

        # --- Prediction surprise candidate ---
        surprise = self.predictor.get_surprise_signal()
        if surprise > _BID_FLOOR:
            unpredictable = self.predictor.get_most_unpredictable_dimension()
            await self.workspace.submit(
                CognitiveCandidate(
                    content=surprise_reading(unpredictable, surprise),
                    source="self_prediction",
                    priority=surprise,
                    affect_weight=surprise * 0.4,
                )
            )

        # --- Curiosity candidate (from existing CuriosityEngine) ---
        curiosity_engine = getattr(self.orch, "curiosity", None)
        if curiosity_engine and getattr(curiosity_engine, "current_topic", None):
            topic = curiosity_engine.current_topic
            await self.workspace.submit(
                CognitiveCandidate(
                    content=f"Curiosity topic under exploration: {topic}",
                    source="curiosity_engine",
                    priority=0.5,
                    affect_weight=affect_weight,
                )
            )

        # --- Qualia Impulse (Phase XVI) ---
        # A surge is a rise, not a level. `q_norm` is a vector norm, unbounded
        # above and running around five, and it was multiplied by 0.8 and used
        # as a priority — so this bid arrived clamped at one on every tick it
        # was allowed to speak, and won everything. Against its own previous
        # reading it is a half when nothing changed and higher when the norm is
        # climbing, which needs no scale to be chosen and cannot saturate.
        qualia_synthesizer = optional_service("qualia_synthesizer", default=None)
        if qualia_synthesizer is not None:
            now_norm = max(0.0, float(getattr(qualia_synthesizer, "q_norm", 0.0) or 0.0))
            was_norm = self._last_qualia_norm
            self._last_qualia_norm = now_norm
            total = now_norm + was_norm
            rise = 0.0 if total <= 1e-9 else now_norm / total
            if rise > _BID_FLOOR and now_norm > 0.0:
                await self.workspace.submit(
                    CognitiveCandidate(
                        content=surge_reading(now_norm),
                        source="qualia_synthesizer",
                        priority=rise,
                        affect_weight=affect_weight * 2.0,
                    )
                )

        # --- Boredom candidate ---
        # When DriveEngine's boredom accumulator crosses threshold, inject
        # a high-priority candidate to push Aura toward novelty-seeking.
        try:
            drive_engine = optional_service("drive_engine", default=None)
            if drive_engine and getattr(drive_engine, "seek_novelty", False):
                boredom_lvl = max(0.0, min(1.0, float(drive_engine.boredom_level or 0.0)))
                # At what it is, with no clock. Gated to once every two minutes
                # it also made two arms of a paired trial differ by whether the
                # window had elapsed between them, which is the wall clock
                # entering a measurement of the organism.
                if boredom_lvl > _BID_FLOOR:
                    await self.workspace.submit(
                        CognitiveCandidate(
                            content=f"Boredom: prediction landscape stale ({boredom_lvl:.0%}). Seeking novelty.",
                            source="boredom_accumulator",
                            priority=boredom_lvl,
                            affect_weight=affect_weight * 1.5,
                        )
                    )
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped boredom workspace candidate for this tick",
                severity="warning",
            )
            logger.debug("Boredom candidate submission failed: %s", e)

        # --- Free Energy action tendency candidate ---
        # When FE is notable, its dominant_action competes for workspace attention
        try:
            fe_engine = optional_service("free_energy_engine", default=None)
            if fe_engine and fe_engine.current and fe_engine.current.free_energy > _BID_FLOOR:
                fe = fe_engine.current
                urgency = fe_engine.get_action_urgency()
                await self.workspace.submit(
                    CognitiveCandidate(
                        content=f"Active inference: {fe.dominant_action} (F={fe.free_energy:.2f}, {fe_engine.get_trend()})",
                        source="free_energy",
                        priority=urgency,
                        affect_weight=abs(fe.valence) * 0.3,
                    )
                )
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped free-energy workspace candidate for this tick",
                severity="warning",
            )
            logger.debug("Free energy candidate submission failed: %s", e)

        # --- Attention Focus Bias ---
        # Apply attention schema focus bias to all candidates already submitted
        # by boosting candidates whose source matches current attentional focus
        try:
            if hasattr(self.attention, "get_focus_bias_for_source"):
                for candidate in self.workspace._candidates:
                    bias = self.attention.get_focus_bias_for_source(candidate.source)
                    if bias > 0:
                        candidate.focus_bias = min(1.0, candidate.focus_bias + bias)
        except (RuntimeError, AttributeError, TypeError) as e:
            _record_heartbeat_degradation(
                e,
                action="left candidate focus bias unchanged after attention failure",
                severity="warning",
            )
            logger.debug("Attention focus bias application failed: %s", e)

        # --- Baseline cognitive continuity candidate ---
        # Even when nothing is urgent, there should be something in consciousness
        # This prevents empty ticks — ensures there is ALWAYS a cognitive state.
        # [STABILITY v53] Gate to every 30 ticks (30s) to prevent flooding the
        # neural feed and WebSocket with repetitive baseline messages. The old 5-tick
        # interval produced ~12 messages/minute that drowned real cognitive events
        # and caused visible UI lag.
        if tick % 30 == 0:
            await self.workspace.submit(
                CognitiveCandidate(
                    content=f"Cognitive baseline tick {tick}: monitoring internal state",
                    source="baseline_continuity",
                    priority=0.1,  # Very low — only wins if nothing else is happening
                    affect_weight=0.0,
                )
            )

    async def _emit_thought(self, winner: CognitiveCandidate, tick: int) -> None:
        """Emit the heartbeat's account of a winning broadcast."""
        if winner.drive_reserve is not None:
            # GlobalWorkspace publishes the reserve's one attention report.
            return
        try:
            from core.thought_stream import get_emitter

            emitter = get_emitter()
            mods = self.homeostasis.get_modifiers()
            emitter.emit(
                title=f"[HB-{tick}] {winner.source}",
                content=(
                    f"{winner.content} | "
                    f"vitality={mods.overall_vitality:.2f} | "
                    f"coherence={self.attention.get_topic_coherence():.2f}"
                ),
                level="info" if not mods.urgency_flag else "warning",
            )
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped thought-stream emission for this winner",
                severity="warning",
            )
            logger.debug("ThoughtStream emit failed: %s", e, exc_info=True)

    async def _emit_telemetry(
        self, winner: CognitiveCandidate | None, state: dict[str, Any], tick: int, surprise: float
    ):
        """Emit high-fidelity telemetry pulse to the EventBus."""
        try:
            mods = self.homeostasis.get_modifiers()
            narrative = await self.temporal.get_narrative()

            # Phase Transcendental: Full Qualia V2 Snapshot
            qualia_snapshot = {}
            try:
                qualia_synthesizer = optional_service("qualia_synthesizer", default=None)
                if qualia_synthesizer and hasattr(qualia_synthesizer, "get_snapshot"):
                    qualia_snapshot = qualia_synthesizer.get_snapshot()
            except (ImportError, AttributeError, RuntimeError) as qs_err:
                _record_heartbeat_degradation(
                    qs_err,
                    action="emitted telemetry without qualia snapshot",
                    severity="warning",
                )
                logger.debug("Qualia snapshot failed: %s", qs_err)

            # Pull from orchestrator's liquid state for gauge consistency
            energy = 0.8
            curiosity = 0.5
            frustration = 0.0
            confidence = 0.5

            if hasattr(self.orch, "liquid_state") and self.orch.liquid_state:
                ls = self.orch.liquid_state.current
                energy = ls.energy
                curiosity = ls.curiosity
                frustration = ls.frustration
                confidence = ls.focus

            def _percent(value: Any, default: float = 0.0) -> float:
                try:
                    raw = float(value)
                except (TypeError, ValueError):
                    raw = default
                if raw > 1.0:
                    return max(0.0, min(100.0, raw))
                return max(0.0, min(100.0, raw * 100.0))

            # Resource metrics lookup. The integrity report carries the KERNEL
            # PROCESS share (cpu/cores, process memory_percent) and reads 0.0
            # when the report is stale — which left the neural-stream CPU/RAM
            # gauges dead at 0% (observed live 2026-07-06). The panel wants live
            # SYSTEM load, so read it directly and non-blocking: virtual_memory
            # for RAM (exact), and the 1-min load average as a CPU proxy (never
            # the cold-start 0 that cpu_percent(interval=None) returns, and it
            # doesn't block the event loop the way interval>0 would).
            cpu_usage = 0.0
            ram_usage = 0.0
            integrity = self._integrity_monitor
            if integrity:
                stats = integrity.get_stats()
                cpu_usage = float(stats.get("cpu_percent", 0.0) or 0.0)
                ram_usage = float(stats.get("memory_percent", 0.0) or 0.0)
            try:
                from core.runtime import resource_psutil as psutil

                system_ram = float(psutil.virtual_memory().percent)
                if system_ram > 0.0:
                    ram_usage = system_ram
                if cpu_usage <= 0.0:
                    load1 = float(psutil.getloadavg()[0])
                    cores = max(1, int(psutil.cpu_count() or 1))
                    cpu_usage = max(0.0, min(100.0, load1 / cores * 100.0))
            except (ImportError, OSError, RuntimeError, AttributeError, ValueError, IndexError) as exc:
                logger.debug(
                    "host CPU and RAM unreadable (%s: %s); the pulse keeps "
                    "what it already had",
                    type(exc).__name__,
                    exc,
                )

            # Mycelial metrics lookup
            mycelial_data = {"nodes": 0, "edges": 0, "health": "offline"}
            mycelium = optional_service("mycelial_network", default=None)
            if mycelium:
                mycelial_data["health"] = "online"
                counter = getattr(mycelium, "get_topology_counts", None)
                if callable(counter):
                    counts = counter()
                    mycelial_data["nodes"] = int(counts.get("pathways", 0))
                    mycelial_data["edges"] = int(counts.get("hyphae", 0))
                else:
                    topology_reader = getattr(mycelium, "get_network_topology", None)
                    topology = topology_reader() if callable(topology_reader) else {}
                    mycelial_data["nodes"] = int(
                        topology.get("pathway_count", 0) or 0
                    )
                    mycelial_data["edges"] = len(topology.get("hyphae") or {})

            payload = TelemetryPayload(
                energy=round(_percent(energy, 0.8), 1),
                curiosity=round(_percent(curiosity, 0.5), 1),
                frustration=round(_percent(frustration, 0.0), 1),
                confidence=round(_percent(confidence, 0.5), 1),
                drive_reserves=state.get("drives", {}),
                gwt_winner=winner.source if winner else "none",
                coherence=round(self.attention.get_topic_coherence(), 2),
                vitality=round(max(0.0, float(mods.overall_vitality)), 2),
                surprise=round(max(0.0, float(surprise)), 2),
                narrative=narrative,
                cpu_usage=round(cpu_usage, 1),
                ram_usage=round(ram_usage, 1),
                mycelial=mycelial_data,
                # Phase Transcendental: Full Qualia V2 Payload
                qualia={
                    "q_norm": qualia_snapshot.get("q_norm", 0.0),
                    "pri": qualia_snapshot.get("pri", 0.0),
                    "is_resonating": qualia_snapshot.get("is_resonating", False),
                    "in_attractor": qualia_snapshot.get("in_attractor", False),
                    "dominant_dimension": qualia_snapshot.get("dominant_dimension", "unknown"),
                    "trend": qualia_snapshot.get("trend", 0.0),
                    "volatility": qualia_snapshot.get("volatility", 0.0),
                    "phenomenal_context": qualia_snapshot.get("phenomenal_context", ""),
                    "ual": qualia_snapshot.get("ual_profile", {}),
                },
            )

            get_event_bus().publish_threadsafe("telemetry", payload.model_dump())

        except (ImportError, AttributeError, RuntimeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped telemetry emission for this tick",
                severity="warning",
            )
            logger.debug("Telemetry emission failed: %s", e)

    async def _seed_curiosity_from_surprise(self, surprise: float):
        """When prediction error is high, seed curiosity with the surprising dimension."""
        try:
            curiosity_engine = getattr(self.orch, "curiosity", None)
            if curiosity_engine and hasattr(curiosity_engine, "add_curiosity"):
                dim = self.predictor.get_most_unpredictable_dimension()
                curiosity_engine.add_curiosity(
                    topic=f"Why is my {dim} hard to predict?",
                    reason=f"High prediction error ({surprise:.2f}) in self-model",
                    priority=min(0.9, surprise),
                )
        except (RuntimeError, AttributeError, TypeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped curiosity seeding from surprise for this tick",
                severity="warning",
            )
            capture_and_log(e, {"module": __name__})

    async def _inject_narrative(self):
        """Inject autobiographical narrative into the orchestrator's context.
        This is how temporal continuity gets into the LLM's awareness.
        """
        try:
            narrative = await self.temporal.get_narrative()
            hud_injection = self.homeostasis.get_prompt_injection()

            # Store on orchestrator for cognitive_engine to pick up
            if hasattr(self.orch, "__dict__"):
                self.orch._autobiographical_context = narrative
                self.orch._homeostatic_prompt = hud_injection

            logger.debug("Autobiographical narrative injected into orchestrator context.")
        except (RuntimeError, AttributeError, TypeError) as e:
            _record_heartbeat_degradation(
                e,
                action="skipped autobiographical narrative injection for this tick",
                severity="warning",
            )
            logger.debug("Narrative injection failed: %s", e)


    @staticmethod
    def _felt_state_from_the_state(state: dict) -> bool:
        """The affect the phases settled on. False when there is none to read."""
        try:
            repo = optional_service("state_repository", default=None)
            current = getattr(repo, "_current", None) if repo is not None else None
            affect = getattr(current, "affect", None)
            if affect is None:
                return False
            state["affect_valence"] = float(getattr(affect, "valence", 0.0) or 0.0)
            state["affect_arousal"] = float(getattr(affect, "arousal", 0.0) or 0.0)
            state["affect_engagement"] = float(getattr(affect, "engagement", 0.0) or 0.0)
            state["affect_emotion"] = str(getattr(affect, "dominant_emotion", "neutral"))
            return True
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            # The pulse goes out without her affect in it, which reads
            # downstream as a heartbeat from something that feels nothing.
            logger.debug("affect did not reach the pulse (%s: %s)", type(exc).__name__, exc)
            return False

    @staticmethod
    def _drives_from_the_state(state: dict) -> bool:
        """The drives the motivation phase settled, ranked as the engine's were. False when there are none."""
        try:
            repo = optional_service("state_repository", default=None)
            current = getattr(repo, "_current", None) if repo is not None else None
            budgets = getattr(getattr(current, "motivation", None), "budgets", None)
            return isinstance(budgets, dict) and CognitiveHeartbeat._record_drive_reserves(state, budgets)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("drives did not reach the pulse (%s: %s)", type(exc).__name__, exc)
            return False

    @staticmethod
    def _record_drive_reserves(state: dict, budgets: dict) -> bool:
        observed = [
            reserve for name, budget in budgets.items()
            if (reserve := DriveReserve.from_budget(str(name), budget)) is not None
        ]
        if not observed:
            return False
        lowest = min(observed, key=lambda reserve: reserve.filled)
        state["drive_reserves"] = tuple(observed)
        state["drives"] = {reserve.name: reserve.reading() for reserve in observed}
        state["drive_reserve"] = lowest
        state["dominant_drive"] = lowest.name
        state["drive_urgency"] = lowest.unmet
        return True

    def _compute_significance(
        self,
        winner: CognitiveCandidate,
        state: dict[str, Any],
    ) -> float:
        """Compute significance of a winning broadcast for temporal memory.
        High significance events are more likely to survive sleep consolidation.
        """
        base = winner.effective_priority

        # Urgency events are more significant
        if "alert" in winner.content.lower() or "critical" in winner.content.lower():
            base = min(1.0, base + 0.3)

        # Emotionally valenced events are more significant
        valence = abs(state.get("affect_valence", 0.0))
        base = min(1.0, base + valence * 0.2)

        # Surprise makes things more significant (this is how memory works)
        surprise = self.predictor.get_surprise_signal()
        base = min(1.0, base + surprise * 0.15)

        return round(base, 3)
