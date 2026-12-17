from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from core.container import ServiceContainer
from core.continuity import is_evaluation_contamination
from core.goals.goal_text import is_actionable_goal_text, is_intrinsic_goal_text
from core.goals.standing_objective import is_valid_standing_objective
from core.goals.objective_lifecycle import (
    is_actionable_foreground_objective,
    is_transient_foreground_projection,
)
from core.predictive.predictive_self_model import PredictiveSelfModel
from core.runtime.errors import record_degradation
from core.runtime.proposal_governance import propose_governed_initiative_to_state
from core.state.aura_state import _origin_is_user_anchored
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.ExecutiveClosure")


def _stated_urgency(goal: Any) -> float:
    """What a goal says it is asking to be thought about now.

    The same rule the workspace prices a deliberation bid by, so the goals
    kept here are the goals that would have competed. A goal that states
    nothing has made no claim and sits at neutral.
    """
    if not isinstance(goal, dict):
        return 0.5
    stated = goal.get("urgency")
    if stated is None:
        return 0.5
    if isinstance(stated, str):
        named = {"critical": 1.0, "high": 0.8, "medium": 0.5, "normal": 0.5, "low": 0.25}
        return named.get(stated.strip().lower(), 0.5)
    try:
        return max(0.0, min(1.0, float(stated)))
    except (TypeError, ValueError):
        return 0.5


def _by_pressure(goals: list[Any]) -> list[Any]:
    """Hardest-pressing first, ties in the order they were written."""
    return sorted(goals, key=_stated_urgency, reverse=True)

_EXECUTIVE_CLOSURE_RECOVERABLE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    TimeoutError,
    OSError,
    LookupError,
    TypeError,
    ValueError,
)


def _record_closure_degradation(exc: BaseException, action: str) -> None:
    try:
        record_degradation("executive_closure", exc, severity="warning", action=action)
    except TypeError:
        record_degradation("executive_closure", exc)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _how_full_the_working_memory_is(state: Any) -> float:
    """Working-memory occupancy against the capacity the trimmer enforces.

    Imported inside the function: this module is on the import path of the
    state package it would otherwise reach at module load.
    """
    from core.state.one_working_memory import how_full

    return how_full(state)


@dataclass
class ObjectiveCommitment:
    """Tracks a foreground task commitment to prevent digital ADHD.

    Once the executive closure commits to a user-anchored objective, minor
    homeostatic fluctuations (CPU noise, mild free-energy, curiosity spikes)
    should dampen rather than dethrone the task.  Only critical integrity
    or vitality failures are allowed to interrupt.
    """
    objective: str
    origin: str = ""
    started_at: float = 0.0
    last_confirmed_at: float = 0.0
    min_hold_s: float = 240.0
    max_hold_s: float = 1200.0
    completed: bool = False
    interrupt_reason: str = ""

    def age_s(self, now: float) -> float:
        return max(0.0, now - self.started_at)

    def active(self, now: float) -> bool:
        if self.completed:
            return False
        return self.age_s(now) <= self.max_hold_s


@dataclass
class ExecutiveClosureSnapshot:
    timestamp: float = 0.0
    dominant_need: str = "stability"
    need_pressure: float = 0.0
    attention_focus: str = ""
    workspace_source: str = ""
    selected_objective: str = ""
    free_energy: float = 0.0
    phi_estimate: float = 0.0
    vitality: float = 1.0
    prediction_error: float = 0.0
    closure_score: float = 0.0
    active_goal_count: int = 0
    pending_initiatives: int = 0
    motivation_pressures: dict[str, float] = field(default_factory=dict)
    # Hysteresis tracking
    committed_objective: str = ""
    commitment_age_s: float = 0.0
    hysteresis_active: bool = False
    interrupt_allowed: bool = False
    interrupt_reason: str = ""


class ExecutiveClosureEngine:
    """Bind Aura's distributed loops into a single recurrent control surface.

    This layer does not replace the existing heartbeat, workspace, volition, or
    homeostatic systems. It fuses their outputs into the authoritative runtime
    state that MindTick phases consume downstream.
    """

    _SELF_MODEL_SYNC_INTERVAL_S = 30.0
    _GOAL_SYNC_INTERVAL_S = 20.0
    _VOLITION_SEED_INTERVAL_S = 8.0
    _HOMEOSTASIS_PULSE_INTERVAL_S = 2.0
    _HOMEOSTASIS_PULSE_TIMEOUT_S = 0.35
    _BOOT_WARMUP_CYCLES = 12

    _OBJECTIVE_TEMPLATES = {
        "stability": "Stabilize runtime load and preserve continuous cognition.",
        "integrity": "Protect identity, memory integrity, and process continuity.",
        "curiosity": "Investigate the most novel unresolved pattern in the current context.",
        "social": "Seek clearer social grounding and relational understanding.",
        "growth": "Consolidate learning into durable improvements.",
    }

    def __init__(self):
        self._predictive_self = PredictiveSelfModel(dim=32)
        self._last_snapshot = ExecutiveClosureSnapshot()
        self._last_self_model_sync = 0.0
        self._last_goal_sync = 0.0
        # Each hierarchy goal her store was found to hold open, and how her store stood then
        # (_settle_what_her_store_ended).
        self._found_open: dict[str, tuple[float, int]] = {}
        self._last_volition_seed = 0.0
        self._last_homeostasis_pulse = 0.0
        self._cached_homeostasis_status: dict[str, float] = {}
        self._self_model_sync_task: asyncio.Task[Any] | None = None
        # Hysteresis: commitment tracking
        self._commitment: ObjectiveCommitment | None = None
        self._MIN_USER_TASK_HOLD_S = 240.0
        self._MAX_USER_TASK_HOLD_S = 1200.0
        self._SWITCH_COOLDOWN_S = 45.0
        self._last_objective_switch = 0.0

    async def integrate(self, state: Any) -> Any:
        now = time.time()
        warmup_mode = int(getattr(state, "loop_cycle", 0) or 0) < self._BOOT_WARMUP_CYCLES
        background_commitment = ""

        current_objective = str(getattr(state.cognition, "current_objective", "") or "").strip()
        current_origin = str(getattr(state.cognition, "current_origin", "") or "")
        foreground_chat_active = bool(
            current_objective
            and _origin_is_user_anchored(current_origin)
            and not is_actionable_foreground_objective(current_objective)
        )
        if is_evaluation_contamination(current_objective):
            state.cognition.current_objective = None
            current_objective = ""
            foreground_chat_active = False
        if current_objective and not _origin_is_user_anchored(current_origin):
            background_commitment = current_objective
            state.cognition.current_objective = None

        homeostasis_status = await self._get_homeostasis_status(warmup=warmup_mode)
        closed_loop_status = self._get_closed_loop_status()
        workspace_snapshot = self._get_workspace_snapshot()

        prediction_error = self._observe_state_vector(state, closed_loop_status, homeostasis_status)
        pressures = self._compute_pressures(state, homeostasis_status, closed_loop_status, prediction_error)
        interaction_signals = self._get_interaction_signals_status()
        fused_interaction = dict(interaction_signals.get("fused", {}) or {})
        if fused_interaction:
            engagement = _clamp01(float(fused_interaction.get("engagement", 0.0) or 0.0))
            hesitation = _clamp01(float(fused_interaction.get("hesitation", 0.0) or 0.0))
            attention = _clamp01(float(fused_interaction.get("attention_available", 0.5) or 0.5))
            pressures["social"] = max(float(pressures.get("social", 0.0) or 0.0), engagement * 0.72)
            pressures["stability"] = max(float(pressures.get("stability", 0.0) or 0.0), hesitation * 0.48)
            pressures["curiosity"] = max(float(pressures.get("curiosity", 0.0) or 0.0), engagement * attention * 0.45)

        # ── Executive Hysteresis ──────────────────────────────────────
        # CRITICAL FIX (2026-04-28): Prevents digital ADHD.  When a
        # user-anchored task is committed, minor homeostatic noise
        # (CPU load, mild free-energy, curiosity spikes) is dampened.
        # Only critical vitality/integrity failures can interrupt.
        self._refresh_commitment(state, now)
        commitment = self._active_commitment(now)

        if commitment and self._task_completion_observed(state):
            commitment.completed = True
            commitment = None

        interrupt_reason = ""
        hysteresis_active = False

        if commitment:
            interrupt_reason = self._critical_interrupt_reason(
                pressures=pressures,
                homeostasis_status=homeostasis_status,
                closed_loop_status=closed_loop_status,
            )
            if not interrupt_reason:
                pressures = self._apply_executive_hysteresis(
                    pressures, commitment=commitment,
                )
                hysteresis_active = True

        dominant_need, need_pressure = max(
            pressures.items(),
            key=lambda item: item[1],
        ) if pressures else ("stability", 0.0)

        if not getattr(state.cognition, "current_objective", None):
            await asyncio.to_thread(self._settle_what_her_store_ended)
        selected_objective = self._select_objective(
            state,
            dominant_need=dominant_need,
            need_pressure=need_pressure,
            workspace_snapshot=workspace_snapshot,
        )

        # Hysteresis override: keep committed objective stable.
        if commitment and not interrupt_reason:
            selected_objective = commitment.objective
            # The commitment holds the task against her own noise, not against
            # the person. When they have just said something that is not a
            # task, the turn answers them and the task waits behind it. This
            # wrote the task over their words: on 23 October, asked "How are you
            # feeling right now?" after an earlier "Write today's plan into
            # notes.txt.", twenty of her answers were a refusal of a file write.
            if foreground_chat_active:
                background_commitment = background_commitment or commitment.objective
            else:
                state.cognition.current_objective = commitment.objective
            state.cognition.modifiers["executive_hysteresis"] = {
                "active": True,
                "committed_objective": commitment.objective,
                "age_s": round(commitment.age_s(now), 2),
                "dampened_minor_homeostasis": True,
            }
        elif interrupt_reason:
            state.cognition.modifiers["executive_hysteresis"] = {
                "active": False,
                "committed_objective": commitment.objective if commitment else "",
                "interrupt_allowed": True,
                "interrupt_reason": interrupt_reason,
            }
        else:
            state.cognition.modifiers.pop("executive_hysteresis", None)
        active_goal_count = self._sync_active_goals(
            state,
            selected_objective,
            persist_selected=not foreground_chat_active,
            pressure=need_pressure,
            need=dominant_need,
            pressures=pressures,
        )

        if is_actionable_goal_text(selected_objective) and not getattr(state.cognition, "current_objective", None):
            state, decision = await propose_governed_initiative_to_state(
                state,
                selected_objective,
                orchestrator=None,
                source="executive_closure",
                kind="executive_closure",
                urgency=max(0.45, min(0.98, need_pressure)),
                triggered_by=dominant_need,
                metadata={
                    "workspace_focus": workspace_snapshot.get("last_content"),
                    "workspace_source": workspace_snapshot.get("last_winner"),
                    "dominant_need": dominant_need,
                    "need_pressure": round(need_pressure, 4),
                },
            )
            logger.debug("ExecutiveClosure: queued selected objective via executive authority (%s).", decision.get("reason"))

        _ws_content = str(workspace_snapshot.get("last_content") or "")
        _ws_source = str(workspace_snapshot.get("last_winner") or "")
        # Never promote internal housekeeping (baseline ticks, drive alerts)
        # into attention_focus — it leaks into user-facing fallback responses.
        _internal_sources = {"baseline_continuity", "drive_growth", "drive_social"}
        if (
            _ws_content
            and not is_evaluation_contamination(_ws_content)
            and _ws_source not in _internal_sources
            and "baseline tick" not in _ws_content.lower()
        ):
            state.cognition.attention_focus = _ws_content
        elif is_evaluation_contamination(state.cognition.attention_focus):
            state.cognition.attention_focus = ""

        if is_actionable_goal_text(selected_objective) and not foreground_chat_active:
            state.cognition.modifiers["executive_objective"] = selected_objective
        else:
            state.cognition.modifiers.pop("executive_objective", None)
        if background_commitment:
            state.cognition.modifiers["executive_background_commitment"] = background_commitment
        else:
            state.cognition.modifiers.pop("executive_background_commitment", None)
        state.cognition.modifiers["executive_dominant_need"] = dominant_need
        state.cognition.modifiers["executive_need_pressure"] = round(need_pressure, 4)
        state.cognition.modifiers["prediction_error"] = round(prediction_error, 4)

        state.loop_cycle = int(closed_loop_status.get("cycle_count") or (state.loop_cycle + 1))
        state.free_energy = float(closed_loop_status.get("free_energy", state.free_energy))
        # A default may not overwrite a measurement.
        #
        # This read phi_estimate with a fallback of 0.0 and then assigned it to
        # BOTH phi_estimate and phi. When the closed loop had nothing to report —
        # it is not running in every context this phase runs in — the zero won,
        # and it won against a phi that PhiConsciousnessPhase had computed one
        # phase earlier. Measured across three objectives: 0.3256, 0.3237, 0.3237
        # out of phi consciousness, and 0.0 out of here, every time.
        #
        # So the workspace's own reading never reached higher-order monitoring or
        # the self model, and the links out of the workspace measured 0.009 and
        # below in the effective connectome. An absent reading now leaves what
        # the earlier phase measured.
        reported_phi = (
            closed_loop_status.get("phi_estimate")
            if closed_loop_status.get("phi_measured", True)
            else None
        )
        if reported_phi is not None:
            phi_estimate = float(reported_phi)
            state.phi_estimate = phi_estimate
            state.phi = phi_estimate
        else:
            if state.phi:
                # The estimate has no other writer at all, so carry the
                # measurement into it rather than leaving a field nothing fills.
                #
                # Every turn, not only the first. The guard here was
                # `not state.phi_estimate`, which filled the field once and
                # latched it: with the closed loop silent there is no earlier
                # reading to protect, so all the guard did was keep the first
                # value for the life of the state while `phi` moved underneath
                # it. Recurrent cognition's own headline number was a constant
                # in every recording the battery has made.
                state.phi_estimate = float(state.phi)
            # And bind the local from what the state now holds. The first
            # version bound it only on the branch where the closed loop
            # reported, and three lines below read it unconditionally — so in
            # the case this change was written for, an absent report, the phase
            # raised UnboundLocalError and died on every turn.
            phi_estimate = float(state.phi_estimate or state.phi or 0.0)
        state.vitality = float(homeostasis_status.get("will_to_live", state.vitality))

        state.response_modifiers["executive_closure"] = {
            "dominant_need": dominant_need,
            "need_pressure": round(need_pressure, 4),
            "attention_focus": state.cognition.attention_focus,
            "workspace_source": workspace_snapshot.get("last_winner"),
            "selected_objective": selected_objective,
            "background_commitment": background_commitment,
            "prediction_error": round(prediction_error, 4),
            "free_energy": round(state.free_energy, 4),
            "phi_estimate": round(phi_estimate, 4),
            "vitality": round(state.vitality, 4),
            "interaction_signals": interaction_signals,
            # Hysteresis state
            "hysteresis_active": hysteresis_active,
            "committed_objective": commitment.objective if commitment else "",
            "commitment_age_s": round(commitment.age_s(now), 2) if commitment else 0.0,
            "interrupt_allowed": bool(interrupt_reason),
            "interrupt_reason": interrupt_reason,
        }

        if not state.cognition.phenomenal_state:
            state.cognition.phenomenal_state = (
                f"Attention converges on {state.cognition.attention_focus or 'internal monitoring'}. "
                f"Dominant need is {dominant_need}. "
                f"Free energy is {state.free_energy:.3f}."
            )

        closure_score = self._compute_closure_score(
            free_energy=state.free_energy,
            phi_estimate=phi_estimate,
            vitality=state.vitality,
            prediction_error=prediction_error,
            has_focus=bool(state.cognition.attention_focus),
            has_objective=bool(selected_objective or state.cognition.current_objective),
        )

        self._last_snapshot = ExecutiveClosureSnapshot(
            timestamp=now,
            dominant_need=dominant_need,
            need_pressure=round(need_pressure, 4),
            attention_focus=str(state.cognition.attention_focus or ""),
            workspace_source=str(workspace_snapshot.get("last_winner") or ""),
            selected_objective=str(selected_objective or state.cognition.current_objective or ""),
            free_energy=round(state.free_energy, 4),
            phi_estimate=round(phi_estimate, 4),
            vitality=round(state.vitality, 4),
            prediction_error=round(prediction_error, 4),
            closure_score=round(closure_score, 4),
            active_goal_count=active_goal_count,
            pending_initiatives=len(getattr(state.cognition, "pending_initiatives", []) or []),
            motivation_pressures={k: round(v, 4) for k, v in pressures.items()},
            committed_objective=commitment.objective if commitment else "",
            commitment_age_s=round(commitment.age_s(now), 2) if commitment else 0.0,
            hysteresis_active=hysteresis_active,
            interrupt_allowed=bool(interrupt_reason),
            interrupt_reason=interrupt_reason,
        )

        self._maybe_sync_self_model(
            self._last_snapshot,
            warmup=warmup_mode or foreground_chat_active,
        )
        # A person's task is theirs. The commitment keeps it stable while
        # they wait; syncing it into her own goal hierarchy made it hers to
        # pursue afterwards, without them and without their authority. LIVE
        # 2026-07-25 to 2026-09-20: "Find out who wrote the novel Solaris and
        # reply with just the author's name" — an endurance probe's turn —
        # sat in ~/.aura/goals.json for two months, was ranked first of seven
        # initiatives, and ran as a background tick sixteen times in one
        # uptime, each web_search refused by the Will for lack of a lease,
        # each refusal a warning, and nobody there to reply to.
        theirs = bool(commitment and selected_objective == commitment.objective) or (
            bool(selected_objective) and self._is_user_task(selected_objective, current_origin)
        )
        self._maybe_sync_goal_hierarchy(
            selected_objective,
            dominant_need,
            need_pressure,
            warmup=warmup_mode or foreground_chat_active or theirs,
        )

        return state

    def get_status(self) -> dict[str, Any]:
        return asdict(self._last_snapshot)

    def _observe_state_vector(
        self,
        state: Any,
        closed_loop_status: dict[str, Any],
        homeostasis_status: dict[str, float],
    ) -> float:
        vec = np.zeros((32,), dtype=np.float32)

        budgets = getattr(state.motivation, "budgets", {}) or {}

        def budget_level(name: str, default: float = 50.0) -> float:
            payload = budgets.get(name, {})
            capacity = float(payload.get("capacity", 100.0) or 100.0)
            level = float(payload.get("level", default) or default)
            return _clamp01(level / max(1.0, capacity))

        vec[0] = float(getattr(state.affect, "valence", 0.0))
        vec[1] = float(getattr(state.affect, "arousal", 0.5))
        vec[2] = float(getattr(state.affect, "curiosity", 0.5))
        vec[3] = float(getattr(state.affect, "engagement", 0.5))
        vec[4] = float(getattr(state.affect, "social_hunger", 0.5))
        vec[5] = budget_level("energy")
        vec[6] = budget_level("curiosity")
        vec[7] = budget_level("social")
        vec[8] = budget_level("integrity")
        vec[9] = budget_level("growth")
        vec[10] = float(homeostasis_status.get("integrity", 1.0))
        vec[11] = float(homeostasis_status.get("persistence", 1.0))
        vec[12] = float(homeostasis_status.get("metabolism", 1.0))
        vec[13] = float(homeostasis_status.get("sovereignty", 1.0))
        vec[14] = float(homeostasis_status.get("will_to_live", 1.0))
        vec[15] = _clamp01(float(getattr(state.soma.hardware, "get", lambda *_: 0.0)("cpu_usage", 0.0)) / 100.0) if hasattr(state.soma, "hardware") else 0.0
        vec[16] = _clamp01(float(getattr(state.soma.hardware, "get", lambda *_: 0.0)("vram_usage", 0.0)) / 100.0) if hasattr(state.soma, "hardware") else 0.0
        vec[17] = _clamp01(float(getattr(state.soma.hardware, "get", lambda *_: 0.0)("temperature", 0.0)) / 100.0) if hasattr(state.soma, "hardware") else 0.0
        vec[18] = _clamp01(len(getattr(state.world, "recent_percepts", []) or []) / 20.0)
        # Against the capacity that is actually enforced. Divided by 20 this
        # sat at 1.0 for everything past the twentieth exchange, so the
        # element carried no prediction signal for most of a conversation.
        vec[19] = _clamp01(_how_full_the_working_memory_is(state))
        vec[20] = _clamp01(len(getattr(state.cognition, "pending_initiatives", []) or []) / 10.0)
        vec[21] = _clamp01(len(getattr(state.cognition, "active_goals", []) or []) / 10.0)
        vec[22] = _clamp01(float(getattr(state, "free_energy", 0.0)))
        vec[23] = _clamp01(float(closed_loop_status.get("free_energy", 0.0)))
        vec[24] = _clamp01(float(closed_loop_status.get("phi_estimate", 0.0)))
        vec[25] = _clamp01(float(getattr(state.cognition, "conversation_energy", 0.5)))
        vec[26] = _clamp01(float(getattr(state.cognition, "discourse_depth", 0)) / 10.0)
        vec[27] = 1.0 if getattr(state.cognition, "current_objective", None) else 0.0
        vec[28] = 1.0 if getattr(state.cognition, "attention_focus", None) else 0.0
        vec[29] = 1.0 if getattr(state.cognition, "phenomenal_state", None) else 0.0
        vec[30] = _clamp01(float(getattr(state, "vitality", 1.0)))
        vec[31] = _clamp01(float(getattr(state, "phi_estimate", 0.0)))

        return float(self._predictive_self.observe_and_update(vec, lr=0.015))

    def _compute_pressures(
        self,
        state: Any,
        homeostasis_status: dict[str, float],
        closed_loop_status: dict[str, Any],
        prediction_error: float,
    ) -> dict[str, float]:
        budgets = getattr(state.motivation, "budgets", {}) or {}

        def deficit(name: str) -> float:
            payload = budgets.get(name, {})
            capacity = float(payload.get("capacity", 100.0) or 100.0)
            level = float(payload.get("level", capacity) or capacity)
            return _clamp01(1.0 - (level / max(1.0, capacity)))

        cpu_pressure = _clamp01(float(getattr(state.soma, "hardware", {}).get("cpu_usage", 0.0)) / 100.0)
        free_energy = _clamp01(float(closed_loop_status.get("free_energy", getattr(state, "free_energy", 0.0)) or 0.0))
        vitality = _clamp01(float(homeostasis_status.get("will_to_live", getattr(state, "vitality", 1.0)) or 1.0))

        # ── SUBSTRATE-DERIVED PRESSURES ──────────────────────────────
        # The unified field, neurochemical state, and interoceptive body
        # are now PRIMARY inputs to pressure computation — not supplements.
        # The executive closure derives its "needs" from the substrate.
        field_coherence = 0.6
        field_valence = 0.0
        chem_stress = 0.0
        chem_motivation = 0.5
        chem_sociality = 0.4
        body_budget = 0.0
        body_energy = 0.5

        try:
            unified_field = ServiceContainer.get("unified_field", default=None)
            if unified_field:
                quality = unified_field.get_experiential_quality()
                field_coherence = float(quality.get("coherence", 0.6))
                field_valence = float(quality.get("valence", 0.0))
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("executive_closure", exc)
            logger.debug("Unified field pressure read failed: %s", exc)

        try:
            ncs = ServiceContainer.get("neurochemical_system", default=None)
            if ncs:
                mood = ncs.get_mood_vector()
                chem_stress = mood.get("stress", 0.0)
                chem_motivation = mood.get("motivation", 0.5)
                chem_sociality = mood.get("sociality", 0.4)
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("executive_closure", exc)
            logger.debug("Neurochemical pressure read failed: %s", exc)

        try:
            intero = ServiceContainer.get("embodied_interoception", default=None)
            if intero:
                bb = intero.get_body_budget()
                body_budget = float(bb.get("budget", 0.0))
                body_energy = float(bb.get("energy_reserves", 0.5))
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("executive_closure", exc)
            logger.debug("Interoceptive pressure read failed: %s", exc)

        # Stability pressure: now includes field incoherence + chemical stress +
        # body energy deficit — the substrate IS the stability signal.
        field_distress = _clamp01((1.0 - max(-1.0, min(1.0, field_valence))) * 0.5)
        body_budget_deficit = 1.0 - _clamp01(body_budget)
        stability_pressure = max(
            deficit("energy"),
            1.0 - float(homeostasis_status.get("metabolism", 1.0)),
            cpu_pressure,
            free_energy,
            1.0 - vitality,
            1.0 - field_coherence,       # incoherent field = instability
            chem_stress,                  # chemical stress = instability
            1.0 - body_energy,            # low body energy = instability
            field_distress,               # negative valence = distress
            body_budget_deficit,          # exhausted body budget = instability
        )

        integrity_pressure = max(
            deficit("integrity"),
            1.0 - float(homeostasis_status.get("integrity", 1.0)),
            1.0 - float(homeostasis_status.get("sovereignty", 1.0)),
        )

        # Novelty should drive exploration only when the runtime is healthy enough
        # to sustain it. Under stress, closure should bias toward stabilization.
        # Chemical motivation directly modulates exploration headroom.
        survival_guard = max(stability_pressure, integrity_pressure)
        exploration_headroom = max(0.15, min(1.0,
            (1.0 - survival_guard * 0.75) * (0.5 + chem_motivation * 0.5)
        ))
        consolidation_headroom = max(0.2, 1.0 - (survival_guard * 0.6))

        curiosity_drive = max(
            deficit("curiosity"),
            min(1.0, prediction_error * 0.55),
            free_energy * 0.35,
        )
        # Social drive now includes neurochemical sociality (oxytocin/serotonin)
        social_drive = max(
            deficit("social"),
            _clamp01(float(getattr(state.affect, "social_hunger", 0.5))),
            chem_sociality * 0.6,
        )
        growth_drive = max(
            deficit("growth"),
            min(1.0, prediction_error * 0.45),
        )

        return {
            "stability": stability_pressure,
            "integrity": integrity_pressure,
            "curiosity": curiosity_drive * exploration_headroom,
            "social": social_drive * max(0.45, 1.0 - (stability_pressure * 0.45)),
            "growth": growth_drive * consolidation_headroom,
        }

    def _settle_what_her_store_ended(self) -> None:
        """Settle each next goal of the hierarchy whose words her goal store holds as ended and open nowhere (F24).

        Her own pick is written into the hierarchy (``_maybe_sync_goal_hierarchy``) and nothing settled it there, so the
        goal she had just put down was the next one offered. One set of words was taken up 146 times from 20 September
        to 16 December, 96 of them put down with nothing done, each taken up again a median of 24.5 minutes after. Only
        an ending after the goal was set settles it, and a goal found open is asked about again once her store changes.
        Each comes out here as it came out there."""
        hierarchy = ServiceContainer.get("goal_hierarchy", default=None)
        store = ServiceContainer.get("goal_engine", default=None)
        if not (hasattr(hierarchy, "get_next_goal") and hasattr(hierarchy, "ended")):
            return
        if not all(hasattr(store, name) for name in ("ended_and_open_nowhere", "changed_at", "get_goal")):
            return
        try:
            changed = store.changed_at()
            for _ in range(len(getattr(hierarchy, "goals", None) or {}) + 1):
                goal = hierarchy.get_next_goal()
                if goal is None or self._found_open.get(goal.id) == changed:
                    return
                ended = store.ended_and_open_nowhere([goal.description], since=float(goal.created_at or 0.0))
                if not ended:
                    self._found_open[goal.id] = changed
                    return
                by = next(iter(ended.values()))
                hierarchy.ended(goal.id, came_out=str((store.get_goal(by) or {}).get("status") or ""), by=by)
        except (sqlite3.Error, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation(
                "executive_closure", exc, action="offered the hierarchy's next goal without asking her goal store",
            )

    def _select_objective(
        self,
        state: Any,
        *,
        dominant_need: str,
        need_pressure: float,
        workspace_snapshot: dict[str, Any],
    ) -> str:
        current_objective = str(getattr(state.cognition, "current_objective", "") or "")
        if (
            current_objective
            and not is_evaluation_contamination(current_objective)
            and not is_intrinsic_goal_text(current_objective)
            # A chat turn, control-contract scaffold, or screen render must
            # never surface as the executive imperative even transiently:
            # hysteresis commits whatever is selected here, and the live
            # instance carried "Ok. Once more. You with me?" (then a NetHack
            # framebuffer) as CURRENT IMPERATIVE through exactly this path.
            and is_valid_standing_objective(current_objective)
        ):
            return current_objective

        goal_hierarchy = ServiceContainer.get("goal_hierarchy", default=None)
        if goal_hierarchy:
            try:
                next_goal = goal_hierarchy.get_next_goal()
                if (
                    next_goal
                    and getattr(next_goal, "description", None)
                    and not is_evaluation_contamination(next_goal.description)
                    and is_actionable_goal_text(next_goal.description)
                ):
                    return str(next_goal.description)
            except (RuntimeError, AttributeError, TypeError) as exc:
                record_degradation('executive_closure', exc)
                logger.debug("ExecutiveClosure: goal hierarchy lookup failed: %s", exc)

        volition = ServiceContainer.get("volition_engine", default=None)
        if volition:
            try:
                result = getattr(volition, "_last_goal", None)
                if (
                    result
                    and result.get("objective")
                    and not is_evaluation_contamination(result["objective"])
                    and is_actionable_goal_text(result["objective"])
                ):
                    return str(result["objective"])
            except (OSError, ConnectionError, TimeoutError) as _exc:
                record_degradation('executive_closure', _exc)
                logger.debug("Suppressed Exception: %s", _exc)

            if (
                not getattr(state.cognition, "pending_initiatives", [])
                and (time.time() - self._last_volition_seed) >= self._VOLITION_SEED_INTERVAL_S
            ):
                try:
                    # Volition is meaningful but non-authoritative. Use a short task so it
                    # can seed future continuity without parking the current tick.
                    get_task_tracker().create_task(
                        self._seed_from_volition(volition, current_objective),
                        name="executive_closure.seed_from_volition",
                    )
                    self._last_volition_seed = time.time()
                except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                    record_degradation('executive_closure', exc)
                    logger.debug("ExecutiveClosure: volition seed failed: %s", exc)

        # What won her attention is an objective only when it was an intention.
        # A recollection that wins is something she remembered, not something
        # she set herself to do, and this took its text, score mark and all,
        # as her objective: on 24 October her forks held five goals reading
        # "[memory score=0.845] I ...", a new one most turns at the need's
        # pressure, and those were most of what she anticipated.
        workspace_focus = str(workspace_snapshot.get("last_content") or "").strip()
        if (
            workspace_focus
            and workspace_snapshot.get("last_content_type") == "INTENTIONAL"
            and not is_evaluation_contamination(workspace_focus)
            and float(workspace_snapshot.get("last_priority") or 0.0) >= 0.55
            and is_actionable_goal_text(workspace_focus)
        ):
            return workspace_focus

        return ""

    async def _seed_from_volition(self, volition: Any, current_objective: str) -> None:
        try:
            proposal = await volition.tick(current_objective)
            if not proposal or not proposal.get("objective"):
                return
            if is_evaluation_contamination(proposal["objective"]):
                return
            volition._last_goal = proposal
        except (OSError, ConnectionError, TimeoutError) as exc:
            record_degradation('executive_closure', exc)
            logger.debug("ExecutiveClosure: volition tick failed: %s", exc)

    def _sync_active_goals(
        self,
        state: Any,
        selected_objective: str,
        *,
        persist_selected: bool = True,
        pressure: float = 0.0,
        need: str = "",
        pressures: dict[str, float] | None = None,
    ) -> int:
        head: list[Any] = []
        active = [
            goal
            for goal in list(getattr(state.cognition, "active_goals", []) or [])
            if not is_intrinsic_goal_text(goal)
            and not is_transient_foreground_projection(goal)
            and not is_evaluation_contamination(
                goal.get("description", "") if isinstance(goal, dict) else goal
            )
        ]
        if (
            persist_selected
            and not is_evaluation_contamination(selected_objective)
            and is_actionable_goal_text(selected_objective)
        ):
            record = {
                "description": selected_objective,
                "priority": 1.0,
                # And what it is asking to be thought about now, which is not
                # the same thing and which this record did not state. The very
                # next statement proposes the same objective as an initiative
                # carrying the need pressure that selected it; the goal record
                # of the same decision carried a flat priority and no urgency
                # at all. The workspace prices deliberation's bid on urgency,
                # so the thing she had just chosen to work on entered attention
                # at the neutral default every turn, and two records of one
                # decision disagreed about how much it mattered.
                "urgency": round(max(0.0, min(1.0, float(pressure))), 4),
                # Which need chose it, so its urgency can follow that need.
                "need": need,
                "source": "executive_closure",
                "timestamp": time.time(),
            }
            if not any(goal.get("description") == selected_objective for goal in active if isinstance(goal, dict)):
                head = [record]
        # What each of her own goals is asking for now, not the most it asked
        # for when it was chosen. A record kept the need pressure of the turn
        # that chose it, and the list below keeps the five pressing hardest,
        # so a goal chosen once at 0.99 held first place for the rest of the
        # run whatever its need did: D.goal_urgency read 0.9946 on every one
        # of 24 offline turns on 22 September, after the reminders had stopped
        # climbing. executive_authority made the same change for initiatives.
        # The floor is the need's pressure this turn; whatever lifts the
        # motivation phase recorded on the goal this turn stay on top of it,
        # because each is taken back from the urgency before the next goes in.
        for goal in active:
            if not isinstance(goal, dict) or goal.get("source") != "executive_closure":
                continue
            named = str(goal.get("need") or "")
            if not pressures or named not in pressures:
                continue
            lifted = sum(
                float(value or 0.0) for key, value in goal.items() if key.endswith("_lift") and isinstance(value, (int, float))
            )
            goal["urgency"] = round(max(0.0, min(1.0, float(pressures[named]) + lifted)), 4)
        # Five goals, and the five that are pressing hardest. This was
        # `active[:5]` over a list in the order things had been written to it,
        # so an intention formed this turn because a need had just become
        # urgent was dropped in favour of five older ones that were not. What
        # is kept is what each one states it is asking for; the objective
        # executive closure has just chosen keeps its place at the head,
        # because dropping the decision this method exists to record would be
        # a different defect.
        state.cognition.active_goals = (head + _by_pressure(active))[:5]
        return len(getattr(state.cognition, "active_goals", []) or [])

    async def _get_homeostasis_status(self, *, warmup: bool = False) -> dict[str, float]:
        homeostasis = ServiceContainer.get("homeostasis", default=None)
        if homeostasis is None:
            return dict(self._cached_homeostasis_status)

        now = time.time()
        should_pulse = (
            hasattr(homeostasis, "pulse")
            and not warmup
            and (now - self._last_homeostasis_pulse) >= self._HOMEOSTASIS_PULSE_INTERVAL_S
        )
        try:
            if should_pulse:
                result = await asyncio.wait_for(
                    homeostasis.pulse(),
                    timeout=self._HOMEOSTASIS_PULSE_TIMEOUT_S,
                )
                if isinstance(result, dict):
                    self._cached_homeostasis_status = dict(result)
                    self._last_homeostasis_pulse = now
                    return dict(self._cached_homeostasis_status)
            if hasattr(homeostasis, "get_status"):
                self._cached_homeostasis_status = dict(homeostasis.get_status() or {})
                return dict(self._cached_homeostasis_status)
        except TimeoutError:
            logger.debug("ExecutiveClosure: homeostasis pulse timed out; using cached status.")
        except (RuntimeError, asyncio.CancelledError, AttributeError) as exc:
            record_degradation('executive_closure', exc)
            logger.debug("ExecutiveClosure: homeostasis pulse failed: %s", exc)
        return dict(self._cached_homeostasis_status)

    def _get_closed_loop_status(self) -> dict[str, Any]:
        closed_loop = ServiceContainer.get("closed_causal_loop", default=None)
        if closed_loop is None:
            consciousness = ServiceContainer.get("consciousness", default=None)
            closed_loop = getattr(consciousness, "closed_loop", None) if consciousness else None
        if closed_loop and hasattr(closed_loop, "get_status"):
            try:
                status = closed_loop.get_status()
                phi_block = status.get("phi", {})
                # Whether there IS a reading, not only what it is. A witness that
                # has never cycled reports 0.0, and a 0.0 that means "nothing was
                # measured" cannot be told from one that means "measured, zero" —
                # which is how a phi computed one phase earlier got overwritten.
                measured = bool(
                    phi_block.get("measured", phi_block.get("estimate") is not None)
                )
                return {
                    "cycle_count": int(status.get("loop", {}).get("cycle_count", 0)),
                    "free_energy": float(status.get("free_energy", {}).get("current", 0.0)),
                    "phi_estimate": float(phi_block.get("estimate", 0.0)),
                    "phi_measured": measured,
                }
            except (OSError, ConnectionError, TimeoutError) as exc:
                record_degradation('executive_closure', exc)
                logger.debug("ExecutiveClosure: closed-loop read failed: %s", exc)
        return {
            "cycle_count": 0,
            "free_energy": 0.0,
            "phi_estimate": 0.0,
            "phi_measured": False,
        }

    def _get_workspace_snapshot(self) -> dict[str, Any]:
        workspace = ServiceContainer.get("global_workspace", default=None)
        if workspace and hasattr(workspace, "get_snapshot"):
            try:
                return dict(workspace.get_snapshot() or {})
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation('executive_closure', exc)
                logger.debug("ExecutiveClosure: workspace snapshot failed: %s", exc)
        return {}

    def _get_interaction_signals_status(self) -> dict[str, Any]:
        interaction_signals = ServiceContainer.get("interaction_signals", default=None)
        if interaction_signals and hasattr(interaction_signals, "get_status"):
            try:
                return dict(interaction_signals.get_status() or {})
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation('executive_closure', exc)
                logger.debug("ExecutiveClosure: interaction signal snapshot failed: %s", exc)
        return {}

    def _compute_closure_score(
        self,
        *,
        free_energy: float,
        phi_estimate: float,
        vitality: float,
        prediction_error: float,
        has_focus: bool,
        has_objective: bool,
    ) -> float:
        return _clamp01(
            (0.2 if has_focus else 0.0)
            + (0.2 if has_objective else 0.0)
            + (_clamp01(vitality) * 0.2)
            + ((1.0 - _clamp01(free_energy)) * 0.2)
            + (_clamp01(phi_estimate) * 0.15)
            + ((1.0 - min(1.0, prediction_error)) * 0.05)
        )

    def _maybe_sync_self_model(self, snapshot: ExecutiveClosureSnapshot, *, warmup: bool = False) -> None:
        if warmup:
            return
        now = time.time()
        if now - self._last_self_model_sync < self._SELF_MODEL_SYNC_INTERVAL_S:
            return
        if self._self_model_sync_task and not self._self_model_sync_task.done():
            return

        self_model = ServiceContainer.get("self_model", default=None)
        if self_model is None:
            return

        payload = {
            "dominant_need": snapshot.dominant_need,
            "attention_focus": snapshot.attention_focus,
            "selected_objective": snapshot.selected_objective,
            "free_energy": snapshot.free_energy,
            "phi_estimate": snapshot.phi_estimate,
            "vitality": snapshot.vitality,
            "closure_score": snapshot.closure_score,
            "timestamp": snapshot.timestamp,
        }

        try:
            self._last_self_model_sync = now
            self._self_model_sync_task = get_task_tracker().create_task(
                self._sync_self_model_payload(self_model, payload),
                name="executive_closure.self_model_sync",
            )
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation('executive_closure', exc)
            logger.debug("ExecutiveClosure: self-model sync failed: %s", exc)

    async def _sync_self_model_payload(self, self_model: Any, payload: dict[str, Any]) -> None:
        try:
            if hasattr(self_model, "update_belief"):
                await self_model.update_belief(
                    "executive_closure",
                    payload,
                    note="Continuous closure update",
                )
            elif hasattr(self_model, "beliefs") and isinstance(self_model.beliefs, dict):
                constitutional_runtime_live = (
                    ServiceContainer.has("executive_core")
                    or ServiceContainer.has("aura_kernel")
                    or ServiceContainer.has("kernel_interface")
                    or bool(getattr(ServiceContainer, "_registration_locked", False))
                )
                if constitutional_runtime_live:
                    try:
                        from core.health.degraded_events import record_degraded_event

                        record_degraded_event(
                            "executive_closure",
                            "direct_self_model_sync_suppressed",
                            detail="executive_closure",
                            severity="warning",
                            classification="background_degraded",
                            context={"reason": "update_belief_unavailable"},
                        )
                    except (ImportError, AttributeError, RuntimeError) as degraded_exc:
                        record_degradation('executive_closure', degraded_exc)
                        logger.debug("ExecutiveClosure degraded-event logging failed: %s", degraded_exc)
                    return
                self_model.beliefs["executive_closure"] = payload
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('executive_closure', exc)
            logger.debug("ExecutiveClosure: self-model sync task failed: %s", exc)

    def _maybe_sync_goal_hierarchy(
        self,
        selected_objective: str,
        _dominant_need: str,
        need_pressure: float,
        *,
        warmup: bool = False,
    ) -> None:
        if warmup:
            return
        now = time.time()
        if (
            not is_actionable_goal_text(selected_objective)
            or need_pressure < 0.55
            or (now - self._last_goal_sync) < self._GOAL_SYNC_INTERVAL_S
        ):
            return

        goal_hierarchy = ServiceContainer.get("goal_hierarchy", default=None)
        if goal_hierarchy is None or not hasattr(goal_hierarchy, "add_goal"):
            return

        try:
            goal_hierarchy.add_goal(
                selected_objective,
                priority=max(0.6, min(1.0, need_pressure)),
            )
            self._last_goal_sync = now
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation('executive_closure', exc)
            logger.debug("ExecutiveClosure: goal sync failed: %s", exc)

    # ------------------------------------------------------------------
    # Executive Hysteresis — commitment tracking helpers
    # ------------------------------------------------------------------

    def _is_user_task(self, objective: str, origin: str) -> bool:
        """Return True if the objective is user-anchored foreground work."""
        if not objective:
            return False
        if is_evaluation_contamination(objective):
            return False
        if is_intrinsic_goal_text(objective):
            return False
        if _origin_is_user_anchored(origin):
            return is_actionable_foreground_objective(objective)
        return False

    def _refresh_commitment(self, state: Any, now: float) -> None:
        """Create or refresh the current foreground task commitment."""
        objective = str(getattr(state.cognition, "current_objective", "") or "").strip()
        origin = str(getattr(state.cognition, "current_origin", "") or "")
        if _origin_is_user_anchored(origin) and not is_actionable_foreground_objective(
            objective
        ):
            if self._commitment and self._commitment.objective == objective:
                self._commitment.completed = True
                self._commitment = None
            return

        if not self._is_user_task(objective, origin):
            return

        if self._commitment and self._commitment.objective == objective:
            self._commitment.last_confirmed_at = now
            return

        self._commitment = ObjectiveCommitment(
            objective=objective,
            origin=origin,
            started_at=now,
            last_confirmed_at=now,
            min_hold_s=self._MIN_USER_TASK_HOLD_S,
            max_hold_s=self._MAX_USER_TASK_HOLD_S,
        )
        self._last_objective_switch = now

    def complete_foreground_turn(self, objective: str, origin: str) -> bool:
        """Release matching in-memory hysteresis after the response completes."""
        if not _origin_is_user_anchored(origin) or self._commitment is None:
            return False
        normalized = " ".join(str(objective or "").split())
        if " ".join(self._commitment.objective.split()) != normalized:
            return False
        self._commitment.completed = True
        self._commitment = None
        return True

    def _active_commitment(self, now: float) -> ObjectiveCommitment | None:
        if self._commitment and self._commitment.active(now):
            return self._commitment
        return None

    def _task_completion_observed(self, state: Any) -> bool:
        """Release commitment only on explicit completion signals."""
        try:
            mods = getattr(state.cognition, "modifiers", {}) or {}
            if mods.get("task_completed") or mods.get("response_completed_task"):
                return True
        except _EXECUTIVE_CLOSURE_RECOVERABLE_ERRORS as exc:
            _record_closure_degradation(exc, action="task completion modifier read failed")
            logger.debug("Task completion modifier read failed: %s", exc)

        try:
            # From the module: "task_commitment_verifier" is registered
            # nowhere, so this read None and never saw her tasks end.
            from core.agency.task_commitment_verifier import existing_task_commitment_verifier

            verifier = existing_task_commitment_verifier()
            if verifier and hasattr(verifier, "get_all_active"):
                active = verifier.get_all_active()
                if not active and self._commitment:
                    # Don't instantly release; allow the response phase to finish.
                    return self._commitment.age_s(time.time()) > self._commitment.min_hold_s
        except _EXECUTIVE_CLOSURE_RECOVERABLE_ERRORS as exc:
            _record_closure_degradation(exc, action="task commitment verifier read failed")
            logger.debug("Task commitment verifier read failed: %s", exc)

        return False

    def _critical_interrupt_reason(
        self,
        *,
        pressures: dict[str, float],
        homeostasis_status: dict[str, float],
        closed_loop_status: dict[str, Any],
    ) -> str:
        """Return reason if homeostasis is severe enough to interrupt user work."""
        vitality = _clamp01(float(homeostasis_status.get("will_to_live", 1.0) or 1.0))
        integrity = _clamp01(float(homeostasis_status.get("integrity", 1.0) or 1.0))
        sovereignty = _clamp01(float(homeostasis_status.get("sovereignty", 1.0) or 1.0))
        free_energy = _clamp01(float(closed_loop_status.get("free_energy", 0.0) or 0.0))

        stability = _clamp01(float(pressures.get("stability", 0.0) or 0.0))
        integrity_pressure = _clamp01(float(pressures.get("integrity", 0.0) or 0.0))

        if vitality < 0.25:
            return "critical_vitality"
        if integrity < 0.35 or sovereignty < 0.35:
            return "critical_integrity"
        if integrity_pressure > 0.90:
            return "integrity_pressure"
        if stability > 0.95 and free_energy > 0.85:
            return "runaway_instability"

        return ""

    def _apply_executive_hysteresis(
        self,
        pressures: dict[str, float],
        *,
        commitment: ObjectiveCommitment,
    ) -> dict[str, float]:
        """Dampen minor drive fluctuations while committed to foreground work.

        This does NOT ignore homeostasis — it caps non-critical pressures
        so they modulate behavior (shorter responses, smaller model tier)
        without dethroning the user's task.
        """
        adjusted = dict(pressures)

        # During a user task, stability can still matter, but it should not
        # dethrone the task for mild CPU/free-energy/body-noise.
        adjusted["stability"] = min(adjusted.get("stability", 0.0), 0.72)
        adjusted["curiosity"] = min(adjusted.get("curiosity", 0.0), 0.35)
        adjusted["social"] = min(adjusted.get("social", 0.0), 0.40)
        adjusted["growth"] = min(adjusted.get("growth", 0.0), 0.35)

        # Preserve integrity channel more than generic stability.
        adjusted["integrity"] = pressures.get("integrity", 0.0)

        return adjusted
