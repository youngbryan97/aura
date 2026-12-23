from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from core.container import ServiceContainer
from core.runtime import service_access
from core.runtime.errors import record_degradation
from core.runtime.service_access import resolve_inference_gate
from core.state.onto_the_latest import save_onto_the_latest

logger = logging.getLogger("Aura.ExecutiveAuthority")


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _observed_number(reading: Any, name: str) -> float | None:
    value = reading.get(name) if isinstance(reading, dict) else getattr(reading, name, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _normalize_text(text: Any) -> str:
    return " ".join(str(text or "").strip().split())


def _is_generic_continuity_reentry_goal(text: Any) -> bool:
    lowered = _normalize_text(text).lower()
    return (
        "reconcile continuity gap" in lowered
        or "re-establish the interrupted thread" in lowered
    )


def _asked_for_at(item: Any) -> float | None:
    """When an initiative was asked for; 0 where a restart put it back by its words, None where nothing says."""
    if not isinstance(item, dict):
        return None
    if item.get("continuity_restored") or (item.get("metadata") or {}).get("continuity_restored"):
        return 0.0
    try:
        return float(item.get("timestamp") or 0.0) or None
    except (TypeError, ValueError):
        return None


def _which_initiative(item: Any) -> tuple[str, str, str, float | None]:
    """What tells one initiative from another wherever it is held: its words, who asked for it, and when."""
    if not isinstance(item, dict):
        return (_normalize_text(item), "", "", None)
    return (_normalize_text(item.get("goal", "")), str(item.get("source") or ""), str(item.get("type") or ""), _asked_for_at(item))


@dataclass
class ExecutiveAuthoritySnapshot:
    last_action: str = "idle"
    last_reason: str = ""
    last_source: str = ""
    last_goal: str = ""
    last_content: str = ""
    last_target: str = ""
    last_decision_at: float = 0.0
    primary_releases: int = 0
    secondary_releases: int = 0
    suppressed: int = 0
    queued_initiatives: int = 0


class ExecutiveAuthority:
    """Single control surface for autonomous initiatives and spontaneous output.

    This broker does not replace MindTick or ExecutiveClosure. It makes sure
    legacy/background subsystems must ask before they inject new goals or
    user-facing speech into the organism.
    """

    _PRIMARY_SILENCE_WINDOW_S = 300.0
    _VISIBLE_PRESENCE_IDLE_WINDOW_S = 300.0
    _DEDUP_WINDOW_S = 180.0

    def __init__(self, orchestrator: Any = None):
        self.orchestrator = orchestrator
        self._snapshot = ExecutiveAuthoritySnapshot()
        self._recent_fingerprints: dict[tuple[str, str, str], float] = {}
        self._pending_fingerprints: set[tuple[str, str, str]] = set()

    def bind(self, orchestrator: Any) -> None:
        if orchestrator is not None:
            self.orchestrator = orchestrator

    @staticmethod
    def _is_visible_presence(metadata: Optional[Dict[str, Any]]) -> bool:
        meta = dict(metadata or {})
        return bool(
            meta.get("visible_presence")
            or meta.get("overt_presence")
            or meta.get("initiative_activity")
        )

    def _autonomy_pause_reason(self) -> str:
        try:
            from core.runtime.runtime_settings import autonomous_actions_admitted

            admitted, setting_reason = autonomous_actions_admitted(
                "executive_authority"
            )
            if not admitted:
                return setting_reason

            router = ServiceContainer.get("llm_router", default=None)
            if router and getattr(router, "high_pressure_mode", False):
                return "memory_pressure"

            gate = resolve_inference_gate()
            if gate and hasattr(gate, "_background_local_deferral_reason"):
                reason = str(gate._background_local_deferral_reason(origin="executive_authority") or "").strip()
                if reason:
                    return reason
        except (ImportError, AttributeError, RuntimeError) as _exc:
            record_degradation('executive_authority', _exc)
            logger.debug("Suppressed Exception: %s", _exc)
        return ""

    def get_status(self) -> Dict[str, Any]:
        return asdict(self._snapshot)

    def _build_initiative(
        self,
        *,
        goal: str,
        source: str,
        kind: str,
        urgency: float,
        triggered_by: str,
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
        status: str = "suggested",
    ) -> Dict[str, Any]:
        return {
            "type": kind,
            "goal": goal,
            "source": source,
            "triggered_by": triggered_by or source,
            "urgency": round(_clamp01(urgency), 4),
            "timestamp": float(timestamp or time.time()),
            "status": status,
            "metadata": dict(metadata or {}),
        }

    def _sort_initiatives(self, initiatives: list[dict]) -> list[dict]:
        initiatives.sort(
            key=lambda item: (
                float(item.get("urgency", 0.0) or 0.0),
                float(item.get("timestamp", 0.0) or 0.0),
            ),
            reverse=True,
        )
        return initiatives[:10]

    def _goal_runtime_policy(self, initiative: Dict[str, Any]) -> Dict[str, Any]:
        metadata = dict(initiative.get("metadata", {}) or {})
        triggered_by = str(initiative.get("triggered_by", "") or metadata.get("triggered_by", "") or "").strip().lower()
        kind = str(initiative.get("type", "") or metadata.get("kind", "") or "").strip().lower()
        source = str(initiative.get("source", "") or metadata.get("source", "") or "").strip().lower()

        horizon = str(metadata.get("horizon", "") or "").strip().lower().replace("-", "_")
        if horizon not in {"short_term", "long_term"}:
            if (
                bool(metadata.get("continuity_obligation", False))
                or bool(initiative.get("continuity_obligation", False))
                or bool(metadata.get("continuity_restored", False))
                or bool(initiative.get("continuity_restored", False))
                or triggered_by in {"continuity", "integrity", "growth", "stability"}
                or source in {"executive_closure", "motivation_update"}
                or kind == "motivational_drive"
            ):
                horizon = "long_term"
            else:
                horizon = "short_term"

        explicit_quick_win = metadata.get("quick_win", None)
        if explicit_quick_win is None:
            quick_win = horizon == "short_term" and triggered_by in {"curiosity", "social", "social_hunger", "boredom"}
        else:
            quick_win = bool(explicit_quick_win)

        attention_policy = str(
            metadata.get("attention_policy")
            or ("interruptible" if quick_win else "sustained")
        ).strip().lower()
        if attention_policy not in {"interruptible", "sustained"}:
            attention_policy = "interruptible" if quick_win else "sustained"

        priority = round(
            _clamp01(
                metadata.get("priority", initiative.get("urgency", 0.5))
            ),
            4,
        )

        return {
            "horizon": horizon,
            "quick_win": quick_win,
            "attention_policy": attention_policy,
            "priority": priority,
        }

    async def _bind_objective_to_goal_engine(self, initiative: Dict[str, Any]) -> Dict[str, Any]:
        goal = _normalize_text(initiative.get("goal", ""))
        if not goal:
            return {}
        try:
            goal_engine = ServiceContainer.get("goal_engine", default=None)
        except (ImportError, AttributeError, RuntimeError) as exc:
            # The objective is not bound to a goal, so nothing pursues it.
            logger.warning(
                "no goal engine to bind %r to (%s: %s)",
                goal,
                type(exc).__name__,
                exc,
            )
            goal_engine = None
        if goal_engine is None or not hasattr(goal_engine, "add_goal"):
            return {}

        policy = self._goal_runtime_policy(initiative)
        metadata = dict(initiative.get("metadata", {}) or {})
        binding_metadata = {
            "initiative_source": initiative.get("source"),
            "initiative_kind": initiative.get("type"),
            "triggered_by": initiative.get("triggered_by"),
            "governed": True,
            **metadata,
            "taken_up_at": time.time(),
        }
        try:
            record = await goal_engine.add_goal(
                goal,
                objective=goal,
                status="in_progress",
                horizon=policy["horizon"],
                source="executive_authority",
                priority=policy["priority"],
                quick_win=policy["quick_win"],
                attention_policy=policy["attention_policy"],
                metadata=binding_metadata,
            )
            if isinstance(record, dict):
                # What she had as her objective before this is put down. It stayed in progress when she turned to
                # something else, for as long as 146 days, and she could take it up again on her own time.
                if record.get("id") and hasattr(goal_engine, "turned_to"):
                    await asyncio.to_thread(goal_engine.turned_to, str(record["id"]))
                return {
                    **policy,
                    "goal_id": str(record.get("id", "") or ""),
                    "status": str(record.get("status", "") or ""),
                }
        except (OSError, ConnectionError, TimeoutError) as exc:
            record_degradation('executive_authority', exc)
            logger.debug("ExecutiveAuthority goal binding skipped: %s", exc)
        return policy

    async def propose_initiative_to_state(
        self,
        state: Any,
        goal: str,
        *,
        source: str,
        kind: str = "autonomous_thought",
        urgency: float = 0.5,
        triggered_by: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        goal = _normalize_text(goal)
        if state is None:
            return state, self._record("rejected", "state_missing", source=source, goal=goal)
        if len(goal) < 4:
            return state, self._record("rejected", "empty_goal", source=source, goal=goal)
        if _is_generic_continuity_reentry_goal(goal):
            return state, self._record(
                "rejected",
                "generic_continuity_reentry_quarantined",
                source=source,
                goal=goal,
            )

        current_objective = _normalize_text(getattr(state.cognition, "current_objective", ""))
        if current_objective and current_objective == goal:
            return state, self._record("duplicate", "already_current_objective", source=source, goal=goal)

        now = time.time()
        initiatives = list(getattr(state.cognition, "pending_initiatives", []) or [])
        def same_proposal(item: Any) -> bool:
            return (isinstance(item, dict) and _normalize_text(item.get("goal", "")) == goal
                    and item.get("source") == source and item.get("type") == kind)

        if any(same_proposal(item) for item in initiatives):
            new_state = state.derive("executive_authority_refresh", origin=source)
            refreshed = list(getattr(new_state.cognition, "pending_initiatives", []) or [])
            for item in refreshed:
                if same_proposal(item):
                    # What it is asking for now, not the loudest it has ever
                    # asked. This was a max, so an intention's claim on
                    # attention could only ratchet up: the motivation phase
                    # reproposes the same goal for the same drive every turn it
                    # runs, and once a need had been at its most depleted it
                    # went on pressing at that level after it was met. The one
                    # number deliberation writes into the workspace was latched
                    # at its own maximum, and a displacement that lowered it
                    # reached nothing.
                    item["urgency"] = _clamp01(urgency)
                    item["timestamp"] = now
                    item["source"] = item.get("source") or source
                    item.setdefault("triggered_by", triggered_by or source)
                    item["metadata"] = {
                        **dict(item.get("metadata", {}) or {}),
                        **dict(metadata or {}),
                    }
                    break
            refreshed = self._sort_initiatives(refreshed)
            new_state.cognition.pending_initiatives = refreshed
            self._record_constitutional_decision(
                kind="initiative",
                source=source,
                summary=goal,
                outcome="queued",
                reason="initiative_refreshed",
                target="pending_initiatives",
                payload={"urgency": urgency, "metadata": metadata or {}},
                state=new_state,
            )
            return new_state, self._record(
                "queued",
                "initiative_refreshed",
                source=source,
                goal=goal,
                queued_initiatives=len(refreshed),
                target="pending_initiatives",
            )

        new_state = state.derive("executive_authority_initiative", origin=source)
        new_initiatives = list(getattr(new_state.cognition, "pending_initiatives", []) or [])
        new_initiatives.append(
            self._build_initiative(
                goal=goal,
                source=source,
                kind=kind,
                urgency=urgency,
                triggered_by=triggered_by,
                metadata=metadata,
                timestamp=now,
            )
        )
        new_initiatives = self._sort_initiatives(new_initiatives)
        new_state.cognition.pending_initiatives = new_initiatives
        self._record_constitutional_decision(
            kind="initiative",
            source=source,
            summary=goal,
            outcome="queued",
            reason="initiative_queued",
            target="pending_initiatives",
            payload={"urgency": urgency, "metadata": metadata or {}},
            state=new_state,
        )

        return new_state, self._record(
            "queued",
            "initiative_queued",
            source=source,
            goal=goal,
            queued_initiatives=len(new_initiatives),
            target="pending_initiatives",
        )

    async def queue_initiative(
        self,
        goal: str,
        *,
        source: str,
        kind: str = "autonomous_thought",
        urgency: float = 0.5,
        triggered_by: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        repo = self._get_state_repository()
        if repo is None:
            return self._record("rejected", "state_repository_missing", source=source, goal=_normalize_text(goal))

        state = await repo.get_current()
        new_state, decision = await self.propose_initiative_to_state(
            state,
            goal,
            source=source,
            kind=kind,
            urgency=urgency,
            triggered_by=triggered_by,
            metadata=metadata,
        )
        if new_state is not None and new_state is not state and decision.get("action") == "queued":
            await save_onto_the_latest(repo, new_state, before=state, cause=f"executive_authority:{source}")
        return decision

    async def _without_what_has_ended(self, state: Any) -> Any:
        """Her state, less each pending initiative whose goal her store has ended since it was asked for (F24).

        An initiative makes a goal when it is taken up, and it is over when that goal is. Nothing took it off her list:
        a kernel tick works on the kernel's own state and saves that one, where it was still pending. LIVE one asked for
        once, on 17 December 2026 at 02:38, was still listed on 18 December, and each time its goal was put down it made
        another. Asked for again after the goal ended, it is a new one and is kept. What a restart put back by its words
        (core/continuity.py) has no time of its own, so any ending of them counts.

        Where one is dropped, what comes back is a new state, for the caller to save. Dropped only from the copies in
        memory, it was back at the next tick: on the desktop her state is held by another process, and each reading
        replaces the copy here with what that one has. LIVE 18 and 19 December 2026 one ended initiative was dropped
        1,213 times in a day, every ten seconds.
        """
        pending = list(getattr(state.cognition, "pending_initiatives", []) or [])
        engine = ServiceContainer.get("goal_engine", default=None)
        timed = [(item, since) for item in pending if (since := _asked_for_at(item)) is not None]
        if not timed or engine is None or not hasattr(engine, "ended_and_open_nowhere"):
            return state

        def over_now() -> list[tuple[dict[str, Any], str]]:
            found = []
            for item, since in timed:
                ended = engine.ended_and_open_nowhere([str(item.get("goal") or "")], since=since)
                found.extend((item, goal_id) for goal_id in ended.values())
            return found

        over = await asyncio.to_thread(over_now)
        if not over:
            return state
        for item, goal_id in over:
            logger.info("Not taken up again: goal %s has ended, and nothing of hers holds it open (%d characters).",
                        goal_id, len(str(item.get("goal") or "")))
        less = state.derive("executive_authority_ended", origin="executive_authority")
        self._take_off_her_list([item for item, _ in over], less)
        return less

    def _take_off_her_list(self, items: list[dict[str, Any]], state: Any) -> None:
        """Take these off the list in ``state`` and in each state that is saved over it: the kernel's and her store's."""
        gone = {_which_initiative(item) for item in items}
        kernel = ServiceContainer.get("aura_kernel", default=None)
        for holder in (state, getattr(kernel, "state", None), getattr(self._get_state_repository(), "_current", None)):
            cognition = getattr(holder, "cognition", None)
            held = getattr(cognition, "pending_initiatives", None)
            if held:
                cognition.pending_initiatives = [item for item in held if _which_initiative(item) not in gone]

    async def promote_next_initiative(
        self,
        state: Any,
        *,
        source: str = "mind_tick",
    ) -> Tuple[Any, Optional[Dict[str, Any]], Dict[str, Any]]:
        if state is None:
            return state, None, self._record("rejected", "state_missing", source=source)
        pause_reason = self._autonomy_pause_reason()
        if pause_reason:
            return state, None, self._record(
                "suppressed",
                f"autonomy_paused:{pause_reason}",
                source=source,
            )
        if getattr(state.cognition, "current_objective", None):
            return state, None, self._record(
                "duplicate",
                "objective_already_active",
                source=source,
                goal=str(state.cognition.current_objective or ""),
            )

        state = await self._without_what_has_ended(state)
        if not list(getattr(state.cognition, "pending_initiatives", []) or []):
            return state, None, self._record("rejected", "no_pending_initiatives", source=source)

        try:
            from core.agency.initiative_arbiter import get_initiative_arbiter

            selected = await get_initiative_arbiter().arbitrate(state)
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("executive_authority", exc)
            return state, None, self._record("suppressed", "arbitration_unavailable", source=source)
        if selected is None:
            return state, None, self._record("rejected", "no_selectable_initiatives", source=source)

        chosen = selected.initiative
        initiative = dict(chosen)
        forecast = None
        affect_before = self._gather_affect_context()
        try:
            engine = ServiceContainer.get("counterfactual_engine", default=None)
            if engine is not None and "hedonic_score" in affect_before:
                forecast = await engine.forecast_initiative(initiative, affect_before)
        except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
            record_degradation("executive_authority", exc)
            logger.debug("Consequence forecast unavailable: %s", exc)

        goal = _normalize_text(initiative.get("goal", ""))

        # ── Agency Comparator: emit efference copy (prediction) ──────────
        try:
            from core.consciousness.agency_comparator import get_agency_comparator
            predicted_state = {"goal_completed": 1.0}
            if forecast is not None and forecast.forecast_evidence == "measured":
                predicted_state["hedonic_gain"] = forecast.simulated_hedonic_gain
            get_agency_comparator().emit_efference(
                layer="executive_authority",
                predicted_state=predicted_state,
                action_goal=goal,
                action_source=str(initiative.get("source") or source),
            )
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('executive_authority', exc)
            logger.debug("AgencyComparator efference emission skipped: %s", exc)
        # ── End agency comparator emission ────────────────────────────────

        new_state = state.derive("executive_authority_promote", origin=source)
        remaining = []
        removed = False
        for item in list(getattr(new_state.cognition, "pending_initiatives", []) or []):
            if not removed and item == chosen:
                removed = True
                continue
            remaining.append(item)
        new_state.cognition.pending_initiatives = remaining
        new_state.cognition.current_objective = goal or initiative.get("goal")
        new_state.cognition.current_origin = str(initiative.get("source") or initiative.get("type") or source)
        binding = await self._bind_objective_to_goal_engine(initiative)
        modifiers = dict(getattr(new_state.cognition, "modifiers", {}) or {})
        objective_binding = {
            "goal": goal or str(initiative.get("goal", "") or ""),
            "source": str(initiative.get("source") or source or ""),
            "kind": str(initiative.get("type") or ""),
            "triggered_by": str(initiative.get("triggered_by") or source or ""),
            "goal_id": str(binding.get("goal_id", "") or ""),
            "horizon": str(binding.get("horizon", "") or ""),
            "quick_win": bool(binding.get("quick_win", False)),
            "attention_policy": str(binding.get("attention_policy", "") or ""),
            "priority": float(binding.get("priority", initiative.get("urgency", 0.5)) or 0.5),
            "metadata": dict(initiative.get("metadata", {}) or {}),
            "promoted_at": time.time(),
        }
        objective_binding["affect_before"] = affect_before
        if forecast is not None:
            objective_binding["counterfactual_forecast"] = asdict(forecast)
        modifiers["current_objective_binding"] = objective_binding
        modifiers["current_goal_id"] = objective_binding["goal_id"]
        new_state.cognition.modifiers = modifiers

        reason = "initiative_promoted"
        if getattr(selected, "rationale", None):
            reason = f"initiative_promoted:{selected.rationale[:180]}"

        self._record_constitutional_decision(
            kind="initiative",
            source=source,
            summary=goal or "initiative",
            outcome="approved",
            reason=reason,
            target="current_objective",
            payload=initiative,
            state=new_state,
        )
        return new_state, initiative, self._record(
            "promoted",
            reason,
            source=source,
            goal=goal or str(initiative.get("goal", "")),
            queued_initiatives=len(remaining),
            target="current_objective",
        )

    async def complete_current_objective(
        self,
        state: Any,
        reason: str,
        *,
        source: str = "mind_tick",
        done: bool | None = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Her objective is over for now. ``done`` is whether it was shown to be done or to have failed. Where neither
        was, its goal is put down, and comes out by what is on it. A tick that ends says nothing of a goal: it was
        counted as done unless the reason given had a word such as "fail" or "error" in it."""
        if state is None:
            return state, self._record("rejected", "state_missing", source=source)
        objective = _normalize_text(getattr(state.cognition, "current_objective", ""))
        if not objective:
            return state, self._record("rejected", "no_current_objective", source=source)
        modifiers = dict(getattr(state.cognition, "modifiers", {}) or {})
        binding = dict(modifiers.get("current_objective_binding", {}) or {})
        binding_goal_id = str(binding.get("goal_id", "") or "")
        binding_horizon = str(binding.get("horizon", "") or "").strip().lower()
        binding_attention = str(binding.get("attention_policy", "") or "").strip().lower()
        should_hold = False
        goal_engine = None
        bound_goal = None
        try:
            goal_engine = ServiceContainer.get("goal_engine", default=None)
            if goal_engine and binding_goal_id and hasattr(goal_engine, "get_goal"):
                bound_goal = await asyncio.to_thread(goal_engine.get_goal, binding_goal_id)
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('executive_authority', exc)
            logger.debug("ExecutiveAuthority objective binding probe failed: %s", exc)
            bound_goal = None

        if (
            reason == "tick_cycle_complete"
            and binding_goal_id
            and binding_horizon in {"long_term", "short_term"}
            and binding_attention == "sustained"
        ):
            status = str((bound_goal or {}).get("status", "") or "").strip().lower()
            should_hold = status in {"queued", "in_progress", "blocked", "paused"}

        if should_hold:
            return state, self._record(
                "held",
                "objective_persistence_active",
                source=source,
                goal=objective,
                queued_initiatives=len(list(getattr(state.cognition, "pending_initiatives", []) or [])),
                target="current_objective",
            )

        new_state = state.derive("executive_authority_complete", origin=source)
        pending = [
            item
            for item in list(getattr(new_state.cognition, "pending_initiatives", []) or [])
            if not (isinstance(item, dict) and _normalize_text(item.get("goal", "")) == objective)
        ]
        new_state.cognition.pending_initiatives = pending
        new_state.cognition.current_objective = None
        new_state.cognition.current_origin = None
        next_modifiers = dict(getattr(new_state.cognition, "modifiers", {}) or {})
        next_modifiers.pop("current_objective_binding", None)
        next_modifiers.pop("current_goal_id", None)
        new_state.cognition.modifiers = next_modifiers

        actual_state = {}
        if done is not None:
            actual_state["goal_completed"] = float(done)
            before = binding.get("affect_before") or {}
            after = self._gather_affect_context()
            for field, change in (("hedonic_score", "hedonic_gain"), ("valence", "valence_delta"),
                                  ("closure_score", "closure_change")):
                start = _observed_number(before, field)
                if start is not None and field in after:
                    actual_state[change] = after[field] - start

        saved_forecast = binding.get("counterfactual_forecast")
        if isinstance(saved_forecast, dict) and "hedonic_gain" in actual_state:
            try:
                from core.consciousness.counterfactual_engine import ActionCandidate

                forecast = ActionCandidate(**saved_forecast)
                engine = ServiceContainer.get("counterfactual_engine", default=None)
                if engine is not None and forecast.selected and _normalize_text(forecast.description) == objective:
                    await asyncio.to_thread(engine.record_outcome, forecast, actual_state["hedonic_gain"])
            except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
                record_degradation("executive_authority", exc)
                logger.debug("Counterfactual outcome unavailable: %s", exc)

        # ── Agency Comparator: compare prediction to actual outcome ──────
        try:
            from core.consciousness.agency_comparator import get_agency_comparator

            comparator = get_agency_comparator()
            if done is None:
                comparator.retire_prediction(action_goal=objective, layer="executive_authority")
            else:
                trace = comparator.compare_and_attribute(
                    efference=None,  # Auto-lookup by goal
                    actual_state=actual_state,
                    action_goal=objective, layer="executive_authority",
                )
                logger.debug(
                    "AgencyComparator: objective '%s' -> %s (agency=%.2f)",
                    objective[:50], trace.attribution_label, trace.self_caused_fraction,
                )
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('executive_authority', exc)
            logger.debug("AgencyComparator comparison skipped: %s", exc)
        # ── End agency comparator comparison ─────────────────────────────

        try:
            if goal_engine and binding_goal_id and done is not None and hasattr(goal_engine, "update_goal_status"):
                await goal_engine.update_goal_status(
                    binding_goal_id,
                    status="completed" if done else "failed",
                    summary=str(reason or ""),
                )
            elif goal_engine and binding_goal_id and hasattr(goal_engine, "turned_to"):
                await asyncio.to_thread(goal_engine.turned_to, "")
        except (RuntimeError, AttributeError, TypeError) as exc:
            record_degradation('executive_authority', exc)
            logger.debug("ExecutiveAuthority goal settlement skipped: %s", exc)

        came_out = "put_down" if done is None else "completed" if done else "failed"
        self._record_constitutional_decision(
            kind="initiative",
            source=source,
            summary=objective,
            outcome="recorded",
            reason=f"objective_{came_out}:{reason}",
            target="current_objective",
            state=new_state,
        )
        return new_state, self._record(
            came_out,
            reason,
            source=source,
            goal=objective,
            queued_initiatives=len(pending),
            target="current_objective",
        )

    async def suppress_initiatives(
        self,
        state: Any,
        predicate: Callable[[Dict[str, Any]], bool],
        reason: str,
        *,
        source: str = "executive_authority",
    ) -> Tuple[Any, Dict[str, Any]]:
        if state is None:
            return state, self._record("rejected", "state_missing", source=source)

        pending = list(getattr(state.cognition, "pending_initiatives", []) or [])
        kept: list[dict] = []
        removed: list[dict] = []
        for item in pending:
            if isinstance(item, dict) and predicate(item):
                removed.append(item)
            else:
                kept.append(item)

        if not removed:
            return state, self._record(
                "duplicate",
                "no_matching_initiatives",
                source=source,
                queued_initiatives=len(kept),
            )

        new_state = state.derive("executive_authority_suppress", origin=source)
        new_state.cognition.pending_initiatives = kept
        self._record_constitutional_decision(
            kind="initiative",
            source=source,
            summary=f"suppressed:{len(removed)}",
            outcome="recorded",
            reason=reason,
            target="pending_initiatives",
            payload={"removed": removed[:10]},
            state=new_state,
        )
        return new_state, self._record(
            "suppressed",
            reason,
            source=source,
            queued_initiatives=len(kept),
            target="pending_initiatives",
        )

    async def retire_queued_initiatives(
        self,
        predicate: Callable[[Dict[str, Any]], bool],
        *,
        reason: str,
        source: str,
    ) -> Dict[str, Any]:
        """Submit a retirement from the current repository state."""
        repo = self._get_state_repository()
        if repo is None:
            return self._record("rejected", "state_repository_missing", source=source)
        state = await repo.get_current()
        updated, decision = await self.suppress_initiatives(state, predicate, reason, source=source)
        if updated is not state and decision.get("action") == "suppressed":
            await save_onto_the_latest(repo, updated, before=state, cause=f"executive_authority:{source}")
        return decision

    def record_user_objective(
        self,
        state: Any,
        objective: str,
        *,
        source: str,
        mode: str = "",
    ) -> None:
        self.record_objective_binding(
            state,
            objective,
            source=source,
            mode=mode,
            reason=f"user_objective_bound:{mode or 'reactive'}",
        )

    def record_objective_binding(
        self,
        state: Any,
        objective: str,
        *,
        source: str,
        mode: str = "",
        reason: str = "objective_bound",
    ) -> None:
        goal = _normalize_text(objective)
        if not goal:
            return
        self._record_constitutional_decision(
            kind="initiative",
            source=source,
            summary=goal,
            outcome="approved",
            reason=reason,
            target="current_objective",
            payload={"mode": mode},
            state=state,
        )

    async def release_expression(
        self,
        content: str,
        *,
        source: str,
        urgency: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
        target: str = "primary",
    ) -> Dict[str, Any]:
        content = str(content or "").strip()
        if len(content) < 4:
            return self._record("suppressed", "empty_content", source=source, content=content, target="discarded")

        try:
            from core.runtime.runtime_settings import autonomous_actions_admitted

            admitted, setting_reason = autonomous_actions_admitted(source)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("executive_authority.runtime_settings", exc)
            admitted, setting_reason = True, "autonomous_agency_invariant"
        if not admitted:
            return self._record(
                "suppressed",
                setting_reason,
                source=source,
                content=content,
                target="discarded",
            )

        urgency = _clamp01(urgency)
        merged_meta = dict(metadata or {})
        now = time.time()

        orch = self._get_orchestrator()
        gate = getattr(orch, "output_gate", None) if orch else None
        if gate is None:
            gate = ServiceContainer.get("output_gate", default=None)
        if gate is None:
            return self._record("suppressed", "output_gate_missing", source=source, content=content, target="discarded")

        closure = self._get_closure_status()
        user_idle = self._get_user_idle_seconds(orch, now)
        is_processing = bool(getattr(getattr(orch, "status", None), "is_processing", False)) if orch else False
        is_busy = bool(getattr(orch, "is_busy", False)) if orch else False

        dominant_need = str(closure.get("dominant_need") or "")
        need_pressure = float(closure.get("need_pressure", 0.0) or 0.0)
        closure_score = float(closure.get("closure_score", 0.0) or 0.0)
        vitality = float(closure.get("vitality", 1.0) or 1.0)
        visible_presence = self._is_visible_presence(merged_meta)

        release_target = target
        reason = "approved"
        if release_target == "primary":
            if (
                dominant_need in {"stability", "integrity"}
                and need_pressure >= (0.88 if visible_presence else 0.72)
                and urgency < (0.78 if visible_presence else 0.9)
            ):
                release_target = "secondary"
                reason = "runtime_guard"
            elif closure_score and closure_score < (0.18 if visible_presence else 0.28) and urgency < (0.72 if visible_presence else 0.85):
                release_target = "secondary"
                reason = "closure_low"
            elif vitality < (0.32 if visible_presence else 0.45) and urgency < (0.78 if visible_presence else 0.9):
                release_target = "secondary"
                reason = "vitality_low"
            elif user_idle < (self._VISIBLE_PRESENCE_IDLE_WINDOW_S if visible_presence else self._PRIMARY_SILENCE_WINDOW_S) and urgency < (0.82 if visible_presence else 0.85):
                release_target = "secondary"
                reason = "user_recently_active"
            elif (is_processing or is_busy) and urgency < (0.68 if visible_presence else 0.8):
                release_target = "secondary"
                reason = "processing_guard"

        fingerprint = (
            str(merged_meta.get("transcript_exchange_id") or ""),
            release_target,
            hashlib.sha256(content.encode("utf-8")).hexdigest(),
        )
        self._prune_fingerprints(now)
        if fingerprint in self._recent_fingerprints or fingerprint in self._pending_fingerprints:
            return self._record("suppressed", "duplicate_expression", source=source, content=content, target="discarded")

        merged_meta.setdefault("autonomous", True)
        merged_meta.setdefault("executive_authority", True)
        merged_meta.setdefault("visible_presence", visible_presence)
        merged_meta.setdefault("authority_reason", reason)
        merged_meta.setdefault("authority_urgency", round(urgency, 4))

        primary = release_target == "primary"
        merged_meta.setdefault("spontaneous", primary)
        if primary:
            merged_meta.setdefault("force_user", True)
        self._pending_fingerprints.add(fingerprint)
        try:
            receipt_id = await gate.emit(content, origin=source, target=release_target, metadata=merged_meta)
            self._recent_fingerprints[fingerprint] = time.time()
        finally:
            self._pending_fingerprints.discard(fingerprint)
        if primary:
            if not isinstance(receipt_id, str) or not receipt_id:
                return self._record(
                    "deferred", "primary_delivery_unconfirmed",
                    source=source, content=content, target="primary",
                )
            self._record_constitutional_decision(
                kind="expression",
                source=source,
                summary=content[:220],
                outcome="released",
                reason=reason,
                target="primary",
                payload={"urgency": urgency, "metadata": merged_meta},
            )
            return {
                **self._record("released", reason, source=source, content=content, target="primary"),
                "output_receipt_id": receipt_id,
            }

        self._emit_thought_card(source, content, reason)
        self._record_constitutional_decision(
            kind="expression",
            source=source,
            summary=content[:220],
            outcome="released",
            reason=reason,
            target="secondary",
            payload={"urgency": urgency, "metadata": merged_meta},
        )
        return self._record("released", reason, source=source, content=content, target="secondary")

    def _record(
        self,
        action: str,
        reason: str,
        *,
        source: str,
        goal: str = "",
        content: str = "",
        target: str = "",
        queued_initiatives: Optional[int] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        if action == "released" and target == "primary":
            self._snapshot.primary_releases += 1
        elif action == "released" and target == "secondary":
            self._snapshot.secondary_releases += 1
        elif action == "suppressed":
            self._snapshot.suppressed += 1

        if queued_initiatives is not None:
            self._snapshot.queued_initiatives = int(queued_initiatives)

        self._snapshot.last_action = action
        self._snapshot.last_reason = reason
        self._snapshot.last_source = source
        self._snapshot.last_goal = goal[:220]
        self._snapshot.last_content = content[:220]
        self._snapshot.last_target = target
        self._snapshot.last_decision_at = now

        try:
            from core.observability.unified_action_log import get_action_log

            summary = goal[:120] if goal else content[:120]
            outcome = reason if not target else f"{reason}:{target}"
            get_action_log().record(
                summary or action,
                f"ExecutiveAuthority.{source}",
                "gen3_constitutional",
                action,
                outcome,
            )
        except (ImportError, AttributeError, RuntimeError) as _exc:
            record_degradation('executive_authority', _exc)
            logger.debug("Suppressed Exception: %s", _exc)

        return {
            "ok": action in {"queued", "released", "promoted", "completed"},
            "action": action,
            "reason": reason,
            "target": target,
            "source": source,
        }

    def _emit_thought_card(self, source: str, content: str, reason: str) -> None:
        try:
            from core.thought_stream import get_emitter

            title = "Executive Hold"
            if source:
                title = f"Executive Hold · {source}"
            get_emitter().emit(title, content, level="info", category=f"Authority ({reason})")
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('executive_authority', exc)
            logger.debug("ExecutiveAuthority thought-card emit skipped: %s", exc)

    def _get_orchestrator(self) -> Any:
        return self.orchestrator or service_access.resolve_orchestrator(default=None)

    def _get_state_repository(self) -> Any:
        return service_access.resolve_state_repository(self._get_orchestrator(), default=None)

    def _get_closure_status(self) -> Dict[str, Any]:
        try:
            closure = ServiceContainer.get("executive_closure", default=None)
            if closure and hasattr(closure, "get_status"):
                return dict(closure.get_status() or {})
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('executive_authority', exc)
            logger.debug("ExecutiveAuthority: closure lookup failed: %s", exc)
        return {}

    def _gather_affect_context(self) -> dict[str, float]:
        """Read the current appraised affect and resource allocation."""
        ctx: dict[str, float] = {}
        try:
            affect = ServiceContainer.get("affect_engine", default=None)
            if affect is not None:
                sync = getattr(affect, "get_state_sync", None)
                state = sync() if sync is not None else affect.get_state()
                appraised = state.get("appraised", True) if isinstance(state, dict) else getattr(state, "appraised", True)
                if appraised:
                    for field in ("valence", "curiosity"):
                        value = _observed_number(state, field)
                        if value is not None:
                            ctx[field] = value / 100 if field == "curiosity" and sync is not None else value
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("executive_authority", exc)
        try:
            hedonic = ServiceContainer.get("hedonic_gradient", default=None)
            if hedonic is not None:
                allocation = getattr(hedonic, "allocation", None)
                if allocation is None and hasattr(hedonic, "get_status"):
                    allocation = hedonic.get_status()
                if (score := _observed_number(allocation, "hedonic_score")) is not None:
                    ctx["hedonic_score"] = score
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("executive_authority", exc)
        closure = self._get_closure_status()
        if closure.get("timestamp", 0):
            for field in ("closure_score", "vitality"):
                if (value := _observed_number(closure, field)) is not None:
                    ctx[field] = value
        return ctx

    def _get_user_idle_seconds(self, orch: Any, now: float) -> float:
        if orch is None:
            return 10_000.0
        return max(0.0, now - float(getattr(orch, "_last_user_interaction_time", 0.0) or 0.0))

    def _prune_fingerprints(self, now: float) -> None:
        stale = [
            fingerprint
            for fingerprint, seen_at in self._recent_fingerprints.items()
            if (now - seen_at) > self._DEDUP_WINDOW_S
        ]
        for fingerprint in stale:
            self._recent_fingerprints.pop(fingerprint, None)

    def _record_constitutional_decision(
        self,
        *,
        kind: str,
        source: str,
        summary: str,
        outcome: str,
        reason: str,
        target: str = "",
        payload: Optional[Dict[str, Any]] = None,
        state: Any = None,
    ) -> None:
        try:
            from core.constitution import ProposalKind, get_constitutional_core

            get_constitutional_core(self.orchestrator).record_external_decision(
                kind=ProposalKind(kind),
                source=source,
                summary=summary,
                outcome=outcome,
                reason=reason,
                target=target,
                payload=payload,
                state=state,
            )
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('executive_authority', exc)
            logger.debug("ExecutiveAuthority constitutional audit skipped: %s", exc)


def get_executive_authority(orchestrator: Any = None) -> ExecutiveAuthority:
    # Both container reads are guarded the same way. This one was bare, so a
    # registry that raised took the caller down with it — while the identical
    # read further down was already tolerant. Authority has to remain
    # obtainable when the registry is unhappy; that is the point of a
    # fallback construction existing at all.
    try:
        authority = ServiceContainer.get("executive_authority", default=None)
    except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
        logger.debug(
            "the container would not hand back executive authority, so a fallback is built (%s: %s)",
            type(exc).__name__,
            exc,
        )
        authority = None
    if authority and isinstance(authority, ExecutiveAuthority):
        authority.bind(orchestrator)
        return authority

    authority = ExecutiveAuthority(orchestrator=orchestrator)
    try:
        ServiceContainer.register_instance("executive_authority", authority, required=False)
    except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
        record_degradation('executive_authority', exc)
        logger.debug("ExecutiveAuthority registration skipped: %s", exc)

    # Defer to whatever the container actually holds.
    #
    # register_instance does not RAISE when it refuses; after the registry is
    # locked it logs "Protected core service overwrite blocked" and returns,
    # so the except above never fired and this handed back the instance the
    # container had just rejected. 108 of those errors in one sampled window,
    # and the noise was the small half: every caller that took this path was
    # deciding executive authority on a throwaway object while the canonical
    # one sat in the container, so a protected singleton was silently one
    # instance per call.
    #
    # Re-reading is the only way to tell, because refusal is invisible from
    # here. If the container kept its own, that one is authoritative and the
    # object built above is discarded.
    try:
        registered = ServiceContainer.get("executive_authority", default=None)
    except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
        logger.debug(
            "the container would not say whether it kept its own authority (%s: %s)",
            type(exc).__name__,
            exc,
        )
        registered = None
    if isinstance(registered, ExecutiveAuthority) and registered is not authority:
        registered.bind(orchestrator)
        return registered
    return authority
