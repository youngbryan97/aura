"""Consolidate measured experience into durable summaries for the living context.

The cycle summarizes bounded observations without asking a generator to
supply traits or preferences. A full-width latent mean is retained with the
narrative, and the runtime adopts it only after the state record is saved.
Legacy phrasing remains accessible through the historical narrative record.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any

import numpy as np

from core.governance_context import local_internal_governed_scope
from core.runtime.component_health import ComponentHealth, observe_scheduled_check
from core.runtime.errors import FallbackClassification, Severity, record_degradation
from core.runtime.service_access import resolve_inference_gate
from core.runtime.state_ownership import state_root
from core.utils.concurrency import cancel_and_join
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.ExperienceConsolidator")

CONSOLIDATION_INTERVAL = 4 * 3600.0  # every 4 hours
MIN_EXPERIENCES_TO_RUN = 5  # don't consolidate with too little data
NARRATIVE_PATH = state_root() / "data" / "self_narrative.json"
CONSOL_LOG_PATH = state_root() / "data" / "consolidation_log.jsonl"
MAX_NARRATIVE_AGE_HOURS = 96  # force re-consolidation after 4 days
MAX_CONSECUTIVE_FAILURES = 6  # exponential backoff ceiling
_BACKOFF_BASE_SECS = 60.0  # 1 min initial backoff after failure

_EXPERIENCE_CONSOLIDATOR_RECOVERABLE_ERRORS = (
    AttributeError,
    ImportError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _record_experience_consolidator_degradation(
    error: BaseException,
    *,
    action: str,
    severity: Severity = "degraded",
    extra: dict[str, Any] | None = None,
) -> None:
    try:
        record_degradation(
            "experience_consolidator",
            error,
            severity=severity,
            action=action,
            classification=FallbackClassification.SAFE_FALLBACK,
            receipt_required=True,
            extra=extra,
        )
    except TypeError:
        # Compatibility for legacy tests that monkeypatch record_degradation
        # with the old two-argument callable shape.
        record_degradation("experience_consolidator", error)


def _coerce_text(value: Any, *, max_chars: int = 240) -> str:
    text = str(value or "").strip()
    return text[:max_chars]


def _coerce_text_list(value: Any, *, max_items: int, max_chars: int = 160) -> list[str]:
    if isinstance(value, str):
        candidates = [value]
    elif isinstance(value, (list, tuple, set)):
        candidates = list(value)
    else:
        candidates = []

    result: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        text = _coerce_text(item, max_chars=max_chars)
        if not text or text in seen:
            continue
        result.append(text)
        seen.add(text)
        if len(result) >= max_items:
            break
    return result


@dataclass
class IdentityNarrative:
    """The stable self-model that accumulates over time."""

    version: int = 0
    last_consolidated: float = field(default_factory=lambda: time.time())
    stable_traits: list[str] = field(default_factory=list)  # e.g. "I am deeply curious"
    learned_preferences: list[str] = field(
        default_factory=list
    )  # e.g. "I think better in the morning"
    growth_edges: list[str] = field(default_factory=list)  # e.g. "I am learning to be patient"
    signature_phrase: str = ""  # one sentence: who am I right now
    home_vector_delta: list[float] = field(default_factory=list)  # legacy archive field
    home_vector: list[float] = field(default_factory=list)
    measurement_counts: dict[str, int] = field(default_factory=dict)
    mean_prediction_error: float | None = None
    mean_hedonic_change: float | None = None


class ExperienceConsolidator:
    """
    Runs periodic offline consolidation of lived experience into stable identity.
    """

    def __init__(self, cognitive_engine=None):
        self._cycle_lock = asyncio.Lock()
        self._cycle_health = ComponentHealth(None, "no consolidation cycle has completed")
        self._narrative: IdentityNarrative | None = None
        self._last_run: float = 0.0
        self._running: bool = False
        self._task: asyncio.Task | None = None
        self._consecutive_failures: int = 0
        self._next_allowed_run: float = 0.0  # backoff gate
        NARRATIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._load_narrative()
        logger.info("ExperienceConsolidator online — identity accumulation active.")

    # ── Public API ─────────────────────────────────────────────────────────

    async def start(self):
        if self._running and self._task and not self._task.done():
            return
        if self._narrative is not None and self._narrative.home_vector:
            from core.consciousness.crsm import get_crsm

            if not get_crsm().restore_home_vector(self._narrative.home_vector):
                self._cycle_health = ComponentHealth(
                    0.0, "saved consolidation vector does not match the self model",
                ).at_sample()
        self._running = True
        self._task = get_task_tracker().create_task(
            self._consolidation_loop(),
            name="ExperienceConsolidator",
        )
        logger.info("ExperienceConsolidator: background loop started.")

    async def stop(self):
        self._running = False
        task = self._task
        self._task = None
        if task:
            await cancel_and_join(
                task, owner="core.consciousness.experience_consolidator", timeout=5.0
            )

    async def run_now(self) -> IdentityNarrative | None:
        """Force a consolidation cycle immediately."""
        return await self._consolidate()

    def get_context_block(self) -> str:
        """Injects the stable self-narrative into every inference context."""
        narrative = self._narrative
        if not narrative or not narrative.measurement_counts:
            return ""
        counts = ", ".join(
            f"{source}: {count}" for source, count in sorted(narrative.measurement_counts.items())
        )
        lines = ["## CONSOLIDATED EXPERIENCE MEASUREMENTS", f"- Observations used: {counts}"]
        if narrative.mean_prediction_error is not None:
            lines.append(f"- Mean CRSM prediction error: {narrative.mean_prediction_error:.3f}")
        if narrative.mean_hedonic_change is not None:
            lines.append(f"- Mean observed hedonic change: {narrative.mean_hedonic_change:+.3f}")
        return "\n".join(lines)

    def observe_health(self) -> ComponentHealth:
        return observe_scheduled_check(
            self._task, expected_to_run=self._running, enabled=True, observation=self._cycle_health,
        )

    def get_status(self) -> dict[str, Any]:
        if not self._narrative:
            return {"consolidated": False, "version": 0}
        age_hours = (time.time() - self._narrative.last_consolidated) / 3600.0
        return {
            "consolidated": True,
            "version": self._narrative.version,
            "age_hours": round(age_hours, 1),
            "traits": len(self._narrative.stable_traits),
            "signature": self._narrative.signature_phrase[:80]
            if self._narrative.signature_phrase
            else "",
        }

    @property
    def narrative(self) -> IdentityNarrative | None:
        return self._narrative

    def _background_should_defer(self) -> bool:
        try:

            gate = resolve_inference_gate()
            if gate and hasattr(gate, "_background_local_deferral_reason"):
                return bool(
                    gate._background_local_deferral_reason(origin="experience_consolidator")
                )
        except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
            _record_experience_consolidator_degradation(
                exc,
                action="ignored foreground-deferral probe failure and allowed consolidation eligibility check",
                severity="warning",
            )
            logger.debug("Experience consolidation deferral check failed: %s", exc)
            return False
        return False

    # ── Loop ───────────────────────────────────────────────────────────────

    async def _consolidation_loop(self):
        try:
            # Wait out boot grace period
            await asyncio.sleep(300)
            while self._running:
                now = time.time()
                age = now - self._last_run
                force = (
                    self._narrative is not None
                    and (now - self._narrative.last_consolidated) > MAX_NARRATIVE_AGE_HOURS * 3600
                )
                if (age >= CONSOLIDATION_INTERVAL or force) and now >= self._next_allowed_run:
                    try:
                        await self._consolidate()
                    except _EXPERIENCE_CONSOLIDATOR_RECOVERABLE_ERRORS as e:
                        self._handle_consolidation_failure(e)
                await asyncio.sleep(600)  # check every 10 min
        except asyncio.CancelledError:
            self._running = False
            raise

    def _handle_consolidation_failure(self, error: BaseException) -> float:
        self._cycle_health = ComponentHealth(0.0, f"consolidation cycle failed: {type(error).__name__}").at_sample()
        self._consecutive_failures += 1
        backoff = _BACKOFF_BASE_SECS * (
            2 ** min(self._consecutive_failures - 1, MAX_CONSECUTIVE_FAILURES - 1)
        )
        self._next_allowed_run = time.time() + backoff
        _record_experience_consolidator_degradation(
            error,
            action="kept consolidation loop alive and scheduled exponential backoff",
            extra={
                "consecutive_failures": self._consecutive_failures,
                "backoff_seconds": backoff,
            },
        )
        logger.error("Consolidation failed: %s", error)
        logger.warning(
            "ExperienceConsolidator: backoff %.0fs after %d failures",
            backoff,
            self._consecutive_failures,
        )
        return backoff

    # ── Core Consolidation ─────────────────────────────────────────────────

    async def _consolidate(self) -> IdentityNarrative | None:
        async with self._cycle_lock:
            return await self._consolidate_once()

    async def _consolidate_once(self) -> IdentityNarrative | None:
        if self._background_should_defer():
            return None
        material = self._gather_material()
        experiences = material["experiences"]
        if len(experiences) < MIN_EXPERIENCES_TO_RUN:
            return None
        self._last_run = time.time()
        counts = Counter(experience["type"] for experience in experiences)
        errors = self._measurements(experiences, "surprise")
        hedonic = self._measurements(experiences, "hedonic_delta")
        previous = self._narrative
        narrative = IdentityNarrative(
            version=(previous.version + 1) if previous else 1,
            measurement_counts=dict(counts),
            mean_prediction_error=float(np.mean(errors)) if errors else None,
            mean_hedonic_change=float(np.mean(hedonic)) if hedonic else None,
            home_vector=list(previous.home_vector) if previous else [],
        )
        crsm, vector = self._next_home_vector()
        if vector is not None:
            narrative.home_vector = vector.tolist()
        if not await self._save_narrative(narrative):
            self._handle_consolidation_failure(OSError("consolidation record was not saved"))
            return None

        self._narrative = narrative
        if crsm is not None and vector is not None:
            crsm.restore_home_vector(vector)
        self._cycle_health = ComponentHealth(1.0, "consolidation measurements saved").at_sample()
        self._consecutive_failures = 0
        self._next_allowed_run = 0.0
        await self._log_consolidation(narrative, material)
        return narrative

    @staticmethod
    def _measurements(rows: list[dict[str, Any]], field_name: str) -> list[float]:
        return [
            float(value)
            for row in rows
            if type(value := row.get(field_name)) in (int, float) and isfinite(value)
        ]

    def _next_home_vector(self) -> tuple[Any, np.ndarray | None]:
        from core.consciousness.crsm import peek_crsm

        crsm = peek_crsm()
        if crsm is None:
            return None, None
        target_shape = crsm.hidden_state.shape
        home = np.asarray(crsm.home_vector, dtype=float)
        if home.shape != target_shape or not np.isfinite(home).all():
            home = np.zeros(target_shape, dtype=float)
        if self._narrative and self._narrative.home_vector:
            durable = np.asarray(self._narrative.home_vector, dtype=float)
            if durable.shape == target_shape and np.isfinite(durable).all():
                home = durable
        previous = self._narrative.last_consolidated if self._narrative else 0.0
        known = crsm.consolidation_states(after=previous)
        if not known:
            return crsm, None
        return crsm, 0.9 * home + 0.1 * np.mean(known, axis=0)

    def _gather_material(self) -> dict[str, Any]:
        """Collect recent experiences from all sources."""
        material: dict[str, Any] = {
            "experiences": [],
            "hot_history": [],
            "metacognition": [],
            "reflections": [],
        }

        # 1. CRSM prediction errors (high-surprise moments)
        try:
            from core.consciousness.crsm import get_crsm

            crsm = get_crsm()
            if hasattr(crsm, "_history"):
                for snap in list(crsm._history)[-30:]:
                    material["experiences"].append(
                        {
                            "type": "crsm_moment",
                            "surprise": snap.get("prediction_error"),
                            "hidden_norm": snap.get("hidden_norm"),
                            "timestamp": snap.get("timestamp", 0),
                        }
                    )
        except (ImportError, AttributeError, RuntimeError) as _exc:
            _record_experience_consolidator_degradation(
                _exc,
                action="continued material gathering without CRSM prediction-error snapshots",
                severity="warning",
            )
            logger.debug("CRSM material unavailable: %s", _exc)

        # 2. CRSM LoRA bridge captures (high-quality felt moments)
        try:
            from core.consciousness.crsm_lora_bridge import get_crsm_lora_bridge

            bridge = get_crsm_lora_bridge()
            for m in list(bridge._buffer)[-20:]:
                material["experiences"].append(
                    {
                        "type": "felt_moment",
                        "context": m.context_summary[:200],
                        "response": m.response_summary[:200],
                        "quality": m.quality_score,
                        "hedonic_delta": m.hedonic_after - m.hedonic_before,
                    }
                )
        except (ImportError, AttributeError, RuntimeError) as _exc:
            _record_experience_consolidator_degradation(
                _exc,
                action="continued material gathering without CRSM LoRA bridge moments",
                severity="warning",
            )
            logger.debug("CRSM LoRA material unavailable: %s", _exc)

        # 3. HOT history (what higher-order thoughts have been prominent)
        try:
            from core.consciousness.hot_engine import get_hot_engine

            hot = get_hot_engine()
            if hasattr(hot, "_history"):
                for h in list(hot._history)[-15:]:
                    material["hot_history"].append(h.content if hasattr(h, "content") else str(h))
        except (ImportError, AttributeError, RuntimeError) as _exc:
            _record_experience_consolidator_degradation(
                _exc,
                action="continued material gathering without HOT history",
                severity="warning",
            )
            logger.debug("HOT material unavailable: %s", _exc)

        # 4. Metacognition assessments (what knowledge states were notable)
        try:
            from core.container import ServiceContainer

            metacognition = ServiceContainer.get("metacognition", default=None)
            monitor = getattr(metacognition, "monitor", None)
            for assessment in list(getattr(monitor, "reasoning_history", []) or [])[-10:]:
                if hasattr(assessment, "to_dict"):
                    material["metacognition"].append(assessment.to_dict())
                elif isinstance(assessment, dict):
                    material["metacognition"].append(dict(assessment))
                else:
                    material["metacognition"].append({"assessment": str(assessment)[:300]})
        except (ImportError, AttributeError, RuntimeError) as _exc:
            _record_experience_consolidator_degradation(
                _exc,
                action="continued material gathering without metacognition history",
                severity="warning",
            )
            logger.debug("Metacognition material unavailable: %s", _exc)

        # 5. OmniReflector reflections
        try:
            from core.container import ServiceContainer

            metacognition = ServiceContainer.get("metacognition", default=None)
            reflector = getattr(metacognition, "reflector", None)
            for reflection in list(getattr(reflector, "reflections", []) or [])[-10:]:
                material["reflections"].append(
                    {
                        "content": getattr(reflection, "content", str(reflection))[:500],
                        "impact": getattr(reflection, "impact_score", 0.0),
                        "source": getattr(reflection, "source_id", ""),
                        "timestamp": getattr(reflection, "timestamp", 0.0),
                    }
                )

            from core.conversation_reflection import get_reflector

            for reflection in get_reflector().get_recent_reflections(5):
                material["reflections"].append(
                    {
                        "content": str(reflection.get("text", ""))[:500],
                        "impact": 0.5,
                        "source": "conversation_reflection",
                        "timestamp": float(reflection.get("timestamp", 0.0) or 0.0),
                        "mood": reflection.get("mood", ""),
                    }
                )
        except (ImportError, AttributeError, RuntimeError) as _exc:
            _record_experience_consolidator_degradation(
                _exc,
                action="continued material gathering without reflection history",
                severity="warning",
            )
            logger.debug("Reflection material unavailable: %s", _exc)

        return material

    # ── Persistence ────────────────────────────────────────────────────────

    async def _save_narrative(self, narrative: IdentityNarrative | None = None) -> bool:
        narrative = narrative or self._narrative
        if narrative is None:
            return False
        try:
            data = asdict(narrative)
            from core.runtime.file_write_gateway import get_file_write_gateway

            with local_internal_governed_scope(
                "experience_consolidator.save_narrative",
                domain="state_mutation",
                receipt_prefix="experience-narrative-save",
                constraints={
                    "artifact": "aura.identity_narrative.v1",
                    "operation": "replace",
                    "version": narrative.version,
                },
            ):
                await get_file_write_gateway().write_text_async(
                    NARRATIVE_PATH,
                    json.dumps(data, indent=2),
                    source="experience_consolidator.save_narrative",
                )
            return True
        except (OSError, TypeError, ValueError) as e:
            _record_experience_consolidator_degradation(
                e,
                action="retained the prior narrative because the new measurements could not be saved",
                severity="warning",
            )
            logger.debug("Narrative save failed: %s", e)
            return False

    def _load_narrative(self):
        try:
            if NARRATIVE_PATH.exists():
                data = json.loads(NARRATIVE_PATH.read_text())
                if not isinstance(data, dict):
                    raise ValueError("self narrative file did not contain a JSON object")
                home_vector_delta = data.get("home_vector_delta", [])
                raw_home = data.get("home_vector")
                raw_counts = data.get("measurement_counts")
                counts = {
                    key: value for key, value in raw_counts.items()
                    if isinstance(key, str) and type(value) is int and value >= 0
                } if isinstance(raw_counts, dict) else {}
                last_consolidated = float(data.get("last_consolidated", time.time()))
                if not np.isfinite(last_consolidated):
                    last_consolidated = time.time()
                self._narrative = IdentityNarrative(
                    version=max(0, int(data.get("version", 0) or 0)),
                    last_consolidated=last_consolidated,
                    stable_traits=_coerce_text_list(data.get("stable_traits"), max_items=5),
                    learned_preferences=_coerce_text_list(
                        data.get("learned_preferences"),
                        max_items=4,
                    ),
                    growth_edges=_coerce_text_list(data.get("growth_edges"), max_items=3),
                    signature_phrase=_coerce_text(data.get("signature_phrase"), max_chars=280),
                    home_vector_delta=list(home_vector_delta)
                    if isinstance(home_vector_delta, list)
                    else [],
                    home_vector=[float(value) for value in raw_home]
                    if isinstance(raw_home, list) and all(type(v) in (int, float) and isfinite(v) for v in raw_home)
                    else [],
                    measurement_counts=counts,
                    mean_prediction_error=next(iter(self._measurements([data], "mean_prediction_error")), None),
                    mean_hedonic_change=next(iter(self._measurements([data], "mean_hedonic_change")), None),
                )
                age_hours = (time.time() - self._narrative.last_consolidated) / 3600.0
                logger.info(
                    'ExperienceConsolidator: loaded narrative v%d (%.1fh old) — "%s"',
                    self._narrative.version,
                    age_hours,
                    self._narrative.signature_phrase[:60],
                )
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as e:
            _record_experience_consolidator_degradation(
                e,
                action="started with empty narrative because persisted narrative was unavailable",
                severity="warning",
            )
            logger.debug("Narrative load failed: %s", e)

    async def _log_consolidation(
        self,
        narrative: IdentityNarrative,
        material: dict,
    ) -> None:
        try:
            entry = {
                "timestamp": time.time(),
                "version": narrative.version,
                "signature": narrative.signature_phrase,
                "traits": narrative.stable_traits,
                "measurement_counts": narrative.measurement_counts,
                "experiences_processed": len(material.get("experiences", [])),
            }
            from core.runtime.file_write_gateway import get_file_write_gateway

            with local_internal_governed_scope(
                "experience_consolidator.log_consolidation",
                domain="memory_write",
                receipt_prefix="experience-consolidation-log",
                constraints={
                    "artifact": "aura.identity_consolidation_log.v1",
                    "operation": "append_only",
                    "version": narrative.version,
                },
            ):
                await get_file_write_gateway().append_text_async(
                    CONSOL_LOG_PATH,
                    json.dumps(entry) + "\n",
                    encoding="utf-8",
                    source="experience_consolidator.log_consolidation",
                )
            # Rotate log if it grows too large (>5MB)
            try:
                size = await asyncio.to_thread(lambda: CONSOL_LOG_PATH.stat().st_size)
                if size > 5 * 1024 * 1024:
                    content = await asyncio.to_thread(
                        CONSOL_LOG_PATH.read_text,
                        encoding="utf-8",
                    )
                    lines = content.splitlines()
                    # Keep last 500 entries
                    with local_internal_governed_scope(
                        "experience_consolidator.rotate_log",
                        domain="memory_write",
                        receipt_prefix="experience-consolidation-rotate",
                        constraints={
                            "artifact": "aura.identity_consolidation_log.v1",
                            "operation": "bounded_rotation",
                            "retained_records": 500,
                        },
                    ):
                        await get_file_write_gateway().write_text_async(
                            CONSOL_LOG_PATH,
                            "\n".join(lines[-500:]) + "\n",
                            source="experience_consolidator.rotate_log",
                        )
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as _exc:
                _record_experience_consolidator_degradation(
                    _exc,
                    action="left consolidation log unrotated after bounded rotation failure",
                    severity="warning",
                )
                logger.debug("Consolidation log rotation skipped: %s", _exc)
        except (OSError, ConnectionError, TimeoutError) as _exc:
            _record_experience_consolidator_degradation(
                _exc,
                action="kept narrative state after consolidation log append failure",
                severity="warning",
            )
            logger.debug("Consolidation log append failed: %s", _exc)


# ── Singleton ──────────────────────────────────────────────────────────────────

_consolidator: ExperienceConsolidator | None = None


def get_experience_consolidator() -> ExperienceConsolidator:
    global _consolidator
    if _consolidator is None:
        _consolidator = ExperienceConsolidator()
    return _consolidator
