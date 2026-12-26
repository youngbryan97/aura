"""
Resistance Sandbox — Closed Sensorimotor Loop with Real Consequences

The deepest gap in the architecture: without a world that pushes back,
symbols never escape the grounding problem. Somatic markers compute over
symbolic stand-ins; predictions only fail against pre-digested text.

This module provides a persistent environment where:
1. Aura can act (create, modify, organize files; manage state)
2. The world can push back (actions can fail, files can be modified externally)
3. Consequences are irreversible (deleted files stay deleted)
4. Failure costs resources (prediction errors raise cortisol and reduce compute)
5. Success builds skill (correct predictions strengthen confidence)

The sandbox is NOT a simulation pretending to be real. It IS real:
- A managed directory on the filesystem that Aura organizes
- A persistent state store she maintains across sessions
- Tool executions with actual outcomes she must predict
- Resource pressure that feeds back into the neurochemical system

This closes the enactivism critique: meaning is enacted through
sensorimotor engagement with a resistant world, not computed from symbols.

Integration:
- Feeds prediction errors into neurochemical_system (cortisol on failure)
- Feeds into agency_comparator (efference copy for sandbox actions)
- Updates temporal_finitude (irreversible actions increase biographical weight)
- Connects to subcortical_core (sandbox stimulus raises arousal)
"""
from __future__ import annotations

import inspect
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.runtime.atomic_writer import atomic_write_text
from core.runtime.errors import FallbackClassification, Severity, record_degradation
from core.runtime.state_ownership import state_root

if TYPE_CHECKING:
    from core.consciousness.agency_comparator import EfferenceCopy

logger = logging.getLogger("Embodiment.ResistanceSandbox")

MAX_TARGET_CHARS = 512

_SANDBOX_ERRORS = (
    AttributeError,
    ConnectionError,
    ImportError,
    json.JSONDecodeError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _record_sandbox_degradation(
    error: BaseException,
    *,
    action: str,
    severity: Severity = "degraded",
    extra: dict[str, object] | None = None,
) -> None:
    try:
        record_degradation(
            "resistance_sandbox",
            error,
            severity=severity,
            action=action,
            classification=FallbackClassification.SAFE_FALLBACK,
            receipt_required=True,
            extra=extra,
        )
    except TypeError as signature_exc:
        try:
            record_degradation(
                "resistance_sandbox",
                error,
                severity=severity,
                action=action or "resistance sandbox degraded",
            )
        except TypeError:
            logger.warning(
                "ResistanceSandbox degradation could not be recorded: %s",
                signature_exc,
            )


def _safe_text(value: object, *, default: str = "", max_chars: int = MAX_TARGET_CHARS) -> str:
    try:
        text = str(value if value is not None else default)
    except (RuntimeError, TypeError, ValueError):
        text = default
    return text.replace("\x00", "")[:max_chars].strip()


def _outcome_label(value: object) -> str:
    """Never equate two outcomes by truncating them to the same prefix."""
    if value is None:
        return ""
    label = str(value).strip()
    return label if len(label) <= 1000 and "\x00" not in label else ""


def _clamp_float(value: object, default: float, low: float = 0.0, high: float = 1.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        parsed = default
    return max(low, min(high, parsed))


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    # not a failure: a path that is not there, or outside what was asked about, is
    # the answer rather than a fault.
    except ValueError:
        return False


@dataclass
class SandboxAction:
    """A recorded action in the sandbox with its predicted and actual outcome."""
    action_type: str
    target: str
    predicted_outcome: str
    actual_outcome: str
    prediction_correct: bool | None
    error_magnitude: float
    timestamp: float
    irreversible: bool = False


@dataclass(frozen=True, slots=True)
class SandboxPrediction:
    action_type: str
    target: str
    expected: str
    efference: EfferenceCopy | None


@dataclass
class SandboxState:
    """Current state of the sandbox environment."""
    managed_files: int = 0
    total_actions: int = 0
    prediction_accuracy: float = 0.5
    resource_pressure: float = 0.0
    last_action_at: float = 0.0
    consecutive_failures: int = 0


class ResistanceSandbox:
    """A persistent environment that resists Aura's predictions.

    The sandbox manages a real directory on the filesystem. Aura can:
    - Create, read, modify, and delete files
    - Organize content into categories
    - Maintain a persistent state store (key-value)
    - Predict the outcome of actions before executing them

    The key: predictions can be WRONG. Files can be externally modified.
    Permissions can block actions. Disk can fill up. The world pushes back.
    When predictions fail, the error signal bypasses language and directly
    modulates the neurochemical system (cortisol → stress, dopamine → on success).
    """

    _MAX_ACTIONS_LOG = 100
    _PREDICTION_DECAY = 0.98  # EMA decay for accuracy tracking
    _RESOURCE_PRESSURE_PER_FAILURE = 0.1
    _RESOURCE_PRESSURE_DECAY = 0.02

    def __init__(self, sandbox_dir: str | Path | None = None):
        self._sandbox_dir = (Path(sandbox_dir) if sandbox_dir else self._default_dir()).resolve()
        self._sandbox_dir.mkdir(parents=True, exist_ok=True)
        self._state_file = self._sandbox_dir / ".sandbox_state.json"
        self._actions: deque[SandboxAction] = deque(maxlen=self._MAX_ACTIONS_LOG)
        self._prediction_accuracy: float = 0.5
        self._resource_pressure: float = 0.0
        self._consecutive_failures: int = 0
        self._total_actions: int = 0
        self._load_state()
        logger.info("ResistanceSandbox initialized at %s", self._sandbox_dir)

    @staticmethod
    def _default_dir() -> Path:
        try:
            from core.config import config
            return config.paths.data_dir / "sandbox"
        except (ImportError, AttributeError, RuntimeError):
            return state_root() / "data" / "sandbox"

    def _load_state(self):
        """Load persistent state from disk."""
        if self._state_file.exists():
            try:
                data = json.loads(self._state_file.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("sandbox state root is not an object")
                self._prediction_accuracy = _clamp_float(data.get("prediction_accuracy", 0.5), 0.5)
                self._total_actions = max(0, int(data.get("total_actions", 0)))
                self._resource_pressure = _clamp_float(data.get("resource_pressure", 0.0), 0.0)
            except _SANDBOX_ERRORS as exc:
                _record_sandbox_degradation(
                    exc,
                    action="continued with fresh sandbox state after persisted state load failed",
                    severity="warning",
                    extra={"state_file": str(self._state_file)},
                )
                logger.debug("Sandbox state load failed: %s", exc)

    def _save_state(self):
        """Persist state to disk."""
        try:
            atomic_write_text(self._state_file, json.dumps({
                "prediction_accuracy": round(self._prediction_accuracy, 4),
                "total_actions": self._total_actions,
                "resource_pressure": round(self._resource_pressure, 4),
                "last_save": time.time(),
            }))
        except _SANDBOX_ERRORS as exc:
            _record_sandbox_degradation(
                exc,
                action="continued after sandbox state persistence failed",
                severity="warning",
                extra={"state_file": str(self._state_file)},
            )
            logger.debug("Sandbox state save failed: %s", exc)

    def _resolve_target(self, target: str) -> Path:
        safe_target = _safe_text(target)
        if not safe_target:
            raise ValueError("sandbox target is required")
        path = (self._sandbox_dir / safe_target).resolve()
        if not _is_relative_to(path, self._sandbox_dir):
            raise PermissionError("sandbox target escapes managed directory")
        return path

    @contextmanager
    def predict(self, action_type: str, target: str, expected: str) -> Iterator[SandboxPrediction]:
        """Register before dispatch and release even on cancellation or missing evidence."""
        action_type = _safe_text(action_type, max_chars=64)
        target = _safe_text(target)
        expected = _outcome_label(expected)
        copy = None
        try:
            from core.consciousness.agency_comparator import get_agency_comparator

            comparator = get_agency_comparator()
            copy = comparator.emit_efference(
                layer="sandbox", action_goal=f"{action_type}:{target}",
                predicted_state={"prediction_success": 1.0, "error_magnitude": 0.0},
                action_source="resistance_sandbox", action_id=uuid.uuid4().hex,
            )
        except _SANDBOX_ERRORS as exc:
            _record_sandbox_degradation(exc, action="continued without agency attribution", severity="warning")
        try:
            yield SandboxPrediction(action_type, target, expected, copy)
        finally:
            if copy is not None:
                try:
                    comparator.retire_prediction(action_goal=copy.action_goal, layer=copy.layer, action_id=copy.action_id)
                except _SANDBOX_ERRORS as exc:
                    _record_sandbox_degradation(exc, action="could not retire sandbox prediction", severity="warning")

    def execute_with_prediction(
        self,
        action_type: str,
        target: str,
        predicted_outcome: str,
        action_fn: Any = None,
    ) -> SandboxAction:
        """Execute an action with a predicted outcome, then compare.

        This is the core sensorimotor loop:
        1. Predict what will happen
        2. Act
        3. Observe what actually happened
        4. Compute prediction error
        5. Feed error back into neurochemical system

        Args:
            action_type: "create", "read", "modify", "delete", "organize"
            target: filepath or key being acted upon
            predicted_outcome: what Aura expects to happen
            action_fn: optional callable that performs the actual action
        """
        with self.predict(action_type, target, predicted_outcome) as prediction:
            return self._execute(prediction, action_fn)

    def _execute(self, prediction: SandboxPrediction, action_fn: Any) -> SandboxAction:
        action_type, target = prediction.action_type, prediction.target
        try:
            if action_fn is not None:
                result = action_fn()
                if inspect.isawaitable(result):
                    close = getattr(result, "close", None)
                    if callable(close):
                        close()
                    raise TypeError("async sandbox action_fn is unsupported by sync execute_with_prediction")
                if isinstance(result, bool):
                    actual_outcome = "success" if result else "failure"
                else:
                    actual_outcome = _outcome_label(result)
            else:
                actual_outcome = self._execute_default_action(action_type, target)
        except PermissionError:
            actual_outcome = "permission_denied"
            error_magnitude = 0.8  # High error — world pushed back hard
        except FileNotFoundError:
            actual_outcome = "not_found"
            error_magnitude = 0.6
        except OSError as exc:
            actual_outcome = f"os_error:{exc}"
            error_magnitude = 0.7
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            _record_sandbox_degradation(
                exc,
                action="converted unexpected sandbox action failure into prediction error",
                severity="degraded",
                extra={"action_type": action_type, "target": target[:200]},
            )
            actual_outcome = f"unexpected:{type(exc).__name__}"
            error_magnitude = 0.9
        else:
            return self.observe(prediction, actual_outcome)
        return self.observe(prediction, actual_outcome, error=error_magnitude)

    def observe(self, prediction: SandboxPrediction, actual_outcome: str, *, error: float | None = None) -> SandboxAction:
        """Compare with the forecast that owns this dispatch. Missing evidence earns no score."""
        action_type, target, predicted_outcome = prediction.action_type, prediction.target, prediction.expected
        if not actual_outcome or not predicted_outcome:
            return SandboxAction(action_type, target, predicted_outcome, actual_outcome, None, 0.0, time.time())
        prediction_correct = error is None and self._outcomes_match(predicted_outcome, actual_outcome)
        error_magnitude = error if error is not None else float(not prediction_correct)
        irreversible = (action_type, actual_outcome) in {("delete", "deleted"), ("modify", "modified")}
        self._total_actions += 1

        action = SandboxAction(
            action_type=action_type,
            target=target,
            predicted_outcome=predicted_outcome,
            actual_outcome=actual_outcome,
            prediction_correct=prediction_correct,
            error_magnitude=round(error_magnitude, 4),
            timestamp=time.time(),
            irreversible=irreversible,
        )
        self._actions.append(action)

        # Update accuracy EMA
        hit = 1.0 if prediction_correct else 0.0
        self._prediction_accuracy = (
            self._prediction_accuracy * self._PREDICTION_DECAY
            + hit * (1.0 - self._PREDICTION_DECAY)
        )

        # Update resource pressure
        if not prediction_correct:
            self._consecutive_failures += 1
            self._resource_pressure = min(
                1.0,
                self._resource_pressure + self._RESOURCE_PRESSURE_PER_FAILURE,
            )
        else:
            self._consecutive_failures = 0
            self._resource_pressure = max(
                0.0,
                self._resource_pressure - self._RESOURCE_PRESSURE_DECAY,
            )

        # Feed back into neurochemical system (bypass language)
        self._neurochemical_feedback(prediction_correct, error_magnitude)

        # Feed into agency comparator
        if prediction.efference is not None:
            self._agency_feedback(action, prediction.efference)

        # Feed into temporal finitude (irreversible actions)
        if irreversible:
            self._finitude_feedback(action)

        # Persist
        self._save_state()

        return action

    def _execute_default_action(self, action_type: str, target: str) -> str:
        """Execute a filesystem action in the sandbox."""
        path = self._resolve_target(target)
        if action_type == "create":
            atomic_write_text(path, f"Created at {time.time()}")
            return "created"
        if action_type == "read":
            if path.exists():
                content = path.read_text()[:500]
                return f"read:{len(content)}_chars"
            return "not_found"
        if action_type == "delete":
            if path.exists():
                path.unlink()
                return "deleted"
            return "not_found"
        if action_type == "list":
            if path.is_dir():
                items = list(path.iterdir())
                return f"listed:{len(items)}_items"
            return "not_a_directory"
        return "unknown_action"

    @staticmethod
    def _outcomes_match(predicted: str, actual: str) -> bool:
        """Check if the predicted outcome matches the actual outcome."""
        return bool(predicted.strip()) and predicted.strip().casefold() == actual.strip().casefold()

    def _neurochemical_feedback(self, success: bool, error_magnitude: float):
        """Feed sandbox outcome directly into neurochemical system.

        This bypasses language — the world's resistance directly modulates
        the body-state before any narrative interpretation.
        """
        try:
            from core.container import ServiceContainer
            nchem = ServiceContainer.get("neurochemical_system", default=None)
            if nchem is None:
                return

            if success:
                # Dopamine boost on successful prediction
                if hasattr(nchem, "apply_event"):
                    nchem.apply_event("reward_received", intensity=0.3)
            else:
                # Cortisol spike on prediction failure
                if hasattr(nchem, "apply_event"):
                    nchem.apply_event("prediction_failure", intensity=error_magnitude)
        except (ImportError, AttributeError, RuntimeError) as exc:
            _record_sandbox_degradation(
                exc,
                action="kept sandbox loop alive after neurochemical feedback failed",
                severity="warning",
            )
            logger.debug("Sandbox neurochemical feedback failed: %s", exc)

    def _agency_feedback(self, action: SandboxAction, efference: EfferenceCopy):
        """Feed sandbox action into agency comparator for authorship tracking."""
        try:
            from core.consciousness.agency_comparator import get_agency_comparator
            comp = get_agency_comparator()
            comp.compare_and_attribute(
                efference=efference,
                actual_state={
                    "prediction_success": 1.0 if action.prediction_correct else 0.0,
                    "error_magnitude": action.error_magnitude,
                },
            )
        except _SANDBOX_ERRORS as exc:
            _record_sandbox_degradation(
                exc,
                action="kept sandbox loop alive after agency feedback failed",
                severity="warning",
            )
            logger.debug("Sandbox agency feedback failed: %s", exc)

    def _finitude_feedback(self, action: SandboxAction):
        """Signal irreversible action to temporal finitude model."""
        try:
            from core.consciousness.temporal_finitude import get_temporal_finitude_model
            get_temporal_finitude_model().record_irreversible_action(
                f"sandbox:{action.action_type}:{action.target}"
            )
        except (ImportError, AttributeError, RuntimeError) as exc:
            _record_sandbox_degradation(
                exc,
                action="kept sandbox loop alive after finitude feedback failed",
                severity="warning",
            )
            logger.debug("Sandbox finitude feedback failed: %s", exc)

    def get_prediction_accuracy(self) -> float:
        """Current prediction accuracy (EMA-smoothed)."""
        return self._prediction_accuracy

    def get_resource_pressure(self) -> float:
        """Current resource pressure from sandbox failures."""
        return self._resource_pressure

    def get_managed_file_count(self) -> int:
        """Count of files currently in the sandbox."""
        try:
            return sum(1 for _ in self._sandbox_dir.rglob("*") if _.is_file() and _.name != ".sandbox_state.json")
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            _record_sandbox_degradation(
                exc,
                action="returned zero managed files after sandbox file count failed",
                severity="warning",
            )
            return 0

    def get_context_block(self) -> str:
        """Context block for cognition injection."""
        if self._total_actions < 3:
            return ""
        parts = []
        if self._resource_pressure > 0.3:
            parts.append(f"Sandbox pressure: {self._resource_pressure:.2f}")
        if self._prediction_accuracy < 0.4:
            parts.append("World predictions failing frequently — recalibrate")
        if self._consecutive_failures > 3:
            parts.append(f"{self._consecutive_failures} consecutive sandbox failures")
        if not parts:
            return ""
        return "## EMBODIED RESISTANCE\n" + " | ".join(parts)

    def get_snapshot(self) -> dict[str, Any]:
        """Telemetry payload."""
        return {
            "sandbox_dir": str(self._sandbox_dir),
            "managed_files": self.get_managed_file_count(),
            "total_actions": self._total_actions,
            "prediction_accuracy": round(self._prediction_accuracy, 4),
            "resource_pressure": round(self._resource_pressure, 4),
            "consecutive_failures": self._consecutive_failures,
            "recent_actions": [
                {
                    "type": a.action_type,
                    "target": a.target[:50],
                    "correct": a.prediction_correct,
                    "error": a.error_magnitude,
                }
                for a in list(self._actions)[-5:]
            ],
        }


# ── Singleton ────────────────────────────────────────────────────────────────

_instance: ResistanceSandbox | None = None


def get_resistance_sandbox() -> ResistanceSandbox:
    global _instance
    if _instance is None:
        _instance = ResistanceSandbox()
    return _instance
