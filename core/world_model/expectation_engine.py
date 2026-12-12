import ast
import logging
import re
from collections.abc import Mapping
from typing import Any

from core.runtime.executors import off_the_loop

logger = logging.getLogger("WorldModel.ExpectationEngine")

_FAILURE_OUTCOMES = frozenset(
    {
        "aborted",
        "blocked",
        "canceled",
        "cancelled",
        "deferred",
        "denied",
        "error",
        "failed",
        "failure",
        "in_progress",
        "not_executed",
        "pending",
        "queued",
        "refused",
        "rejected",
        "timed_out",
        "timeout",
        "unavailable",
    }
)
_PLAIN_FAILURE_PREFIX = re.compile(
    r"^(?:error|failed|failure|denied|blocked|refused|deferred|cancelled|"
    r"canceled|timeout|timed out|unavailable|will refused)\b",
    re.IGNORECASE,
)


def _coerce_result_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        return dict(result)
    if not isinstance(result, str):
        return {}
    try:
        parsed = ast.literal_eval(result)
    except (RuntimeError, SyntaxError, TypeError, ValueError):
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _coerce_boolean_flag(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1", "ok", "success", "succeeded"}:
            return True
        if normalized in {"false", "no", "0", "failed", "failure", "error"}:
            return False
    return None


def result_supports_learning(result: Any) -> bool:
    """Return whether a result represents an observed execution outcome.

    Deferrals, policy refusals, admission failures, and other non-executions are
    control-plane facts. Feeding them back through surprise/extraction turns a
    scheduler decision into a new cognitive objective and can recursively
    dispatch the same action.
    """

    payload = _coerce_result_payload(result)
    if payload:
        for key in ("ok", "success", "succeeded", "approved", "executed"):
            flag = _coerce_boolean_flag(payload.get(key))
            if flag is False:
                return False

        for key in ("status", "outcome", "state"):
            value = str(payload.get(key) or "").strip().lower()
            normalized = re.sub(r"[\s-]+", "_", value)
            if normalized in _FAILURE_OUTCOMES or any(
                normalized.startswith(f"{marker}_")
                or normalized.endswith(f"_{marker}")
                for marker in _FAILURE_OUTCOMES
            ):
                return False

        error = str(payload.get("error") or "").strip()
        if error:
            return False

        reason = str(payload.get("reason") or "").strip().lower()
        if any(
            marker in reason
            for marker in (
                "admission_denied",
                "background_deferred",
                "orchestrator_busy",
                "standing_authority_lease_missing",
                "temporal_obligation_active",
            )
        ):
            return False
        return True

    text = str(result or "").strip()
    return bool(text) and _PLAIN_FAILURE_PREFIX.match(text) is None

class ExpectationEngine:
    """What an executed tool's result says of the world, kept as beliefs in her belief graph.

    Only what a result states in a form read exactly is kept: whether a path is there, and its kind. Until 7 December
    2026 her model was asked here to write "Entity | Relation | Target" lines out of any other result, and each was kept
    as a belief at confidence 0.8; to predict what an action would bring; and to rate from 0 to 1 how far a result was
    from that prediction. Nothing called the last two any more. What any other result says of the world is not kept as a
    belief: nothing of hers reads it yet. That is the gap left open where her model's lines were.
    """

    @staticmethod
    def _coerce_result_payload(result: Any) -> dict[str, Any]:
        return _coerce_result_payload(result)

    @staticmethod
    def result_supports_learning(result: Any) -> bool:
        return result_supports_learning(result)

    @classmethod
    def _extract_deterministic_beliefs(cls, action: str, result: Any) -> list[tuple[str, str, str]]:
        payload = cls._coerce_result_payload(result)
        beliefs: list[tuple[str, str, str]] = []
        path = str(payload.get("path") or "").strip()
        error = str(payload.get("error") or "").strip().lower()

        if path:
            exists_flag = payload.get("exists")
            state = str(payload.get("state") or "").strip().lower()
            kind = str(payload.get("kind") or "").strip().lower()

            if isinstance(exists_flag, bool):
                beliefs.append((path, "exists", "true" if exists_flag else "false"))
                beliefs.append((path, "state", "present" if exists_flag else "missing"))
                if exists_flag and kind:
                    beliefs.append((path, "type", kind))
                return beliefs

            if state in {"present", "missing"}:
                beliefs.append((path, "state", state))
                beliefs.append((path, "exists", "true" if state == "present" else "false"))
                if state == "present" and kind:
                    beliefs.append((path, "type", kind))
                return beliefs

            if "not found" in error:
                beliefs.append((path, "exists", "false"))
                beliefs.append((path, "state", "missing"))
                return beliefs

        result_text = str(result)
        not_found_match = re.search(r"File not found:\s+([^\s].+)$", result_text, re.IGNORECASE)
        if not_found_match:
            missing_path = not_found_match.group(1).strip().strip("'\"")
            return [
                (missing_path, "exists", "false"),
                (missing_path, "state", "missing"),
            ]

        exists_match = re.search(
            r"([/~][^\s'\"]+)\s+(does not exist|exists)\b",
            result_text,
            re.IGNORECASE,
        )
        if exists_match:
            target_path = exists_match.group(1).strip()
            exists = exists_match.group(2).lower() == "exists"
            return [
                (target_path, "exists", "true" if exists else "false"),
                (target_path, "state", "present" if exists else "missing"),
            ]

        action_lower = str(action or "").lower()
        if "file" in action_lower and "not found" in result_text.lower():
            generic_path = re.search(r"(/[^\s'\"}]+)", result_text)
            if generic_path:
                target_path = generic_path.group(1).strip()
                return [
                    (target_path, "exists", "false"),
                    (target_path, "state", "missing"),
                ]

        return []
        
    async def update_beliefs_from_result(
        self,
        action: str,
        result: Any,
        confidence: float = 0.8,
    ) -> None:
        """Keep what a tool's result states in a form read exactly as beliefs in her belief graph."""
        await off_the_loop(self._observe_result, action, result, confidence)

    def _observe_result(self, action: str, result: Any, confidence: float) -> None:
        deterministic = self._extract_deterministic_beliefs(action, result)
        if not deterministic:
            logger.debug("What %s returned is in no form read exactly, so no belief is kept of it", action)
            return

        from .belief_graph import belief_graph

        for entity, relation, target in deterministic:
            contradiction = belief_graph.detect_contradiction(entity, relation, target)
            if contradiction:
                logger.warning(
                    "REALITY CONTRADICTION: %s -[%s]-> %s conflicts with %s",
                    entity,
                    relation,
                    target,
                    contradiction,
                )
            belief_graph.update_belief(entity, relation, target, confidence_score=confidence)
