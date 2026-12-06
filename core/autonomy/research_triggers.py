"""core/autonomy/research_triggers.py
─────────────────────────────────────
Lightweight queue for "things the system noticed it should research".

Producers (e.g. executive_core when deferring a contested belief-update):
   emit_research_trigger(topic=..., source_intent_id=..., ...)

Consumers (curiosity_scheduler):
   for trigger in drain_research_triggers(): ...

Persisted to disk so triggers survive restarts. Bounded ring (last N entries)
so a runaway producer can't blow up storage.

This module is intentionally tiny so the executive can import it without
pulling in the inference/memory stacks.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.governance_context import local_internal_governed_scope
from core.runtime.atomic_writer import interprocess_file_lock
from core.runtime.errors import record_degradation
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.state_ownership import assert_state_path_allowed, state_root

logger = logging.getLogger("research_triggers")

DEFAULT_TRIGGER_PATH = state_root() / "data" / "autonomy" / "research-triggers.jsonl"
RING_LIMIT = 500
_TRIGGER_PERSISTENCE_ERRORS = (OSError, TypeError, ValueError)
_BLOCKED_PAYLOAD_SURFACES = (
    "i lost the reply lane",
    "failed the reply-quality gate",
    "not starting a second foreground generation",
    "as an ai language model",
    "i don't have personal feelings",
    "i do not have personal feelings",
    "i don't have personal beliefs",
    "i do not have personal beliefs",
)


def _default_trigger_path() -> Path:
    override = os.environ.get("AURA_RESEARCH_TRIGGER_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_TRIGGER_PATH


def _resolve_trigger_path(path: Path | None) -> Path:
    return Path(path).expanduser() if path is not None else _default_trigger_path()


def _store(path: Path, lines: Iterable[str]) -> None:
    with local_internal_governed_scope(
        "research_triggers.store", domain="state_mutation",
        receipt_prefix="research-triggers",
        constraints={"artifact": "aura.research_triggers.v1", "operation": "replace"},
    ):
        get_file_write_gateway().write_text(path, "".join(lines), source="research_triggers.store")


def _locked_path(path: Path) -> Path:
    assert_state_path_allowed(path)
    return path.with_name(f"{path.name}.lock")


def _recent_lines(path: Path) -> deque[str]:
    with path.open(encoding="utf-8") as current:
        return deque((line.rstrip("\n") + "\n" for line in current), maxlen=RING_LIMIT)


@dataclass(frozen=True)
class ResearchTrigger:
    topic: str
    source_intent_id: str
    contested_count: int
    payload_hint: dict[str, Any]
    emitted_at: float
    consumed_at: float | None = None


def emit_research_trigger(
    topic: str,
    source_intent_id: str = "",
    contested_count: int = 0,
    payload_hint: dict[str, Any] | None = None,
    path: Path | None = None,
) -> None:
    """Append a trigger to the persistent queue.

    Persistence failures are recorded and returned because curiosity research is
    supportive, not critical-path. Programmer/invariant errors still surface.
    """
    resolved_path = _resolve_trigger_path(path)
    try:
        resolved_path = resolved_path.resolve()
        safe_payload = _json_safe_payload(payload_hint or {})
        if _contains_blocked_payload_surface(topic) or _contains_blocked_payload_surface(safe_payload):
            logger.warning(
                "Blocked contaminated research trigger from persistent queue (topic=%s, source_intent_id=%s).",
                topic,
                source_intent_id,
            )
            return
        record = {
            "topic": topic,
            "source_intent_id": source_intent_id,
            "contested_count": int(contested_count),
            "payload_hint": safe_payload,
            "emitted_at": time.time(),
            "consumed_at": None,
        }
        with interprocess_file_lock(_locked_path(resolved_path), private_parent=False):
            try:
                lines = _recent_lines(resolved_path)
            except FileNotFoundError:
                lines = deque(maxlen=RING_LIMIT)
            lines.append(json.dumps(record) + "\n")
            _store(resolved_path, lines)
    except _TRIGGER_PERSISTENCE_ERRORS as exc:
        record_degradation("research_triggers", exc)
        logger.warning("Failed to persist research trigger at %s: %s", resolved_path, exc)


def drain_pending_triggers(
    path: Path | None = None,
    max_age_seconds: float = 86400.0 * 7,
) -> list[ResearchTrigger]:
    """Return all unconsumed, non-expired triggers. Does not mark them
    consumed — caller calls ``mark_consumed`` once the trigger has actually
    been picked up by the curiosity scheduler.
    """
    resolved_path = _resolve_trigger_path(path)
    if not resolved_path.exists():
        return []
    out: list[ResearchTrigger] = []
    now = time.time()
    try:
        for line in resolved_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict) or rec.get("consumed_at") is not None:
                continue
            if _contains_blocked_payload_surface(rec.get("topic", "")) or _contains_blocked_payload_surface(
                rec.get("payload_hint", {})
            ):
                continue
            if (now - float(rec.get("emitted_at", 0.0))) > max_age_seconds:
                continue
            out.append(
                ResearchTrigger(
                    topic=str(rec.get("topic", "")),
                    source_intent_id=str(rec.get("source_intent_id", "")),
                    contested_count=int(rec.get("contested_count", 0)),
                    payload_hint=dict(rec.get("payload_hint", {})),
                    emitted_at=float(rec.get("emitted_at", 0.0)),
                    consumed_at=None,
                )
            )
    except _TRIGGER_PERSISTENCE_ERRORS as exc:
        record_degradation("research_triggers", exc)
        return []
    return out


def mark_consumed(
    source_intent_id: str,
    path: Path | None = None,
) -> None:
    """Acknowledge matching triggers in the same transaction as the read."""
    resolved_path = _resolve_trigger_path(path)
    try:
        resolved_path = resolved_path.resolve()
        if not resolved_path.exists():
            return
        with interprocess_file_lock(_locked_path(resolved_path), private_parent=False):
            lines = list(_recent_lines(resolved_path))
            now = time.time()
            changed = False
            for index, line in enumerate(lines):
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (isinstance(rec, dict) and rec.get("source_intent_id") == source_intent_id
                        and rec.get("consumed_at") is None):
                    rec["consumed_at"] = now
                    lines[index] = json.dumps(rec) + "\n"
                    changed = True
            if changed:
                _store(resolved_path, lines)
    except _TRIGGER_PERSISTENCE_ERRORS as exc:
        record_degradation("research_triggers", exc)
        logger.debug("Failed to mark research trigger consumed at %s: %s", resolved_path, exc)


def _json_safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe payload without leaking unserializable runtime objects."""
    safe: dict[str, Any] = {}
    for key, value in dict(payload).items():
        safe[str(key)] = _json_safe_value(value)
    return safe


def _contains_blocked_payload_surface(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        lowered = value.lower()
        return any(surface in lowered for surface in _BLOCKED_PAYLOAD_SURFACES)
    if isinstance(value, dict):
        return any(
            _contains_blocked_payload_surface(key) or _contains_blocked_payload_surface(item)
            for key, item in value.items()
        )
    if isinstance(value, list | tuple | set):
        return any(_contains_blocked_payload_surface(item) for item in value)
    return _contains_blocked_payload_surface(repr(value))


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list | tuple):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    return repr(value)
