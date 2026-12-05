"""core/grounding/sensorimotor_loop.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Action → prediction → verification → surprise: real grounding over the
digital world she actually inhabits.

Symbolic reflexes execute an action and trust the return value. Grounded
action commits to an EXPECTED world-state first (an outcome-ledger
receipt), executes, then checks REALITY with its own senses (filesystem
stats, not the tool's claim) and resolves the receipt with what was
actually observed. The ledger computes prediction error and calibrates
expectations over time — surprise becomes a learning signal instead of
a silent discrepancy.

The sharpest edge is the claim/reality diff: a tool that REPORTS success
while the predicted world-state is absent is a confabulated action —
recorded as fault ACTION-CLAIM-MISMATCH, the exact failure class where
an agent believes its own unexecuted intentions.

Scope (honest): predicates cover filesystem effects first — the
archetypal verifiable action lane. The predicate registry is the
extension seam for scripting/GUI observation lanes.
"""
from __future__ import annotations

import hashlib
import logging
import os
import stat
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("Aura.Grounding.Sensorimotor")

# Predicate: () -> (verified: bool | None, detail: str). Built before execution,
# closed over expected world-state, checked against reality AFTER.
Predicate = Callable[[], tuple[bool | None, str]]


def _file_predicate(params: dict[str, Any]) -> Predicate | None:
    action = str(params.get("action") or params.get("operation") or "").lower()
    path = str(params.get("path") or params.get("full_path") or "").strip()
    if not os.path.isabs(path):
        return None
    expanded = path

    if action == "write":
        content = params.get("content", "")
        if not isinstance(content, str):
            return None
        encoded = content.encode("utf-8")
        expected_size = len(encoded)
        expected_digest = hashlib.sha256(encoded).digest()

        def _written() -> tuple[bool | None, str]:
            try:
                descriptor = os.open(expanded, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                return False, "predicted file absent"
            with os.fdopen(descriptor, "rb") as target:
                observed = os.fstat(target.fileno())
                if not stat.S_ISREG(observed.st_mode) or observed.st_size != expected_size:
                    return False, "observed file does not have the predicted type or length"
                digest = hashlib.sha256()
                remaining = expected_size
                while remaining:
                    chunk = target.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        return None, "the file changed while observed"
                    remaining -= len(chunk)
                    digest.update(chunk)
                current = os.lstat(expanded)
                if (observed.st_dev, observed.st_ino, observed.st_ctime_ns, observed.st_mtime_ns) != (
                        current.st_dev, current.st_ino, current.st_ctime_ns, current.st_mtime_ns):
                    return None, "the file changed while observed"
                equal = digest.digest() == expected_digest
            return equal, "verified exact file payload" if equal else "observed file has a different payload"

        return _written

    if action in {"mkdir", "create_folder", "make_directory"}:
        def _made() -> tuple[bool, str]:
            if os.path.isdir(expanded):
                return True, f"verified: directory {expanded} exists"
            return False, f"predicted directory absent: {expanded}"

        return _made

    if action in {"delete", "remove"}:
        def _gone() -> tuple[bool, str]:
            try:
                os.lstat(expanded)
            except FileNotFoundError:
                return True, "verified path absent"
            return False, "predicted deletion, but the path still exists"

        return _gone

    return None


_PREDICATE_BUILDERS: dict[str, Callable[[dict[str, Any]], Predicate | None]] = {
    "file_operation": _file_predicate,
}


def register_predicate_builder(
    tool_name: str, builder: Callable[[dict[str, Any]], Predicate | None],
) -> None:
    """Extension seam: new observation lanes plug in per tool."""
    _PREDICATE_BUILDERS[tool_name] = builder


def has_grounding(tool_name: str) -> bool:
    """Whether a tool declares an independent observation."""
    return tool_name in _PREDICATE_BUILDERS


def build_predicate(tool_name: str, params: Any) -> Predicate | None:
    builder = _PREDICATE_BUILDERS.get(str(tool_name or ""))
    if builder is None or not isinstance(params, dict):
        return None
    try:
        return builder(params)
    except (TypeError, ValueError, AttributeError) as exc:
        logger.debug("Predicate build failed for %s: %s", tool_name, exc)
        return None


def ground_result(
    tool_name: str,
    params: Any,
    result: Any,
    predicate: Predicate,
    receipt_id: str | None,
) -> None:
    """Verify reality against the pre-execution prediction; learn from it."""
    claimed_ok = isinstance(result, dict) and result.get("ok", result.get("success")) is True
    try:
        verified, detail = predicate()
    except (OSError, TypeError, ValueError) as exc:
        logger.info("Outcome of %s is unobserved (%s)", tool_name, type(exc).__name__)
        return
    if type(verified) is not bool:
        logger.info("Outcome of %s is unobserved", tool_name)
        return

    observed = 1.0 if verified else 0.0
    if receipt_id:
        try:
            from core.cognition.outcome_ledger import get_outcome_ledger

            get_outcome_ledger().resolve(receipt_id, observed, note=detail[:180])
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug("Outcome ledger resolve skipped: %s", exc)

    if claimed_ok and not verified:
        # The confabulated-action class: the tool said yes, the world says no.
        logger.warning(
            "ACTION-CLAIM-MISMATCH: %s claimed success but %s", tool_name, detail,
        )
        try:
            from core.resilience.fault_taxonomy import get_fault_registry

            get_fault_registry().record_fault(
                "ACTION-CLAIM-MISMATCH",
                subsystem=f"grounding.{tool_name}",
                details=detail[:200],
            )
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug("Fault registry unavailable for claim mismatch: %s", exc)
    elif verified:
        logger.debug("Grounded %s: %s", tool_name, detail)


def open_grounding(tool_name: str, params: Any) -> tuple[Predicate | None, str | None]:
    """Pre-execution half: build the predicate and commit the expectation."""
    predicate = build_predicate(tool_name, params)
    if predicate is None:
        return None, None
    receipt_id: str | None = None
    try:
        from core.cognition.outcome_ledger import get_outcome_ledger

        receipt_id = get_outcome_ledger().open(
            action=f"sensorimotor:{tool_name}:{str(params.get('action', ''))[:24]}",
            expected=1.0,  # The requested postcondition is true on success.
            category="sensorimotor",
            horizon_s=300.0,
            context={"tool": tool_name, "expectation": "postcondition"},
            collapse_window_s=0,
        )
    except (ImportError, AttributeError, RuntimeError) as exc:
        logger.debug("Outcome ledger open skipped: %s", exc)
    return predicate, receipt_id
