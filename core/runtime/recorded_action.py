"""Evidence shared by the intention loop and its read-only history.

A caller can close a turn after planning, admission or dispatch. Only a
terminal result can teach success. A dispatched attempt can still be part
of the history even when the objective failed.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from typing import Any

from core.runtime.tool_result_contracts import (
    observed_input_dispatch,
    tool_execution_outcome,
    tool_receipt_is_unconfirmed,
    tool_result_is_deferred,
)


@dataclass(frozen=True, slots=True)
class RecordedAction:
    attempted: bool
    succeeded: bool | None
    said: str = ""


def _envelope(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.lstrip().startswith("{"):
        return None
    # Some earlier rows kept the Python representation of the return.
    # A truncated or unreadable envelope cannot establish an outcome.
    if len(value) > 65536:
        return {}
    try:
        try:
            read = json.loads(value)
        except ValueError:
            read = ast.literal_eval(value.strip())
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return {}
    return read if isinstance(read, dict) else {}


def recorded_action(result: Any, success: object) -> RecordedAction:
    """Interpret a stored action, never words from the associated intention."""
    fields = _envelope(result)
    flag = success if isinstance(success, bool) else None
    if fields is None:
        return RecordedAction(flag is not None, flag)
    if not fields:
        return RecordedAction(False, None)
    dispatched = observed_input_dispatch(fields)
    if tool_receipt_is_unconfirmed(fields):
        return RecordedAction(dispatched is True, None)
    # A wrapped tool may have returned an admission inside an ok transport.
    layer = fields
    visited: set[int] = set()
    while isinstance(layer, dict):
        if id(layer) in visited:
            return RecordedAction(False, None)
        visited.add(id(layer))
        status = str(layer.get("status") or "").casefold().strip()
        if tool_result_is_deferred(layer) or status in {"planning_only", "queued", "scheduled"}:
            return RecordedAction(False, None)
        if "input_dispatched" in layer and dispatched is not True:
            return RecordedAction(False, False if flag is False else None)
        outcome = tool_execution_outcome(layer)
        if outcome.startswith(("unknown:", "denied:")) or layer.get("effect_verified") is False:
            return RecordedAction(dispatched is True, None)
        if outcome.startswith("error:"):
            return RecordedAction(dispatched is True, False, str(fields.get("said") or "") if dispatched else "")
        layer = layer.get("result")
    reported = tool_execution_outcome(fields) == "ok"
    if not reported and ("status" in fields or "ok" in fields):
        return RecordedAction(dispatched is True, None)
    return RecordedAction(dispatched is True or reported or flag is True, flag, str(fields.get("said") or ""))
