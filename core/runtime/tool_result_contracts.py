from __future__ import annotations

import re
import sys
from collections.abc import Iterator, Mapping
from typing import Any


class ObservedToolResult[T](dict[str, Any]):
    """Tool fields with an observation owned by the producing instrument.

    The observation is deliberately outside the mapping that goes to JSON.
    Output text and caller-supplied fields cannot supply this evidence.
    """

    __slots__ = ("_observation",)

    def __init__(self, fields: Mapping[str, Any], observation: T) -> None:
        super().__init__(fields)
        self._observation = observation

    @property
    def observation(self) -> T:
        return self._observation

    def copy(self) -> ObservedToolResult[T]:
        return ObservedToolResult(self, self.observation)


def copy_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    """Keep in-process observation custody when normalizing public fields."""
    return result.copy() if isinstance(result, ObservedToolResult) else dict(result)


def literal_tool_output(text: str) -> str:
    """Show tool-supplied text literally, including its own code delimiters."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    delimiter = "`" * max(3, longest + 1)
    return f"{delimiter}text\n{text}\n{delimiter}"


def _result_layers(result: object) -> Iterator[Mapping[str, Any]]:
    visited: set[int] = set()
    while isinstance(result, Mapping) and id(result) not in visited:
        yield result
        visited.add(id(result))
        result = result.get("result")


CAPTURED_OUTPUT_FIELDS = ("stdout", "stderr")


def captured_output_channels(result: object) -> dict[str, str | None]:
    """Read complete process output, tracking unavailable values separately.

    Only structured fields in the producing return envelope count. Conflicting
    layers, truncation, and values beyond the custody budget remain unknown.
    """
    channels: dict[str, str | None] = {}
    for layer in _result_layers(result):
        for channel in CAPTURED_OUTPUT_FIELDS:
            if channel not in layer:
                continue
            output = layer[channel]
            captured = (output if isinstance(output, str) and len(output) <= 1500
                        and not layer.get(f"{channel}_truncated") else None)
            if channel in channels and channels[channel] != captured:
                channels[channel] = None
            else:
                channels[channel] = captured
    return channels


def tool_requires_reconciliation(result: object) -> bool:
    """Read the executor's explicit uncertainty about an already attempted effect."""
    return any(layer.get("manual_reconciliation_required") is True for layer in _result_layers(result))


def tool_receipt_is_unconfirmed(receipt: Mapping[str, Any]) -> bool:
    """Read uncertainty from either a raw effect receipt or its custody projection."""
    for layer in _result_layers(receipt):
        status = str(layer.get("verification") or "")
        if (layer.get("manual_reconciliation_required") is True
                or status in {"unconfirmed", "unknown"} or status.startswith("unknown:")):
            return True
    return False


def receipt_verifies_effect(receipt: Mapping[str, Any], *, adapter_output: bool = False) -> bool:
    """Check a verified step receipt or an adapter's explicit observation."""
    if receipt.get("ok") is not True or (adapter_output and receipt.get("effect_verified") is not True):
        return False
    if tool_receipt_is_unconfirmed(receipt):
        return False
    layer: Any = receipt
    seen: set[int] = set()
    while isinstance(layer, Mapping):
        if (id(layer) in seen or layer.get("ok") is False or layer.get("effect_verified") is False
                or layer.get("effect_observed") is False or layer.get("input_dispatched") is False
                or layer.get("simulated") is True
                or layer.get("dry_run") is True or layer.get("already_true_at_the_start")):
            return False
        seen.add(id(layer))
        layer = layer.get("result")
    return True


def observed_input_dispatch(result: object) -> bool | None:
    """Return the explicit dispatch observation when every layer agrees."""
    observations = {
        layer["input_dispatched"] for layer in _result_layers(result)
        if type(layer.get("input_dispatched")) is bool
    }
    return next(iter(observations)) if len(observations) == 1 else None


def tool_effect_can_be_retried(result: object) -> bool:
    """Require positive evidence that another dispatch is safe."""
    return (
        isinstance(result, Mapping)
        and result.get("effect_verified") is not True
        and not tool_requires_reconciliation(result)
        and (result.get("input_dispatched") is False or result.get("retry_safe") is True)
    )


def tool_result_for_expression(result: Any) -> Any:
    """Preserve the recorded transport outcome while exposing unresolved effect status."""
    if tool_requires_reconciliation(result):
        return {**result, "ok": False, "manual_reconciliation_required": True}
    if not isinstance(result, Mapping):
        return result
    if tool_receipt_is_unconfirmed(result):
        return {**result, "ok": False, "verification": "unconfirmed"}
    if result.get("ok") is True and tool_execution_outcome(result) != "ok":
        return {**result, "ok": False}
    return result


def tool_execution_outcome(raw_result: object) -> str:
    """Classify the execution envelope for scheduling and receipts."""
    from core.runtime.durable_workflow import WorkflowStatus
    from core.runtime.skill_contract import SkillExecutionResult, SkillStatus

    if isinstance(raw_result, SkillExecutionResult):
        raw_result = {"status": raw_result.status, "ok": raw_result.ok, "result": raw_result.output}
    if not isinstance(raw_result, Mapping):
        return "unknown"
    if tool_requires_reconciliation(raw_result):
        return "unknown:effect_requires_reconciliation"
    if tool_receipt_is_unconfirmed(raw_result):
        return "unknown:effect_unconfirmed"

    declared = raw_result.get("status")
    status = str(getattr(declared, "value", declared) or "").strip().casefold()
    ok = raw_result.get("ok")

    if status in {"denied", "refused", "blocked", "forbidden", "unauthorized", SkillStatus.BLOCKED_BY_POLICY}:
        return f"denied:{status}"
    if raw_result.get("deferred") is True or status in {
        "deferred", "deferred_by_executive", "timeout",
        WorkflowStatus.PENDING.value, WorkflowStatus.RUNNING.value, WorkflowStatus.PAUSED_FOR_APPROVAL.value,
        SkillStatus.NEEDS_HUMAN_APPROVAL, SkillStatus.SUCCESS_UNVERIFIED, SkillStatus.PARTIAL_SUCCESS,
    }:
        return f"unknown:{status or 'deferred'}"
    if ok is False or status in {"error", "failed", "failure", WorkflowStatus.CANCELED.value,
                                 SkillStatus.FAILED_RECOVERABLE, SkillStatus.FAILED_FATAL}:
        reason = str(raw_result.get("error", "") or status or "unspecified")
        return f"error:{reason[:80]}"
    if ok is True:
        return "ok"
    if "ok" not in raw_result and status in {WorkflowStatus.COMPLETED.value, SkillStatus.SUCCESS_VERIFIED}:
        return "ok"
    return "unknown"



def tool_route_execution_unknown() -> dict[str, Any]:
    """A tool-capable endpoint terminated without reporting where execution stopped."""
    return {
        "content": "",
        "turns": 0,
        "tool_calls": [],
        "error": "tool_route_execution_unknown",
        "manual_reconciliation_required": True,
        "retryable": False,
    }


def observed_adapter_return(result: object) -> bool | None:
    """Read an adapter's terminal response before the executor normalizes it."""
    from core.runtime.durable_workflow import WorkflowStatus
    from core.runtime.skill_contract import SkillExecutionResult, SkillStatus

    if isinstance(result, SkillExecutionResult):
        result = {"status": result.status, "ok": result.ok, "result": result.output}
    if not isinstance(result, Mapping) or result.get("deferred") is True:
        return None
    if tool_receipt_is_unconfirmed(result):
        return None

    declared = result.get("ok")
    if type(declared) is not bool:
        return None
    status = result.get("status")
    if status is None:
        return declared
    if status in (SkillStatus.SUCCESS_VERIFIED, WorkflowStatus.COMPLETED):
        return True if declared else None
    if status in (SkillStatus.FAILED_RECOVERABLE, SkillStatus.FAILED_FATAL, WorkflowStatus.FAILED):
        return False if not declared else None
    return None


def tool_result_is_deferred(result: object) -> bool:
    """Recognize admission deferrals without treating them as executions."""
    if isinstance(result, dict):
        status = str(result.get("status") or "").strip().lower()
        return (
            result.get("deferred") is True
            or status in {"deferred", "deferred_by_executive"}
            or any(
                str(result.get(key) or "").strip().lower().startswith("background_deferred:")
                for key in ("error", "reason")
            )
        )
    return "background_deferred:" in str(result or "").lower()


def undispatched_tool_deferral(result: object) -> bool:
    """Recognize admission evidence from the executor, never from output prose."""
    return (
        isinstance(result, Mapping)
        and result.get("input_dispatched") is False
        and result.get("effect_verified") is not True
        and result.get("ok") is not True
        and not tool_requires_reconciliation(result)
        and (result.get("deferred") is True or result.get("status") in ("deferred", "deferred_by_executive"))
    )


def admission_retry_delay(receipt: Mapping[str, object]) -> float:
    """Use a finite positive delay from an admission receipt, or no automatic retry."""
    offered = receipt.get("retry_after_s")
    if isinstance(offered, (int, float)) and not isinstance(offered, bool) and 0 < offered <= sys.float_info.max:
        return float(offered)
    return 0.0


def _truncate_text(value: Any, limit: int = 1200) -> str:
    text = " ".join(str(value or "").split()).strip()
    if not text:
        return ""
    if len(text) <= limit:
        return text
    head = text[:limit].rstrip()
    boundary = head.rfind(" ")
    if boundary > 0:
        head = head[:boundary].rstrip()
    return head + "…[result truncated]"


def _compact_string_list(values: Any, *, limit: int = 3, item_limit: int = 240) -> list[str]:
    compact: list[str] = []
    for item in list(values or [])[:limit]:
        text = _truncate_text(item, limit=item_limit)
        if text:
            compact.append(text)
    return compact


def _mark_tool_provenance(result: object) -> None:
    """Record that this turn ingested tool output.

    Contract-checking the SHAPE of a tool result says nothing about who wrote
    the text inside it: a search result, a fetched page summary, a file listing
    and a repository README all arrive here as validated dicts full of somebody
    else's prose. That is the whole of indirect prompt injection — the payload
    is well-formed and the content is an instruction.

    Never raises: this is a note about the turn, and failing to take the note
    must not fail the result. It is recorded instead, because a missing note
    means an action gate answers "trusted" for a turn that read a stranger's
    text.
    """
    try:
        from core.security.content_provenance import ProvenanceClass, record_ingest

        detail = ""
        if isinstance(result, dict):
            detail = str(result.get("source") or result.get("url") or "")[:120]
        record_ingest(ProvenanceClass.TOOL_OUTPUT, detail or "tool result")
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        from core.runtime.errors import record_degradation

        record_degradation(
            "tool_result_contracts",
            exc,
            severity="warning",
            action="tool output provenance not recorded; action gates will treat this turn as untainted",
            enforce_failure_policy=False,
        )


def compact_result_payload(result: object) -> dict[str, object]:
    """Normalize tool/task outputs into a compact, prompt-safe payload."""
    _mark_tool_provenance(result)
    result = tool_result_for_expression(result)
    if not isinstance(result, dict):
        text = _truncate_text(result)
        return {"result": text} if text else {}

    payload: dict[str, object] = {}
    for key in (
        "ok",
        "summary",
        "content",
        "result",
        "title",
        "source",
        "url",
        "message",
        "time",
        "readable",
        "error",
        "status",
        "deferred",
        "reason",
        "retryable",
        "retry_safe",
        "manual_reconciliation_required",
        "effect_verified",
        "retry_after_s",
        "task_id",
        "commitment_id",
        "objective",
        "requested_objective",
        "continued_from_task_id",
        "plan_id",
        "trace_id",
        "command",
        "phase",
        "active_step",
        "steps_completed",
        "steps_total",
        "duration_s",
        "verified",
        "verification",
        "verification_summary",
        "repair_count",
        "attempts",
        "succeeded",
        "return_code",
        "exit_code",
        "cwd",
        "stdout",
        "stderr",
        "action",
        "opened",
        "typed",
        "hotkey",
        "scrolled",
    ):
        value = result.get(key)
        if value in (None, ""):
            continue
        if isinstance(value, str):
            payload[key] = _truncate_text(value)
        else:
            payload[key] = value

    compact_files = _compact_string_list(result.get("files"), limit=5, item_limit=180)
    if compact_files:
        payload["files"] = compact_files

    compact_evidence = _compact_string_list(result.get("evidence"), limit=4, item_limit=260)
    if compact_evidence:
        payload["evidence"] = compact_evidence

    compact_results: list[dict[str, str]] = []
    for item in list(result.get("results") or [])[:3]:
        if not isinstance(item, dict):
            continue
        compact_item: dict[str, str] = {}
        for key in ("title", "snippet", "url"):
            value = item.get(key)
            if value in (None, ""):
                continue
            compact_item[key] = _truncate_text(value, limit=400)
        if compact_item:
            compact_results.append(compact_item)
    if compact_results:
        payload["results"] = compact_results

    if not payload:
        text = _truncate_text(result)
        if text:
            payload["result"] = text
    return payload
