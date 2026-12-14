"""Bring example acquisition and reuse into the governed task chain."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from core.agency.task_result_bindings import AttributedSourceText, ObservedFileText, ResultTransform
from core.cognition.worked_apart import DeferredWork, worked_apart


async def _work(source: ObservedFileText, *, apply: bool) -> dict[str, Any]:
    outcome = await worked_apart(
        "observed_procedure", {**source.model_dump(), "apply": apply}, within_s=12.0,
    )
    if isinstance(outcome, DeferredWork):
        return {"ok": False, "status": "deferred", "reason": "Procedure computation is waiting for resources."}
    if outcome is None:
        return {"ok": False, "error": "Procedure computation ended without a checked result."}
    if not outcome.established:
        return {"ok": False, "error": outcome.how}
    return {"ok": True, "verified": True, "summary": outcome.how, "procedure_evidence": outcome.evidence}


async def derive_procedure(source: ObservedFileText) -> dict[str, Any]:
    """Induce a candidate using support examples and check it on distinct inputs."""
    return await _work(source, apply=False)


async def apply_procedure(source: ObservedFileText) -> dict[str, Any]:
    """Reverify an explicitly provided computation before executing fresh inputs."""
    return await _work(source, apply=True)


OBSERVED_PROCEDURE_TRANSFORMS = (
    (ResultTransform("derive", "source", "Derive and check an exact procedure from the observed examples."),
     derive_procedure),
    (ResultTransform("apply", "source", "Reverify and run the supplied procedure on the observed inputs."),
     apply_procedure),
)


def checked_procedure_text(result: Any) -> AttributedSourceText:
    """Carry the complete checked JSON, including scope, into governed retention."""
    if (not isinstance(result, Mapping) or result.get("verified") is not True
            or result.get("ok") is not True or not isinstance(result.get("procedure_evidence"), dict)):
        raise ValueError("The procedure computation produced no checked record.")
    return AttributedSourceText(json.dumps(result["procedure_evidence"], sort_keys=True, ensure_ascii=False))
