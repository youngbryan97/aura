"""Run a registered pure specialist against a complete, attributable input."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from core.cognition.worked_apart import DeferredWork, Worked, worked_apart
from core.runtime.chat_delivery_journal import canonical_request_hash


@dataclass(frozen=True, slots=True)
class NativeProblemAnswer:
    text: str
    backend: str
    complete: bool
    receipt: dict[str, Any]


def read_native_problem(text: str) -> tuple[str, str, dict[str, Any]] | None:
    """Read the complete input of a registered pure specialist."""
    if len(text) > 4096 or not text.lstrip().startswith("{"):
        return None
    from core.cognition.her_ways_of_thinking import native_problem_form
    from core.cognition.structured_operation_arguments import read_json_literal

    try:
        payload = read_json_literal(text.strip())
        if (not isinstance(payload, dict) or set(payload) != {"schema", "backend", "inputs"}
                or payload["schema"] != "aura.native_problem.v1" or not isinstance(payload["backend"], str)):
            return None
        backend = payload["backend"]
        if (registered := native_problem_form(backend)) is None:
            return None
        way, form = registered
        inputs = form.model_validate(payload["inputs"]).model_dump(mode="json")
    except (ValueError, RecursionError):
        return None

    return backend, way, inputs


async def work_out_native_problem(
    text: str, *, within_s: float, source_roots: tuple[str, ...] = (),
) -> NativeProblemAnswer | None:
    """Bind the worker's result to the complete input it revalidated."""
    if (admitted := read_native_problem(text)) is None:
        return None
    backend, way, inputs = admitted
    result = await worked_apart(backend, inputs, within_s=within_s)
    complete = isinstance(result, Worked) and result.engine == backend and result.established
    payload = {
        "schema": "aura.native_problem_result.v1", "backend": backend, "way": way, "complete": complete,
        "status": "checked" if complete else "unresolved",
        "source_sha256": hashlib.sha256(text.encode()).hexdigest(), "source_roots": source_roots,
        "inputs": inputs,
    }
    words = "The specialist did not return a checked result."
    if isinstance(result, DeferredWork):
        payload.update(status="deferred", resource_admission=result.admission)
        words = "The specialist was deferred under the current resource budget."
    elif isinstance(result, Worked) and result.engine == backend:
        payload.update(asked=result.asked, answer=result.answer, method=result.how, worker_evidence=result.evidence)
        words = f"{result.asked[:1].upper()}{result.asked[1:]} yielded {result.answer}. {result.how}"
    return NativeProblemAnswer(words, backend, complete, {**payload, "receipt_sha256": canonical_request_hash(payload)})
