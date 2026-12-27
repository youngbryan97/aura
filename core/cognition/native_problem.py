"""Run a registered pure specialist against a complete, attributable input."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from core.cognition.worked_apart import DeferredWork, Worked, worked_apart
from core.runtime.chat_delivery_journal import canonical_request_hash

INLINE_PROBLEM_CHARS = 4096
OBSERVED_PROBLEM_CHARS = 60_000


@dataclass(frozen=True, slots=True)
class NativeProblemAnswer:
    text: str
    backend: str
    complete: bool
    receipt: dict[str, Any]


def directed_equation_input(equation: tuple[str, str]) -> str:
    """Serialize a bound equation in the registered worker's input language."""
    expression, unknown = equation
    return json.dumps({"schema": "aura.native_problem.v1", "backend": "mathematics",
                       "inputs": {"do": "solve", "expression": expression, "unknown": unknown}})


def read_native_request(said: str, *, of_a_whole_field: bool = False) -> str | None:
    """Route a complete natural request to one checked pure specialist made for it, or to one that reads any question of a whole field."""
    from core.cognition.her_ways_of_thinking import native_surface_readings

    # A bit of ordinary punctuation or phrasing must never break a tie
    # between two distinct specialists by their registration order.
    candidates = native_surface_readings(said, of_a_whole_field=of_a_whole_field)
    if len(candidates) != 1:
        return None
    (backend, inputs), = candidates
    return json.dumps({"schema": "aura.native_problem.v1", "backend": backend, "inputs": inputs})


async def work_out_directed_equation(
    source: str, equation: tuple[str, str], *, within_s: float, activity_task: str = "",
    source_roots: tuple[str, ...] = (),
) -> NativeProblemAnswer | None:
    """Run a bound equation while retaining the exact directive as a proof root."""
    return await work_out_native_problem(
        directed_equation_input(equation), within_s=within_s,
        source_roots=(*source_roots, hashlib.sha256(source.encode()).hexdigest()),
        activity_task=activity_task,
    )


def read_native_problem(text: str, *, max_chars: int = INLINE_PROBLEM_CHARS) -> tuple[str, str, dict[str, Any]] | None:
    """Read the complete input of a registered pure specialist."""
    if len(text) > min(max_chars, OBSERVED_PROBLEM_CHARS) or not text.lstrip().startswith("{"):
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


def directive_notation_limit(source: str, notation: str) -> int:
    """A reader can expand short words into a longer problem. Replay gets the same bound as execution."""
    return INLINE_PROBLEM_CHARS if notation == source else OBSERVED_PROBLEM_CHARS


def native_directive_input(source: str) -> str | None:
    """Bind one complete owner's directive, including a registered natural surface."""
    if read_native_problem(source) is not None:
        return source
    notation = read_native_request(source)
    # Her own notation of what somebody wrote is longer than their words, and is bounded as an observed problem is.
    return notation if notation is not None and read_native_problem(notation, max_chars=OBSERVED_PROBLEM_CHARS) is not None else None


async def work_out_native_directive(
    source: str, *, within_s: float, activity_task: str = "",
) -> NativeProblemAnswer | None:
    """Execute an admitted directive and retain the original wording as a proof root."""
    import asyncio

    notation = await asyncio.to_thread(native_directive_input, source)
    if notation is None:
        return None
    roots = (hashlib.sha256(source.encode()).hexdigest(),) if notation != source else ()
    return await work_out_native_problem(
        notation, within_s=within_s, activity_task=activity_task, source_roots=roots,
        max_chars=directive_notation_limit(source, notation),
    )


async def work_out_native_problem(
    text: str, *, within_s: float, source_roots: tuple[str, ...] = (),
    max_chars: int = INLINE_PROBLEM_CHARS, activity_task: str = "",
) -> NativeProblemAnswer | None:
    """Bind the worker's result to the complete input it revalidated."""
    started = time.monotonic()
    if len(text) > INLINE_PROBLEM_CHARS and max_chars > INLINE_PROBLEM_CHARS:
        from core.runtime.executors import run_interactive_cpu

        admitted = await run_interactive_cpu(read_native_problem, text, max_chars=max_chars, timeout_s=within_s)
    else:
        admitted = read_native_problem(text, max_chars=max_chars)
    if admitted is None:
        return None
    backend, way, inputs = admitted
    result = await worked_apart(backend, inputs, within_s=within_s - (time.monotonic() - started))
    worked = isinstance(result, Worked) and result.engine == backend
    supported = False
    rejected_statistical_result = False
    if worked and backend == "stochastic choice acquisition":
        from core.cognition.stochastic_choice_acquisition import (
            StochasticChoiceWorld, describe_stochastic_comparison, recheck_stochastic_snapshot,
        )

        spec = StochasticChoiceWorld.model_validate(inputs)
        evidence = result.evidence or {}
        comparison = evidence.get("statistical_comparison")
        supported = evidence.get("status") == "supported" and recheck_stochastic_snapshot(spec, comparison)
        rejected_statistical_result = not supported and evidence.get("status") != "unresolved"
        if supported:
            result = Worked(backend, *describe_stochastic_comparison(spec, comparison), evidence)
    complete = worked and (supported if backend == "stochastic choice acquisition" else result.established)
    payload = {
        "schema": "aura.native_problem_result.v1", "backend": backend, "way": way, "complete": complete,
        "status": "supported" if supported else "checked" if complete else "unresolved",
        "source_sha256": hashlib.sha256(text.encode()).hexdigest(), "source_roots": source_roots,
        "inputs": inputs,
    }
    words = "The specialist did not return a checked result."
    if isinstance(result, DeferredWork):
        payload.update(status="deferred", resource_admission=result.admission)
        words = result.explanation
    elif rejected_statistical_result:
        words = "The statistical comparison failed replay. The choice remains unresolved."
    elif isinstance(result, Worked) and result.engine == backend:
        payload.update(asked=result.asked, answer=result.answer, method=result.how, worker_evidence=result.evidence)
        # A word may start a sentence with a capital. "f(7)" may not: F is another name.
        asked = result.asked[:1].upper() + result.asked[1:] if result.asked.partition(" ")[0].isalpha() else result.asked
        if (backend == "prediction from observations" and not complete
                and ((result.evidence or {}).get("proposed_observation") or (result.evidence or {}).get("proposed_layout"))):
            words = result.how
        elif backend == "finite predicate reading":
            words = f"**{result.answer}**. {result.how}" if complete else result.how
        elif backend in ("whole question reasoning", "mathematics in words"):
            end = "" if result.answer.endswith((".", "!", "?")) else "."
            words = f"{result.answer}{end} {result.how}"
        elif result.answer.endswith("."):
            # An answer that is a sentence says what it is the answer to.
            words = f"{result.answer} {result.how}"
        else:
            words = f"{asked} yielded {result.answer}. {result.how}"
    receipt = {**payload, "receipt_sha256": canonical_request_hash(payload)}
    if activity_task:
        from core.cognition.invoking_herself import (
            Concern,
            publish_closed_invocation,
            record_closed_invocation,
        )
        from core.runtime.errors import record_degradation

        concern = Concern(text, way, task=activity_task, private=True, has_s=within_s, no_more_than="pure_compute")
        try:
            if complete:
                await record_closed_invocation(concern, way, receipt, time.monotonic() - started, verified=True)
            else:
                publish_closed_invocation(concern, way, receipt, verified=False)
        except (OSError, RuntimeError, ValueError) as exc:
            record_degradation("native_problem.activity", exc, enforce_failure_policy=False,
                               action="kept the specialist result after its activity record failed")
    return NativeProblemAnswer(words, backend, complete, receipt)
