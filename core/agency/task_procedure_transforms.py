"""Bring example acquisition and reuse into the governed task chain."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import asdict
from hashlib import sha256
from typing import Any, Literal, NewType

from pydantic import BaseModel, ConfigDict

from core.agency.task_result_bindings import (
    AttributedSourceText,
    ObservedFileText,
    ResultPort,
    ResultTransform,
)
from core.cognition.worked_apart import DeferredWork, worked_apart
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.skills.http_request import ObservedHttpText

CheckedProcedureArtifact = NewType("CheckedProcedureArtifact", dict[str, Any])
CheckedBooleanLawArtifact = NewType("CheckedBooleanLawArtifact", dict[str, Any])


class ObservedComparisonText(BaseModel):
    """Text for comparison with the identity of the source that supplied it."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    medium: Literal["file", "http"]
    source_sha256: str
    text: str


def procedure_input_digest(
    value: (
        ObservedFileText | ObservedHttpText | ObservedComparisonText
        | CheckedProcedureArtifact | CheckedBooleanLawArtifact
    ),
) -> str:
    if isinstance(value, ObservedHttpText):
        return canonical_request_hash(asdict(value))
    if isinstance(value, (ObservedFileText, ObservedComparisonText)):
        return canonical_request_hash(value.model_dump())
    return canonical_request_hash(value)


async def _work(
    source: ObservedFileText, *, apply: bool, artifact: CheckedProcedureArtifact | None = None,
) -> dict[str, Any]:
    from core.cognition.invoking_herself import Concern, publish_closed_invocation
    from core.learning.observed_procedure import verifies_observed_procedure_source

    observation = source.model_dump()
    arguments = {**observation, "apply": apply}
    if artifact is not None:
        arguments["retained_artifact"] = artifact
    outcome = await worked_apart("observed_procedure", arguments, within_s=12.0)
    if isinstance(outcome, DeferredWork):
        return {"ok": False, "status": "deferred", "reason": "Procedure computation is waiting for resources."}
    if outcome is None:
        return {"ok": False, "error": "Procedure computation ended without a checked result."}
    if not outcome.established:
        return {"ok": False, "error": outcome.how}
    input_digests = {"source": procedure_input_digest(source)}
    if not await asyncio.to_thread(
        verifies_observed_procedure_source, source.text, source.path, outcome.evidence,
        apply=apply, retained_artifact=artifact,
    ):
        return {"ok": False, "error": "The procedure receipt could not be matched to this observation."}
    if artifact is not None:
        if outcome.evidence.get("procedure_receipt_sha256") != artifact["receipt_sha256"]:
            return {"ok": False, "error": "The computation did not use the selected procedure."}
        input_digests["artifact"] = procedure_input_digest(artifact)
    way = apply_procedure.__name__ if apply else derive_procedure.__name__
    publish_closed_invocation(
        Concern("", "checked procedure computation", task="procedure", private=True),
        way, {"status": "checked", "receipt_sha256": outcome.evidence["receipt_sha256"]}, verified=True,
    )
    return {"ok": True, "verified": True, "summary": outcome.how, "procedure_evidence": outcome.evidence,
            "input_digests": input_digests}


async def derive_procedure(source: ObservedFileText) -> dict[str, Any]:
    """Induce a candidate using support examples and check it on distinct inputs."""
    return await _work(source, apply=False)


async def apply_procedure(source: ObservedFileText) -> dict[str, Any]:
    """Reverify an explicitly provided computation before executing fresh inputs."""
    return await _work(source, apply=True)


async def apply_retained_procedure(artifact: CheckedProcedureArtifact, source: ObservedFileText) -> dict[str, Any]:
    """Recheck the selected earlier procedure and evaluate independently observed inputs."""
    return await _work(source, apply=True, artifact=artifact)


def _comparison_summary(first_difference: int | None) -> str:
    if first_difference is None:
        return "The observed texts are identical."
    return f"The observed texts first differ at character {first_difference}."


def _compare_text(left: str, right: str, input_digests: dict[str, str]) -> dict[str, Any]:
    first_difference = None
    if left != right:
        first_difference = next(
            (index for index, (a, b) in enumerate(zip(left, right, strict=False), start=1) if a != b),
            min(len(left), len(right)) + 1,
        )
    return {
        "ok": True, "verified": True, "summary": _comparison_summary(first_difference),
        "input_digests": input_digests,
        "procedure_evidence": {
            "schema": "aura.observed_text_comparison.v1",
            "inputs": list(input_digests.values()),
            "first_difference": first_difference,
        },
    }


async def compare_observed_text(left: ObservedFileText, right: ObservedFileText) -> dict[str, Any]:
    """Compare two complete text observations without rereading their paths."""
    return _compare_text(left.text, right.text,
                         {"left": procedure_input_digest(left), "right": procedure_input_digest(right)})


def _text_projection_evidence(value: ObservedComparisonText) -> dict[str, str]:
    return {
        "schema": "aura.observed_comparison_text.v1",
        "source_sha256": value.source_sha256,
        "projection_sha256": procedure_input_digest(value),
    }


def _project_text(source: ObservedFileText | ObservedHttpText, *, medium: Literal["file", "http"]) -> dict[str, Any]:
    from core.learning.observed_procedure import MAX_SOURCE_BYTES

    source_digest = procedure_input_digest(source)
    projected = ObservedComparisonText(medium=medium, source_sha256=source_digest, text=source.text)
    serialized = json.dumps(projected.model_dump(mode="json"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(serialized) > MAX_SOURCE_BYTES:
        return {"ok": False, "error": "The observed text exceeds the comparison size limit."}
    return {
        "ok": True, "verified": True, "summary": "The complete text is available for comparison.",
        "input_digests": {"source": source_digest},
        "procedure_evidence": _text_projection_evidence(projected),
        "projection": projected,
    }


async def project_file_text(source: ObservedFileText) -> dict[str, Any]:
    return _project_text(source, medium="file")


async def project_http_text(source: ObservedHttpText) -> dict[str, Any]:
    if source.status != 200 or sha256(source.text.encode("utf-8")).hexdigest() != source.content_sha256:
        return {"ok": False, "error": "The HTTP body does not match its source observation."}
    return _project_text(source, medium="http")


async def compare_projected_text(left: ObservedComparisonText, right: ObservedComparisonText) -> dict[str, Any]:
    """Compare complete bodies while keeping the two sources distinct."""
    digests = {"left": procedure_input_digest(left), "right": procedure_input_digest(right)}
    return _compare_text(left.text, right.text, digests)


def checked_text_projection(result: Any) -> ObservedComparisonText:
    value = result.get("projection") if isinstance(result, Mapping) else None
    if (not isinstance(value, ObservedComparisonText)
            or result.get("ok") is not True or result.get("verified") is not True
            or result.get("input_digests") != {"source": value.source_sha256}
            or result.get("procedure_evidence") != _text_projection_evidence(value)):
        raise ValueError("The text projection could not be matched to its observation.")
    return value


def observed_text_result_matches(
    adapter: Any, inputs: Mapping[str, Any], result: Mapping[str, Any], input_digests: Mapping[str, str],
) -> bool:
    """Recheck the content of a text projection or the witness of its first difference."""
    if adapter in (project_file_text, project_http_text):
        source = inputs["source"]
        medium = "file" if adapter is project_file_text else "http"
        try:
            projection = checked_text_projection(result)
        except ValueError:
            return False
        return (projection.medium, projection.text, projection.source_sha256) == (
            medium, source.text, input_digests["source"],
        )
    if adapter not in (compare_observed_text, compare_projected_text):
        return True
    evidence = result["procedure_evidence"]
    if (evidence.keys() != {"schema", "inputs", "first_difference"}
            or evidence["schema"] != "aura.observed_text_comparison.v1"
            or evidence["inputs"] != [input_digests["left"], input_digests["right"]]):
        return False
    left, right = inputs["left"].text, inputs["right"].text
    first = evidence["first_difference"]
    if first is None:
        matches = left == right
    elif type(first) is int and 1 <= first <= min(len(left), len(right)) + 1:
        before = first - 1
        matches = left[:before] == right[:before] and left[before:first] != right[before:first]
    else:
        return False
    return matches and result.get("summary") == _comparison_summary(first)


def checked_file_text_comparison(inputs: Mapping[str, Any], result: Any) -> bool:
    """Verify a task comparison using its retained file observations."""
    if (not isinstance(result, Mapping)
            or result.keys() != {"ok", "verified", "summary", "input_digests", "procedure_evidence"}
            or result["ok"] is not True or result["verified"] is not True
            or not isinstance(result["procedure_evidence"], dict)
            or not all(isinstance(inputs.get(side), ObservedFileText) for side in ("left", "right"))):
        return False
    digests = {side: procedure_input_digest(inputs[side]) for side in ("left", "right")}
    return result["input_digests"] == digests and observed_text_result_matches(compare_observed_text, inputs, result, digests)


async def compare_retained_procedures(left: CheckedProcedureArtifact, right: CheckedProcedureArtifact) -> dict[str, Any]:
    """Compare two separately derived, replayable procedures."""
    from core.learning.observed_procedure import PROCEDURE_COMPARISON_SCHEMA

    input_digests = {"left": procedure_input_digest(left), "right": procedure_input_digest(right)}
    result = await worked_apart("observed procedure comparison", {"left": left, "right": right}, within_s=12.0)
    if isinstance(result, DeferredWork):
        return {"ok": False, "status": "deferred", "reason": "Procedure comparison is waiting for resources."}
    if result is None or not result.established:
        return {"ok": False, "error": result.how if result is not None else "Procedure comparison produced no checked result."}
    evidence = result.evidence
    if (not isinstance(evidence, dict) or evidence.get("schema") != PROCEDURE_COMPARISON_SCHEMA
            or evidence.get("inputs") != list(input_digests.values())
            or evidence.get("receipt_sha256") != canonical_request_hash(
                {key: value for key, value in evidence.items() if key != "receipt_sha256"}
            )):
        return {"ok": False, "error": "The comparison receipt did not match the selected procedures."}
    return {"ok": True, "verified": True, "summary": result.how, "input_digests": input_digests,
            "procedure_evidence": evidence}


def _read_boolean_law_source(text: str) -> str:
    from core.cognition.boolean_law import BooleanLaw
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, read_native_problem
    from core.learning.prose_observations import read_observations

    if len(text) > OBSERVED_PROBLEM_CHARS:
        raise ValueError("The source exceeds the Boolean observation budget.")
    if text.lstrip().startswith(("{", "[")):
        observed = read_native_problem(text, max_chars=OBSERVED_PROBLEM_CHARS)
        if observed is None or observed[0] != "boolean law":
            raise ValueError("The source does not contain Boolean-law observations.")
        return text
    fields, _, rows = read_observations(text, max_inputs=12, max_rows=64)
    law = BooleanLaw.from_observed_rows(fields, rows)
    return json.dumps({"schema": "aura.native_problem.v1", "backend": "boolean law",
                       "inputs": law.model_dump(mode="json")})


async def infer_boolean_law(source: ObservedFileText) -> dict[str, Any]:
    """Fit a law from the observations in a governed file read."""
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, work_out_native_problem

    try:
        notation = await asyncio.to_thread(_read_boolean_law_source, source.text)
    except (TypeError, ValueError, RecursionError) as exc:
        return {"ok": False, "error": str(exc)[:240]}
    digest = procedure_input_digest(source)
    result = await work_out_native_problem(notation, within_s=12.0, max_chars=OBSERVED_PROBLEM_CHARS,
                                           source_roots=("file-reading:" + digest,))
    if result is not None and result.receipt["status"] == "deferred":
        return {"ok": False, "status": "deferred", "reason": result.text}
    if result is None or not result.complete or (result.receipt.get("worker_evidence") or {}).get("status") != "proved":
        return {"ok": False, "error": result.text if result is not None else "No law was established."}
    return {"ok": True, "verified": True, "summary": result.text, "procedure_evidence": result.receipt,
            "input_digests": {"source": digest}}


def _read_boolean_assignments(text: str, artifact: CheckedBooleanLawArtifact) -> Any:
    from core.cognition.boolean_law import BooleanLaw
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS
    from core.cognition.structured_operation_arguments import read_json_literal
    from core.learning.prose_observations import read_named_values

    if len(text) > OBSERVED_PROBLEM_CHARS:
        raise ValueError("The source exceeds the Boolean assignment budget.")
    if text.lstrip().startswith(("{", "[")):
        document = read_json_literal(text)
        if (not isinstance(document, dict) or document.keys() != {"schema", "inputs"}
                or document["schema"] != "aura.boolean_law_inputs.v1"):
            raise ValueError("The input file does not declare Boolean assignments.")
        return document["inputs"]
    names = BooleanLaw.model_validate(artifact.get("inputs")).variables
    assignments = text.strip().removesuffix(".").split(".")
    if not 1 <= len(assignments) <= 128:
        raise ValueError("The source must supply at most 128 named Boolean assignments.")
    values = [read_named_values(assignment) for assignment in assignments]
    if any(row.keys() != set(names) or any(type(value) is not bool for value in row.values()) for row in values):
        raise ValueError("Each assignment must state one Boolean value for each retained input name.")
    return [[row[name] for name in names] for row in values]


async def apply_retained_boolean_law(artifact: CheckedBooleanLawArtifact, source: ObservedFileText) -> dict[str, Any]:
    """Apply the selected law to a separately observed input document."""
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, work_out_native_problem
    try:
        queries = await asyncio.to_thread(_read_boolean_assignments, source.text, artifact)
        notation = json.dumps({"schema": "aura.native_problem.v1", "backend": "boolean law application",
                               "inputs": {"law_receipt": artifact, "queries": queries}})
    except (TypeError, ValueError, RecursionError) as exc:
        return {"ok": False, "error": str(exc)}
    digests = {"artifact": procedure_input_digest(artifact), "source": procedure_input_digest(source)}
    result = await work_out_native_problem(notation, within_s=12.0, max_chars=OBSERVED_PROBLEM_CHARS,
                                           source_roots=tuple(digests.values()))
    if result is not None and result.receipt["status"] == "deferred":
        return {"ok": False, "status": "deferred", "reason": result.text}
    if (result is None or not result.complete
            or (result.receipt.get("worker_evidence") or {}).get("law_receipt_sha256") != artifact.get("receipt_sha256")):
        return {"ok": False, "error": result.text if result is not None else "No application was established."}
    return {"ok": True, "verified": True, "summary": result.text, "procedure_evidence": result.receipt,
            "input_digests": digests}


def checked_boolean_law_artifact(result: Any) -> CheckedBooleanLawArtifact:
    """Only a rechecked acquired law can fill an application operand."""
    from core.cognition.boolean_law import verified_boolean_law

    if not isinstance(result, Mapping) or result.get("ok") is not True or result.get("verified") is not True:
        raise ValueError("The learning operation was not verified.")
    artifact = result.get("procedure_evidence")
    verified_boolean_law(artifact)
    return CheckedBooleanLawArtifact(artifact)


OBSERVED_PROCEDURE_TRANSFORMS = (
    (ResultTransform("derive", "source", "Derive and check an exact procedure from the observed examples.", derived_output="procedure"),
     derive_procedure, {"source": ObservedFileText}),
    (ResultTransform("apply", "source", "Reverify and run the supplied procedure on the observed inputs."),
     apply_procedure, {"source": ObservedFileText}),
    (ResultTransform("apply", "artifact", "Reverify the selected procedure and run it on the new inputs.",
                     peer_field="source"),
     apply_retained_procedure, {"artifact": CheckedProcedureArtifact, "source": ObservedFileText}),
    (ResultTransform("compare", "left", "Compare two complete observations of text.", peer_field="right"),
     compare_observed_text, {"left": ObservedFileText, "right": ObservedFileText}),
    (ResultTransform("compare", "left", "Compare two independently derived procedures.", peer_field="right"),
     compare_retained_procedures, {"left": CheckedProcedureArtifact, "right": CheckedProcedureArtifact}),
    (ResultTransform("infer", "source", "Infer a checked law from the observed Boolean assignments.", derived_output="law"),
     infer_boolean_law, {"source": ObservedFileText}),
    (ResultTransform("apply", "artifact", "Recheck the selected law and evaluate new Boolean assignments.", peer_field="source"),
     apply_retained_boolean_law, {"artifact": CheckedBooleanLawArtifact, "source": ObservedFileText}),
)

# These are enabled when a request names the text projection of each source.
OBSERVED_TEXT_TRANSFORMS = (
    (ResultTransform("project", "source", "Project text from the verified file reading.", derived_output="text"),
     project_file_text, {"source": ObservedFileText}),
    (ResultTransform("project", "source", "Project text from the verified HTTP body.", derived_output="text"),
     project_http_text, {"source": ObservedHttpText}),
    (ResultTransform("compare", "left", "Compare the two observed bodies.", peer_field="right"),
     compare_projected_text, {"left": ObservedComparisonText, "right": ObservedComparisonText}),
)


def checked_procedure_text(result: Any) -> AttributedSourceText:
    """Carry the complete checked JSON, including scope, into governed retention."""
    if (not isinstance(result, Mapping) or result.get("verified") is not True
            or result.get("ok") is not True or not isinstance(result.get("procedure_evidence"), dict)):
        raise ValueError("The procedure computation produced no checked record.")
    return AttributedSourceText(json.dumps(result["procedure_evidence"], sort_keys=True, ensure_ascii=False))


def checked_procedure_artifact(result: Any) -> CheckedProcedureArtifact:
    """Project a derivation receipt without turning a report into a procedure."""
    from core.learning.observed_procedure import observed_receipt_matches

    if not isinstance(result, Mapping) or result.get("ok") is not True or result.get("verified") is not True:
        raise ValueError("The derivation was not verified.")
    artifact = result.get("procedure_evidence")
    if not isinstance(artifact, dict) or not observed_receipt_matches(artifact, artifact.get("source_sha256"), apply=False):
        raise ValueError("The operation did not return a checked procedure artifact.")
    return CheckedProcedureArtifact(artifact)


def observed_procedure_result_ports(adapter: Any) -> dict[str, ResultPort]:
    """The registered outputs of a checked procedure operation."""
    ports = {"source_text": ResultPort(AttributedSourceText, checked_procedure_text)}
    if adapter is derive_procedure:
        ports["procedure"] = ResultPort(CheckedProcedureArtifact, checked_procedure_artifact)
    if adapter is infer_boolean_law:
        ports["law"] = ResultPort(CheckedBooleanLawArtifact, checked_boolean_law_artifact)
    if adapter in (project_file_text, project_http_text):
        ports["text"] = ResultPort(ObservedComparisonText, checked_text_projection)
    return ports
