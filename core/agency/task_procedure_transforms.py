"""Bring example acquisition and reuse into the governed task chain."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, NewType

from core.agency.task_result_bindings import AttributedSourceText, ObservedFileText, ResultPort, ResultTransform
from core.cognition.worked_apart import DeferredWork, worked_apart
from core.runtime.chat_delivery_journal import canonical_request_hash

CheckedProcedureArtifact = NewType("CheckedProcedureArtifact", dict[str, Any])


def procedure_input_digest(value: ObservedFileText | CheckedProcedureArtifact) -> str:
    return canonical_request_hash(value.model_dump() if isinstance(value, ObservedFileText) else value)


async def _work(
    source: ObservedFileText, *, apply: bool, artifact: CheckedProcedureArtifact | None = None,
) -> dict[str, Any]:
    from core.cognition.invoking_herself import Concern, publish_closed_invocation
    from core.learning.observed_procedure import observed_receipt_matches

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
    if not observed_receipt_matches(outcome.evidence, input_digests["source"], apply=apply):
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


async def compare_observed_text(left: ObservedFileText, right: ObservedFileText) -> dict[str, Any]:
    """Compare two complete text observations without rereading their paths."""
    if left.text == right.text:
        first_difference = None
        summary = "The observed texts are identical."
    else:
        first_difference = next(
            (index for index, (a, b) in enumerate(zip(left.text, right.text), start=1) if a != b),
            min(len(left.text), len(right.text)) + 1,
        )
        summary = f"The observed texts first differ at character {first_difference}."
    input_digests = {"left": procedure_input_digest(left), "right": procedure_input_digest(right)}
    return {
        "ok": True, "verified": True, "summary": summary,
        "input_digests": input_digests,
        "procedure_evidence": {
            "schema": "aura.observed_text_comparison.v1",
            "inputs": list(input_digests.values()),
            "first_difference": first_difference,
        },
    }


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
    return ports
