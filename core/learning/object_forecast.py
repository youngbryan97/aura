"""Use checked observations about named objects to answer an ordinary question."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from core.learning.labelled_sequences import read_object_lists
from core.learning.measurement_revision import read_input_revision
from core.learning.observed_procedure import (
    matches_application_inputs,
    read_application_inputs,
    read_procedure_examples,
    verifies_observed_procedure_source,
    work_observed_procedure,
)
from core.learning.prose_observations import named_question, observation_periods, sequence_speech
from core.runtime.chat_delivery_journal import canonical_request_hash


@dataclass(frozen=True, slots=True)
class ObjectForecast:
    observations: str
    condition: str
    target: str
    examples: dict[str, Any]


_REPLACEMENT = re.compile(r"(?:what if(?: we had)?|same (?:with|except(?: for)?))\s+(?P<condition>.+)", re.I)


def read_object_replacement(said: str) -> dict | None:
    """The new turn can replace named input values without supplying a rule."""
    if "[" not in said or len(said) > 4096:
        return None
    match = _REPLACEMENT.fullmatch(said.strip().removesuffix("?"))
    if match is None:
        return None
    try:
        return read_application_inputs(match["condition"])
    except ValueError:
        return None


def revise_object_forecast(before: ObjectForecast, said: str) -> str | None:
    source = before.observations.rstrip() + ". "
    if revised := read_object_replacement(said) or read_input_revision(said):
        inputs = read_application_inputs(before.condition)
        if not revised.keys() <= inputs.keys() or any(type(value) is not type(inputs[role])
                                                    for role, value in revised.items()):
            return None
        clauses = ", ".join(
            f"{role}={json.dumps(value, ensure_ascii=False)}" for role, value in {**inputs, **revised}.items()
        )
        combined = source + f"What would the {before.target} be if {clauses}?"
    else:
        combined = source + said.strip()
    if len(combined) > 4096:
        return None
    after = read_object_forecast(combined)
    return combined if after and after.examples == before.examples and after.target == before.target else None


def read_object_forecast(text: str) -> ObjectForecast | None:
    if "[" not in text or text.count("?") != 1 or not text.rstrip().endswith("?"):
        return None
    try:
        # Retain offsets while shielding names from the sentence grammar.
        speech = sequence_speech(text)
        mask = read_object_lists(
            speech.text if speech else text,
            lambda value: "[" + ("0".ljust(len(value)) if value.strip() else value) + "]",
        )
        boundaries = observation_periods(mask, allow_sequences=True)
        if not boundaries:
            return None
        point = boundaries[-1]
        observations = text[:point]
        examples, _ = read_procedure_examples(observations, allow_sequences=True)
        if "object_names" not in examples:
            return None
        condition, target = named_question(text[point + 1:], forecast=True)
        values = read_application_inputs(condition, examples=examples)
        if target != examples["outcome"] or not matches_application_inputs({"examples": examples}, values):
            return None
    except ValueError:
        return None
    return ObjectForecast(observations, condition, target, examples)


def forecast_from_objects(
    question: ObjectForecast, text: str,
) -> tuple[str, str, str, dict[str, Any]]:
    asked = f"the predicted {question.target}"
    source = canonical_request_hash({"statement": text})
    evidence: dict[str, Any] = {"source_sha256": source, "status": "unresolved"}
    training_path, query_path = "forecast source " + source, "forecast question " + source
    status, detail, rule = work_observed_procedure(question.observations, training_path, apply=False)
    if status != "checked":
        return asked, "an unresolved result", detail, evidence
    if not verifies_observed_procedure_source(question.observations, training_path, rule,
                                             apply=False, retained_artifact=None):
        return asked, "an unresolved result", "The observations did not reproduce the fitted rule.", evidence

    status, detail, receipt = work_observed_procedure(
        question.condition, query_path, apply=True, retained_artifact=rule,
    )
    if status != "checked":
        return asked, "an unresolved result", detail, evidence
    if not verifies_observed_procedure_source(question.condition, query_path, receipt,
                                             apply=True, retained_artifact=rule):
        return asked, "an unresolved result", "The proposed result did not reproduce on the stated inputs.", evidence

    result = receipt["result"]
    rendered = json.dumps(result, ensure_ascii=False)
    support, checks = len(rule["support_receipts"]), len(rule["check_receipts"])
    summary = (f"The rule was fitted to {support} observations and reproduced {checks} separate checks. "
               "The Floor checked the computation on these inputs.")
    if not receipt["input_previously_checked"]:
        summary += " This is a prediction for a case whose outcome was not supplied."
    return asked, rendered, summary, {
        **evidence, "status": "proved", "result": result,
        "rule_receipt": rule["receipt_sha256"], "forecast_receipt": receipt["receipt_sha256"],
        "observations": support + checks, "execution_sha256": receipt["execution_sha256"],
    }
