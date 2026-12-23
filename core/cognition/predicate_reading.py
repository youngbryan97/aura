"""Source-bound counting with explicit interpretation and counterexamples."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.language.measured_speech import measured_speech
from core.reasoning.finite_predicate_language import interpretations
from core.reasoning.predicate_equivalence import check_predicate_readings

ENGINE = "finite predicate reading"
_POINT = re.compile(r"(?P<action>include|count|keep|exclude|skip|omit|leave out)\s+([+-]?[0-9]{1,12})[.!]?", re.I)


class PredicateQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    text: str = Field(min_length=1, max_length=1024)
    clarification: str = Field(default="", max_length=80)


def read_predicate_question(said: str) -> dict[str, str] | None:
    try:
        return {"text": said} if interpretations(said) else None
    except ValueError:
        return None


def possible_clarification(said: str) -> bool:
    return len(said) <= 80 and bool(_POINT.fullmatch(said.strip()) or re.fullmatch(r"[+-]?[0-9]{1,12}[.!]?", said.strip()))


def _resolve(given: PredicateQuestion) -> tuple[str, str, dict[str, Any]]:
    source = given.text
    evidence: dict[str, Any] = {
        "schema": "aura.predicate_reading.v1", "status": "unresolved",
        "utterance_sha256": hashlib.sha256(source.encode()).hexdigest(),
        **measured_speech(source).evidence(),
    }
    options = interpretations(source)
    if not options:
        raise ValueError("I could not account for the entire question.")
    primary = options[0]
    low, high = primary.low, primary.high
    if any((option.low, option.high) != (low, high) for option in options):
        raise ValueError("The question permits several ranges.")
    if any(option.gap for option in options):
        if len(options) != 1:
            raise ValueError("The missing part has more than one possible meaning.")
        evidence["missing"] = "integer"
        if not given.clarification:
            return "", primary.gap, evidence
        if not re.fullmatch(r"[+-]?[0-9]{1,12}[.!]?", given.clarification.strip()):
            raise ValueError(primary.gap)
        end = next(b for word, (_, b) in reversed(tuple(zip(primary.wording.words, primary.wording.spans, strict=True)))
                   if word not in {"?", ".", ",", "please"})
        # Insert only the supplied numeral into the open grammatical slot.
        value = given.clarification.strip().rstrip(".!")
        completed = source[:end] + " " + value + source[end:]
        answer, how, checked = _resolve(PredicateQuestion(text=completed))
        evidence.update(completion=checked, clarification=given.clarification, status=checked["status"])
        return answer, how, evidence
    readings = [(option, r) for option in options for r in option.readings]
    proof = check_predicate_readings(low, high, tuple((r.formula, r.members) for _, r in readings))
    evidence["interpretations"] = [
        {"predicate": r.formula, "condition": r.words, "phrase_spans": [list(span) for span in r.spans],
         "header_span": list(option.wording.span(0, option.header_end)),
         "spelling": [list(edit) for edit in option.wording.corrections]}
        for option, r in readings
    ]
    evidence["comparison"] = proof
    evidence["domain"] = [low, high]
    remaining = list(range(len(readings)))
    if given.clarification:
        match = _POINT.fullmatch(given.clarification.strip())
        if match is None or proof["witness"] is None or int(match[2]) != proof["witness"]:
            raise ValueError("That clarification does not identify the disputed value.")
        include = match["action"].lower() in {"include", "count", "keep"}
        remaining = [i for i in remaining if (proof["witness"] in readings[i][1].members) == include]
        evidence.update(clarification=given.clarification, remaining=remaining)
    first = readings[remaining[0]][1]
    for x in range(low, high + 1):
        matching = [i for i in remaining if x in readings[i][1].members]
        if matching and len(matching) < len(remaining):
            yes = readings[matching[0]][1]
            no = next(readings[i][1] for i in remaining if i not in matching)
            evidence["witness"] = x
            return "", (
                f"Should I include {x} or exclude {x}? "
                f"“{yes.words}” includes it and gives {len(yes.members)}. "
                f"“{no.words}” excludes it and gives {len(no.members)}."
            ), evidence
    evidence.update(status="proved", result=len(first.members))
    changes = sorted({f"“{source[a:b]}” as “{word}”" for option in options for a, b, word in option.wording.corrections})
    detail = "I read " + " and ".join(changes) + ". " if changes else ""
    if evidence["repairs"]:
        detail += "I used your corrected numbers. "
    detail += f"I checked every integer from {low} through {high} against `{first.formula}`."
    if len(remaining) > 1:
        detail += f" All {len(remaining)} readings pick out the same integers."
    if 0 < len(first.members) <= 12:
        detail += " The matches are " + ", ".join(map(str, sorted(first.members))) + "."
    return str(len(first.members)), detail, evidence


def solve_predicate_question(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    try:
        answer, detail, evidence = _resolve(PredicateQuestion.model_validate(
            {key: value for key, value in given.items() if key != "within_s"},
        ))
    except ValueError as exc:
        answer, detail, evidence = "", str(exc)[:180], {"status": "unresolved"}
    return "the count", answer or "an unresolved result", detail, evidence


def clarified_predicate(
    exchanges: list[dict[str, Any]], said: str, session: str,
) -> tuple[str, str] | None:
    """Replay the exact question that was delivered before binding a short reply."""
    import json

    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.utils.injected_blocks import is_stamped_runtime_payload

    if not session or not exchanges or not possible_clarification(said):
        return None
    prior = exchanges[-1]
    if (not is_stamped_runtime_payload(prior) or prior.get("session_id") != session
            or not prior.get("exchange_id") or not isinstance(prior.get("user"), str)):
        return None
    previous = prior["user"]
    if read_predicate_question(previous) is None:
        return None
    _, _, prompt, evidence = solve_predicate_question({"text": previous})
    if (evidence["status"] != "unresolved" or prior.get("aura") != prompt
            or not ("witness" in evidence or "missing" in evidence)):
        return None
    inputs = {"text": previous, "clarification": said}
    result = solve_predicate_question(inputs)[3]
    if result.get("clarification") != said:
        return None
    packet = {"schema": "aura.native_problem.v1", "backend": ENGINE, "inputs": inputs}
    root = canonical_request_hash({"session": session, "exchange_id": prior["exchange_id"],
                                   "text": previous, "clarification_request": prompt})
    return json.dumps(packet), root
