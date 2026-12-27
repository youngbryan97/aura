"""Ground a typed owner request in a fresh desktop observation."""
from __future__ import annotations

import json
import re
from fractions import Fraction

from fastapi.responses import JSONResponse

from core.agency.measure_window_transitions import (
    WindowGrounding,
    WindowGroundingRequest,
    read_window_grounding,
)
from core.cognition.structured_operation_arguments import read_json_literal
from core.conversation.our_shared_past import current_shared_past_scope
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.language.action_authority import action_source
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.errors import record_degradation
from core.runtime.executors import run_blocking_io
from core.runtime.the_turn_clock import time_for_supporting_read
from core.runtime.turn_outcome import current_turn
from core.verify.turn_receipt import record_response_path
from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS
from interface.routes.chat_http_shapes import observed_capability_response
from interface.routes.chat_inquiry_clarification import _active_owner

_WINDOW_CONTROLS = re.compile(
    r"(?:(?:show me|list|what are)\s+(?:the\s+)?visible controls"
    r"|(?P<measure>measure\s+(?:the\s+)?visible numeric controls)"
    r"|(?P<positions>measure\s+(?:the\s+)?positions of (?:the\s+)?visible controls))\s+(?:in|on)\s+"
    r'(?:"(?P<quoted>[^"\r\n]{1,128})"|(?P<unquoted>[\w][\w &+_()-]{0,127}?))[.!?]?',
    re.IGNORECASE,
)


def _window_request(said: str) -> dict | None:
    text = said.strip()
    if text.startswith("{"):
        try:
            document = read_json_literal(text)
        except (ValueError, RecursionError):
            return None
        return document if isinstance(document, dict) and document.get("schema") == "aura.window_grounding.v1" else None
    if (match := _WINDOW_CONTROLS.fullmatch(text)) is None:
        return None
    application = match["quoted"] or match["unquoted"]
    if match["quoted"] is None and re.search(r"\b(?:and|or|then)\b", application, re.IGNORECASE):
        return None
    result = {"schema": "aura.window_grounding.v1", "application": application}
    if match["measure"]:
        result["discover_values"] = True
    if match["positions"]:
        result["discover_positions"] = True
    return result


def may_ask_for_an_act(said: str) -> bool:
    """Whether a turn the owner typed can ask for something to be done.

    A window request written out as JSON has every word between quotation marks, and none of it is anybody else's speech.
    Its schema says what it is. Any other text answers to the rule for quoted and imagined words."""
    return action_source(said).allows(0, len(said)) or _window_request(said) is not None


async def run_window_grounding(said: str) -> JSONResponse | None:
    """Read one nominated foreground surface under owner and screen policy."""
    if not _active_owner(said) or (document := _window_request(said)) is None:
        return None
    turn, scope, custody = current_turn(), current_shared_past_scope(), current_turn_evidence_custody()
    if turn is None or scope is None or custody is None:
        return None

    try:
        request = WindowGroundingRequest.model_validate_json(json.dumps(document))
    except ValueError:
        result = WindowGrounding("invalid_request", "The application, control selectors, or state bounds could not be bound.")
    else:
        if not custody.claim_capability_dispatches(frozenset({"window_grounding"}), f"{turn.turn_id}:window-grounding"):
            result = WindowGrounding("operation_attempt_exists", "This turn already attempted the window reading.")
        else:
            try:
                result = await run_blocking_io(read_window_grounding, request,
                                               timeout_s=time_for_supporting_read(3.0), label="window_grounding")
            except TimeoutError:
                result = WindowGrounding("timeout", "The nominated window did not return a reading in time.")
            except _CHAT_RECOVERABLE_ERRORS as exc:
                record_degradation("chat.window_grounding", exc, enforce_failure_policy=False,
                                   action="left the window state unresolved")
                result = WindowGrounding("inventory_unavailable", "The window could not supply a checked reading.")

    text = result.reason
    labels = result.feature_labels or {}
    if result.measurement is not None and result.discovery is None:
        next_label = labels.get(result.next_axis, result.next_axis) if result.next_axis is not None else None
        scales = result.feature_scales or {}
        values = []
        for axis, (lo, hi) in sorted(result.measurement.measurements.items()):
            scale = scales.get(axis, 1)
            lower, upper = Fraction(lo, scale), Fraction(hi, scale)
            value = f"= {lower}" if lo == hi else f"between {lower} and {upper}"
            if scale != 1 and (document.get("anchors") or document.get("outcome_region")):
                bounds = str(lo) if lo == hi else f"{lo} to {hi}"
                value += f" ({bounds} on the state comparison scale)"
            if request.features is not None and request.features[axis].property == "visible":
                value = "(visible)" if lo == 1 else "(out of view)"
            values.append(f"{json.dumps(labels.get(axis, axis))} {value}")
        text = f"I measured {', '.join(values)} in the nominated window."
        if document.get("discover_positions"):
            text += " These are screen coordinates."
        if result.anchor is not None:
            text += f" The reading matches {json.dumps(result.anchor)} under the supplied state definitions."
        elif result.candidates:
            text += " The reading leaves the state unresolved."
            joint = (result.next_measurement or {}).get("joint_measurement")
            adaptive = (result.next_measurement or {}).get("adaptive_measurement")
            if adaptive:
                axis = adaptive["first_axis"]
                label = json.dumps(labels.get(axis, axis))
                count = adaptive["worst_case_reads_to_isolate"]
                text += (f" Starting with {label}, up to {count} exact readings"
                         " from one capture could leave at most one compatible state.")
            elif joint:
                names = [json.dumps(labels.get(axis, axis)) for axis in joint["axes"]]
                features = ", ".join(names[:-1]) + " and " + names[-1]
                count = joint["max_compatible_anchors"]
                text += (f" Exact readings of {features} from one capture could leave at most"
                         f" {count} candidate {'state' if count == 1 else 'states'}.")
            elif next_label is not None:
                text += f" An exact reading of {json.dumps(next_label)} could narrow it down."
        elif result.status == "discovered_values_partial":
            text += f" {result.reason}"
        elif result.status == "anchor_unresolved":
            text += " The reading falls outside the supplied state definitions."
        elif result.region_status == "inside":
            text += " The reading is within the supplied bounds."
        elif result.region_status == "outside":
            outside = ", ".join(json.dumps(labels.get(axis, axis)) for axis in result.region_axes)
            text += f" The reading is outside the supplied bounds for {outside}."
        elif result.region_status == "unresolved":
            needed = ", ".join(json.dumps(labels.get(axis, axis)) for axis in result.region_axes)
            text += f" I need a narrower or available reading of {needed} to check the bounds."
    if result.missing_axes:
        missing = ", ".join(json.dumps(labels.get(axis, axis)) for axis in result.missing_axes)
        text = f"{text} I could not uniquely measure {missing}.".strip()
    if (discovery := result.discovery) is not None:
        if discovery.controls:
            lines = [
                f"- {control.selector.name} ({control.selector.role})"
                + (f" under {' / '.join(control.selector.under)}" if control.selector.under else "")
                for control in discovery.controls
            ]
            text = "I found these visible, enabled controls in the nominated window."
            text += "\n\n```text\n" + "\n".join(lines) + "\n```"
        else:
            text = "The window's accessibility reading gave me no uniquely identifiable visible, enabled controls."
        if discovery.unresolved_controls:
            text += f"\n\nI could not verify visibility or a unique selector for {discovery.unresolved_controls} controls."
        if discovery.omitted_controls:
            text += f"\n\n{discovery.omitted_controls} more controls were outside this report's limit."
    observation = {
        "request_sha256": canonical_request_hash(document), "status": result.status,
        "capture": result.measurement.model_dump(mode="json") if result.measurement else None,
        "anchor": result.anchor, "candidates": result.candidates, "next_axis": result.next_axis,
        **({"next_measurement": result.next_measurement} if result.next_measurement else {}),
        **({"missing_axes": result.missing_axes} if result.missing_axes else {}),
        **({"feature_labels": result.feature_labels} if result.feature_labels else {}),
        **({"feature_scales": result.feature_scales} if result.feature_scales else {}),
        **({"region_status": result.region_status, "region_axes": result.region_axes}
           if result.region_status is not None else {}),
        **({"repeat_request": result.repeat_request.model_dump(mode="json", by_alias=True, exclude_defaults=True)}
           if result.repeat_request is not None else {}),
        **({"discovery": {
            "capture_sha256": discovery.capture_sha256, "controls": len(discovery.controls),
            "unresolved_controls": discovery.unresolved_controls, "omitted_controls": discovery.omitted_controls,
            "action_hints": {hint: {"role": control.selector.role, "name": control.selector.name,
                                    "under": control.selector.under, "kind": control.kind}
                             for control in discovery.controls if (hint := control.action_hint)},
        }} if discovery is not None else {}),
    }
    turn.record_receipt("window_grounding", observation, once=True)
    if discovery is not None:
        status = "window_controls_observed"
    elif result.status in {"measurement_observed", "discovered_values", "discovered_values_partial"}:
        status = "window_measurement_observed"
    elif result.status == "region_observed":
        status = "window_region_observed"
    else:
        status = "window_grounded" if result.anchor is not None else "window_grounding_open"
    from interface.routes import chat_preflight

    await chat_preflight._log_exchange(said, text, session_id=scope.session_id, record_experience=False)
    record_response_path(status, model_generation=False)
    complete = (
        (result.anchor is not None and not result.missing_axes)
        or result.status in {"measurement_observed", "discovered_values", "region_observed"}
        or (discovery is not None and not (discovery.unresolved_controls or discovery.omitted_controls))
    )
    return observed_capability_response(
        said, text, status=status, complete=complete, data={"window_observation": observation},
    )
