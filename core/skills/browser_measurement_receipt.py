"""Keep browser measurements attached to the computation they supplied."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from typing import Any

from core.cognition.browser_table_observation import ObservedBrowserTable, TableGoal, observed_browser_table
from core.cognition.finite_trace_model import FiniteTraceSpec
from core.cognition.observed_route_memory import checked_replay_path
from core.learning.observed_procedure import MAX_ROWS, verifies_observed_procedure_source
from core.learning.prose_observations import valid_label
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS
from core.learning.tabular_observations import read_measurement_table
from core.runtime.chat_delivery_journal import canonical_request_hash


def measurement_source(observation: dict[str, Any], outcome: str) -> str:
    """Require a complete numerical table under the outcome selected by the owner."""
    buffer = StringIO(newline="")
    buffer.write(f"Outcome: {outcome}\n")
    writer = csv.writer(buffer)
    writer.writerow(observation["columns"])
    writer.writerows(observation["rows"])
    text = buffer.getvalue()
    read_measurement_table(
        text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=2 * MAX_ROWS, requested_outcome=outcome,
    )
    return text


def measurement_replay_digest(
    document: str, caption: str | None, outcome: str, table: ObservedBrowserTable, discovery: dict[str, Any] | None,
) -> str:
    """Bind the second reading to its task and the route that exposed the cells."""
    return canonical_request_hash({
        "document": document, "caption": caption, "outcome": outcome, "cells": table.cells(),
        "discovery": discovery["receipt_sha256"] if discovery is not None else None,
    })


def _intact(record: dict[str, Any]) -> bool:
    return record.get("receipt_sha256") == canonical_request_hash(
        {key: value for key, value in record.items() if key != "receipt_sha256"}
    )


def _table(raw: Any, column: str | None) -> ObservedBrowserTable | None:
    return observed_browser_table(raw, max_rows=2 * MAX_ROWS, max_columns=MAX_SEMANTIC_PROGRAM_INPUTS + 1, column=column)


def confirmed_route_table(discovery: Any, caption: str | None, *, column: str | None = None) -> ObservedBrowserTable | None:
    """Check a host trial's route and terminal reading before using the cells."""
    if (not isinstance(discovery, dict) or discovery.get("status") != "verified"
            or discovery.get("reason") != "goal_confirmed" or discovery.get("goal_observation") != "visible_table"):
        return None
    acquisition, replay = discovery.get("acquisition"), discovery.get("replay")
    table = _table(discovery.get("observed_table"), column)
    if (table is None or not isinstance(acquisition, dict) or acquisition.get("status") != "proved"
            or not isinstance(replay, dict)):
        return None
    try:
        goal = TableGoal(caption=caption, column=column).model_dump(mode="json")
        if (discovery.get("goal_sha256") != canonical_request_hash(goal)
                or not _intact(discovery) or not _intact(acquisition)):
            return None
        trace = FiniteTraceSpec.model_validate(acquisition.get("trace"))
        path = checked_replay_path(trace, replay, limit=4)
        terminal = "table:" + canonical_request_hash(table.cells())
        if path is None or trace.states[path[-1]].observation != terminal:
            return None
        # Tie the recorded instruments to each fresh observation. A visual
        # candidate list must stay open even if a route worked repeatedly.
        steps = [trace.states[state] for state in path[:-1]]
        methods = ["pixels" if row.legal_actions is None else "controls" for row in steps]
        if discovery.get("instrument") == "adaptive":
            if (discovery.get("require_closed_inventory") is not False
                    or discovery.get("action_instruments") != methods
                    or any(not row.observation.startswith(method + ":")
                           for row, method in zip(steps, methods, strict=True))):
                return None
        elif ("instrument" in discovery or "action_instruments" in discovery or "pixels" in methods
              or any(not row.observation.startswith("{") for row in steps)):
            # Older native-only trials have unprefixed JSON control readings.
            return None
        if replay.get("basis") == "repeated_route":
            if (replay.get("acquisition_sha256") != acquisition["receipt_sha256"]
                    or acquisition.get("replayed_success") != {
                        "actions": replay["actions"], "terminal_observation": terminal, "reset_visits": 2,
                    }):
                return None
        else:
            model = acquisition.get("model")
            if not isinstance(model, dict) or model.get("status") != "proved" or not _intact(model):
                return None
            proof = model.get("abstraction")
            if (not isinstance(proof, dict) or not _intact(proof)
                    or proof["receipt_sha256"] != replay.get("certificate_sha256")):
                return None
    except (TypeError, ValueError, UnicodeError):
        return None
    return table


@dataclass(frozen=True, slots=True)
class BrowserMeasurements:
    text: str
    receipt_sha256: str
    steps: int


def verified_browser_measurements(
    receipt: Any, document: str, caption: str | None, outcome: str, *, discover: bool = False,
) -> BrowserMeasurements | None:
    """Check the requested source, every cell and any supplied route or procedure."""
    if not isinstance(receipt, dict) or not valid_label(outcome):
        return None
    fields = {"schema", "observation", "observation_sha256", "receipt_sha256"}
    if receipt.get("schema") == "aura.browser_table_procedure.v1":
        fields.add("procedure")
    elif receipt.get("schema") == "aura.browser_table_measurements.v1":
        fields.update(("outcome", "replay_sha256"))
    else:
        return None
    column = outcome if caption is None else None
    cells = {"columns", "rows"} if column is None else {"columns", "rows", "observed_caption"}
    observed = {"caption", "document_sha256", *cells}
    route = None
    if "discovery" in receipt:
        if not discover:
            return None
        route = confirmed_route_table(receipt["discovery"], caption, column=column)
        if route is None:
            return None
        fields.add("discovery")
        observed.add("discovery_sha256")
    if receipt.keys() != fields:
        return None
    observation = receipt["observation"]
    if (not isinstance(observation, dict) or observation.keys() != observed
            or observation["caption"] != caption
            or observation["document_sha256"] != sha256(document.encode()).hexdigest()):
        return None
    table = _table({key: observation[key] for key in cells}, column)
    if table is None or (route is not None and (
            route != table or observation["discovery_sha256"] != receipt["discovery"]["receipt_sha256"])):
        return None
    try:
        digest = canonical_request_hash(observation)
        if receipt["observation_sha256"] != digest or not _intact(receipt):
            return None
        text = measurement_source(observation, outcome)
        if "procedure" in receipt:
            if not verifies_observed_procedure_source(
                text, f"browser-table:{digest}", receipt["procedure"], apply=False, retained_artifact=None,
            ):
                return None
        elif receipt["outcome"] != outcome or receipt["replay_sha256"] != measurement_replay_digest(
            document, caption, outcome, table, receipt.get("discovery"),
        ):
            return None
    except (TypeError, ValueError, UnicodeError):
        return None
    steps = len(receipt["discovery"]["replay"]["actions"]) if route is not None else 0
    return BrowserMeasurements(text, receipt["receipt_sha256"], steps)


def verified_browser_rule(
    receipt: Any, document: str, caption: str | None, outcome: str, *, discover: bool = False,
) -> dict[str, Any] | None:
    """A checked table alone cannot establish a procedure."""
    if not isinstance(receipt, dict) or "procedure" not in receipt:
        return None
    if verified_browser_measurements(receipt, document, caption, outcome, discover=discover) is None:
        return None
    return receipt["procedure"]
