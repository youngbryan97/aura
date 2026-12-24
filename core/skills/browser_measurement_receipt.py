"""Keep browser measurements attached to the computation they supplied."""

from __future__ import annotations

import csv
from hashlib import sha256
from io import StringIO
from typing import Any

from core.learning.observed_procedure import MAX_ROWS, verifies_observed_procedure_source
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS
from core.runtime.chat_delivery_journal import canonical_request_hash


def measurement_source(observation: dict[str, Any], outcome: str) -> str:
    """Serialize the observed cells under the outcome selected by the owner."""
    buffer = StringIO(newline="")
    buffer.write(f"Outcome: {outcome}\n")
    writer = csv.writer(buffer)
    writer.writerow(observation["columns"])
    writer.writerows(observation["rows"])
    return buffer.getvalue()


def verified_browser_rule(
    receipt: Any, document: str, caption: str, outcome: str,
) -> dict[str, Any] | None:
    """Reopen the exact observed cells and procedure before owner retention."""
    if (not isinstance(receipt, dict)
            or receipt.keys() != {"schema", "observation", "observation_sha256", "procedure", "receipt_sha256"}
            or receipt["schema"] != "aura.browser_table_procedure.v1"):
        return None
    observation, artifact = receipt["observation"], receipt["procedure"]
    if (not isinstance(observation, dict) or observation.keys() != {"caption", "document_sha256", "columns", "rows"}
            or observation["caption"] != caption
            or observation["document_sha256"] != sha256(document.encode()).hexdigest()):
        return None
    columns, rows = observation["columns"], observation["rows"]
    if (not isinstance(columns, list) or not 2 <= len(columns) <= MAX_SEMANTIC_PROGRAM_INPUTS + 1
            or not isinstance(rows, list) or not 4 <= len(rows) <= 2 * MAX_ROWS
            or any(not isinstance(row, list) or len(row) != len(columns) for row in rows)
            or any(type(cell) is not str or not 0 < len(cell) <= 96 for row in (columns, *rows) for cell in row)):
        return None
    try:
        digest = canonical_request_hash(observation)
        if (receipt["observation_sha256"] != digest
                or receipt["receipt_sha256"] != canonical_request_hash(
                    {key: value for key, value in receipt.items() if key != "receipt_sha256"}
                )):
            return None
        text = measurement_source(observation, outcome)
    except (TypeError, ValueError, UnicodeError):
        return None
    if not verifies_observed_procedure_source(
        text, f"browser-table:{digest}", artifact, apply=False, retained_artifact=None,
    ):
        return None
    return artifact
