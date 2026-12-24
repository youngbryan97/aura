"""Derive a checked computation from a separately confirmed browser table."""

from __future__ import annotations

import csv
from hashlib import sha256
from io import StringIO
from typing import Any

from playwright.async_api import Error as PlaywrightError

from core.cognition.browser_observation_trials import observe_trial_table
from core.cognition.browser_table_observation import ObservedBrowserTable
from core.cognition.worked_apart import DeferredWork, Worked, worked_apart
from core.learning.observed_procedure import MAX_ROWS, verifies_observed_procedure_source
from core.learning.prose_observations import valid_label
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS
from core.making.experiment_browser import ExperimentBrowser, open_experiment_browser, open_trial_document, trial_context
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.executors import run_interactive_cpu
from core.runtime.page_gateway import await_browser_call


async def _observe(browser: ExperimentBrowser, document: str, caption: str) -> ObservedBrowserTable | None:
    async def load(page: Any) -> Any:
        return await open_trial_document(browser, page, document, source="skills.browser_measurements")

    return await await_browser_call(
        observe_trial_table(
            lambda: trial_context(browser), load, caption,
            max_rows=MAX_ROWS * 2, max_columns=MAX_SEMANTIC_PROGRAM_INPUTS + 1,
        ),
        timeout=8.0,
    )


def _open(reason: str) -> dict[str, Any]:
    return {"ok": False, "effect_verified": False, "error": reason}


async def learn_browser_measurements(document: str, caption: str, outcome: str) -> dict:
    """Capture the source again in an isolated context and recheck the learned rule."""
    if not valid_label(outcome) or not caption or caption != " ".join(caption.split()):
        return _open("Name one table caption and one measured outcome column.")
    try:
        async with open_experiment_browser() as browser:
            initial = await _observe(browser, document, caption)
            if initial is None:
                return _open("The browser did not expose one complete table with the requested caption.")
            if await _observe(browser, document, caption) != initial:
                return _open("The reopened document did not reproduce the observed table.")
    except (OSError, PlaywrightError, TimeoutError) as exc:
        return _open(f"Browser measurements were unavailable ({type(exc).__name__}).")

    buffer = StringIO(newline="")
    buffer.write(f"Outcome: {outcome}\n")
    writer = csv.writer(buffer)
    writer.writerow(initial.columns)
    writer.writerows(initial.rows)
    measured = buffer.getvalue()
    observation = {
        "caption": caption, "document_sha256": sha256(document.encode()).hexdigest(),
        "columns": list(initial.columns), "rows": [list(row) for row in initial.rows],
    }
    digest = canonical_request_hash(observation)
    source = f"browser-table:{digest}"
    worked = await worked_apart("observed_procedure", {"text": measured, "path": source, "apply": False}, within_s=6.0)
    if isinstance(worked, DeferredWork):
        return _open(worked.explanation)
    if not isinstance(worked, Worked) or not worked.established:
        return _open(worked.how if isinstance(worked, Worked) else "The numerical rule could not be established.")
    try:
        verified = await run_interactive_cpu(
            verifies_observed_procedure_source, measured, source, worked.evidence,
            apply=False, retained_artifact=None, timeout_s=2.0,
        )
    except TimeoutError:
        return _open("The independent check of the browser procedure reached its time limit.")
    if not verified or worked.evidence is None:
        return _open("The procedure did not replay against the browser measurements.")
    receipt = {"schema": "aura.browser_table_procedure.v1", "observation": observation,
               "observation_sha256": digest, "procedure": worked.evidence}
    receipt["receipt_sha256"] = canonical_request_hash(receipt)
    return {"ok": True, "effect_verified": True, "receipt": receipt,
            "message": (f"{worked.how} The same table was read in two isolated browser sessions. "
                        f"Receipt {receipt['receipt_sha256']}.")}
