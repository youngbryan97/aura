"""Derive a checked computation from a separately confirmed browser table."""

from __future__ import annotations

from hashlib import sha256
from typing import Any

from playwright.async_api import Error as PlaywrightError

from core.cognition.browser_observation_trials import observe_trial_table, run_browser_observation_trial
from core.cognition.browser_table_observation import ObservedBrowserTable, TableGoal
from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
from core.cognition.worked_apart import DeferredWork, Worked, worked_apart
from core.learning.observed_procedure import MAX_ROWS, verifies_observed_procedure_source
from core.learning.prose_observations import valid_label
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS
from core.making.experiment_browser import ExperimentBrowser, open_experiment_browser, open_trial_document, trial_context
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.executors import run_interactive_cpu
from core.runtime.page_gateway import await_browser_call
from core.skills.browser_measurement_receipt import confirmed_route_table, measurement_replay_digest, measurement_source


async def _observe(browser: ExperimentBrowser, document: str, goal: TableGoal) -> ObservedBrowserTable | None:
    async def load(page: Any) -> Any:
        return await open_trial_document(browser, page, document, source="skills.browser_measurements")

    return await await_browser_call(
        observe_trial_table(
            lambda: trial_context(browser), load, goal.caption, column=goal.column,
            max_rows=MAX_ROWS * 2, max_columns=MAX_SEMANTIC_PROGRAM_INPUTS + 1,
        ),
        timeout=8.0,
    )


def _open(reason: str) -> dict[str, Any]:
    return {"ok": False, "effect_verified": False, "error": reason}


async def learn_browser_measurements(
    document: str, caption: str | None, outcome: str, *, discover: bool = False, measurements_only: bool = False,
) -> dict:
    """Capture the source again in an isolated context and recheck the learned rule."""
    if not valid_label(outcome) or (caption is not None and (
            not isinstance(caption, str) or not 1 <= len(caption) <= 96 or caption != " ".join(caption.split()))):
        return _open("Name one measured outcome column and, if needed, its table.")
    goal = TableGoal(caption=caption) if caption is not None else TableGoal(column=outcome)
    discovery = None
    try:
        async with open_experiment_browser() as browser:
            initial = await _observe(browser, document, goal)
            if initial is not None:
                repeated = await _observe(browser, document, goal)
                if repeated is None or repeated != initial:
                    return _open("The reopened document did not reproduce the observed table.")
            elif discover:
                async def load(page: Any) -> Any:
                    return await open_trial_document(browser, page, document, source="skills.browser_measurements")

                discovery = await run_browser_observation_trial(
                    lambda: trial_context(browser), load, surface_goal=goal,
                    memory=FiniteOutcomeMemory.for_conversation(), observation="adaptive",
                )
                initial = repeated = confirmed_route_table(discovery, caption, column=goal.column)
                if initial is None:
                    return _open("The trial could not reproduce a route to the requested table.")
            else:
                return _open("The browser did not expose one complete table matching your request.")
    except ValueError as exc:
        return _open(str(exc))
    except (OSError, PlaywrightError, TimeoutError) as exc:
        return _open(f"Browser measurements were unavailable ({type(exc).__name__}).")

    observation = {
        "caption": caption, "document_sha256": sha256(document.encode()).hexdigest(),
        **initial.cells(),
    }
    if discovery is not None:
        observation["discovery_sha256"] = discovery["receipt_sha256"]
    try:
        measured = measurement_source(observation, outcome)
    except ValueError as exc:
        return _open(str(exc))
    digest = canonical_request_hash(observation)
    if measurements_only:
        # Owner chat chooses the candidate after this browser has closed.
        # A fresh fit here could reject a table that a kept computation predicts.
        receipt = {
            "schema": "aura.browser_table_measurements.v1", "observation": observation,
            "observation_sha256": digest, "outcome": outcome,
            "replay_sha256": measurement_replay_digest(document, caption, outcome, repeated, discovery),
        }
        if discovery is not None:
            receipt["discovery"] = discovery
        receipt["receipt_sha256"] = canonical_request_hash(receipt)
        return {"ok": True, "effect_verified": True, "receipt": receipt,
                "message": "I confirmed the same table in two isolated browser sessions."}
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
    if discovery is not None:
        receipt["discovery"] = discovery
    receipt["receipt_sha256"] = canonical_request_hash(receipt)
    path = (f"I replayed {len(discovery['replay']['actions'])} actions to reach the table. "
            if discovery is not None else "")
    return {"ok": True, "effect_verified": True, "receipt": receipt,
            "message": (f"{path}{worked.how} The same table was read in two isolated browser sessions. "
                        f"Receipt {receipt['receipt_sha256']}.")}
