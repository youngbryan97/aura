#!/usr/bin/env python3
"""Learn an offline document's button/checkbox workflow and recheck its stored output.

Run with Python 3.12 and Playwright Chromium installed. The HTML document must
be self-contained, and its finished states must have no enabled controls.
The result only covers this document, this goal and the observed histories.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 1_048_576


async def _run(staged: Path, later: Path | None, args: argparse.Namespace) -> dict[str, Any]:
    from playwright.async_api import Error as PlaywrightError
    from playwright.async_api import async_playwright

    from core.cognition.browser_observation_trials import (
        compare_browser_trial_outcomes,
        run_browser_observation_trial,
    )
    from core.making.experiment_browser import ExperimentBrowser, open_trial, trial_context

    try:
        async with async_playwright() as driver:
            browser = await driver.chromium.launch(headless=True, timeout=15000)
            try:
                host = ExperimentBrowser(browser, staged.parent)

                async def observe(path: Path, key: str, value: str) -> dict[str, Any]:
                    async def load(page):
                        return await open_trial(host, page, path, source="tools.browser_observation_trial", timeout_ms=4000)

                    return await run_browser_observation_trial(
                        lambda: trial_context(host), load, storage_key=key, expected_value=value,
                        observation_budget=args.observation_budget, transition_budget=args.transition_budget,
                        history_depth=args.history_depth, close_inventory=later is not None,
                    )

                trial = await observe(staged, args.storage_key, args.expected_value)
                report: dict[str, Any] = {
                    "status": "proved" if trial["status"] == "verified" else "unresolved",
                    "reason": trial["reason"], "chromium": browser.version, "trial": trial,
                }
                if later is not None and trial["status"] == "verified":
                    evaluation = await observe(later, args.comparison_key, args.comparison_value)
                    report["comparison_trial"] = evaluation
                    try:
                        report["comparison"] = compare_browser_trial_outcomes(trial, evaluation)
                    except ValueError as exc:
                        report.update(status="unresolved", reason=str(exc))
                return report
            finally:
                await browser.close()
    except (PlaywrightError, TimeoutError) as exc:
        print(exc, file=sys.stderr)
        return {"status": "unresolved", "reason": "browser_unavailable"}


def _read_document(path: Path) -> bytes:
    if not path.is_file() or path.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("expected a regular local HTML file")
    with path.open("rb") as source:
        payload = source.read(MAX_BYTES + 1)
    if not 0 < len(payload) <= MAX_BYTES:
        raise ValueError("expected a nonempty document of at most 1 MiB")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path, help="Self-contained local HTML file, at most 1 MiB")
    parser.add_argument("--storage-key", required=True, help="Required localStorage key")
    parser.add_argument("--expected-value", required=True, help="Exact stored string after replay and page closure")
    parser.add_argument("--observation-budget", type=int, default=24)
    parser.add_argument("--transition-budget", type=int, default=64)
    parser.add_argument("--history-depth", type=int, default=4)
    parser.add_argument("--comparison", type=Path, help="A separate local HTML form for outcome evaluation")
    parser.add_argument("--comparison-key", help="Expected localStorage key in the second trial")
    parser.add_argument("--comparison-value", help="Expected localStorage value in the second trial")
    args = parser.parse_args()
    supplied = (args.comparison, args.comparison_key, args.comparison_value)
    if any(item is not None for item in supplied) and any(item is None for item in supplied):
        parser.error("provide the comparison document, key, and value together")
    sys.path.insert(0, str(ROOT))
    receipt: dict[str, Any] = {"schema": "aura.browser_observation_trial.v1", "python": platform.python_version()}
    try:
        payload = _read_document(args.document)
        later_payload = _read_document(args.comparison) if args.comparison else None
        if later_payload == payload:
            raise ValueError("the second trial must use a different document")
        receipt["document_sha256"] = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory(prefix="aura-browser-trial-") as directory, redirect_stdout(sys.stderr):
            root = Path(directory).resolve()
            os.environ.update(AURA_STATE_ROOT=str(root), AURA_PATHS__HOME_DIR=str(root),
                              AURA_LOG_DIR=str(root / "logs"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            staged = root / "document" / "trial.html"
            staged.parent.mkdir()
            staged.write_bytes(payload)
            later = None
            if later_payload is not None:
                later = staged.with_name("comparison.html")
                later.write_bytes(later_payload)
                receipt["comparison_document_sha256"] = hashlib.sha256(later_payload).hexdigest()
            receipt.update(asyncio.run(_run(staged, later, args)))
    except (ValueError, OSError, ImportError) as exc:
        print(exc, file=sys.stderr)
        receipt.update(status="unresolved", reason=type(exc).__name__)
    encoded = json.dumps(receipt, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    receipt["receipt_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    print(json.dumps(receipt, sort_keys=True))
    return 0 if receipt["status"] == "proved" else 1


if __name__ == "__main__":
    raise SystemExit(main())
