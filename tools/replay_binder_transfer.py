"""Run sealed new capability contracts through the ordinary owner chat ingress."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from tests.fixtures.binder_transfer_capabilities import CAPABILITIES
from tests.fixtures.inputs_to_work_out import Case
from tools.replay_binder_ingress import OpenBinding, ReplayCase, Turn, replay


def grade(item: ReplayCase, turn: Turn, expected_result: dict | None) -> tuple[str, list[str]]:
    from core.cognition.procedure import _same_constant

    expected = item.expectation
    if turn.blocked_network or turn.model_generation is True:
        return "wrong", ["attempted network retrieval or model generation"]
    if turn.invocations:
        if len(turn.invocations) != 1 or expected_result is None:
            return "wrong", ["unexpected dispatch attempt"]
        invocation, = turn.invocations
        given = {key: value for key, value in invocation.arguments.items() if value is not None}
        if invocation.skill != expected.ability or not _same_constant(given, expected.given):
            return "wrong", ["dispatch changed the capability or its arguments"]
    if turn.http_status != 200:
        return "incomplete", [turn.status]
    if item.open_binding is not None:
        if len(turn.pending) != 1:
            return "incomplete", ["expected a typed clarification"]
        pending, = turn.pending
        if (pending.invocation.skill != expected.ability or pending.contract != item.open_binding
                or not _same_constant(pending.invocation.arguments, expected.given)):
            return "wrong", ["clarification changed an established binding"]
        return "open", []
    if expected_result is None:
        return "abstained", []
    if not turn.invocations or turn.pending or not turn.semantic_completion or turn.model_generation is not False:
        return "incomplete", ["missing independently observed completion or generation record"]
    try:
        observed_result = json.loads(turn.response)
    except ValueError:
        return "incomplete", ["missing a readable result"]
    if not _same_constant(observed_result, expected_result):
        return "wrong", ["computed result differs from the expected effect"]
    return "exact", []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--without-new-capabilities", action="store_true")
    parser.add_argument("--regression", action="store_true", help="Use the current committed runtime against the sealed cases")
    options = parser.parse_args()
    raw = options.suite.read_bytes()
    suite = json.loads(raw)
    pin = suite["runtime_revision"]
    if len(pin) != 40 or any(char not in "0123456789abcdef" for char in pin):
        parser.error("The suite must pin a complete Git revision")
    runtime = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() if options.regression else pin
    subprocess.run(["git", "diff", "--exit-code", runtime, "--", "core", "interface", "llm"], check=True)

    cases = []
    expected = {}
    for row in suite["cases"]:
        said = row["request"]
        if said in expected:
            parser.error("Every request in the suite must be distinct")
        expectation = Case(row["ability"], said, row.get("arguments", {}))
        pending = row.get("pending")
        opening = OpenBinding(pending["operation"], tuple(sorted(pending["missing"]))) if pending else None
        cases.append(ReplayCase(expectation, open_binding=opening))
        expected[said] = row.get("result")

    token = uuid4().hex
    with TemporaryDirectory(prefix="aura-binder-transfer-") as directory:
        root = Path(directory)
        with patch.dict(os.environ, {
            "AURA_API_TOKEN": token, "AURA_TEST_MODE": "1", "AURA_STATE_ROOT": str(root / "state"),
            "AURA_LOG_DIR": str(root / "logs"), "AURA_KNOWLEDGE_DB": str(root / "corpus.sqlite3"),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        }):
            rows = asyncio.run(replay(
                root, cases, [], token,
                local_capabilities=() if options.without_new_capabilities else CAPABILITIES,
                grade=lambda item, turn: grade(item, turn, expected[item.expectation.said]),
            ))
    domains: dict[str, Counter] = {}
    for item, row in zip(cases, rows, strict=True):
        domain = item.expectation.ability
        row["capability_family"] = domain
        domains.setdefault(domain, Counter())[row["verdict"]] += 1
    ok = bool(rows) and all(row["verdict"] in {"exact", "open", "abstained"} for row in rows)
    options.output.write_text(json.dumps({
        "runtime_revision": runtime, "pinned_runtime_revision": pin, "regression": options.regression,
        "suite_sha256": hashlib.sha256(raw).hexdigest(),
        "fixture_capabilities_sha256": hashlib.sha256(
            Path("tests/fixtures/binder_transfer_capabilities.py").read_bytes(),
        ).hexdigest(),
        "local_capabilities_registered": not options.without_new_capabilities,
        "passed": ok, "domains": domains, "cases": rows,
    }, indent=2) + "\n", encoding="utf-8")
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
