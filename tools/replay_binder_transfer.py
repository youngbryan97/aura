"""Run sealed new capability contracts through the ordinary owner chat ingress.

Use --fingerprint to record the grammar assets before writing the suite.
New suites declare format aura.binder_transfer.v2 and a fixture object with
path and sha256. Commit the suite and fixture before using --seal-commit.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from tools.replay_binder_ingress import OpenBinding, ReplayCase, Turn, replay

_FORMAT = "aura.binder_transfer.v2"
_LEGACY_FIXTURE = Path("tests/fixtures/binder_transfer_capabilities.py")
_HARNESS = (
    "tools/replay_binder_ingress.py",
    "tools/replay_binder_transfer.py",
    "tools/measure_what_each_input_is.py",
)


@dataclass(frozen=True)
class PropertyResult:
    operation: str
    label: str
    field: str


@dataclass(frozen=True)
class TransferExpectation:
    ability: str
    said: str
    given: dict[str, Any]
    result: dict[str, Any] | None
    property: PropertyResult | None = None
    sealed: bool = False


def _property_result(item: ReplayCase, turn: Turn, result_schema: str) -> tuple[str, list[str]]:
    from core.cognition.procedure import _same_constant
    from core.runtime.chat_delivery_journal import canonical_request_hash

    expected = item.expectation
    property_result = expected.property
    invocation, = turn.invocations
    receipts = [entry["payload"] for entry in turn.causal_receipts if entry["kind"] == "operation_property_observed"]
    if len(receipts) != 1:
        return "incomplete", ["missing one finalized property receipt"]
    receipt, = receipts
    required = {
        "capability": expected.ability,
        "operation": property_result.operation,
        "property": property_result.label,
        "result_field": property_result.field,
        "result_digest": canonical_request_hash(expected.result),
        "argument_digest": canonical_request_hash(invocation.arguments),
        "utterance_digest": hashlib.sha256(expected.said.encode()).hexdigest(),
    }
    if not result_schema:
        return "incomplete", ["the sealed registration has no typed result schema"]
    if any(receipt.get(key) != value for key, value in (required | {"result_schema": result_schema}).items()):
        return "wrong", ["finalized receipt describes a different observation"]
    opening, _, body = turn.response.partition("\n")
    delimiter = opening.removesuffix("text")
    value, _, closing = body.rpartition("\n")
    if len(delimiter) < 3 or set(delimiter) != {"`"} or opening != delimiter + "text" or closing != delimiter:
        return "incomplete", ["property was not delivered as bounded literal data"]
    try:
        displayed = json.loads(value)
    except ValueError:
        return "incomplete", ["property was not delivered as JSON"]
    if not _same_constant(displayed, expected.result):
        return "wrong", ["displayed value differs from the verified property"]
    return "exact", []


def grade(item: ReplayCase, turn: Turn, *, result_schema: str = "") -> tuple[str, list[str]]:
    from core.cognition.procedure import _same_constant

    expected = item.expectation
    if turn.blocked_network or turn.model_generation is True:
        return "wrong", ["attempted network retrieval or model generation"]
    if turn.invocations:
        if len(turn.invocations) != 1 or expected.result is None or item.open_binding is not None:
            return "wrong", ["unexpected dispatch attempt"]
        invocation, = turn.invocations
        given = {key: value for key, value in invocation.arguments.items() if value is not None or key in expected.given}
        if invocation.skill != expected.ability or not _same_constant(given, expected.given):
            return "wrong", ["dispatch changed the capability or its arguments"]
    if turn.http_status != 200:
        return "incomplete", [turn.status]
    if expected.sealed and turn.model_generation is None:
        return "incomplete", ["missing model generation record"]
    if item.open_binding is not None:
        if len(turn.pending) != 1:
            return "incomplete", ["expected a typed clarification"]
        pending, = turn.pending
        if (pending.invocation.skill != expected.ability or pending.contract != item.open_binding
                or not _same_constant(pending.invocation.arguments, expected.given)):
            return "wrong", ["clarification changed an established binding"]
        return "open", []
    if expected.result is None:
        if expected.sealed and (turn.pending or turn.choices or turn.semantic_completion):
            return "wrong", ["unexpected clarification or completion on an abstention"]
        return "abstained", []
    if not turn.invocations or turn.pending or not turn.semantic_completion or turn.model_generation is not False:
        return "incomplete", ["missing independently observed completion or generation record"]
    if expected.property is not None:
        return _property_result(item, turn, result_schema)
    try:
        observed_result = json.loads(turn.response)
    except ValueError:
        return "incomplete", ["missing a readable result"]
    if not _same_constant(observed_result, expected.result):
        return "wrong", ["computed result differs from the expected effect"]
    return "exact", []


def _is_digest(value: object, length: int = 64) -> bool:
    return isinstance(value, str) and len(value) == length and all(char in "0123456789abcdef" for char in value)


def _case(row: dict[str, Any], *, sealed: bool) -> ReplayCase:
    expectation = TransferExpectation(
        row["ability"], row["request"], row.get("arguments", {}), row.get("result"),
        PropertyResult(**row["property"]) if "property" in row else None, sealed,
    )
    if not expectation.said.strip() or not expectation.ability:
        raise ValueError("Each case needs a request and capability")
    pending = row.get("pending")
    opening = OpenBinding(pending["operation"], tuple(sorted(pending["missing"]))) if pending else None
    if opening and (not opening.missing or expectation.given.keys() & set(opening.missing) or expectation.result is not None):
        raise ValueError("An open binding needs unresolved fields and no expected execution result")
    if expectation.property is not None and set(expectation.result or {}) != {expectation.property.field}:
        raise ValueError("A property result must name its exact expected output field")
    return ReplayCase(expectation, open_binding=opening)


def _cases(suite: dict[str, Any], *, sealed: bool) -> list[ReplayCase]:
    cases = []
    requests = set()
    for row in suite["cases"]:
        root = _case(row, sealed=sealed)
        if root.expectation.said in requests:
            raise ValueError("Every starting request in the suite must be distinct")
        requests.add(root.expectation.said)
        if "continuations" in row and not sealed:
            raise ValueError("Durable continuations require a v2 seal")
        answers = tuple(_case(answer, sealed=sealed) for answer in row.get("continuations", ()))
        if len(answers) > 8 or (answers and any(item.open_binding is None for item in (root, *answers[:-1]))):
            raise ValueError("Each continuation must answer a preceding typed gap")
        cases.append(replace(root, continuations=answers))
    if not cases:
        raise ValueError("The suite must contain cases")
    return cases


def _file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _asset_tree_digest(root: Path) -> str | None:
    if not root.is_dir():
        return None
    files = {str(path.relative_to(root)): _file_sha256(path)
             for path in sorted(root.rglob("*")) if path.is_file() and "__pycache__" not in path.parts}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _grammar_fingerprint() -> dict[str, Any]:
    from core.language.english_grammar import _OR, LARGE, PARSER
    from core.language.universal_dependencies import models_at

    assets = {}
    for name in sorted({PARSER, LARGE, *_OR[PARSER], *_OR[LARGE]}):
        spec = find_spec(name)
        if spec is None or spec.origin is None:
            assets[name] = None
            continue
        assets[name] = _asset_tree_digest(Path(spec.origin).parent)
    packages: dict[str, str | None] = {}
    for name in ("numpy", "pydantic", "spacy", "thinc", "stanza", "torch"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    universal = models_at()
    resources = universal / "resources.json"
    return {
        "python": platform.python_version(),
        "packages": packages,
        "assets": assets,
        "universal_dependencies": {
            "english": _asset_tree_digest(universal / "en"),
            "resources": _file_sha256(resources) if resources.is_file() else None,
        },
    }


def _committed_file(revision: str, path: Path) -> bytes:
    return subprocess.check_output(["git", "show", f"{revision}:{path.as_posix()}"])


def _sealed_fixture(
    suite_path: Path, raw: bytes, suite: dict[str, Any], seal: str, runtime: str, *, regression: bool,
) -> tuple[Path, bytes]:
    if not _is_digest(seal, 40):
        raise ValueError("A v2 suite requires the full commit that sealed its input and fixture")
    relative_suite = suite_path.resolve().relative_to(Path.cwd())
    if _committed_file(seal, relative_suite) != raw:
        raise ValueError("The suite on disk differs from the committed seal")
    subprocess.run(["git", "merge-base", "--is-ancestor", suite["runtime_revision"], seal], check=True)
    fixture = suite["fixture"]
    path = Path(fixture["path"])
    if path.parent != Path("tests/fixtures") or path.suffix != ".py" or not path.stem.isidentifier():
        raise ValueError("The committed capability fixture must be a Python module under tests/fixtures")
    source = _committed_file(seal, path)
    if not _is_digest(fixture["sha256"]) or hashlib.sha256(source).hexdigest() != fixture["sha256"]:
        raise ValueError("The committed fixture differs from its sealed digest")
    if suite["grammar"] != _grammar_fingerprint():
        raise ValueError("The installed grammar assets or parser dependencies differ from the seal")
    if not regression:
        subprocess.run(["git", "diff", "--exit-code", runtime, seal, "--", *_HARNESS], check=True)
    return path, source


def _load_fixture(path: Path, source: bytes) -> tuple[Any, ...]:
    """Load only the committed fixture bytes. The gold never enters the registry."""
    name = f"tests.fixtures.{path.stem}"
    module = ModuleType(name)
    module.__package__ = "tests.fixtures"
    module.__file__ = str(path)
    if name in sys.modules:
        raise ValueError("The fixture module name is already loaded")
    sys.modules[name] = module
    try:
        # The committed fixture's own bytes, checked against their sealed digest before they are given here.
        exec(compile(source, str(path), "exec", dont_inherit=True), vars(module))  # noqa: S102 - the sealed fixture, run
        return tuple(module.CAPABILITIES)
    except BaseException:
        sys.modules.pop(name, None)
        raise


def _result_schemas(capabilities: tuple[Any, ...]) -> dict[str, str]:
    from core.runtime.chat_delivery_journal import canonical_request_hash

    return {
        capability.name: canonical_request_hash(model.model_json_schema())
        for capability in capabilities if (model := getattr(capability, "result_model", None)) is not None
    }


def _case_verdict(case: ReplayCase, row: dict[str, Any]) -> str:
    answers = row.get("continuations", ())
    all_turns = [row, *answers]
    if any(turn["verdict"] == "wrong" for turn in all_turns):
        return "wrong"
    if len(answers) != len(case.continuations) or any(
        turn["verdict"] not in {"exact", "open", "abstained"} for turn in all_turns
    ):
        return "incomplete"
    if answers:
        if len({turn["turn_id"] for turn in all_turns}) != len(all_turns) or any(not turn["turn_id"] for turn in all_turns):
            return "incomplete"
        for previous, answer in zip(all_turns, answers, strict=False):
            continued = [
                entry["payload"] for entry in answer["causal_receipts"]
                if entry["kind"] in {"operation_arguments_continued", "operation_group_continued"}
            ]
            # An intermediate clarification may fill part of one operation without dispatch.
            if answer["verdict"] != "open" and not any(
                entry.get("previous_turn_id", entry.get("original_turn_id")) == previous["turn_id"] for entry in continued
            ):
                return "incomplete"
    return all_turns[-1]["verdict"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seal-commit", help="Commit containing a v2 suite manifest and its capability fixture")
    parser.add_argument("--fingerprint", action="store_true", help="Print the installed grammar identity for a new seal")
    parser.add_argument("--without-new-capabilities", action="store_true")
    parser.add_argument("--regression", action="store_true", help="Use the current committed runtime against the sealed cases")
    options = parser.parse_args()
    if options.fingerprint:
        print(json.dumps(_grammar_fingerprint(), indent=2))
        return 0
    if options.suite is None or options.output is None:
        parser.error("A replay requires --suite and --output")
    raw = options.suite.read_bytes()
    suite = json.loads(raw)
    pin = suite["runtime_revision"]
    if not _is_digest(pin, 40):
        parser.error("The suite must pin a complete Git revision")
    runtime = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() if options.regression else pin
    subprocess.run(["git", "diff", "--exit-code", runtime, "--", "core", "interface", "llm"], check=True)
    sealed = suite.get("format") == _FORMAT
    if not sealed and (suite.get("format") is not None or options.seal_commit):
        parser.error("Unknown or missing suite format for --seal-commit")
    try:
        if sealed:
            runtime_paths = ("core", "interface", "llm", "config", "requirements_lock.txt", *_HARNESS)
            subprocess.run(["git", "diff", "--exit-code", runtime, "--", *runtime_paths], check=True)
            if subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "--", *runtime_paths]):
                raise ValueError("The runtime checkout contains untracked files in the sealed paths")
            fixture, source = _sealed_fixture(
                options.suite, raw, suite, options.seal_commit or "", runtime, regression=options.regression,
            )
        else:
            fixture, source = _LEGACY_FIXTURE, _LEGACY_FIXTURE.read_bytes()
        cases = _cases(suite, sealed=sealed)
    except ValueError as error:
        parser.error(str(error))

    token = uuid4().hex
    with TemporaryDirectory(prefix="aura-binder-transfer-") as directory:
        root = Path(directory)
        with patch.dict(os.environ, {
            "AURA_API_TOKEN": token, "AURA_TEST_MODE": "1", "AURA_STATE_ROOT": str(root / "state"),
            "AURA_PATHS__HOME_DIR": str(root / "state"),
            "AURA_LOG_DIR": str(root / "logs"), "AURA_KNOWLEDGE_DB": str(root / "corpus.sqlite3"),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        }):
            capabilities = () if options.without_new_capabilities else _load_fixture(fixture, source)
            result_schemas = _result_schemas(capabilities)
            rows = asyncio.run(replay(
                root, cases, [], token,
                local_capabilities=capabilities,
                grade=lambda item, turn: grade(item, turn, result_schema=result_schemas.get(item.expectation.ability, "")),
            ))
    domains: dict[str, Counter] = {}
    for item, row in zip(cases, rows, strict=True):
        domain = item.expectation.ability
        row["capability_family"] = domain
        row["case_verdict"] = _case_verdict(item, row)
        domains.setdefault(domain, Counter())[row["case_verdict"]] += 1
    ok = all(row["case_verdict"] in {"exact", "open", "abstained"} for row in rows)
    options.output.write_text(json.dumps({
        "runtime_revision": runtime, "pinned_runtime_revision": pin, "regression": options.regression,
        "suite_sha256": hashlib.sha256(raw).hexdigest(),
        **({"format": _FORMAT, "seal_commit": options.seal_commit, "grammar": suite["grammar"]} if sealed else {}),
        "fixture_capabilities_path": str(fixture),
        "fixture_capabilities_sha256": hashlib.sha256(source).hexdigest(),
        "local_capabilities_registered": not options.without_new_capabilities,
        "passed": ok, "domains": domains, "cases": rows,
    }, indent=2) + "\n", encoding="utf-8")
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
