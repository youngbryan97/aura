import asyncio
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from tools import replay_binder_transfer as transfer
from tools.replay_binder_ingress import replay


def test_ingress_audit_requires_the_exact_checkout_and_a_suite_only_seal(tmp_path, monkeypatch):
    from tools.replay_binder_ingress import _sealed_ingress_suite

    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Binder test")
    git("config", "user.email", "binder@example.invalid")
    helper = Path("tests/fixtures/binder_forms.py")
    helper.parent.mkdir(parents=True)
    helper.write_text("original = True\n")
    git("add", ".")
    git("commit", "-qm", "Freeze the runtime")
    runtime = git("rev-parse", "HEAD")
    grammar = {"assets": {}}
    monkeypatch.setattr(transfer, "_grammar_fingerprint", lambda: grammar)
    suite = helper.with_suffix(".json")
    suite.write_text(json.dumps({"runtime_revision": runtime, "grammar": grammar}))
    git("add", str(suite))
    git("commit", "-qm", "Seal the cases")
    seal = git("rev-parse", "HEAD")
    assert _sealed_ingress_suite(suite, seal, audit=True) == runtime

    helper.write_text("original = False\n")
    with pytest.raises(ValueError, match="checkout must be clean"):
        _sealed_ingress_suite(suite, seal, audit=True)
    git("add", str(helper))
    git("commit", "-qm", "Change a helper read by the harness")
    with pytest.raises(ValueError, match="from the suite seal commit"):
        _sealed_ingress_suite(suite, seal, audit=True)
    with pytest.raises(ValueError, match="only the suite JSON"):
        _sealed_ingress_suite(suite, git("rev-parse", "HEAD"), audit=True)


def test_ingress_audit_grades_choice_receipts_and_never_ignores_a_side_effect():
    from tests.fixtures.inputs_to_work_out import Case
    from tools.replay_binder_ingress import ExpectedClarification, Invocation, ReplayCase, Turn, _grade

    request = "Look up the height of the retaining wall on the web"
    choices = (("source", "On the web, look up `the height of the retaining wall`"),
               ("topic", "On the web, look up `the height of the retaining wall on the web`"))
    item = ReplayCase(Case("search", request), clarification=ExpectedClarification("inquiry_scope", choices))
    receipt = {
        "kind": "binding_clarification", "payload": {
            "kind": "inquiry_scope", "capability": "web_search",
            "request_digest": hashlib.sha256(request.encode()).hexdigest(), "readings": ["source", "topic"],
        },
    }
    observed = Turn(200, "binding_clarification", "Choose a reading",
                    [{"role": role, "message": message} for role, message in choices], [],
                    binding_capability="web_search", model_generation=False, causal_receipts=[receipt])
    assert _grade(item, observed)[0] == "open"
    for failed in (replace(observed, causal_receipts=[]), replace(observed, choices=observed.choices[::-1]),
                   replace(observed, blocked_processes=["subprocess.Popen"]),
                   replace(observed, invocations=[Invocation("web_search", {"query": "height"})])):
        assert _grade(item, failed)[0] == "wrong"

    mail = ReplayCase(Case("email", "A synthetic execution record", {"query": "work"}))
    attempted = Turn(200, "ok", "", [], [Invocation("email_adapter", {"query": "work", "mode": "search"})])
    assert _grade(mail, attempted)[0] == "exact"
    assert _grade(mail, attempted, include_all=True)[0] == "wrong"


def test_ingress_seal_preflight_checks_expected_types_without_binder_execution():
    from tests.fixtures.inputs_to_work_out import Case
    from tools.replay_binder_ingress import OpenBinding, ReplayCase, _validate_expected_arguments

    case = Case("http", "Request text is out of scope for this check.", {"timeout_seconds": 13})
    with pytest.raises(ValueError, match=r"encode timeout_seconds as 13\.0"):
        _validate_expected_arguments([ReplayCase(case)])
    with pytest.raises(ValueError, match="outside the declared option inventory"):
        _validate_expected_arguments([ReplayCase(Case("image", case.said, {"style": "oil painting"}))])
    _validate_expected_arguments([
        ReplayCase(Case("http", case.said, {"timeout_seconds": 13.0}),
                   open_binding=OpenBinding("get", ("url",))),
        ReplayCase(Case("file", case.said, {"path": ["/tmp/one", "/tmp/two"]})),
        ReplayCase(Case("image", case.said, {"style": "oil_painting"})),
    ])


def test_external_fixture_and_suite_are_read_from_the_recorded_seal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Binder test")
    git("config", "user.email", "binder@example.invalid")
    git("commit", "--allow-empty", "-qm", "Freeze the runtime")
    runtime = git("rev-parse", "HEAD")
    fixture = Path("tests/fixtures/river_gauge.py")
    fixture.parent.mkdir(parents=True)
    original = b"CAPABILITIES = ()\n"
    fixture.write_bytes(original)
    suite_path = fixture.with_suffix(".json")
    grammar = {"assets": {"en_core_web_md": "installed"}}
    suite = {
        "runtime_revision": runtime,
        "fixture": {"path": fixture.as_posix(), "sha256": hashlib.sha256(original).hexdigest()},
        "grammar": grammar,
    }
    raw = json.dumps(suite).encode()
    suite_path.write_bytes(raw)
    git("add", "--", str(fixture), str(suite_path))
    git("commit", "-qm", "Seal the independent case")
    seal = git("rev-parse", "HEAD")
    monkeypatch.setattr(transfer, "_grammar_fingerprint", lambda: grammar)

    fixture.write_text("raise RuntimeError('unsealed fixture body')")
    assert transfer._sealed_fixture(suite_path, raw, suite, seal, runtime, regression=False) == (fixture, original)
    with pytest.raises(ValueError, match="differs from the committed seal"):
        transfer._sealed_fixture(suite_path, raw + b" ", suite, seal, runtime, regression=False)
    with pytest.raises(ValueError, match="differs from its sealed digest"):
        changed = suite | {"fixture": suite["fixture"] | {"sha256": "0" * 64}}
        transfer._sealed_fixture(suite_path, raw, changed, seal, runtime, regression=False)
    monkeypatch.setattr(transfer, "_grammar_fingerprint", lambda: {})
    with pytest.raises(ValueError, match="grammar assets"):
        transfer._sealed_fixture(suite_path, raw, suite, seal, runtime, regression=False)


def test_property_replay_observes_durable_ingress_and_final_result_receipt(tmp_path):
    token = uuid4().hex
    environment = {name: value for name, value in os.environ.items() if not name.startswith("AURA_")} | {
        "AURA_API_TOKEN": token,
        "AURA_TEST_MODE": "1",
        "AURA_STATE_ROOT": str(tmp_path / "state"),
        "AURA_PATHS__HOME_DIR": str(tmp_path / "state"),
        "AURA_LOG_DIR": str(tmp_path / "logs"),
    }
    run = subprocess.run(
        [sys.executable, "-m", "tests.test_replay_binder_transfer", str(tmp_path), token],
        env=environment, capture_output=True, text=True, timeout=45,
    )
    assert run.returncode == 0, run.stdout + run.stderr


async def _exercise_property_replay(tmp_path: Path, token: str) -> None:
    fixture = b"""
from typing import Annotated, Literal
from pydantic import BaseModel, model_validator
from core.engineering.units import QuantityInput
from core.runtime.argument_types import ArgumentType, ClauseContent, OperationField, OperationInput, OperationObservation

class Survey(OperationInput):
    foreground_operation_binding = True
    method: Literal['survey']
    site: Annotated[str, ArgumentType.QUOTED_TEXT, ClauseContent.DIRECT_OPERAND,
                    OperationObservation('discharge', 'survey', result_field='litres')]
    seconds: Annotated[float | None, QuantityInput('s'),
                       OperationField('method', frozenset({'survey'}), frozenset({'survey'}))] = None

    @model_validator(mode='after')
    def required_inputs(self):
        return self.validate_operation('method')

class WaterReading(BaseModel):
    litres: float

class RiverGauge:
    name = 'river_gauge'
    description = 'Measure discharge over an interval at a named site.'
    effect_scope = 'pure_compute'
    input_model = Survey
    result_model = WaterReading
    ACTION_EFFECT_SCOPES = {'survey': 'pure_compute'}

    async def execute(self, args, context):
        return {'ok': True, 'effect_verified': True, 'litres': 0.25 * args.seconds, 'private': 'not delivered'}

CAPABILITIES = (RiverGauge(),)
"""
    capabilities = transfer._load_fixture(Path("tests/fixtures/river_gauge.py"), fixture)
    schemas = transfer._result_schemas(capabilities)
    initial = {"method": "survey", "site": "Harbor West"}
    cases = transfer._cases({"cases": [{
        "ability": "river_gauge", "request": "What is the discharge of 'Harbor West'?",
        "arguments": initial, "pending": {"operation": "survey", "missing": ["seconds"]},
        "continuations": [{
            "ability": "river_gauge", "request": "4 seconds.",
            "arguments": initial | {"seconds": 4.0}, "result": {"litres": 1.0},
            "property": {"operation": "survey", "label": "discharge", "field": "litres"},
        }],
    }]}, sealed=True)
    (row,) = await replay(
        tmp_path, cases, [], token, local_capabilities=capabilities,
        grade=lambda item, turn: transfer.grade(item, turn, result_schema=schemas.get(item.expectation.ability, "")),
    )
    assert row["verdict"] == "open" and row["invocations"] == [], row
    assert transfer._case_verdict(cases[0], row) == "exact", row
    confirmation, = row["continuations"]
    assert "private" not in confirmation["response"]
    typed_receipts = [item for item in confirmation["causal_receipts"] if item["kind"] == "operation_property_observed"]
    assert len(typed_receipts) == 1 and typed_receipts[0]["payload"]["result_schema"] == schemas["river_gauge"]
    assert transfer._case_verdict(cases[0], row | {"continuations": []}) == "incomplete"
    assert transfer._case_verdict(cases[0], row | {"continuations": [confirmation | {"causal_receipts": []}]}) == "incomplete"


if __name__ == "__main__":
    asyncio.run(_exercise_property_replay(Path(sys.argv[1]), sys.argv[2]))
