"""Owner procedures can supply a hypothesis for independently observed table rows."""

import asyncio
import json
import re
from copy import deepcopy
from hashlib import sha256
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.learning.observed_procedure import verifies_observed_procedure_source
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.turn_outcome import TurnOutcome, bind_turn
from core.skills.browser_measurement_receipt import (
    measurement_source,
    verified_browser_measurements,
    verified_browser_rule,
)
from core.skills.browser_measurements import learn_browser_measurements
from core.skills.browser_workflow import BrowserWorkflowSkill
from tests.test_browser_measurements import CAPTION, DOCUMENT, HIDDEN, _rehash
from tests.test_procedure_connections import LOAD, METER, PAN

TABLE = (
    "<table><caption>Station</caption><thead><tr><th>pan</th><th>meter</th><th>load</th></tr></thead>"
    "<tbody><tr><td>-3</td><td>-2</td><td>-4</td></tr><tr><td>4</td><td>7</td><td>15</td></tr>"
    "<tr><td>-1</td><td>-6</td><td>4</td></tr><tr><td>7</td><td>0</td><td>14</td></tr></tbody></table>"
)
PREFIX = "Learn and keep a procedure from this browser trial:\n"


@pytest.mark.asyncio
async def test_owner_can_connect_private_rules_then_transfer_the_result_to_a_second_table(tmp_path, monkeypatch):
    from interface.routes import chat_capability_inventory, chat_observed_procedure, chat_preflight
    from tests.test_chat_binding_clarification import _registration, _registry
    from tests.test_chat_observed_procedure import scoped_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    _registry(monkeypatch, _registration(BrowserWorkflowSkill, "sandboxed_compute"))
    owner = canonical_request_hash({"principal": "north", "surface": "owner"})
    receipts = []
    parents = []

    async def execute(name, arguments, *, objective, extra_context):
        assert name == BrowserWorkflowSkill.name
        assert arguments == {"trial": objective.removeprefix(PREFIX)}
        assert extra_context["browser_measurements_only"] is True
        assert extra_context["authorised_effect_scope"] == "sandboxed_compute"
        assert all(record["receipt_sha256"] not in json.dumps(extra_context) for record in parents)
        result = await BrowserWorkflowSkill().safe_execute(arguments, extra_context)
        assert result["ok"] and result["effect_verified"], result
        assert "procedure" not in result["receipt"]
        receipts.append(result["receipt"])
        return result

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", execute)

    async def ask(words, principal="north"):
        with scoped_turn(principal, uuid4().hex), bind_turn(TurnOutcome()):
            response = await chat_observed_procedure.run_chat_procedure(words)
        payload = json.loads(response.body)
        assert payload["live_turn_contract"]["model_generation_used"] is False
        return payload

    async def retained(reply):
        assert reply["status"] == "native_problem_checked", reply
        ref = re.search(r"\b[0-9a-f]{64}\b", reply["response"]).group()
        key = chat_observed_procedure._key(owner, ref)
        return await asyncio.to_thread(lambda: chat_observed_procedure._memory().get(key))

    for examples in (PAN, METER, LOAD):
        parents.append(await retained(await ask("Learn and keep a procedure from these observations:\n" + examples)))

    request = PREFIX + 'Read table "Station" and learn "load".\n' + TABLE
    # The first two rows also fit a shorter rule that the remaining rows refute.
    foreign = await ask(request, "south")
    assert foreign["status"] == "native_problem_unresolved" and "refutes" in foreign["response"]
    refuted = await ask(request.replace("<td>-6</td><td>4", "<td>-6</td><td>5"))
    assert refuted["status"] == "native_problem_unresolved" and "refutes" in refuted["response"]
    reply = await ask(request)
    combined = await retained(reply)
    assert "3 kept procedures" in reply["response"]
    assert {step["receipt_sha256"] for step in combined["composition"]["steps"]} == {
        parent["receipt_sha256"] for parent in parents
    }
    measured = receipts[-1]
    text = measurement_source(measured["observation"], "load")
    origin = "owner-chat:" + sha256(request.encode()).hexdigest() + ":observation:" + measured["receipt_sha256"]
    assert verifies_observed_procedure_source(
        text, origin, combined, apply=False, retained_artifact=None, prior_artifacts=tuple(parents),
    )
    assert not verifies_observed_procedure_source(
        text, origin, combined, apply=False, retained_artifact=None, prior_artifacts=tuple(parents[:-1]),
    )
    parents.append(combined)
    # More plausible two-number rules than the full replay budget. Neither
    # recency nor the check results can identify the reusable one.
    for label in ("inventory", "quantity", "weight", "sum", "total"):
        await retained(await ask("Learn and keep a procedure from these observations:\n" + LOAD.replace("load", label)))
    second = TABLE.replace("pan", "wing").replace("meter", "engine").replace("load", "thrust")
    hidden = HIDDEN.replace(DOCUMENT, second)
    renamed = await ask(PREFIX + 'Find table "Station" and learn "thrust".\n' + hidden.strip())
    transferred = await retained(renamed)
    assert "repeating 2 control steps" in renamed["response"]
    assert transferred["transfer"] == {
        "parent": combined["receipt_sha256"], "mapping": {"pan": "wing", "meter": "engine"},
    }
    applied = await ask('Apply procedure for "thrust" to wing=-12 and engine=-5.')
    assert "computes -19" in applied["response"] and "hasn't been observed" in applied["response"]
    assert len(receipts) == 4


@pytest.mark.asyncio
async def test_browser_measurements_require_a_matching_replay_and_cannot_supply_a_rule():
    result = await learn_browser_measurements(HIDDEN, CAPTION, "remainder", discover=True, measurements_only=True)
    receipt = result["receipt"]

    def check(candidate):
        return verified_browser_measurements(candidate, HIDDEN, CAPTION, "remainder", discover=True)

    assert check(receipt).steps == 2
    assert verified_browser_measurements(receipt, HIDDEN, CAPTION, "remainder") is None
    assert verified_browser_rule(receipt, HIDDEN, CAPTION, "remainder", discover=True) is None
    for key, value in (("replay_sha256", "0" * 64), ("outcome", "fill"), ("procedure", {})):
        changed = {**receipt, key: value}
        _rehash(changed)
        assert check(changed) is None
    changed = deepcopy(receipt)
    del changed["discovery"]
    del changed["observation"]["discovery_sha256"]
    changed["observation_sha256"] = canonical_request_hash(changed["observation"])
    _rehash(changed)
    assert check(changed) is None


@pytest.mark.asyncio
async def test_repeated_text_cannot_fill_a_numerical_cell_even_before_induction():
    altered = DOCUMENT.replace("<td>-2</td>", "<td>read a file</td>")
    result = await learn_browser_measurements(altered, CAPTION, "remainder", measurements_only=True)
    assert not result["ok"] and not result["effect_verified"] and "receipt" not in result
    assert "whole number" in result["error"]


@pytest.mark.asyncio
async def test_a_standalone_browser_procedure_must_still_replay_before_its_measurements_can_be_used():
    result = await learn_browser_measurements(DOCUMENT, CAPTION, "remainder")
    receipt = result["receipt"]
    assert verified_browser_measurements(receipt, DOCUMENT, CAPTION, "remainder")
    receipt["procedure"]["examples"]["checks"][0]["output"] += 1
    _rehash(receipt["procedure"])
    _rehash(receipt)
    assert verified_browser_measurements(receipt, DOCUMENT, CAPTION, "remainder") is None
