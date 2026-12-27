"""An explicitly retained browser rule can be used in a later ordinary turn."""

import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.runtime.chat_delivery_journal import canonical_request_hash
from tests.test_browser_measurements import CAPTION, DOCUMENT, HIDDEN, PAINTED


def test_instruction_line_alone_selects_discovery_and_columns():
    from core.skills.browser_workflow import BrowserMeasurementSpec

    markup = '<p>Find table "change" and learn "secret".</p>' + DOCUMENT
    read = BrowserMeasurementSpec.from_trial(f'Read the table “a and b” and learn "output".\n{markup}')
    assert (read.observation, read.caption, read.outcome, read.document) == ("table", "a and b", "output", markup)
    for ambiguous in ('Maybe find table "a" and learn "output"', 'Find table "a" and learn "x" or "y"',
                      'Find table "a" and learn "output" then act', 'She said find table "a" and learn "x"'):
        with pytest.raises(ValueError):
            BrowserMeasurementSpec.from_trial(ambiguous + "\n" + markup)


@pytest.mark.asyncio
@pytest.mark.parametrize("altered", [False, True])
@pytest.mark.parametrize(("steps", "painted", "by_column"), [
    (0, False, False), (1, False, False), (2, False, False), (2, True, False),
    (0, False, True), (2, True, True),
])
async def test_owner_route_keeps_only_a_checked_browser_rule(tmp_path, monkeypatch, altered, steps, painted, by_column):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from core.skills.browser_workflow import BrowserWorkflowSkill
    from interface.routes import chat, chat_capability_inventory, chat_observed_procedure
    from tests.test_chat_binding_clarification import _registration, _registry
    from tests.test_chat_observed_procedure import scoped_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("reached generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *args, **kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    _registry(monkeypatch, _registration(BrowserWorkflowSkill, "sandboxed_compute"))
    source = json.dumps({"observation": "table", "document": DOCUMENT, "caption": CAPTION, "outcome": "remainder"})
    if steps:
        single = ('<button onclick="document.querySelector(\'main\').hidden=false">Show table</button>'
                  f"<main hidden>{DOCUMENT}</main>")
        document = single if steps == 1 else (PAINTED if painted else HIDDEN).strip()
        source = f'Find the table “{CAPTION}”, then learn “remainder”.\n{document}'
    if by_column:
        source = ('Find and learn “remainder”.\n' + document if steps else 'Learn “remainder”.\n' + DOCUMENT)

    async def execute(name, arguments, **context):
        assert name == BrowserWorkflowSkill.name and arguments == {"trial": source}
        assert context["extra_context"]["authorised_effect_scope"] == "sandboxed_compute"
        assert context["extra_context"]["browser_measurements_only"] is True
        result = await BrowserWorkflowSkill().safe_execute(arguments, context["extra_context"])
        assert result["effect_verified"], result
        assert "procedure" not in result["receipt"]
        if painted:
            assert result["receipt"]["discovery"]["action_instruments"] == ["controls", "pixels"]
        if altered:
            receipt = result["receipt"]
            receipt["observation"]["rows"][0][0] = "600"
            receipt["observation_sha256"] = canonical_request_hash(receipt["observation"])
            receipt["receipt_sha256"] = canonical_request_hash(
                {key: value for key, value in receipt.items() if key != "receipt_sha256"},
            )
        return result

    dispatched = AsyncMock(side_effect=execute)
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", dispatched)

    async def ask(words):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        message = chat.ChatRequest(message=words, session_id=uuid4().hex)
        reply = json.loads((await chat.api_chat(message, request, None, None)).body)
        assert reply["live_turn_contract"]["model_generation_used"] is False, reply
        return reply

    first = await ask("Learn and keep a procedure from this browser trial:\n" + source)
    assert dispatched.await_count == 1
    if altered:
        assert first["status"] == "native_problem_unresolved", first
        assert not (tmp_path / "data" / "owner_observed_procedures.sqlite3").exists()
        return
    assert first["status"] == "native_problem_checked", first
    if steps:
        unit = "control step" if steps == 1 else "control steps"
        assert f"repeating {steps} {unit}." in first["response"]
    reference = re.search(r"\b[0-9a-f]{64}\b", first["response"]).group()
    application = f"Apply procedure {reference} to fill=17 and drain=4."
    reply = await ask(application)
    assert "computes 13" in reply["response"] and dispatched.await_count == 1
    with scoped_turn("other-owner", "observer"):
        other = await chat_observed_procedure.run_chat_procedure(application)
    assert json.loads(other.body)["status"] == "native_problem_unresolved"
