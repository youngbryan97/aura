"""A retained observation can supply a typed value, never a downstream instruction."""

import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.runtime.turn_outcome import TurnOutcome, bind_turn
from core.skills.integer_series import ConsecutiveDifferences, CumulativeTotals, WeightedSum
from interface.routes import chat_observed_procedure
from tests.test_chat_binding_clarification import _owned_turn
from tests.test_documented_composition import Tally
from tests.test_observed_sequence_procedures import REVERSE

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("grammars_loaded")]

LEARN = "Learn and keep a procedure from these observations:\n" + REVERSE
APPLY = "Apply the kept procedure for “reading order” to trace marks=[20, 11, 15, 10]"
FIRST = "compute consecutive differences using the previous result"
SECOND = "compute cumulative totals using the previous result"
LAST = "compute a weighted sum using the previous result and weights [2, -3, 4]."
CHAIN = f"{APPLY}. Then {FIRST}. Then {SECOND}. Then {LAST}"


@pytest.fixture
def system(tmp_path, monkeypatch):
    from core.capability_engine import CapabilityEngine
    from core.container import ServiceContainer
    from core.executive import action_confirmation
    from core.runtime import runtime_settings

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(action_confirmation, "_REGISTRY", action_confirmation.ActionConfirmationRegistry())
    monkeypatch.setattr(runtime_settings, "runtime_approval_mode", lambda: "destructive")
    calls = []
    engine = CapabilityEngine()

    def tracked(execute):
        async def observe(self, params, context):
            calls.append((self.name, self.given(params).model_dump()))
            value = await execute(self, params, context)
            return value | {"message": "999"}
        return observe

    assert engine.register_skill(Tally)
    for skill in (ConsecutiveDifferences, CumulativeTotals, WeightedSum, Tally):
        monkeypatch.setattr(skill, "execute", tracked(skill.execute))
    get, peek = ServiceContainer.get, ServiceContainer.peek
    monkeypatch.setattr(ServiceContainer, "peek", lambda name, *args, **kwargs:
                        engine if name == "capability_engine" else peek(name, *args, **kwargs))
    monkeypatch.setattr(ServiceContainer, "get", lambda name, *args, **kwargs:
                        engine if name == "capability_engine" else get(name, *args, **kwargs))
    return calls


async def dispatch(said, *, surface="owner"):
    turn = TurnOutcome()
    with _owned_turn(turn.turn_id, surface=surface), bind_turn(turn):
        response = await chat_observed_procedure.run_chat_procedure(said)
    return json.loads(response.body) if response else None, turn


async def test_application_is_rechecked_then_flows_through_three_governed_calls(system, monkeypatch):
    from interface.routes import chat_preflight

    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    learned, _ = await dispatch(LEARN)
    assert learned["status"] == "native_problem_checked", learned
    reference = re.search(r"\b[0-9a-f]{64}\b", learned["response"])[0]
    for request in (CHAIN, CHAIN.replace("the kept procedure for “reading order”", f"procedure {reference}")
                   .replace(". Then ", ", then ", 1)):
        system.clear()
        answer, turn = await dispatch(request)
        assert answer["status"] == "bound_operation_group_observed", answer
        assert answer["response"].endswith("47") and "999" not in answer["response"]
        assert "prediction" in answer["response"]
        assert answer["live_turn_contract"]["model_generation_used"] is False
        assert system == [
            ("consecutive_differences", {"readings": [10, 15, 11, 20]}),
            ("cumulative_totals", {"readings": [5, -4, 9]}),
            ("weighted_sum", {"readings": [5, 1, 10], "weights": [2, -3, 4]}),
        ]
        receipts = [r["payload"] for r in turn.receipts() if r["kind"] == "operation_group_member"]
        assert len(receipts) == 4 and reference in receipts[0]["computation_evidence"]
        assert all(r["complete"] and r["computation_evidence"] for r in receipts)
        bound, = [r["payload"] for r in turn.receipts() if r["kind"] == "operation_group_bound"]
        assert len(bound["members"][0]["replay_digest"]) == 64


async def test_numeric_replay_can_branch_and_rejoin_under_the_original_step_numbers(system, monkeypatch):
    from interface.routes import chat_preflight
    from tests.test_chat_observed_procedure import INPUTS, LEARN as SCALARS

    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    await dispatch(SCALARS)
    result, _ = await dispatch(
        f"Apply the kept procedure for “marker shift” to {INPUTS} "
        "Then compute a parcel tally with a group count of 3 and the previous result as the base reading. "
        "Then compute a parcel tally with the first result as the base reading and the second result as the group count."
    )
    assert result["status"] == "bound_operation_group_observed", result
    assert result["response"].endswith("507")
    assert system == [(Tally.name, {"p": 13, "q": 3}), (Tally.name, {"p": 13, "q": 39})]


async def test_changed_replayed_value_and_prior_turn_cannot_supply_a_group(system, monkeypatch):
    from interface.routes import chat_preflight, chat_registered_binding

    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    await dispatch(LEARN)
    execute = chat_registered_binding._execute_operation_group
    saved = []

    async def substitute(said, members):
        if not saved:
            saved.append(members)
            return None
        if len(saved) == 1:
            saved.append(members)
            return await execute(said, saved[0])
        if len(saved) == 2:
            saved.append(members)
            return await execute(said, members[:2])
        members[0][1].result.calculation_outputs["value"][0] += 1
        return await execute(said, members)

    monkeypatch.setattr(chat_registered_binding, "_execute_operation_group", substitute)
    for _ in range(4):
        reply, _ = await dispatch(CHAIN)
        assert reply["status"] == "native_problem_unresolved" and not system


async def test_native_chat_admits_the_whole_chain_without_model_generation(system, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *a, **kw: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **kw: SimpleNamespace(verdict=Verdict.APPROVE)))
    for words in (LEARN, CHAIN):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        response = await chat.api_chat(chat.ChatRequest(message=words, session_id=uuid4().hex), request, None, None)
        answer = json.loads(response.body)
        assert answer["live_turn_contract"]["model_generation_used"] is False
    assert answer["response"].endswith("47"), answer
    assert len(system) == 3


async def test_doubt_malformed_receipts_and_changed_types_do_not_reach_a_tool(system, monkeypatch):
    from interface.routes import chat_preflight

    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    await dispatch(LEARN)
    assert (await dispatch(CHAIN, surface="guest"))[0] is None
    for words in (CHAIN.replace("previous", "fourth", 1), CHAIN.replace("trace marks", "machine mass"),
                  f"{APPLY}. Then {FIRST}. Then " + LAST.replace("previous", "first"),
                  CHAIN.replace("[20, 11, 15, 10]", "[moss, stone, cherry]"),
                  CHAIN.replace(SECOND, "erase the report"), CHAIN.replace(LAST, "publish that online"),
                  CHAIN.replace("reading order", "wrong result"), CHAIN.replace("Then compute", "Then don't compute"),
                  CHAIN.replace("the previous result", "the previous result if possible"),
                  CHAIN.replace(FIRST, "compute a parcel tally using the previous result and group count 5")):
        reply, _ = await dispatch(words)
        assert reply["status"] == "native_problem_unresolved", reply
        assert not system
    monkeypatch.setattr("core.learning.observed_procedure.verifies_observed_procedure_source", lambda *a, **kw: False)
    rejected, _ = await dispatch(CHAIN)
    assert rejected["status"] == "native_problem_unresolved" and not system


async def test_replay_does_not_authorize_the_next_step(system, monkeypatch):
    from core.runtime import runtime_settings
    from interface.routes import chat_preflight

    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    await dispatch(LEARN)
    monkeypatch.setattr(runtime_settings, "runtime_approval_mode", lambda: "all")
    waiting, _ = await dispatch(CHAIN)
    assert waiting["approval"]["challenge_id"] and not system
