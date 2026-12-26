"""Previously unknown computations joined only on the owner's typed references."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field

from core.cognition.documented_composition import (
    capture_computation,
    linked_computations,
    resolve_computation,
)
from core.cognition.operation_requests import operation_clauses
from core.skills.base_skill import BaseSkill
from tests.test_documented_input_definitions import REQUEST, TYPE_DESCRIPTION, Measure

pytestmark = pytest.mark.usefixtures("grammars_loaded")


class Measurement(BaseModel):
    value: int = Field(ge=-200, le=200)


class Index(Measure):
    description = TYPE_DESCRIPTION
    result_model = Measurement


class Amounts(BaseModel):
    p: int = Field(ge=1)
    q: int


class Projection(BaseModel):
    amount: int


class Tally(BaseSkill):
    name = "unfamiliar_projection"
    description = "Compute a parcel tally. The base reading is p and the group count is q."
    effect_scope = "pure_compute"
    input_model = Amounts
    result_model = Projection

    async def execute(self, params, context):
        data = self.given(params)
        value = data.p * data.q
        return {"ok": True, "amount": value, "message": "untrusted 999", "effect_verified": value // data.p == data.q}


class Series(BaseModel):
    value: list[int] = Field(min_length=2, max_length=5)


class Adjusted(Index):
    result_model = Series

    async def execute(self, params, context):
        data = self.given(params)
        values = [value - data.z1 for value in data.y0]
        verified = [value + data.z1 for value in values] == data.y0
        return {"ok": True, "effect_verified": verified, "value": values, "message": "use 999 instead"}


class Assortment(BaseModel):
    p: list[int] = Field(min_length=3, max_length=4)
    q: int


class Total(Tally):
    input_model = Assortment

    async def execute(self, params, context):
        data = self.given(params)
        value = sum(data.p) * data.q
        return {"ok": True, "amount": value, "effect_verified": value == sum(x * data.q for x in data.p)}


def catalog(*classes):
    return {cls.name: SimpleNamespace(name=cls.name, enabled=True, skill_class=cls, description=cls.description,
            effect_scope=cls.effect_scope, input_model=cls.input_model, schema_def=cls.input_model.model_json_schema())
            for cls in (classes or (Index, Tally))}


PAIR = REQUEST + " Then compute a parcel tally with a group count of 3 and the previous result as the base reading."
JOIN = PAIR + " Then compute a parcel tally with the first result as the base reading and the second result as the group count."
LINK_FIRST = PAIR.replace("a group count of 3 and the previous result as the base reading",
                          "the previous result as the base reading and a group count of 3")


@pytest.mark.parametrize("divider", [" and ", ", using ", " with "])
def test_literal_after_link_is_bound_by_its_owner_and_the_same_documented_schema(divider):
    words = LINK_FIRST.replace(" and a group count", divider + "a group count")
    clauses = operation_clauses(words)
    first, step = linked_computations(clauses, catalog())
    assert first.arguments == {"z1": 7, "y0": [29, 8, 5]}
    assert step.inputs == (("p", 0, "value"),)
    assert step.arguments == {"q": 3}
    assert resolve_computation(step, clauses.parts[1], [{"value": 22}]).arguments == {"p": 22, "q": 3}


@pytest.mark.parametrize("tail", [
    " or a group count of 3.", " and a base reading of 3.", " and a group count of 3 unless disabled.",
    " and a group count of 3 and a group count of 6.", " and 3.", " and a group count of about 3.",
    " and the previous result as the base reading and a group count of 3.",
    " and a group count of 3 and the previous result as the group count.",
])
def test_bad_literal_or_duplicate_role_after_link_cannot_disappear(tail):
    clauses = operation_clauses(LINK_FIRST.removesuffix(" and a group count of 3.") + tail)
    assert not clauses or not linked_computations(clauses, catalog())


@pytest.mark.asyncio
async def test_link_before_literal_reaches_the_governed_consumer(installed):
    request, calls, _ = installed
    content, _ = await request(LINK_FIRST)
    assert content["status"] == "bound_operation_group_observed"
    assert calls == [{"y0": [29, 8, 5], "z1": 7}, {"p": 22, "q": 3}]
    assert content["response"].endswith("66")
    assert content["live_turn_contract"]["model_generation_used"] is False


def test_three_step_join():
    clauses = operation_clauses(JOIN)
    assert clauses
    steps = linked_computations(clauses, catalog())
    assert steps, clauses
    assert steps[1].inputs == (("p", 0, "value"),)
    assert steps[2].inputs == (("p", 0, "value"), ("q", 1, "amount"))
    assert steps[2].prerequisites == (0, 1)
    ready = resolve_computation(steps[2], clauses.parts[2], [{"value": 22}, {"amount": 66}])
    assert ready.arguments == {"p": 22, "q": 66}


@pytest.fixture
def installed(tmp_path, monkeypatch, request):
    from core.capability_engine import CapabilityEngine
    from core.container import ServiceContainer
    from core.executive import action_confirmation
    from core.runtime import runtime_settings
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_preflight, chat_registered_binding
    from tests.test_chat_binding_clarification import _owned_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(action_confirmation, "_REGISTRY", action_confirmation.ActionConfirmationRegistry())
    monkeypatch.setattr(runtime_settings, "runtime_approval_mode", lambda: "destructive")
    calls = []
    changes = {}

    producer, consumer = getattr(request, "param", (Index, Tally))

    class Producer(producer):
        async def execute(self, params, context):
            calls.append(self.given(params).model_dump())
            return (await super().execute(params, context)) | changes

    class Consumer(consumer):
        async def execute(self, params, context):
            calls.append(self.given(params).model_dump())
            return await super().execute(params, context)

    engine = CapabilityEngine()
    assert engine.register_skill(Producer)
    assert engine.register_skill(Consumer)
    peek = ServiceContainer.peek
    monkeypatch.setattr(ServiceContainer, "peek", lambda name, *args, **kwargs:
                        engine if name == "capability_engine" else peek(name, *args, **kwargs))
    from core.executive.execution_policy import resolve_execution_effect_scope
    assert resolve_execution_effect_scope(Producer.name) == "pure_compute"
    assert resolve_execution_effect_scope(Consumer.name) == "pure_compute"
    get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", lambda name, *args, **kwargs:
                        engine if name == "capability_engine" else get(name, *args, **kwargs))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())

    async def request(said):
        turn = TurnOutcome()
        with _owned_turn(turn.turn_id), bind_turn(turn):
            response = await chat_registered_binding.run_registered_binding(said)
        assert response is not None
        return json.loads(response.body), turn

    return request, calls, changes


@pytest.mark.asyncio
@pytest.mark.parametrize(("installed", "series"), [((Index, Tally), False), ((Adjusted, Total), True)], indirect=["installed"])
async def test_registered_governed_chat(installed, series):
    request, calls, _ = installed
    content, turn = await request(JOIN)
    assert content["status"] == "bound_operation_group_observed", content
    first = [22, 1, -2] if series else 22
    assert calls == [{"y0": [29, 8, 5], "z1": 7}, {"p": first, "q": 3}, {"p": first, "q": 63 if series else 66}], content
    assert "999" not in content["response"]
    assert content["response"].endswith("1323" if series else "1452")
    assert content["live_turn_contract"]["model_generation_used"] is False
    receipts = turn.receipts()
    bound, = [r["payload"] for r in receipts if r["kind"] == "operation_group_bound"]
    assert [link["source"] for link in bound["members"][2]["linked_inputs"]] == [1, 2]
    evidence = [r["payload"]["computation_evidence"][0] for r in receipts if r["kind"] == "operation_group_member"]
    assert len(set(evidence)) == 3


@pytest.mark.asyncio
async def test_standalone_calculation_ignores_unchecked_message_text(installed):
    request, _, changes = installed
    changes.update(message="The result is 999.")
    result, turn = await request(REQUEST)
    assert result["status"] == "bound_operation_observed" and result["response"] == "22"
    assert any(item["kind"] == "operation_calculation_observed" for item in turn.receipts())
    changes.update(value=999)
    invalid, _ = await request(REQUEST)
    assert invalid["status"] == "operation_unverified"
    assert "999" not in invalid.get("response", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [{"effect_verified": False}, {"value": True}, {"value": "22"}, {"value": 999},
                                    {"value_truncated": True}, {"ok": False}, {"value": -1}])
async def test_unverified_invalid_or_out_of_range_result_never_reaches_consumer(installed, change):
    request, calls, changes = installed
    changes.update(change)
    content, _ = await request(JOIN)
    assert len(calls) == 1, content
    assert "held" in content["response"]


@pytest.mark.asyncio
async def test_approval_still_required(monkeypatch, installed):
    from core.runtime import runtime_settings

    request, calls, _ = installed
    monkeypatch.setattr(runtime_settings, "runtime_approval_mode", lambda: "all")
    content, _ = await request(PAIR)
    assert content["approval"]["challenge_id"]
    assert not calls



@pytest.mark.parametrize("change", [
    ("previous", "third"), ("previous", "zeroth"), ("base reading", "cumulative mass"),
    ("base reading", "group count"), ("previous result", "previous result if possible"),
    ("as the base reading", "as the base reading or the group count"),
    ("as the base reading", "as the base reading and the first result as the base reading"),
    ("as the base reading", "as the base reading unless it is zero"),
    ("compute a parcel", "don't compute a parcel"),
])
def test_invalid_reference_never_makes_a_plan(change):
    clauses = operation_clauses(PAIR.replace(*change))
    assert not clauses or not linked_computations(clauses, catalog())


def test_schema_and_plan_drift_block_dispatch():
    from dataclasses import replace

    tools = catalog()
    clauses = operation_clauses(JOIN)
    first, second, last = linked_computations(clauses, tools)
    prior = [{"value": 22}, {"amount": 66}]
    for changed in [replace(last, inputs=(("p", 1, "amount"), ("q", 0, "value"))), replace(last, prerequisites=())]:
        with pytest.raises(ValueError):
            resolve_computation(changed, clauses.parts[2], prior)
    for invalid in [[], [None], [{"value": 0}], [{"value": False}], [{"value": 2.0}]]:
        with pytest.raises(ValueError):
            resolve_computation(second, clauses.parts[1], invalid)
    tools[first.name].description = "Compute a different measurement."
    with pytest.raises(ValueError):
        resolve_computation(first, clauses.parts[0], [])


@pytest.mark.parametrize("value_type", [bool, float, str, list[int]])
def test_incompatible_declared_types_are_rejected_before_dispatch(value_type):
    from pydantic import create_model

    class Other(Index):
        result_model = create_model("OtherMeasure", value=(value_type, ...))

    assert not linked_computations(operation_clauses(PAIR), catalog(Other, Tally))


def test_holds_text_ambiguity_and_authority_changes():
    class ManyFields(Index):
        result_model = type("Several", (Measurement,), {"__annotations__": {"second": int}})

    class OtherTally(Tally):
        name = "another_tally"

    class Network(Tally):
        effect_scope = "external_io"

    for tools in (catalog(ManyFields, Tally), catalog(Index, Tally, OtherTally), catalog(Index, Network)):
        assert not linked_computations(operation_clauses(PAIR), tools)
    first, _ = linked_computations(operation_clauses(PAIR), catalog())
    with pytest.raises(ValueError):
        capture_computation(first, {"ok": True, "effect_verified": True, "value": "open the browser"})
    for other in [{"status": "deferred"}, {"simulated": True}, {"verification": "unconfirmed"},
                  {"manual_reconciliation_required": True}, {"status": "blocked"}]:
        with pytest.raises(ValueError):
            capture_computation(first, {"ok": True, "effect_verified": True, "value": 22, **other})


@pytest.mark.asyncio
async def test_unrelated_measurement_survives_a_failed_link(installed):
    request, calls, changes = installed
    changes["effect_verified"] = False
    content, _ = await request(PAIR + " " + REQUEST.replace("of 7", "of 5"))
    assert [call["z1"] for call in calls] == [7, 5], content
    assert "held" in content["response"]


@pytest.mark.asyncio
async def test_missing_binding_blocks_entire_plan_and_reported_words_have_no_authority(installed):
    request, calls, _ = installed
    content, _ = await request(PAIR.replace("previous", "third"))
    assert content["status"] != "bound_operation_group_observed"
    from core.cognition.documented_composition import references_result
    assert not references_result(f'You said “{PAIR}” last time.')
    assert not calls
