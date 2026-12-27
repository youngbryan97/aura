"""Opaque names can acquire roles from an executable tool's complete documentation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field

from core.cognition.described_operation import registered_description_contract
from core.cognition.operation_requests import read_operations
from core.skills.base_skill import BaseSkill

pytestmark = pytest.mark.usefixtures("grammars_loaded")


class Inputs(BaseModel):
    z1: int = Field(ge=0, le=200)
    y0: list[int] = Field(min_length=1, max_length=6)


class Measure(BaseSkill):
    name = "unfamiliar_index"
    description = "Compute a load index. The scale offset is `z1` and the crate readings are `y0`."
    effect_scope = "pure_compute"
    input_model = Inputs

    async def execute(self, params, context):
        data = self.given(params)
        value = max(data.y0) - data.z1
        upper = value + data.z1
        attained = upper in data.y0 and all(reading <= upper for reading in data.y0)
        return {"ok": True, "message": f"{value}", "value": value, "effect_verified": attained}


STATEMENT = Measure.description
REQUEST = "Compute a load index using crate readings [29, 8, 5] and a scale offset of 7."
TYPE_DESCRIPTION = "Compute a load index. It takes a list of integers for the crate readings and an integer for the scale offset."
MIXED = "Compute a load index. The scale offset is `z1`. It takes a list of integers for the crate readings."
BOUNDED = "Compute a load index. It takes an integer from 0 to 200 for the scale offset. Uses a list of 1 to 6 integers for the crate readings."


def registration(description=STATEMENT, form=Inputs):
    cls = type("NewMeasure", (Measure,), {"description": description, "input_model": form})
    return SimpleNamespace(name=cls.name, enabled=True, skill_class=cls, description=description,
                           effect_scope=cls.effect_scope, input_model=form, schema_def=form.model_json_schema())


@pytest.mark.parametrize("description", [
    STATEMENT,
    TYPE_DESCRIPTION,
    MIXED,
    "Compute a load index. Uses an integer as the scale offset. y0: crate readings.",
    "Compute a load index. y0: crate readings. The scale offset is z1.",
    "Compute a load index. Accepts the scale offset (a whole number) and crate readings (a list of integers).",
    "Compute a load index. Uses an integer as the scale offset, and an array of numbers as the crate readings.",
    "Compute a load index. z1 is the scale offset, and y0 are the crate readings.",
    "Compute a load index. y0: crate readings; z1: scale offset.",
    "Compute a load index. The crate readings are y0 and the scale offset is z1.",
])
def test_role_mapping_is_independent_of_identifier_order_and_statement_direction(description):
    offered = registration(description)
    reading, = read_operations(REQUEST, {offered.name: offered})
    assert reading.arguments == {"z1": 7, "y0": [29, 8, 5]}
    assert not reading.pending and reading.effect_scope == "pure_compute"


@pytest.mark.parametrize("description", [
    "It takes an integer for the scale offset and an integer for the crate readings.",
    "It takes a list of integers for the crate readings and an integer for the crate readings.",
    "It takes an integer for the scale offset and a list of integers for crate readings if available.",
    "It takes an integer for the scale offset or a list of integers for the crate readings.",
    "It takes a list of integers for crate readings and an integer for the scale offset. Also send results.",
    "It takes a list of integers for crate readings and a default of 7 for the scale offset.",
    "The scale offset is z1. Takes a list of integers for the scale offset.",
    "z1 is the scale offset. z1 is the scale offset. Takes a list of integers for crate readings.",
    "z1 is the scale offset. It takes a list of integers for crate readings. Send them.",
    "Uses a list of integers for the crate readings. z1 is the scale offset or the weight.",
    "The crate readings are y0. It takes a whole number from 0 to 199 for the scale offset.",
    "The crate readings are y0. It takes a list of integers for the scale offset.",
])
def test_unsupported_or_incomplete_type_correspondence_cannot_select_a_tool(description):
    tool = registration("Compute a load index. " + description)
    assert registered_description_contract(tool, tool.name) is None
    assert not read_operations(REQUEST, {tool.name: tool})


def test_types_are_matched_jointly_and_no_request_value_fills_a_documentation_gap():
    from core.cognition.described_input_types import typed_input_roles

    class Opaque(BaseModel):
        k: int
        j: float

    # The first role admits either field, but the second admits only k.
    assert typed_input_roles("Takes a number for the ramp slope and an integer for the section count",
                             Opaque.model_fields) == {"j": "ramp slope", "k": "section count"}
    for fields in (Opaque.model_fields, dict(reversed(Opaque.model_fields.items()))):
        assert typed_input_roles("Takes a number for the ramp slope and a number for the section count", fields) is None

    class Conflict(BaseModel):
        u: int = Field(description="The crate readings.")
        v: list[int] = Field(description="The scale offset.")

    tool = registration(TYPE_DESCRIPTION, Conflict)
    assert registered_description_contract(tool, tool.name) is None


@pytest.mark.parametrize("description", [TYPE_DESCRIPTION, MIXED])
def test_new_tool_with_unknown_fields_keeps_bound_arguments_during_clarification(description):
    from interface.routes.chat_operation_continuation import _advance_operation

    tool = registration(description)
    waiting, = read_operations("Compute a load index with a scale offset of seven.", {tool.name: tool})
    assert waiting.pending and waiting.pending.missing == {"y0"}
    result, _, gap = _advance_operation(waiting, "[29,8,5]")
    assert not gap and result.arguments == {"z1": 7, "y0": [29, 8, 5]}


@pytest.mark.parametrize("definitions", [
    "z1 is the scale offset.",
    "z1 is a scale offset and q is the crate readings.",
    "z1 is a scale offset and y0 is the scale offset.",
    "z1 is the scale offset, z1 is the crate readings, y0 is the crate readings.",
    "z1 is y0 and y0 is the crate readings.",
    "z1 is a scale offset and y0 are the crate readings. Also send them.",
    "z1 is a scale offset and y0 are the crate readings if enabled.",
    "z1 is a scale offset and y0 are the crate readings [19, 8].",
    "z1 is a scale offset or y0 are the crate readings.",
    "z1 is a scale offset and `y0 are the crate readings.",
])
def test_a_partial_or_ambiguous_description_is_insufficient(definitions):
    offered = registration("Compute a load index. " + definitions)
    assert registered_description_contract(offered, offered.name) is None
    assert not read_operations(REQUEST, {offered.name: offered})


def test_a_definition_cannot_replace_a_declaration_or_supply_a_user_value():
    class Disagrees(Inputs):
        z1: int = Field(description="The crate width.")

    conflict = registration(form=Disagrees)
    assert not registered_description_contract(conflict, conflict.name)
    offered = registration()
    catalog = {offered.name: offered}
    for bad in (f"She said, “{REQUEST}”", REQUEST.replace("7.", "250."), "Suppose you " + REQUEST,
                REQUEST.replace("crate readings", "crate numbers")):
        assert not read_operations(bad, catalog)
    item, = read_operations("Compute a load index with crate readings [29, 8, 5].", catalog)
    assert item.pending and item.pending.missing == {"z1"} and item.arguments is None
    from interface.routes.chat_operation_continuation import (
        _advance_operation,
        continuation_receipt,
    )

    old = continuation_receipt(offered, item.pending, "owner")
    other = registration(STATEMENT.replace("scale offset", "machine offset"))
    assert old and old != continuation_receipt(other, item.pending, "owner")
    resumed, _, gap = _advance_operation(item, "7")
    assert not gap and resumed.arguments == {"z1": 7, "y0": [29, 8, 5]}


@pytest.mark.parametrize(("amount", "expected"), [("seven", 7), ("ninety-nine", 99), ("one hundred and seven", 107)])
def test_documented_roles_bind_full_spoken_cardinals(amount, expected):
    tool = registration()
    words = REQUEST.removesuffix("7.") + amount + "."
    asked, = read_operations(words, {tool.name: tool})
    assert asked.arguments == {"z1": expected, "y0": [29, 8, 5]}
    assert asked.pending is None


@pytest.mark.parametrize("ambiguous", [
    "about seven", "seven or eight", "seven point one", "7 point one", "seven to fourteen",
    "two hundred and one", "negative eight", "seven and a half", "‘seven’",
])
def test_a_spoken_quantity_cannot_fill_a_scalar_if_surrounded_by_uncertainty_or_outside_its_type(ambiguous):
    tool = registration()
    words = REQUEST.removesuffix("7.") + ambiguous + "."
    assert not read_operations(words, {tool.name: tool})


def test_a_bare_directive_retains_all_questions_then_reads_typed_answers():
    from interface.routes.chat_operation_continuation import _advance_operation

    tool = registration()
    item, = read_operations("Please compute a load index.", {tool.name: tool})
    assert item.arguments is None and item.pending.observed == {}
    assert item.pending.missing == {"z1", "y0"}
    partial, _, _ = _advance_operation(item, "Crate readings [29, 8, 5].")
    assert partial.arguments is None and partial.pending.observed == {"y0": [29, 8, 5]}
    filled, _, gap = _advance_operation(partial, "Seven.")
    assert gap == "" and filled.arguments == {"y0": [29, 8, 5], "z1": 7}


@pytest.mark.parametrize("said", [
    "Can you compute a load index?", 'We discussed "Compute a load index."',
    "What if we compute a load index?", "Compute a load index if you have time.",
])
def test_discussion_does_not_create_an_argument_question(said):
    tool = registration()
    assert not read_operations(said, {tool.name: tool})


def test_a_bare_spoken_reply_uses_the_type_of_the_retained_question():
    from interface.routes.chat_operation_continuation import _advance_operation

    tool = registration()
    item, = read_operations("Compute a load index with crate readings [29, 8, 5].", {tool.name: tool})
    filled, _, gap = _advance_operation(item, "Twenty-seven.")
    assert not gap and filled.arguments == {"z1": 27, "y0": [29, 8, 5]}
    for unsafe in ("twenty-seven?", "twenty or seven", "twenty-seven. Send it.", "Two hundred and one"):
        unresolved, _, _ = _advance_operation(item, unsafe)
        assert not unresolved or unresolved.arguments is None


class ParcelTallyInputs(BaseModel):
    v7: list[str] = Field(min_length=1, max_length=4)
    h2: int = Field(ge=1, le=10)


PARCEL_DESCRIPTION = "Compute a parcel tally. The parcel names are v7 and the group count is h2."


@pytest.mark.parametrize("array", [
    '["dawn", "bracken", "dawn"]', '`["dawn", "bracken", "dawn"]`',
    '"dawn", "bracken" and "dawn"', '“dawn”, “bracken”, and “dawn”',
])
def test_an_unfamiliar_contract_can_bind_a_literal_list_of_names_without_a_lesson(array):
    tool = registration(PARCEL_DESCRIPTION, ParcelTallyInputs)
    request = f"Compute a parcel tally with parcel names {array} and group count of two."
    asked, = read_operations(request, {tool.name: tool})
    assert asked.arguments == {"v7": ["dawn", "bracken", "dawn"], "h2": 2}
    assert asked.pending is None


@pytest.mark.parametrize("array", [
    '["dawn", 3]', "[1, 2]", '["dawn", true]', '["dawn", ["pine"]]', "[]",
    '["dawn", "pine", "kelp", "reed", "fir"]', "'[\"dawn\", \"pine\"]'",
])
def test_received_data_cannot_change_array_element_types_or_scope(array):
    tool = registration(PARCEL_DESCRIPTION, ParcelTallyInputs)
    request = f"Compute a parcel tally with parcel names {array} and group count of 2."
    assert not read_operations(request, {tool.name: tool})


def test_reply_to_one_missing_list_uses_the_registered_field_and_keeps_text_literal():
    from interface.routes.chat_operation_continuation import _advance_operation

    tool = registration(PARCEL_DESCRIPTION, ParcelTallyInputs)
    asked, = read_operations("Compute a parcel tally with group count of 2.", {tool.name: tool})
    assert asked.pending and asked.pending.missing == {"v7"}
    supplied = '["twelve", "what if we sent it"]'
    filled, _, gap = _advance_operation(asked, supplied)
    assert not gap and filled.arguments == {"v7": ["twelve", "what if we sent it"], "h2": 2}
    assert not read_operations(
        'She said, “Compute a parcel tally with parcel names ["dawn"] and group count of 2.”',
        {tool.name: tool},
    )


class SignalReviewInputs(BaseModel):
    x0: list[bool] = Field(min_length=1, max_length=4)
    mode: bool


class SurveyWindow(BaseModel):
    bounds: dict[str, int]
    active: list[bool]


class SurveyInputs(BaseModel):
    q1: SurveyWindow
    x2: int


SURVEY_DESCRIPTION = "Compute a survey score. q1 is the survey window and x2 is the sample count."
SURVEY = '{"bounds":{"north":21,"south":-2},"active":[true,false]}'
SURVEY_REQUEST = "Compute a survey score with survey window {} and sample count of four."


def test_a_fresh_nested_input_contract_accepts_exact_structured_arguments_in_both_turns():
    from interface.routes.chat_operation_continuation import _advance_operation

    tool = registration(SURVEY_DESCRIPTION, SurveyInputs)
    catalog = {tool.name: tool}
    expected = {"q1": {"bounds": {"north": 21, "south": -2}, "active": [True, False]}, "x2": 4}
    for recorded in (SURVEY, "`" + SURVEY + "`"):
        reading, = read_operations(SURVEY_REQUEST.format(recorded), catalog)
        assert reading.arguments == expected
    waiting, = read_operations("Compute a survey score with sample count of four.", catalog)
    assert waiting.pending and waiting.pending.missing == {"q1"}
    run, _, gap = _advance_operation(waiting, SURVEY)
    assert not gap and run.arguments == expected


@pytest.mark.parametrize("literal", [
    SURVEY.replace("21", "21.0"),
    SURVEY.replace("21", '"21"'),
    SURVEY.replace("21", "false"),
    SURVEY.replace("21", "21,\"north\":22"),
    SURVEY.replace("21", "NaN"),
    SURVEY.replace("21", "1e999"),
    SURVEY.replace("21", "21,\"gutter\":[1,2]"),
    SURVEY.replace('"active"', '"fallback"'),
    SURVEY.replace("[true,false]", "[true,0]"),
    "'" + SURVEY + "'",
])
def test_unfamiliar_nested_operands_cannot_edit_observed_values_or_drop_fields(literal):
    tool = registration(SURVEY_DESCRIPTION, SurveyInputs)
    assert not read_operations(SURVEY_REQUEST.format(literal), {tool.name: tool})


@pytest.mark.parametrize(("literal", "expected"), [("true", True), ("False", False)])
def test_unfamiliar_pure_tool_reads_boolean_slots_and_lists(literal, expected):
    tool = registration("Review the signal run. The readings are x0 and the settling flag is mode.", SignalReviewInputs)
    catalog = {tool.name: tool}
    statement = "Review the signal run with readings [true, false] and settling flag "
    reading, = read_operations(statement + literal + ".", catalog)
    assert reading.arguments == {"x0": [True, False], "mode": expected}
    assert all(type(value) is bool for value in (*reading.arguments["x0"], reading.arguments["mode"]))
    for unreliable in ("1", "0", "not true", "true or false", '"true"', "probably false"):
        assert not read_operations(statement + unreliable + ".", catalog)
    assert not read_operations(statement.replace("true, false", "true, 0") + literal + ".", catalog)


def test_a_boolean_choice_can_supply_a_registered_request_or_a_pending_reply():
    from interface.routes.chat_operation_continuation import _advance_operation

    class Mode(BaseModel):
        s8: bool

    single = registration("Compute a timing model. s8 is the warm condition.", Mode)
    run, = read_operations("Compute a timing model using warm condition false.", {single.name: single})
    assert run.arguments == {"s8": False}

    tool = registration("Review the signal run. The readings are x0 and the settling flag is mode.", SignalReviewInputs)
    asked, = read_operations("Review the signal run with readings [true, false].", {tool.name: tool})
    assert asked.pending and asked.pending.missing == {"mode"}
    applied, _, gap = _advance_operation(asked, "False.")
    assert not gap and applied.arguments == {"x0": [True, False], "mode": False}
    for said in ("False?", "'False'", "False or true", "False. Submit the report."):
        applied, _, gap = _advance_operation(asked, said)
        assert not applied or applied.arguments is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("wording", "revision"), [
    (REQUEST, REQUEST.replace("7.", "8.")),
    (REQUEST.replace("using", "with the"), REQUEST.replace("using", "with the").replace("7.", "8.")),
    (REQUEST.replace("using", "using the"), REQUEST.replace("using", "using the").replace("7.", "8.")),
    ("Compute a load index with crate readings twenty-nine, eight and five and a scale offset of seven.",
     "Compute a load index with crate readings twenty-nine, eight and four and a scale offset of seven."),
    (REQUEST.replace("using", "with"), REQUEST.replace("using", "with").replace("7.", "8.")),
    (REQUEST.removesuffix("7.") + "seven.", REQUEST.replace("7.", "8.")),
    ('Compute a parcel tally with parcel names ["pine", "ash", "pine"] and group count of 2.',
     'Compute a parcel tally with parcel names ["pine", "ash", "pine"] and group count of 3.'),
    ('Compute a parcel tally with parcel names "pine", "ash" and "pine" and group count of 2.',
     'Compute a parcel tally with parcel names "pine", "ash" and "maple" and group count of 2.'),
])
async def test_installed_runtime_implementation_runs_through_the_capability_engine(
    tmp_path, monkeypatch, wording, revision,
):
    import json

    from core.capability_engine import CapabilityEngine
    from core.container import ServiceContainer
    from core.executive import action_confirmation
    from core.runtime import runtime_settings
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_preflight, chat_registered_binding
    from tests.test_chat_binding_clarification import _owned_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    registry = action_confirmation.ActionConfirmationRegistry()
    monkeypatch.setattr(action_confirmation, "_REGISTRY", registry)
    monkeypatch.setattr(runtime_settings, "runtime_approval_mode", lambda: "all")
    calls = []

    class Installed(Measure):
        description = (MIXED if "with the" in wording else BOUNDED if "using the" in wording else
                       TYPE_DESCRIPTION if wording.startswith("Compute a load index with") else STATEMENT)

        async def execute(self, params, context):
            calls.append(self.given(params))
            return await super().execute(params, context)

    class ParcelTally(BaseSkill):
        name = "parcel_tally"
        description = PARCEL_DESCRIPTION
        input_model = ParcelTallyInputs
        effect_scope = "pure_compute"

        async def execute(self, params, context):
            data = self.given(params)
            calls.append(data)
            value = len(set(data.v7)) * data.h2
            return {"ok": True, "message": str(value), "value": value, "effect_verified": True}

    engine = CapabilityEngine()
    is_parcel = wording.startswith("Compute a parcel tally")
    assert engine.register_skill(ParcelTally if is_parcel else Installed)
    get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", lambda name, *args, **kwargs:
                        engine if name == "capability_engine" else get(name, *args, **kwargs))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())

    async def request(said):
        turn = TurnOutcome()
        with _owned_turn(turn.turn_id), bind_turn(turn):
            response = await chat_registered_binding.run_registered_binding(said)
        assert response is not None
        return json.loads(response.body)

    challenge = await request(wording)
    assert challenge["status"] == "approval_required" and not challenge["response"]
    registry.authorize(challenge["approval"]["challenge_id"])
    assert (await request(revision))["status"] == "approval_required"
    assert not calls
    content = await request(wording)
    assert content["status"] == "bound_operation_observed", content
    assert content["response"] == ("4" if is_parcel else "22"), content["response"]
    assert content["live_turn_contract"]["model_generation_used"] is False
    assert (await request(wording))["status"] == "approval_required"
    expected = ParcelTallyInputs(v7=["pine", "ash", "pine"], h2=2) if is_parcel else Inputs(z1=7, y0=[29, 8, 5])
    assert calls == [expected]
