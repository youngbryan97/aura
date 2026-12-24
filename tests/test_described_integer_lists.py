"""Unfamiliar pure computations describe their own list operands."""

from types import SimpleNamespace
from typing import Annotated

import pytest
from pydantic import BaseModel, Field

from core.cognition.operation_requests import read_operations
from interface.routes.chat_operation_continuation import _advance_operation, continuation_receipt

pytestmark = pytest.mark.usefixtures("grammars_loaded")


class NewForm(BaseModel):
    nv: list[Annotated[int, Field(ge=-20, le=20)]] = Field(
        description="The shelf markings.", min_length=1, max_length=4,
    )
    op: int = Field(description="The scale offset.", ge=0)


def tool(scope="pure_compute"):
    implementation = type("UndocumentedCardTool", (), {
        "name": "card_profile", "description": "Compute a card profile.",
        "effect_scope": scope, "input_model": NewForm,
    })
    return SimpleNamespace(
        name=implementation.name, description=implementation.description, enabled=True,
        effect_scope=scope, skill_class=implementation, input_model=NewForm,
        schema_def=NewForm.model_json_schema(),
    )


def catalog(scope="pure_compute"):
    registration = tool(scope)
    return {registration.name: registration}


@pytest.mark.parametrize("said", [
    "Compute a card profile with shelf markings [7, 1, -2] and the scale offset of 5.",
    "Compute a card profile with shelf markings `[7, 1, -2]` and the scale offset of 5.",
    "Compute a card profile with [7, 1, -2] as the shelf markings and 5 as the scale offset.",
    "With [7, 1, -2] as the shelf markings and the scale offset of 5, compute a card profile.",
    "Compute a card profile using shelf markings seven, one and minus two and scale offset of 5.",
    "Compute a card profile using the scale offset of five and shelf markings 7, 1, and -2.",
    "With 7, one and -2 as the shelf markings and the scale offset of 5, compute a card profile.",
])
def test_a_new_schema_binds_an_entire_explicit_integer_array(said):
    item, = read_operations(said, catalog())
    assert item.arguments == {"nv": [7, 1, -2], "op": 5}
    assert item.pending is None and item.effect_scope == "pure_compute"


@pytest.mark.parametrize("said", [
    "Compute a card profile with shelf markings [true, 1] and the scale offset of 5.",
    "Compute a card profile with shelf markings [1, [2]] and the scale offset of 5.",
    "Compute a card profile with shelf markings [1.0, 2] and the scale offset of 5.",
    "Compute a card profile with shelf markings [21] and the scale offset of 5.",
    "Compute a card profile with shelf markings [1, 2, 3, 4, 5] and the scale offset of 5.",
    "Compute a card profile with shelf markings [] and the scale offset of 5.",
    'Compute a card profile with shelf markings "[7, 1, -2]" and the scale offset of 5.',
    "Compute a card profile with warehouse markings [7, 1, -2] and the scale offset of 5.",
    'She said, "Compute a card profile with shelf markings [7, 1, -2] and the scale offset of 5."',
])
def test_no_unaddressed_quoted_out_of_range_or_coerced_list_is_bound(said):
    assert not read_operations(said, catalog())


@pytest.mark.parametrize("series", [
    "1,000", "1 through 4", "11 or 12", "seven or eight", "5, 3 or 9", "7, 3 and roughly 5",
    "one, 1.0 and 9", "seven, three and twenty-one", "one, two, three, four and five",
    "7, 1 and 2. Send them", "7, 1 and 2 or 5", "7 kg, 3 kg", "3.1, 4", "3, -2x", "7, 2 and 9, jk",
])
def test_an_enumeration_must_remain_complete_unambiguous_and_in_bounds(series):
    request = f"Compute a card profile with shelf markings {series} and the scale offset of 5."
    assert not read_operations(request, catalog())
    item, = read_operations("Compute a card profile with the scale offset of 5.", catalog())
    resumed, _, _ = _advance_operation(item, series)
    assert resumed is None or resumed.arguments is None


@pytest.mark.parametrize("series", ["7, 1 and -2", "seven, one, and minus two", "seven, 1 and minus two"])
def test_pending_list_preserves_the_order_of_ordinary_spoken_and_written_values(series):
    item, = read_operations("Compute a card profile with the scale offset of 5.", catalog())
    resumed, answered, gap = _advance_operation(item, series)
    assert resumed and not gap and answered == ["nv"]
    assert resumed.arguments == {"nv": [7, 1, -2], "op": 5}


def test_list_clarification_is_bound_to_the_same_registration_and_known_arguments():
    registrations = catalog()
    request = "Compute a card profile with the scale offset of 5."
    item, = read_operations(request, registrations)
    assert item.pending is not None and item.pending.missing == {"nv"}
    snapshot = continuation_receipt(item.registration, item.pending, "owner-session")
    assert snapshot and snapshot["description_contract"] and snapshot["observed"] == {"op": 5}
    assert continuation_receipt(item.registration, item.pending, "different-session") != snapshot
    resumed, answered, gap = _advance_operation(item, "[7, 1, -2]")
    assert resumed and not gap and answered == ["nv"]
    assert resumed.arguments == {"nv": [7, 1, -2], "op": 5}
    refused, _, gap = _advance_operation(item, "Shelf markings [7, 1, -2] and the scale offset of 6.")
    assert refused is None and "changed" in gap
    assert not read_operations(request, catalog("state_mutation"))


def test_an_empty_list_is_an_explicit_argument_when_the_schema_allows_it():
    from pydantic import create_model

    from core.cognition.described_operation import read_described_arguments

    form = create_model("EmptyAllowed", marks=(list[int], Field(description="The shelf markings.")))
    supplied = read_described_arguments(
        form, "Compute a card profile.",
        "Compute a card profile with the shelf markings [].", "card_profile",
    )
    assert supplied and supplied.pending is None and supplied.arguments == {"marks": []}


@pytest.mark.asyncio
async def test_new_list_documentation_reaches_governed_chat(monkeypatch):
    import json
    from unittest.mock import AsyncMock

    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_capability_inventory, chat_preflight, chat_registered_binding
    from tests.test_chat_binding_clarification import _owned_turn, _registry

    registration = tool()
    _registry(monkeypatch, registration)
    calls = []

    async def execute(name, arguments, **context):
        assert name == registration.name
        assert context["extra_context"]["authorised_effect_scope"] == "pure_compute"
        validated = NewForm.model_validate(arguments, strict=True)
        calls.append(validated.nv)
        return {"ok": True, "effect_verified": True, "message": str(sum(validated.nv) + validated.op)}

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", execute)
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    turn = TurnOutcome()
    with _owned_turn(turn.turn_id), bind_turn(turn):
        response = await chat_registered_binding.run_registered_binding(
            "Compute a card profile with shelf markings [7, 1, -2] and the scale offset of 5.",
        )
    reply = json.loads(response.body)
    assert reply["status"] == "bound_operation_observed" and reply["response"] == "11"
    assert reply["live_turn_contract"]["model_generation_used"] is False
    assert calls == [[7, 1, -2]]
