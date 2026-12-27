"""Independently authored tool descriptions and requests, with no tool-specific lessons."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import Field, create_model

from core.cognition.described_operation import read_described_arguments
from core.cognition.operation_requests import read_operations

pytestmark = pytest.mark.usefixtures("grammars_loaded")
_CASES = json.loads((Path(__file__).parent / "fixtures" / "description_binding.json").read_text())


def registration(case, *, name="untaught", effect_scope="pure_compute"):
    form = create_model(
        "NewInput",
        **{key: (str, Field(description=description)) for key, description in case["fields"].items()},
    )
    skill = type("NewComputation", (), {
        "name": name, "description": case["description"], "input_model": form, "effect_scope": effect_scope,
    })
    return SimpleNamespace(name=name, description=skill.description, enabled=True, effect_scope=effect_scope,
                           skill_class=skill, input_model=form, schema_def=form.model_json_schema())


@pytest.mark.parametrize("case", _CASES)
def test_novel_documentation_reaches_the_registered_operation_reader(case):
    meta = registration(case)
    reading = read_operations(case["request"], {meta.name: meta})
    expected = case["expected"]
    if expected is None:
        assert reading == []
        return
    one, = reading
    missing = set(case["fields"]) - expected.keys()
    if missing:
        assert one.arguments is None and one.pending is not None
        assert dict(one.pending.observed) == expected and one.pending.missing == missing
    else:
        assert one.arguments == expected and one.pending is None and one.effect_scope == "pure_compute"


@pytest.mark.parametrize("said", [
    'Prepare a sample with the first label "one" and the first label "two".',
    'Prepare a sample with the first label "one" and the extra label "two".',
    'Prepare a sample with the first label "one" and the second label "two" after tomorrow.',
    'Suppose you prepare a sample with the first label "one" and the second label "two".',
    'Prepare a sample with the first label "one" and the second label "two" if I say yes.',
    'Prepare a sample with "one" or the first label "two".',
    'Prepare a sample with the first label "one" and just ignore the second label "two".',
    'Prepare a sample with the former first label "one" and the second label "two".',
])
def test_no_guessing_of_arguments_or_authority(said):
    case = {"description": "Prepare a sample.", "fields": {"a": "The first label.", "b": "The second label."}}
    meta = registration(case)
    assert read_operations(said, {meta.name: meta}) == []


def test_conflicting_capability_or_descriptions_and_effect_are_not_guessed():
    case = _CASES[0]
    first, second = registration(case, name="first"), registration(case, name="second")
    assert not read_operations(case["request"], {"first": first, "second": second})
    external = registration(case, effect_scope="state_mutation")
    assert not read_operations(case["request"], {external.name: external})

    ambiguous = create_model("Ambiguous", a=(str, Field(description="The owner name.")),
                             b=(str, Field(description="The owner name.")))
    assert read_described_arguments(ambiguous, case["description"], case["request"], "unknown") is None
    qualified = create_model("Qualified", a=(str, Field(description="The name of the owner.")))
    assert read_described_arguments(qualified, case["description"], case["request"], "unknown") is None


def test_numbers_and_counted_nouns_use_the_declared_numeric_types():
    form = create_model(
        "CountForm",
        x=(int, Field(description="The number of copper beads.", ge=0)),
        y=(int, Field(description="The number of glass beads.", ge=1)),
    )
    for said in (
        "Compute a bead index with 12 glass beads and 9 copper beads.",
        "Compute a bead index using the glass beads of 12 and the copper beads of 9.",
    ):
        result = read_described_arguments(form, "Compute a bead index.", said, "beads")
        assert result and result.pending is None and result.arguments == {"x": 9, "y": 12}
    for said in (
        "Compute a bead index with 12 glass beads and 9.5 copper beads.",
        "Compute a bead index with 0 glass beads and 9 copper beads.",
        "Compute a bead index with the glass beads of 12 kg and the copper beads of 9.",
    ):
        assert not read_described_arguments(form, "Compute a bead index.", said, "beads")


@pytest.mark.parametrize("suffix", ['using 6, "aperture", and -2', 'with "aperture" and -2 and 6'])
def test_unnamed_operands_bind_by_the_same_typed_constraints_in_any_order(suffix):
    fields = {
        "v": (int, Field(description="The upper offset.", gt=0)),
        "u": (int, Field(description="The lower offset.", lt=0)),
        "l": (str, Field(description="The component label.")),
    }
    for schema_order in (tuple(fields), tuple(reversed(fields))):
        form = create_model("RegisterInput", **{key: fields[key] for key in schema_order})
        read = read_described_arguments(form, "Compute a lattice profile.", f"Compute a lattice profile {suffix}.", "new_profile")
        assert read is not None and read.pending is None
        assert read.arguments == {"v": 6, "u": -2, "l": "aperture"}


@pytest.mark.parametrize("suffix", [
    'using "aperture" and "beacon" and 6',
    'using "aperture" or -2 and 6',
    'using "aperture" and -2 and 6 after you read the file',
    'using "aperture" and -2',
])
def test_alternatives_incomplete_and_unread_material_cannot_supply_an_operand_group(suffix):
    form = create_model(
        "RegisterInput", a=(str, Field(description="The component label.")),
        b=(int, Field(description="The lower offset.", lt=0)),
        c=(int, Field(description="The upper offset.", gt=0)),
    )
    assert read_described_arguments(form, "Compute a lattice profile.", f"Compute a lattice profile {suffix}.", "new_profile") is None


def test_an_ambiguous_operand_assignment_does_not_adopt_utterance_or_schema_order():
    form = create_model(
        "TwoCoordinates", a=(int, Field(description="The north coordinate.")),
        b=(int, Field(description="The east coordinate.")),
    )
    assert read_described_arguments(form, "Compute a station offset.",
                                    "Compute a station offset using 6 and 9.", "new_offset") is None


def test_the_full_contract_can_reject_a_uniquely_typed_assignment():
    from pydantic import BaseModel, model_validator

    class Offsets(BaseModel):
        x: int = Field(description="The upper offset.", gt=0)
        y: int = Field(description="The lower offset.", lt=0)

        @model_validator(mode="after")
        def symmetric(self):
            if self.x != -self.y:
                raise ValueError("The offsets must be opposite.")
            return self

    assert read_described_arguments(Offsets, "Compute a mirror check.",
                                    "Compute a mirror check using 6 and -3.", "mirror_check") is None


def test_inferred_question_and_continuation_keep_the_current_registration_and_scope():
    from interface.routes.chat_operation_continuation import _advance_operation, continuation_receipt

    case = _CASES[6]
    meta = registration(case)
    reading, = read_operations(case["request"], {meta.name: meta})
    assert reading.pending is not None
    snapshot = continuation_receipt(meta, reading.pending, "owner-session")
    assert snapshot and snapshot["description_contract"] and snapshot["scope"] == "pure_compute"
    assert continuation_receipt(meta, reading.pending, "other-session") != snapshot

    for said in ('"Northern Arc" as the sky region and "7" as the chart number.',
                 'the chart number "7"'):
        completed, answered, failure = _advance_operation(reading, said)
        assert completed and not failure and completed.pending is None
        assert answered == ["nbj"] and completed.arguments == {**case["expected"], "nbj": "7"}
    wrong, _, failure = _advance_operation(reading, 'the sky region "Southern Rim" and the chart number "7"')
    assert wrong is None and failure
    still_open, answered, _ = _advance_operation(reading, 'If I said "7" for the chart number')
    assert still_open and still_open.pending is not None and not answered
    meta.skill_class.description = "Format a star table."
    assert continuation_receipt(meta, reading.pending, "owner-session") != snapshot


@pytest.mark.asyncio
async def test_new_documentation_reaches_chat_dispatch_and_observed_result(monkeypatch):
    from unittest.mock import AsyncMock

    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_capability_inventory, chat_preflight, chat_registered_binding
    from tests.test_chat_binding_clarification import _owned_turn, _registry

    case = _CASES[1]
    meta = registration(case)
    _registry(monkeypatch, meta)
    calls = []

    async def dispatch(name, arguments, **context):
        assert name == meta.name and arguments == case["expected"]
        assert context["extra_context"]["authorised_effect_scope"] == "pure_compute"
        validated = meta.input_model.model_validate(arguments, strict=True)
        calls.append(validated)
        return {"ok": True, "effect_verified": True, "message": f"{validated.vln} / {validated.qfw}"}

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", dispatch)
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    turn = TurnOutcome()
    with _owned_turn(turn.turn_id), bind_turn(turn):
        response = await chat_registered_binding.run_registered_binding(case["request"])
    payload = json.loads(response.body)
    assert payload["status"] == "bound_operation_observed"
    assert payload["response"] == "blue ring / double dash"
    assert payload["live_turn_contract"]["model_generation_used"] is False and len(calls) == 1


@pytest.mark.asyncio
async def test_registered_chat_uses_only_the_forced_bindings_from_current_words(monkeypatch):
    from unittest.mock import AsyncMock

    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_capability_inventory, chat_preflight, chat_registered_binding
    from tests.test_chat_binding_clarification import _owned_turn, _registry

    form = create_model(
        "UnfamiliarCalculation",
        a=(int, Field(description="The ridge height.", ge=1)),
        b=(str, Field(description="The sign code.")),
    )
    description = "Compute a survey profile."
    name = "unknown_profile"
    skill = type("NewComputation", (), {
        "name": name, "description": description, "input_model": form, "effect_scope": "pure_compute",
    })
    meta = SimpleNamespace(name=name, description=description, enabled=True, effect_scope="pure_compute",
                           skill_class=skill, input_model=form, schema_def=form.model_json_schema())
    _registry(monkeypatch, meta)
    dispatch = AsyncMock(return_value={"ok": True, "effect_verified": True, "message": "profile found"})
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", dispatch)
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    turn = TurnOutcome()
    with _owned_turn(turn.turn_id), bind_turn(turn):
        response = await chat_registered_binding.run_registered_binding('Compute a survey profile using "marker H" and 13.')
    payload = json.loads(response.body)
    assert payload["status"] == "bound_operation_observed"
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert dispatch.await_args.args == (name, {"a": 13, "b": "marker H"})
    assert dispatch.await_args.kwargs["extra_context"]["authorised_effect_scope"] == "pure_compute"
