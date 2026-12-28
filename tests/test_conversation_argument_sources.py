"""A fresh directive can use a fact from a verified earlier turn."""
from hashlib import sha256
from typing import Annotated

import pytest
from pydantic import create_model

from core.cognition.references_in_requests import request_reference
from core.conversation.delivered_history import dialogue_binding
from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.conversation.rolling_dialogue import admitted_dialogue
from core.runtime.argument_types import ArgumentType
from core.runtime.what_is_wanted import Wanted
from core.utils.injected_blocks import stamp_runtime_payload
from interface.routes.chat_request_reading import _read_parts
from tools.replay_fresh_set import made_up

pytestmark = pytest.mark.usefixtures("grammars_loaded")
SESSION, PRINCIPAL, SURFACE = "thread", "owner-id", "owner"


def _exchange(index, user, answer="Acknowledged.", *, session=SESSION):
    digest = sha256(answer.encode()).hexdigest()
    turn = f"turn-{index}"
    return stamp_runtime_payload(dict(
        session_id=session, principal_id=PRINCIPAL, principal_surface=SURFACE,
        user=user, aura=answer, exchange_id=f"exchange-{index}", delivery_turn_id=turn,
        opened_at=100 + 2 * index, timestamp=101 + 2 * index, delivered_response_sha256=digest,
        dialogue_binding=dialogue_binding(session, PRINCIPAL, SURFACE, user, turn, digest),
    ))


def _window(*exchanges):
    with bind_shared_past_scope(SharedPastScope(SESSION, PRINCIPAL, SURFACE, admitted_at=111.0)):
        return admitted_dialogue(exchanges, SESSION, "current-turn")


def _tool(name="opaque", effect="read_only"):
    skill = made_up(dict(name=name, wanted="Someone wants to inspect a serial number.", inputs={
        "code": dict(kind="words", question="Which serial number?", needed=True),
    }))
    skill.effect_scope = effect
    return skill


def _read(text, window, *skills):
    mention = request_reference(text)
    assert mention is not None
    offered = {one.name: one for one in skills or (_tool(),)}
    parts = _read_parts(text, offered, across_turns=(mention, window))
    return parts[0].readings[0][0] if parts and parts[0].readings else None


def test_argument_keeps_exact_source_and_current_mention_spans():
    source = 'Serial number: "EAST-4".'
    said = "Could you inspect that serial number?"
    operation = _read(said, _window(_exchange(1, source), _exchange(2, "Thanks.")))
    assert operation.arguments == {"code": "EAST-4"}
    receipt, = operation.argument_sources
    assert (receipt.field, receipt.turn_id) == ("code", "turn-1")
    assert source[slice(*receipt.source_span)] == '"EAST-4"'
    assert said[slice(*receipt.mention_span)] == "that serial number"
    assert receipt.text_sha256 == sha256(source.encode()).hexdigest()


def test_ordinal_refers_to_the_ordered_list_in_one_turn():
    source = 'Serial numbers: "R-1", "B-0", and "N-2".'
    read = _read("Inspect the second one.", _window(_exchange(1, source)))
    assert read.arguments == {"code": "B-0"}
    location, = read.argument_sources
    assert source[slice(*location.source_span)] == '"B-0"'


def test_a_web_address_preserves_its_literal_type_across_turns():
    tool = _tool()
    model = create_model("InspectURL", url=(Annotated[str | None, ArgumentType.WEB_ADDRESS], None))
    model.wanted = {"": Wanted("Someone wants to inspect an address.", ("url",))}
    model.asked_for = {"url": "Which address?"}
    tool.input_model = model
    source = "Address: https://example.com/a."
    result = _read("Inspect that address.", _window(_exchange(1, source)), tool)
    assert result.arguments == {"url": "https://example.com/a"}
    receipt, = result.argument_sources
    assert source[slice(*receipt.source_span)] == "https://example.com/a"


def _batch_tool():
    return made_up(dict(name="batch-checker", wanted="Someone wants to inspect a sample batch.", inputs={
        "code": dict(kind="words", question="Which serial number?", needed=True),
        "vials": dict(kind="whole number", question="How many vials?", needed=True),
    }))


@pytest.mark.parametrize("said", [
    "Inspect the sample batch with 5 vials and that serial number.",
    "Could you inspect a sample batch with that serial number and 5 vials?",
])
def test_current_literals_and_a_past_field_bind_to_different_roles(said):
    source = 'Serial number: "F-17".'
    binding = _read(said, _window(_exchange(1, source)), _batch_tool())
    assert binding.arguments == {"code": "F-17", "vials": 5}
    receipt, = binding.argument_sources
    assert receipt.field == "code" and source[slice(*receipt.source_span)] == '"F-17"'
    assert said[slice(*receipt.mention_span)] == "that serial number"


def test_complete_but_competing_field_mentions_leave_the_binding_open():
    source = _window(_exchange(1, 'Serial number: "F-17".'))
    said = 'Inspect the sample batch with serial number "F-18", that serial number, and 5 vials.'
    assert _read(said, source, _batch_tool()) is None


def test_an_incomplete_binding_does_not_send_a_borrowed_value_into_clarification():
    source = _window(_exchange(1, 'Serial number: "F-17".'))
    binding = _read("Inspect the sample batch with that serial number.", source, _batch_tool())
    assert binding.arguments is None and binding.pending.missing == {"code", "vials"}
    assert binding.argument_sources == ()


@pytest.mark.parametrize("turns", [
    (_exchange(1, 'Serial numbers: "R-1" and "B-0".'),),
    (_exchange(1, 'Serial number: "R-1".'), _exchange(2, 'Serial number: "B-0".')),
    (_exchange(1, "Nothing specified.", 'Serial number: "R-1".'),),
    (_exchange(1, 'Serial number: "R-1".', session="another-thread"),),
    (_exchange(1, 'If the serial number is "R-1", verify the checksum.'),),
    (_exchange(1, 'Serial number: "R-1". Do another job first.'),),
    (_exchange(1, 'Serial number: "R-1".'), _exchange(2, "The serial number above is obsolete.")),
])
def test_ambiguous_external_or_incomplete_sources_leave_a_typed_gap(turns):
    reading = _read("Inspect that serial number.", _window(*turns))
    assert reading.arguments is None and reading.pending.missing == {"code"}
    assert reading.argument_sources == ()


@pytest.mark.parametrize("said", [
    "That serial number.", "Could they inspect that serial number?",
    "Do not inspect that serial number.", 'She said "Inspect that serial number."',
    "Could you possibly inspect that serial number yesterday?",
])
def test_a_previous_turn_cannot_supply_the_current_directive(said):
    assert request_reference(said) is None


def test_unsupported_effect_and_competing_goals_do_not_dispatch():
    source = _window(_exchange(1, 'Serial number: "R-1".'))
    said = "Inspect that serial number."
    assert _read(said, source, _tool(effect="write_local")) is None
    assert _read(said, source, _tool("t1"), _tool("t2")) is None


@pytest.mark.asyncio
async def test_registered_route_uses_scoped_transcript_and_preserves_source_at_handoff(monkeypatch):
    from core.cognition import invoking_herself
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_memory_state, chat_registered_binding

    said, tool = "Inspect that serial number.", _tool()

    async def history(**options):
        assert options["session_id"] == SESSION and options["allow_cross_session"] is False
        return [_exchange(1, 'Serial number: "F-17".')]

    async def run(text, *, readings):
        assert text == said
        one, = readings
        assert one.arguments == {"code": "F-17"} and one.argument_sources[0].turn_id == "turn-1"
        return "handed off"

    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda: {tool.name: tool})
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", history)
    monkeypatch.setattr(chat_registered_binding, "run_bound_operation", run)
    turn = TurnOutcome("conversation-source-test")
    with (bind_turn(turn), bind_turn_evidence_custody(session_id=SESSION, turn_id=turn.turn_id),
          bind_shared_past_scope(SharedPastScope(SESSION, PRINCIPAL, SURFACE, admitted_at=111.0))):
        assert await chat_registered_binding.run_registered_binding(said) == "handed off"
