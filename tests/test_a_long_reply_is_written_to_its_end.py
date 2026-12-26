"""A reply whose room ran out goes on until she ends it, and what it took to write it proves whose it is.

23 December 2026, 19962b52f, in the first fifty instruction questions: a draft cut at 384 tokens was continued once, cut again at 512 and served
as finished; another was served cut after two pieces of about a thousand; and a corrected reply that went on was called two answers and withheld.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.conversation.continuation import (
    room_to_go_on,
    says_more,
    space_around,
    space_between,
    space_kept,
    stopped_for_room,
)
from tests.test_server_conversation_lane import (
    AsyncCallFixture,
    _bound_live_mind_controls_metadata,
    patch_chat_lane,
)

LINES = [f"Step {n} of the walk goes past the {place}, where the path turns {turn}." for n, (place, turn) in enumerate(
    [(p, t) for p in ("mill", "old bridge", "orchard", "chapel", "quarry", "ferry") for t in ("left", "right")], start=1)]


def _metadata(stop: str) -> dict:
    said = _bound_live_mind_controls_metadata()
    cut = stop == "max_tokens"
    said.update({"reply_generation_incomplete": cut, "reply_generation_stop_reason": stop, "reply_generation_failure_reasons": []})
    said["live_mind_surface_control_receipt"].update({"generation_stop_reason": stop, "surface_quality_gate_passed": True, "surface_quality_gate_reasons": []})
    return said


class _Writes:
    """An engine that gives the next piece each time it is asked; the last piece ends by itself."""

    def __init__(self, pieces: list[str], stops: list[str], resumed: bool = True):
        self.pieces, self.stops, self.contexts, self.times, self.resumed = pieces, stops, [], [], resumed

    async def think(self, _objective, context=None, timeout_s=0.0, **_kwargs):
        at = len(self.contexts)
        self.contexts.append(dict(context or {}))
        self.times.append(timeout_s)
        metadata = _metadata(self.stops[at])
        metadata["live_mind_surface_control_receipt"].update(space_around(self.pieces[at]), continuation_resume_applied=bool(at) and self.resumed)
        return SimpleNamespace(content=self.pieces[at].strip(), metadata=metadata)


async def _asked(monkeypatch, engine, words="Describe the whole walk."):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed", lambda **_kwargs: (True, "ready"))
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    monkeypatch.setattr(chat.ServiceContainer, "get", staticmethod(lambda name, default=None: engine if name == "cognitive_engine" else default))
    trace: dict = {}
    reply = await chat._run_cognitive_engine_chat_turn(
        words, visible_user_message=words, origin="user", timeout_s=60.0, source="desktop_ui", require_engine=True, turn_trace=trace,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"})
    return reply, trace


@pytest.mark.asyncio
async def test_a_reply_cut_for_room_goes_on_until_she_ends_it(monkeypatch):
    pieces = ["\n".join(LINES[:2]), *("\n" + "\n".join(LINES[at:at + 2]) for at in range(2, 12, 2))]
    engine = _Writes(pieces, ["max_tokens"] * 5 + ["eos"])
    reply, trace = await _asked(monkeypatch, engine)
    assert reply.splitlines() == LINES
    assert len(engine.contexts) == 6 and trace["completion_retry_count"] == 5
    assert trace["authored_answer_completion_proven"] is True and not trace.get("completion_incumbent_preserved")
    assert engine.times[-1] > 180, "a reply still being written has the rest of the turn"


@pytest.mark.asyncio
async def test_a_piece_that_reads_as_finished_is_not_when_its_room_ran_out(monkeypatch):
    engine = _Writes(["\n".join(LINES[:3]), "\n" + "\n".join(LINES[3:6]), "\n" + "\n".join(LINES[6:])], ["max_tokens", "max_tokens", "eos"])
    reply, _trace = await _asked(monkeypatch, engine)
    assert reply.splitlines() == LINES


@pytest.mark.asyncio
async def test_a_reply_going_round_is_not_written_for_ever(monkeypatch):
    engine = _Writes(["\n".join(LINES[:4])] + ["\n" + "\n".join(LINES[:4])] * 20, ["max_tokens"] * 21)
    _reply, trace = await _asked(monkeypatch, engine)
    assert len(engine.contexts) <= 4 and trace["completion_incumbent_preserved"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("at", [40, 66, 67, 68, 75, 101])
async def test_wherever_it_is_cut_it_reads_as_it_was_written(monkeypatch, at):
    whole = "\n\n".join(f"{n}. {line}" for n, line in enumerate(LINES[:4], start=1))
    reply, _trace = await _asked(monkeypatch, _Writes([whole[:at], whole[at:]], ["max_tokens", "eos"]))
    assert reply == whole


def test_the_space_at_a_join_is_carried_and_nothing_else_is():
    from core.brain.llm.mlx_client import _sanitize_surface_control_receipt as public

    assert space_around("\nthe end \n\n") == {"space_before": "\n", "space_after": " \n\n"} and space_around("  \n") == {}
    assert space_kept({"space_before": "", "space_after": "words she wrote"}) == {"space_before": ""}
    before, now = {"space_after": ""}, {"space_before": "", "continuation_resume_applied": True}
    assert space_between(before, now) == "" and space_between(before, {**now, "space_before": " "}) == " "
    assert space_between(before, {**now, "continuation_resume_applied": False}) is None and space_between({}, now) is None
    assert public({"space_before": "\n", "space_after": "x"})["space_before"] == "\n"


def test_the_room_doubles_and_a_short_reply_has_the_least_there_is():
    assert room_to_go_on("", 100) == 512 and room_to_go_on("a word", 900) == 900 and room_to_go_on("a word", 5000) == 1024
    written, pieces = 384, 0
    while written < 32_768:
        written, pieces = written + room_to_go_on("x" * 3 * written, 0), pieces + 1
    assert pieces <= 7


def test_what_goes_on_and_what_goes_round():
    first = "\n".join(LINES[:4]) + "\nStep 5 of the"
    assert says_more(first, first + " walk goes past the orchard.\n" + "\n".join(LINES[5:8]))
    assert not says_more(first, first) and not says_more(first, "\n".join(LINES[:2]))
    assert not says_more("\n".join(LINES[:4]), "\n".join(LINES[:4] + LINES[:4]))
    assert stopped_for_room("max_tokens") and not stopped_for_room("eos") and not stopped_for_room(None)


@pytest.mark.parametrize(("pieces", "corrections", "answers", "whose"), [(0, 1, 2, True), (3, 1, 2, True), (3, 1, 3, False), (3, 2, 3, False), (13, 1, 2, False)])
def test_a_corrected_reply_that_went_on_is_one_answer_of_hers(pieces, corrections, answers, whose):
    from interface.routes import chat

    contract = chat._build_live_turn_contract_payload(
        desktop_required=True, request_surface="desktop-ui", lane_status={"conversation_ready": True, "state": "ready"}, response_confidence="high",
        status="cognitive_engine_repair_retry", reply_source="cognitive_engine_repair_retry",
        turn_trace={"cognitive_engine_required": True, "engine_think_invoked": True, "cognitive_engine_reply_accepted": True, "foreground_model_generation_consumed": True,
                    "foreground_model_generation_count": 2 + pieces, "foreground_model_generation_segment_count": 2 + pieces,
                    "foreground_model_generation_transaction_count": answers, "foreground_model_generation_transaction_id": "one-turn",
                    "completion_retry_count": pieces, "repair_retry_attempt_count": corrections, "response_path": "cognitive_engine_repair_retry"})
    assert contract["single_owner_model_generation_proven"] is whose


@pytest.mark.asyncio
async def test_words_that_were_set_aside_leave_the_record_of_the_reply_that_stands(monkeypatch):
    """25 December 2026, e387d3919: a reply she had ended went out marked as cut for room, which was so of a try at a part of it that was
    not joined on. She was asked for that part four times, and each was set aside."""
    whole = "The walk goes past the mill, where the path turns left. It ends at the ferry."
    engine = _Writes([whole] + ["Past the mill the path turns left, and then it goes on and"] * 4, ["eos"] + ["max_tokens"] * 4)
    patch_chat_lane(monkeypatch, "_merge_obligation_completion", lambda reply, _words, _part: str(reply))
    reply, trace = await _asked(monkeypatch, engine, "Describe the walk past the mill. What does the timetable say about the last bus? Which coat is best?")
    assert reply == whole
    assert len(engine.contexts) == 2, "a part whose words were set aside is not asked for again"
    assert trace["live_mind_surface_control_receipt"]["generation_stop_reason"] == "eos"
    assert trace["completion_retry_count"] == 1 and trace["completion_incumbent_preserved"] is True


@pytest.mark.asyncio
async def test_words_that_were_joined_on_bring_their_record(monkeypatch):
    whole = "The walk goes past the mill, where the path turns left."
    engine = _Writes([whole, "The timetable says the last bus leaves at ten, and the coat to take is the"] + ["The timetable says"] * 4, ["eos"] + ["max_tokens"] * 5)
    _reply, trace = await _asked(monkeypatch, engine, "Describe the walk past the mill. What does the timetable say about the last bus?")
    assert trace["live_mind_surface_control_receipt"]["generation_stop_reason"] == "max_tokens"


def _room_given(request, **context):
    """What the worker is handed for a request her gate has 4,000 tokens for."""
    from core.brain.inference_gate_turn_setup import _SetsTheTurnUp
    from core.conversation.response_reliability import requested_output_contract

    contract, handed = requested_output_contract(request), {}
    _, room = _SetsTheTurnUp._generate_with_metadata_sink_turn_executes_something(
        {"brief": "", **context}, None, 4000, handed, contract, True, contract.as_dict() if contract.constrained else None, None)
    return room, handed


def test_a_number_of_sentences_does_not_say_how_much_room_they_take():
    """LIVE 24 and 25 December 2026: three sentences that had to be worked out were held to 288 tokens, and never ended."""
    room, handed = _room_given("Describe the harbour in three sentences of equal length.")
    assert room == 4000 and not handed.get("hard_output_token_ceiling")
    assert handed["requested_output_contract"]["sentence_count"] == 3
    room, handed = _room_given("Describe the harbour in three short sentences.")
    assert room == handed["hard_output_token_ceiling"] == 144


def test_a_reply_cut_at_a_ceiling_does_not_go_on_under_it():
    room, handed = _room_given("Describe the harbour in 40 words.")
    assert room == handed["hard_output_token_ceiling"] < 4000
    room, handed = _room_given("Describe the harbour in 40 words.", user_surface_continuation_partial="The harbour is wide and")
    assert room == 4000 and not handed.get("hard_output_token_ceiling")
    assert handed["requested_output_contract"]["word_max"] == 40
