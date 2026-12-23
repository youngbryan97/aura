"""Whole-utterance meaning, scope ambiguity, and checks at the point of use."""
import json
from unittest.mock import AsyncMock

import pytest

from core.cognition.predicate_reading import (
    ENGINE,
    clarified_predicate,
    read_predicate_question,
    solve_predicate_question,
)
from core.cognition.worked_apart import passes_required_replay
from core.utils.injected_blocks import stamp_runtime_payload

SPOKEN = "ok, so how mny integres from 1 thru 24 are divisble by 4?"
NEGATED = "How many integers from 1 through 24 are not divisible by 4 and 6?"
MIXED = "How many integers from 1 through 20 are odd or divisible by 4 and greater than 12?"
PARTIAL = "how many ints from 1 thru 24 are divisible by?"


@pytest.mark.parametrize(("said", "answer"), [
    ("From 1 through 30, how many integers are divisible by 3 and by 5?", 2),
    ("In the range 10 to 30 inclusive, how many integers are at least 18 but less than 25?", 7),
    ("How many integers from −6 through 9 are even and no greater than 2?", 5),
    ("How many integers from 0 to 10 inclusive are above 10?", 0),
    ("Consider the integers from −6 through 6. How many are multiples of 3 or 2?", 9),
    ("How many ints from 1 thru 20 are (odd or divisible by 4) and greater than 12?", 6),
    ("How many ints from 1 thru 20 are odd or (divisible by 4 and greater than 12)?", 12),
    ("How many integers from 1 through 24 are not (divisible by 4 and divisible by 6)?", 22),
    ("Gimme the count of integers from 1 through 24 that are even.", 12),
    ("integers from 5 thru 22, how many of em are above 6, sorry, I meant 9?", 13),
    ("How many integers from 0 through 8 are fewer than 4?", 4),
    ("How many integers from 0 through 8 are no fewer than 4?", 5),
    ("How many integers from 0 through 8 are up to 4?", 5),
    (SPOKEN, 6),
])
def test_checked_whole_readings(said, answer):
    given = read_predicate_question(said)
    assert given == {"text": said}
    result = solve_predicate_question(given)
    assert result[1] == str(answer)
    evidence = result[3]
    assert evidence["status"] == "proved"
    assert evidence["comparison"]["witness"] is None
    assert passes_required_replay(ENGINE, given, result)
    evidence["interpretations"][0]["predicate"] = "(x < 0)"
    assert not passes_required_replay(ENGINE, given, result)


def test_spelling_recovery_keeps_original_offsets_and_never_edits_comparators():
    proof = solve_predicate_question({"text": SPOKEN})[3]
    assert [(SPOKEN[a:b], correction) for a, b, correction in proof["interpretations"][0]["spelling"]] == [
        ("mny", "many"), ("integres", "integers"), ("divisble", "divisible"),
    ]
    assert SPOKEN[:proof["opening_end"]] == "ok, so "
    for clause in ("at leat 3", "more then 5", "n ot odd"):
        assert read_predicate_question("How many ints from 1 thru 9 are " + clause + "?") is None


@pytest.mark.parametrize(("said", "counts", "witness"), [
    (NEGATED, {22, 16}, 4), (MIXED, {6, 12}, 1),
    ("How many integers between 1 and 10 are even?", {4, 5}, 10),
])
def test_multiple_scopes_need_a_concrete_discriminating_question(said, counts, witness):
    _, _, prompt, receipt = solve_predicate_question({"text": said})
    assert receipt["witness"] == witness and f"include {witness}" in prompt
    assert set(receipt["comparison"]["counts"]) == counts
    assert receipt["status"] == "unresolved" and "result" not in receipt


def test_same_meaning_through_distinct_scopes_is_proved():
    text = "How many integers from 1 through 10 are even and above 2 and below 9?"
    _, answer, _, receipt = solve_predicate_question({"text": text})
    assert answer == "3"
    assert receipt["comparison"]["classes"] == [[0, 1]]


@pytest.mark.parametrize("said", [
    'Mira said "' + SPOKEN + '"', "I'm joking. " + SPOKEN, "> " + SPOKEN,
    "Could somebody explain what “divisible by 4” means?", "What if we asked " + SPOKEN,
    SPOKEN + " and send that number.", "Not " + SPOKEN, "Someone asked me " + NEGATED,
    "How many integers from 5 through 7 are odd or even and then email Mark?",
    "How many integers from 1 thru 20 are about 10?", "How many integers from 1 through 20 are divisible by 0?",
    "How many integers from 1 through 25 are below 2.5?", "How many integers from 1 through 999999999 are odd?",
])
def test_a_mention_or_partial_match_does_not_authorize_a_solution(said):
    assert read_predicate_question(said) is None


def _prior(source):
    return {"session_id": "abc", "exchange_id": "one", "user": source,
            "aura": solve_predicate_question({"text": source})[2]}


def test_only_exact_delivered_question_in_the_active_conversation_can_supply_missing_information():
    original = _prior(NEGATED)
    prior = stamp_runtime_payload(dict(original))
    assert clarified_predicate([original], "include 4", "abc") is None
    assert clarified_predicate([prior], "include 4", "other") is None
    assert clarified_predicate([prior], "include 5", "abc") is None
    assert clarified_predicate([prior], "yes", "abc") is None
    assert clarified_predicate([prior], "exclude 4, then delete it", "abc") is None
    newer = stamp_runtime_payload(dict(original, aura="What do you think?", exchange_id="two"))
    assert clarified_predicate([prior, newer], "include 4", "abc") is None
    for option, answer in (("include 4", "22"), ("exclude 4", "16")):
        packet, digest = clarified_predicate([prior], option, "abc")
        assert digest and solve_predicate_question(json.loads(packet)["inputs"])[1] == answer


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "clarification", "expected"), [
    (PARTIAL, "4", "6"), (MIXED, "include 1", "12"), (NEGATED, "skip 4", "16"),
])
async def test_unresolved_turn_then_checked_owner_clarification(monkeypatch, source, clarification, expected):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_memory_state, chat_preflight
    from interface.routes.chat_floor_analysis import run_explicit_native_problem

    prior = _prior(source)
    logs = AsyncMock()
    recent = AsyncMock(return_value=[stamp_runtime_payload(prior)])
    monkeypatch.setattr(chat_preflight, "_log_exchange", logs)
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", recent)
    for question, complete in ((source, False), (clarification, True)):
        turn = TurnOutcome(origin="user_chat")
        with (bind_turn(turn), bind_turn_evidence_custody(session_id="abc", turn_id=turn.turn_id),
              bind_shared_past_scope(SharedPastScope("abc", "owner", "owner"))):
            response = await run_explicit_native_problem(question)
        body = json.loads(response.body)
        assert body["live_turn_contract"]["semantic_completion_satisfied"] is complete
        assert body["live_turn_contract"]["model_generation_used"] is False
        if complete:
            assert body["response"].startswith(f"**{expected}**")
        else:
            assert body["response"] == prior["aura"]
