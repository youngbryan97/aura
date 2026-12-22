"""What her engines can settle is settled before a word of the reply is written, and only what they settled is taken out."""
from __future__ import annotations

import asyncio

import pytest

from core.cognition.settled_from_the_words import (
    Reader,
    asks_nothing_else,
    seating_worked_out,
    settled_parts,
)

TABLE = (
    "Six people sit around a round table: Nadia, Omar, Petra, Quinn, Rosa and Sven. Nadia sits directly opposite Omar. "
    "Petra sits immediately to the left of Nadia. Quinn sits next to Omar. Rosa does not sit next to Nadia. "
)
RULE = "If 1 2 3 4 becomes 2 3 4 1 and 5 6 7 8 becomes 6 7 8 5, what does 9 3 1 7 become?"


@pytest.fixture(autouse=True)
def _her_own_state(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))


def test_a_question_is_settled_with_the_statements_it_rests_on():
    part, = settled_parts(TABLE + "Who sits next to Sven?")
    assert part.asked == "Who sits next to Sven" and len(part.premises) == 5
    assert "Nadia, Quinn" in part.answer and "Nadia, Rosa" in part.answer


def test_each_question_is_settled_by_itself():
    first, second = settled_parts(TABLE + "Who sits next to Sven? Who sits opposite Petra?")
    assert (first.asked, second.asked) == ("Who sits next to Sven", "Who sits opposite Petra")


@pytest.mark.parametrize("clue", [
    "Quinn is allergic to whoever sits opposite Rosa.",
    "Sven will only sit where he can see the door.",
])
def test_a_clue_the_engine_cannot_read_settles_nothing(clue):
    assert settled_parts(TABLE + clue + " Who sits next to Sven?") == ()
    assert seating_worked_out(TABLE + clue + " Who sits next to Sven?") == ""


def test_a_statement_about_something_else_is_left_in_the_request():
    request = TABLE + "I'm planning my mother's birthday. Who sits next to Sven? What should I cook?"
    part, = settled_parts(request)
    assert "I'm planning my mother's birthday" not in part.premises
    assert not asks_nothing_else(request, [part])


def test_whoever_is_directly_left_or_right_at_a_round_table_is_read():
    row = "Five people sit around a round table: Ana, Ben, Cal, Dee and Eli. Ana sits immediately to the left of Ben. "
    more = "Cal sits immediately to the right of Ben. Dee sits next to Ana. Who sits next to Eli?"
    part, = settled_parts(row + more)
    assert "Cal" in part.answer and "Dee" in part.answer and "not settled" not in part.answer


def test_another_request_joined_to_the_question_stays_open():
    request = RULE[:-1] + ", and can you write me a verse about rain?"
    part, = settled_parts(request)
    assert request[slice(*part.span)] == part.asked == RULE[:-1]
    assert not asks_nothing_else(request, [part])
    alone, = settled_parts(RULE)
    assert asks_nothing_else(RULE, [alone])


def test_an_ordinary_remark_is_no_problem():
    assert settled_parts("I sat next to Omar at the wedding and it was lovely.") == ()


def test_two_engines_that_differ_leave_the_question_open():
    def engine(said):
        return Reader(said, lambda text: "sum" if "sum" in text else None, lambda _: (), lambda _: said, "As given.")

    asked = "What is the sum of my shopping?"
    assert [part.answer for part in settled_parts(asked, [engine("nine"), engine("nine")])] == ["nine"]
    assert settled_parts(asked, [engine("nine"), engine("ten")]) == ()


def test_a_denial_the_engine_passed_over_settles_nothing():
    blind = Reader("blind", lambda text: "sum" if "sum" in text else None, lambda _: (), lambda _: "nine", "As given.")
    assert settled_parts("What is the sum that I did not pay?", [blind]) == ()


def _turn(request, reply=""):
    from core.conversation.supporting_evidence import (
        complete_supported_reply,
        source_findings_for_delivery,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_served_answers import (
        _serve_positional_solution,
        _serve_worked_out_sequence,
    )
    from interface.routes.chat_supporting_evidence import record_computational_support

    async def go():
        turn = TurnOutcome(origin="user_chat")
        with bind_turn(turn), bind_turn_evidence_custody(session_id="table", turn_id=turn.turn_id):
            await record_computational_support(request)
            whole = complete_supported_reply(request)
            written, _packet = source_findings_for_delivery(request, reply)
            return whole, _serve_worked_out_sequence(request, _serve_positional_solution(request, written))

    return asyncio.run(go())


@pytest.mark.parametrize(("request_", "holds"), [(TABLE + "Who sits next to Sven?", "Nadia, Quinn"), (RULE, "[3, 1, 7, 9]")])
def test_a_request_settled_whole_needs_no_draft(request_, holds):
    whole, _ = _turn(request_)
    assert holds in whole


def test_the_settled_part_and_what_was_written_for_the_rest_both_arrive():
    verse = "Grey drums the slate at dawn,\nthe gutters hum along."
    whole, delivered = _turn(RULE + " Also, write me a two-line verse about rain.", verse)
    assert whole == ""
    assert "[3, 1, 7, 9]" in delivered and delivered.endswith(verse)


def test_the_late_route_keeps_what_was_written_for_the_rest():
    from interface.routes.chat_served_answers import _serve_worked_out_sequence

    verse = "Grey drums the slate at dawn."
    served = _serve_worked_out_sequence(RULE + " Also, write me a verse about rain.", verse)
    assert "[3, 1, 7, 9]" in served and served.endswith(verse)
    assert verse not in _serve_worked_out_sequence(RULE, "It becomes 7 1 3 9.")
