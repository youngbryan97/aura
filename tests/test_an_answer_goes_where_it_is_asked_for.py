"""What her own solvers settle goes where the request leaves a place for it, and what they cannot settle is left to the rest of her."""
from __future__ import annotations

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from core.cognition.native_problem import read_native_request, work_out_native_problem
from core.conversation.supporting_evidence import (
    complete_supported_reply,
    record_supporting_reply_evidence,
)
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
from core.language.an_answer_in_its_place import in_its_place
from core.language.the_place_for_the_answer import place_for_the_answer, words_before_the_answer
from core.runtime.turn_outcome import TurnOutcome, bind_turn
from interface.routes import chat_floor_analysis

BOXED = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
SQUARE = "Let $f(x) = x^2 + 1$. Find $f(4)$."


def test_the_place_is_the_one_the_request_leaves_open():
    assert place_for_the_answer(SQUARE + BOXED) == "\\boxed{}"
    assert place_for_the_answer("Give it as \\fbox{ }.") == "\\fbox{}"
    assert not place_for_the_answer(SQUARE) and not place_for_the_answer("Show that \\boxed{17} is right.")
    assert not place_for_the_answer("Put the sum in \\fbox{} and the answer in \\boxed{}.")


@pytest.mark.parametrize(("found", "placed"), [
    ("120", "\\boxed{120}"), ("f(11) = 149.", "\\boxed{149}"), ("[4]", "\\boxed{4}"), ("-33/65", "\\boxed{-33/65}"),
    ("\\boxed{4}", ""), ("[4, 5]", None), ("Ann has the red ball.", None), ("", None), ("a = b = 3", None)])
def test_only_a_single_value_can_go_there(found, placed):
    assert in_its_place(SQUARE + BOXED, found) == placed
    assert in_its_place(SQUARE, found) == ""


def _settled(request, asked, found):
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="s", turn_id=turn.turn_id):
        assert record_supporting_reply_evidence(
            request, producer="a procedure", source=asked.rstrip(" .!?"), observed=found, scope="Worked out exactly.", completes_clause=True,
            evidence_roots=(sha256(found.encode()).hexdigest(),))
        return complete_supported_reply(request)


def test_a_settled_reply_ends_in_the_place_it_was_asked_for():
    request = "What is the least common multiple of 8 and 15?"
    assert _settled(request, request, "120") == "120\n\nWorked out exactly."
    whole = request + BOXED
    assert _settled(whole, whole, "120") == "120\n\nWorked out exactly.\n\n\\boxed{120}"
    assert _settled(whole, whole, "It is 120, as both of them divide it.") == ""


async def _answered(request):
    if (notation := read_native_request(request)) is None:
        return None
    return await work_out_native_problem(notation, within_s=20.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("request_", "value"), [
    ("The function $f(x)$ is defined by $f(x)=x^{2}-x$. What is the value of $f(4)$?", "12"),
    ("Define $A\\star B$ as $A\\star B = \\frac{(A+B)}{3}$. What is the value of $(2\\star 10) \\star 5$?", "3")])
async def test_a_definition_that_says_its_name_twice_is_no_circle(request_, value):
    answer = await _answered(request_)
    assert answer is not None and answer.complete and answer.receipt["answer"] == value


@pytest.mark.parametrize("request_", [
    "If $\\cos \\theta = \\frac{2}{3},$ then find $\\cos 2 \\theta.$", "If $A=2+i$ and $S=2+4i$, find $A+S$.",
    "Let $f(x) = f(x) + 1$. Find $f(2)$."])
def test_what_she_cannot_work_out_is_not_taken_from_the_rest_of_her(request_):
    assert read_native_request(request_) is None
    assert read_native_request(request_ + BOXED) is None


@pytest.mark.asyncio
async def test_a_name_keeps_its_small_letter():
    assert (await _answered(SQUARE)).text.startswith("f(4) yielded 17.")


@pytest.mark.asyncio
@pytest.mark.parametrize(("asked", "said"), [(SQUARE, "f(4) yielded 17."), (SQUARE + BOXED, "\\boxed{17}")])
async def test_the_reply_that_is_sent_has_the_answer_in_its_place(monkeypatch, asked, said):
    from core.conversation import our_shared_past
    from interface.routes import chat_inquiry_clarification

    sent = []

    async def deliver(request, output, source, session):
        sent.append(output)
        return json.dumps(output.text)

    monkeypatch.setattr(chat_inquiry_clarification, "_active_owner", lambda *_a, **_k: True)
    monkeypatch.setattr(our_shared_past, "current_shared_past_scope", lambda: SimpleNamespace(session_id="s", principal_id="owner", principal_surface="desktop"))
    monkeypatch.setattr(chat_floor_analysis, "_deliver_source_computation", deliver)
    assert await chat_floor_analysis.run_explicit_native_problem(asked)
    assert sent[0].complete and said in sent[0].text and ("\\boxed" in sent[0].text) == ("\\boxed" in asked)


LEAD = 'Which jar is full?\n(A) the red jar\n(B) the blue jar\n\nUse the prefix "The answer is:" and give only the letter. For example, "The answer is: (a)".'


@pytest.mark.parametrize(("found", "placed"), [
    ("(B) the blue jar.", "The answer is: (B)"), ("(B)", "The answer is: (B)"), ("42", "The answer is: 42"), ("150, 2", "The answer is: 150, 2"),
    ("Omar.", "The answer is: Omar"), ("The blue jar is full.", None), ("(B) the red jar.", None), ("The answer is: (B)", ""), ("", None)])
def test_an_answer_goes_behind_the_words_quoted_for_it(found, placed):
    assert in_its_place(LEAD, found) == placed


def test_the_words_for_it_are_the_ones_shown_with_an_answer():
    assert words_before_the_answer(LEAD) == "The answer is:"
    assert words_before_the_answer('Start your last line with "Total:".') == "Total:"
    assert not words_before_the_answer('Is the caption "Before:" or "After:"?') and not words_before_the_answer('Who said "I am late"?')


def test_a_settled_option_is_given_by_its_letter_where_that_is_asked_for():
    assert _settled(LEAD, LEAD, "(B) the blue jar.") == "(B) the blue jar.\n\nWorked out exactly.\n\nThe answer is: (B)"
