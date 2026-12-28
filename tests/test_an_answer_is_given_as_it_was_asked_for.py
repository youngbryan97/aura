"""What says only how an answer is to be given is no part of the problem, and a part of her that has the answer gives it itself."""
from __future__ import annotations

import pytest

from core.cognition.settled_from_the_words import asks_nothing_else, settled_parts
from core.conversation.supporting_evidence import (
    complete_supported_reply,
    record_supporting_reply_evidence,
)
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
from core.language.how_an_answer_is_to_be_given import (
    fits_what_is_wanted,
    how_it_is_to_be_given,
    without_how_it_is_given,
)
from core.runtime.turn_outcome import TurnOutcome, bind_turn
from interface.routes.chat_supporting_evidence import record_computational_support

LIARS = ("In this question, assume each person either always tells the truth or always lies. Ada says Ben lies. Ben says Cleo tells the truth. "
         "Cleo tells the truth.")
PATH = ("You are on a round path of 7 connected stones. At the start, you are on the stone at the top of the path, where you find a kettle. "
        "Moving in a clockwise direction from the kettle, the things on the path are a drum, a violin, a lamp, a candle, a spoon, and a mirror. "
        "Starting from the kettle, you move around the ring by 2 steps in a clockwise direction.")
HOW = 'Reason step by step, and when you provide the final answer, use the prefix "My answer:" and give it directly, with no formatting.'


@pytest.mark.parametrize(("said", "kinds"), [
    ("Your answer should be a list of two words, yes or no (for example, yes, no).", ("list",)), ("Answer with just the integer.", ("integer",)),
    ("Your final answer must be in number form.", ("number",)), ("Express your answer as a common fraction.", ("fraction",)),
    ("Give only the letter of the option.", ("letter",)), ("Give only the letter.", ("letter",)), ("Reply with one word.", ("word",)),
    ("Your final answer must be only the object name.", ("name",)), (HOW, ()), ("Please reason step by step, and put your final answer within \\boxed{}.", ())])
def test_a_sentence_on_how_to_give_the_answer_is_known(said, kinds):
    way, = how_it_is_to_be_given(f"What is six times seven? {said}")
    assert way.kinds == kinds


@pytest.mark.parametrize("said", [
    "Give the number of sheep.", "Give only the number of sheep.", "Write your answer as a poem.", "Reply in French.", "Explain your answer.",
    "Your answer should explain why.", "Check your answer.", "Rosa gives the answer to Ben.", "Think about the sheep.", "Compute A + B.",
    "The solution must be in a flask.", "Your answer must be a list of three reasons.", "Round your answer to two decimal places.",
    'If you saw nothing there, your answer must be "unknown".', 'Write "No" if there are no mistakes.'])
def test_what_asks_for_more_is_left_to_be_read(said):
    assert how_it_is_to_be_given(f"What is six times seven? {said}") == ()


def test_every_other_word_stays_where_it_was():
    request = "What is 6 times 7? Answer with just the integer.\nIs it even?"
    plain = without_how_it_is_given(request)
    assert len(plain) == len(request) and "integer" not in plain and plain.index("Is it even") == request.index("Is it even")


@pytest.mark.parametrize(("short", "fits"), [("yes, no", True), ("yes, maybe", False), ("yes", False)])
def test_an_answer_is_what_the_request_names(short, fits):
    request = "Do Ada and Ben lie? Your answer should be a list of two words separated by commas. Each of them must be either yes or no."
    assert fits_what_is_wanted(request, short) is fits


@pytest.mark.parametrize(("asked", "short", "fits"), [
    ("fraction", "\\frac{17}{6}", True), ("fraction", "- \\frac{1}{2}", True), ("fraction", "2.5", False), ("decimal", "5.5", True), ("decimal", "11/2", False),
    ("integer", "-52", True), ("integer", "5.5", False), ("number", "\\frac{11}{2}", True), ("number", "unknown", False)])
def test_a_number_is_written_the_way_asked_for(asked, short, fits):
    assert fits_what_is_wanted(f"What is half of eleven? Give your answer as {'an' if asked == 'integer' else 'a'} {asked}.", short) is fits


@pytest.mark.parametrize(("hoped", "chance"), [
    ("the red coin and the green coin come up the same", "1/2"), ("they all come up the same", "1/4"), ("the red coin and the blue coin both come up heads", "1/4"),
    ("the red coin and the euro come up the same", None)])
def test_what_is_hoped_of_two_coins_is_not_hoped_of_the_third(hoped, chance):
    parts = settled_parts(f"We flip three coins: a red coin, a blue coin and a green coin. What is the probability that {hoped}?")
    assert [part.answer.rstrip(".") for part in parts] == ([chance] if chance else [])


@pytest.mark.parametrize(("thrown", "hoped", "chance"), [
    ("Three standard, six-faced dice are rolled.", "the sum is 9", "25/216"), ("A pair of fair dice is rolled.", "the sum is 7", "1/6"),
    ("Two fair 8-sided dice are rolled.", "the total is 5", "1/16"), ("A fair die is rolled.", "the number is even", "1/2"),
    ("Dice are rolled.", "the sum is 9", None), ("Several fair coins are flipped.", "they all come up the same", None)])
def test_as_many_are_thrown_as_the_text_says(thrown, hoped, chance):
    assert [part.answer.rstrip(".") for part in settled_parts(f"{thrown} What is the probability that {hoped}?")] == ([chance] if chance else [])


def test_a_list_with_one_word_in_it_is_a_list():
    request = "On which days of the week could it be? Your answer should be an ordered list (for example, [answer1, answer2])."
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="s", turn_id=turn.turn_id):
        record_supporting_reply_evidence(request, producer="the calendar", source=request.rstrip("."), observed="[monday]", scope="Worked out in order.",
                                         completes_clause=True, evidence_roots=("a" * 64,))
        assert complete_supported_reply(request).startswith("[monday]")


async def _reply_with_no_model(request):
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="s", turn_id=turn.turn_id):
        await record_computational_support(request)
        return complete_supported_reply(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(("problem", "last"), [
    (f"{LIARS} Do Ada, Ben, and Cleo tell the truth?", "My answer: no, yes, yes"),
    (f"{PATH} What will you find?", "My answer: violin"),
    ("Consider the following new operations:\n\n$a # b$ equals $a - b$ if $a > b$ and $a + b$ otherwise.\n\nLet A = (7 # 2)\nLet B = (3 # 9)\nCompute A * B.", "My answer: 60"),
])
async def test_an_answer_of_hers_goes_out_as_it_was_asked_for(problem, last):
    reply = await _reply_with_no_model(f"{problem}\n\n{HOW}")
    assert reply.splitlines()[-1] == last


@pytest.mark.asyncio
@pytest.mark.parametrize(("asked", "boxed"), [
    ("Factor $12x^5-30x^{8}$.", "\\boxed{- 6 x^{5} \\left(5 x^{3} - 2\\right)}"), ("Simplify $\\sqrt{72}$.", "\\boxed{6 \\sqrt{2}}"),
    ("Solve $x^2-5x+6=0$ for $x$.", "\\boxed{2, 3}"), ("Expand $(x+3)(2x-1)$.", "\\boxed{2 x^{2} + 5 x - 3}")])
async def test_an_exact_result_of_several_signs_goes_in_the_place_left_for_it(asked, boxed):
    reply = await _reply_with_no_model(f"{asked}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.")
    assert reply.splitlines()[-1] == boxed


TRADES = ("Three friends each bring a kite: Ines has the red kite, Omar has the blue kite, and Petra has the green kite. Omar and Petra swap kites. "
          "At the end, Omar has the\nOptions:\n(A) red kite\n(B) blue kite\n(C) green kite")


@pytest.mark.asyncio
async def test_an_option_told_of_in_a_sentence_is_given_by_its_letter():
    reply = await _reply_with_no_model(f"{TRADES}\n\nPlease give your final answer using the prefix \"The answer is:\". Give only the letter of the option.")
    assert reply.splitlines()[-1] == "The answer is: (C)"


def test_an_answer_that_cannot_be_put_as_asked_does_not_stop_one_that_can():
    request = f"{TRADES}\n\nAnswer with the letter only."
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="s", turn_id=turn.turn_id):
        record_supporting_reply_evidence(request, producer="one part", source=TRADES, observed="Omar ends with the last of the three kites.", scope="Followed in order.",
                                         completes_clause=True, source_span=(0, len(TRADES)), one_of=1, evidence_roots=("b" * 64,))
        assert not complete_supported_reply(request)
        record_supporting_reply_evidence(request, producer="another part", source=request.rstrip("."), observed="(C)", scope="Proven on its kind.",
                                         completes_clause=True, source_span=(0, len(request) - 1), evidence_roots=("c" * 64,))
        assert complete_supported_reply(request).startswith("(C)")


@pytest.mark.asyncio
@pytest.mark.parametrize(("asked", "last"), [
    ("If $x^2+x+4 = y - 4$ and $x = 3$, what is the value of $y$?", "\\boxed{20}"), ("If $a = 4$ and $b = a^2 - 1$, what is $b$?", "\\boxed{15}"),
    ("Find the product of $1011_2$ and $11_2$. Express your answer in base $2$.", r"\boxed{100001_2}"),
    ("Find the product of $1011_2$ and $11_2$. Express your answer in base two.", r"\boxed{100001_2}"),
    ("Find the product of $1011_2$ and $11_2$. Express your answer in base one.", None),
    ("Find the product of $1011_2$ and $11_2$. Express your answer in an unspecified base.", None)])
async def test_two_parts_with_one_answer_agree_and_a_number_is_not_given_in_another_base(asked, last):
    reply = await _reply_with_no_model(f"{asked}\n\nPlease put your final answer within \\boxed{{}}.")
    assert (reply.splitlines() or [None])[-1] == last


@pytest.mark.asyncio
async def test_what_is_asked_besides_is_left_to_the_rest_of_her():
    asked = f"{LIARS} Do Ada, Ben, and Cleo tell the truth?"
    assert await _reply_with_no_model(asked)
    assert not await _reply_with_no_model(f"{asked} Write a short poem about honesty.")
    assert not await _reply_with_no_model(f"{asked} Write your answer as a poem.")


def test_a_sentence_that_leads_in_asks_nothing():
    facts = "\n\n$a # b$ equals $a - b$ if $a > b$ and $a + b$ otherwise.\n\nCompute 7 # 2."
    leads_in = f"Consider the following new operations:{facts}"
    assert (parts := settled_parts(leads_in)) and asks_nothing_else(leads_in, parts)
    asks = f"Write a poem about the following new operations:{facts}"
    assert not asks_nothing_else(asks, settled_parts(asks))


VISIT = ("I am in Marlow at 9:00 and want to meet as many friends as I can today. It takes 20 minutes to walk from Marlow to Hatch and 15 minutes from "
         "Hatch to Marlow. Ida will be in Hatch from 9:30 to 11:00. I would like to meet Ida for at least 30 minutes.")


@pytest.mark.parametrize(("said", "first"), [
    ("Your response should start with 'PLAN:'.", "PLAN:"), ('Begin your answer with "Result".', "Result"), ("Start your reply with the word 'Total'.", "Total"),
    ("Your reply should not start with 'Sure'.", None), ("If you agree, start your answer with 'Yes'.", None), ("The story should start with 'Once'.", None),
    ("Every line should begin with '-'.", None), ("End your response with 'DONE'.", None)])
def test_the_words_a_reply_is_to_begin_with_are_known(said, first):
    assert [way.first for way in how_it_is_to_be_given(f"What is six times seven? {said}")] == ([first] if first else [])


@pytest.mark.parametrize(("said", "observed", "short", "reply"), [
    ("Start your reply with 'PLAN:'.", "Go to the mill. Then wait for Ann.", "", "PLAN: Go to the mill. Then wait for Ann.\n\nEvery way was tried."),
    ("Start your reply with 'Total'.", "42", "", "Total 42\n\nEvery way was tried."),
    ("Start your reply with 'Total:'.", "42", "", "Total: 42\n\nEvery way was tried."),
    ("Start your reply with 'Sum:' and put the answer within \\boxed{}.", "42", "", "Sum: 42\n\nEvery way was tried.\n\n\\boxed{42}"),
    ('Finish with "The answer is:" and the answer.', "Go to the mill. Then wait for Ann.", "", "")])
def test_a_settled_reply_begins_as_it_is_asked_to(said, observed, short, reply):
    asked = "What is to be done"
    request = f"{asked}? {said}"
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="s", turn_id=turn.turn_id):
        record_supporting_reply_evidence(request, producer="a planner", source=asked, observed=observed, scope="Every way was tried.", completes_clause=True,
                                         source_span=(0, len(asked)), evidence_roots=("d" * 64,))
        assert complete_supported_reply(request) == reply


@pytest.mark.asyncio
async def test_a_plan_of_several_sentences_goes_out_behind_the_words_asked_for():
    reply = await _reply_with_no_model(f"{VISIT}\n\nYour response should start with 'SOLUTION:'.")
    assert reply.startswith("SOLUTION: You start at Marlow at 9:00AM.") and "You meet Ida for 30 minutes from 9:30AM to 10:00AM." in reply
