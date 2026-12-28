"""Questions of mathematics are read to their last word and worked out exactly, or left alone. The questions are made up here."""
from __future__ import annotations

import pytest
from sympy import simplify, sympify

from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.mathematics_in_tex import read_tex


def _said(asked: str) -> str | None:
    read = asked_in_numbers(words_of(asked), asked)
    came = read and come_to(read)
    return came[0] if came else None


@pytest.mark.parametrize(("asked", "answer"), [
    ("Add $24_6+31_6$. Express your answer in base 6.", "55_6"),
    (r"Multiply $3\cdot 19$.", "57"),
    ("Multiply $2^3$ by $5$.", "40"),
    ("Multiply $3+4$.", None),
    ("Subtract $25-9$.", "16"),
    (r"Divide $81\div 9$.", "9"),
    (r"Divide $16\div 0$.", None),
    ("Add $5-3$.", None),
    ("Add $2+3$ and $4$.", "9"),
])
def test_operation_in_words_agrees_with_the_outer_operation_in_notation(asked, answer):
    assert _said(asked) == answer


@pytest.mark.parametrize(("text", "answer"), [
    ("Find the terminating decimal expansion of $21/80$.", "0.2625"),
    ("What is the decimal form of $3/125$?", "0.024"),
    ("What is the mixed number form of $25/6$?", r"4\frac{1}{6}"),
    ("Find the decimal expansion of $t$ if $t=19/32$.", "0.59375"),
    ("Find the terminating decimal expansion of $2/7$.", None),
    ("Find the nonterminating decimal expansion of $2/7$.", None),
    ("Find the decimal expansion of $2/7$ as a percent.", None),
])
def test_representation_scopes_to_its_operand_and_preserves_its_output_contract(text, answer):
    assert _said(text) == answer


@pytest.mark.parametrize(("text", "answer"), [
    ("What is the digit in the thousandths place of the decimal equivalent of $7/16$?", "7"),
    ("Find the digit in the tens place of $-987.61$.", "8"),
    ("What is the digit in the hundredths position of $8/9$?", "8"),
    ("What is the 25th digit after the decimal point in the decimal expansion of $2/7$?", "2"),
    ("What is the first digit after the decimal point of $2/7$?", "2"),
    ("What is the second digit after the decimal point of $2/7$?", "8"),
    ("Find the digit in the thousandths place of $1/2$.", "0"),
    ("Find the digit in the ones place when $389$ is written in decimal notation.", "9"),
    ("What is the digit in the thousandths place of $11/32$ in base 2?", None),
])
def test_place_names_compile_to_exact_weights_in_the_stated_representation(text, answer):
    assert _said(text) == answer


@pytest.mark.parametrize(("asked", "said"), [
    ("What is the difference of the squares of 9 and 7?", "32"),
    ("What is the sum of the reciprocals of 3, 4 and 12?", r"\frac{2}{3}"),
    ("What is the product of the cubes of 2 and 5?", "1000"),
    ("What is the sum of the positive factors of 28?", "56"),
    ("How many positive integers less than 100 are divisible by 2, 3 and 5?", "3"),
    ("What is the greatest prime factor of 154?", "11"),
    ("What is the remainder when $7^{20}$ is divided by 5?", "1"),
    ("If $a$ is three times $b$ and $c$ is four times $d$, what is the value of $\\frac{a c}{b d}$?", "12"),
    ("If $(x+1)(x-4)=6$, find the sum of the possible values of $x$.", "3"),
    ("Find the greatest value of $t$ such that $-t^2+9t-14 \\ge 0$.", "7"),
    ("Real numbers $x$ and $y$ satisfy the equation $x^2 + y^2 = 4x - 2y - 5$. What is $x+y$?", "1"),
    ("Solve for $x$: $(x-1)^3=27$", "4"),
    ("Find the solutions to $z^4 = -4.$ Enter the solutions, separated by commas.", "-1 - i, -1 + i, 1 - i, 1 + i"),
    ("Evaluate $(-8)^{5/3}$.", "-32"),
    ("Find all the solutions to \\[\\sqrt[3]{3 - x} + \\sqrt{x - 2} = 1.\\]Enter all the solutions, separated by commas.", "2, 3, 11"),
    ("Find the quotient when $x^3+2x^2-5x+1$ is divided by $x-1$.", "x^{2} + 3 x - 2"),
    ("What is the value of $x$ for which $|2x+7|$ is not positive? Express your answer as a common fraction.", r"- \frac{7}{2}"),
])
def test_it_is_worked_out(asked, said):
    assert _said(asked) == said


@pytest.mark.parametrize("asked, wanted", [
    ("The first and the thirteenth terms of an arithmetic sequence are 7 and 31, respectively. What is the seventh term?", "19"),
    ("An arithmetic sequence has first term 7 and common difference 2. What is the twenty-first term?", "47"),
    ("An arithmetic sequence has first term 7 and common difference 2. What is the twenty first term?", "47"),
    ("Suppose a geometric progression has first term 2 and common ratio 3. Determine the twelfth term.", "354294"),
    ("In an arithmetic sequence, the third term is 15 and the eighth term is 40. What is the thirteenth term?", "65"),
    ("An arithmetic sequence has first term 7 and common difference 2. What are the twenty-first and thirty-first terms?", "47, 67"),
    ("An arithmetic sequence has first term 7 and common difference 2. What is the - twenty-first term?", None),
])
def test_ordinal_roles_and_quantity_agreement_use_the_same_sequence(asked, wanted):
    assert _said(asked) == wanted


@pytest.mark.parametrize("asked", [
    "What is the sum of the purple factors of 28?",
    "How many positive integers less than 100 are liked by everybody?",
    "Find the value of $f(3)$.",
    "A box holds 12 pens. How many pens do 3 boxes and a half hold if one leaks?",
    "Evaluate $\\sum_{n=1}^{\\infty} \\frac{\\sin n}{n^{3} + g(n)}$.",
])
def test_a_word_nothing_here_takes_leaves_the_question_alone(asked):
    assert _said(asked) is None


def test_what_can_be_read_in_two_ways_is_answered_only_where_both_agree():
    # "2, 3 and 5" is one list, and not "by 2 and 3" and then "is 5".
    assert _said("How many positive integers less than 200 are divisible by 2, 3 and 5?") == "6"


def test_unsettled_interpretation_cannot_vote_by_abstaining():
    from sympy import Integer, Symbol

    from core.cognition.what_a_phrase_comes_to import InNumbers
    from core.cognition.words_of_numbers import State

    fixed = State(asked=("value", Integer(7)))
    free = State(asked=("value", Symbol("z")))
    assert come_to(InNumbers((fixed, fixed), "Find $z$."))[0] == "7"
    assert come_to(InNumbers((fixed, free), "Find $z$.")) is None
    assert come_to(InNumbers((free, fixed), "Find $z$.")) is None


def test_a_function_name_and_a_sample_are_different_types_of_range():
    question = "Let $g(t) = t^2 + 3$. What is the range of $g$?"
    readings = asked_in_numbers(words_of(question), question)
    assert readings and all(state.asked[1][0] == "range" for state in readings.ways)
    assert come_to(readings)[0] == r"[3,\infty)"
    assert _said("What is the range of 2, 3 and 11?") == "9"


def test_ambiguity_budget_is_shared_and_overflow_leaves_the_question_open(monkeypatch):
    from core.cognition import what_a_phrase_comes_to as phrase
    from core.cognition.words_of_numbers import State

    monkeypatch.setattr(phrase, "_WAYS", 2)
    monkeypatch.setattr(phrase._Reader, "sentence", lambda self, state: iter((State(asked=("value", 1)),) * 2))
    assert len(asked_in_numbers([[]]).ways) == 2
    assert asked_in_numbers([[], []]) is None


@pytest.mark.parametrize(("tex", "comes_to"), [(r"\frac{3}{4} + \frac14", "1"), (r"2^{10}", "1024"), (r"\sqrt{50}", "5*sqrt(2)"), (r"\binom{6}{2}", "15"), (r"\log_2 32", "5")])
def test_tex_is_read_by_its_own_grammar(tex, comes_to):
    (came,) = read_tex(tex).statements
    assert simplify(came - sympify(comes_to)) == 0


def test_a_question_said_over_again_is_no_answer():
    # Taken by itself, the last line of a longer problem says nothing of its letters.
    assert _said("Find $m + n$.") is None and _said("What is $a + b + c$?") is None
    assert _said("What is $2x + 3x$?") == "5 x"


@pytest.mark.parametrize(("question", "answer"), [
    ("What is the 12th term of the arithmetic sequence 2, 5, 8, 11, ...?", "35"),
    ("The third term of an arithmetic sequence is 9 and the sixth term is 21. What is the first term?", "1"),
    ("An arithmetic sequence has first term 4 and common difference 3. What is the sum of the first eight terms?", "116"),
    ("What is the common ratio of the geometric sequence $5, 10, 20, 40, \\ldots$?", "2"),
    ("The numbers 2, 8 and x form a geometric sequence. What is x?", "32"),
    ("What is the 8th term of the sequence 2, 6, 19, ...?", None),
])
def test_numbers_that_go_on_by_a_rule(question: str, answer: str | None) -> None:
    assert _said(question) == answer


@pytest.mark.parametrize(("question", "answer"), [
    ("What is the domain of the function $f(x) = \\sqrt{x - 4}$?", "[4,\\infty)"),
    ("Let $f(x) = x^2 - 6x + 10$. What is the range of $f$?", "[1,\\infty)"),
    ("What is the range of the function $y = \\frac{x^2 + 3x + 2}{x+1}$?", "(-\\infty,1) \\cup (1,\\infty)"),
    ("The equation $x^2 + 10x + c = 0$ has exactly one real solution. What is $c$?", "25"),
])
def test_what_may_go_in_and_what_comes_out(question: str, answer: str) -> None:
    assert _said(question) == answer


@pytest.mark.parametrize(("question", "answer"), [
    ("A circle has an area of $64\\pi$ square inches. What is its radius?", "8"),
    ("The perimeter of a square is 28 cm. What is its area, in square centimeters?", "49"),
    ("The hypotenuse of a right triangle is 25 and one leg is 7. What is the length of the other leg?", "24"),
    ("Two angles of a triangle measure 35 degrees and 65 degrees. What is the third angle?", "80"),
    ("A box is 2 feet long, 3 feet wide and 7 feet high. What is its volume?", "42"),
    ("The length of a rectangle is three times its width. Its perimeter is 40. What is its area?", "75"),
    ("What is the measure of each interior angle of a regular pentagon?", "108"),
    ("Triangle $ABC$ has sides of length 3, 4 and 5, and triangle $DEF$ has sides of length 5, 12 and 13. "
     "What is the ratio of the area of triangle $ABC$ to the area of triangle $DEF$?", "\\frac{1}{5}"),
    # Feet and inches in one question are not one unit, and nothing is said of a figure too little is told of.
    ("A rectangle is 3 feet wide and 48 inches long. What is its area?", None),
    ("A rectangle has a length of 8. What is its area?", None),
])
def test_figures_and_their_measures(question: str, answer: str | None) -> None:
    assert _said(question) == answer


def test_a_reader_of_the_whole_field_takes_no_request_from_her_other_routes():
    """"Let a # b = 2a + b" defines something, and her way for definitions takes it. What none of her specialists is made for is left to
    the rest of her, and goes to this reader only where it is asked for by name."""
    import json

    from core.cognition.native_problem import read_native_request

    assert json.loads(read_native_request("Let $a # b = 2 * a + b$. What is $5 # 3$?"))["backend"] == "definitions"
    asked = "What is the greatest common divisor of 36 and 60?"
    assert read_native_request(asked) is None
    assert json.loads(read_native_request(asked, of_a_whole_field=True))["backend"] == "mathematics in words"


@pytest.mark.asyncio
@pytest.mark.parametrize(("asked", "reply"), [
    ("What is the greatest common divisor of 36 and 60?", "12."),
    # It has no answer, and nothing is noted that would keep the rest of her from saying so.
    ("Let $f(x) = f(x) + 1$. Find $f(2)$.", ""),
    # What somebody else is said to have asked is not asked of her.
    ('Her note says "What is the greatest common divisor of 36 and 60?"', ""),
])
async def test_in_a_turn_only_what_it_finishes_is_kept(monkeypatch, asked, reply):
    from core.conversation.supporting_evidence import has_supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_supporting_evidence as support

    # What is kept is asked here, not how fast this machine is while other tests run on it.
    monkeypatch.setattr(support, "time_for_supporting_read", lambda _most: 60.0)
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="s", turn_id=turn.turn_id):
        await support._keep_what_a_reader_of_the_field_works_out(asked)
        assert support.complete_supported_reply(asked).split("\n")[0] == reply
        assert has_supporting_reply_evidence() is bool(reply)
