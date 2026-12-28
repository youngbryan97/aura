"""Follow the exact answer vector, including earlier questions and definedness."""
from dataclasses import replace

import pytest
import sympy as sp

from core.cognition.mathematics_asked import read_mathematics, work_out_mathematics
from core.cognition.polynomial_domain import defined_on_every_solution
from core.cognition.what_a_phrase_comes_to import InNumbers, asked_in_numbers, come_to, words_of
from core.cognition.words_of_numbers import State

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def result(text):
    read = asked_in_numbers(words_of(text), text)
    answer = read and come_to(read)
    return answer and answer[0]


@pytest.mark.parametrize("text, outputs", [
    ("Find $2+3$. Find $7+9$.", ["5", "16"]),
    ("Let $x=4$. What is $x^2$? What is $x^3$?", ["16", "64"]),
    ("What is $3+4$? And $11+9$?", ["7", "20"]),
    ("Find $2+3$ and find $7+8$.", ["5", "15"]),
    ("Let $x=5$. Find $x^2$. What is $x^3$? And $x+7$?", ["25", "125", "12"]),
    ("The sum of two consecutive even integers is 46. What is the smaller number? "
     "What is the larger number?", ["22", "24"]),
    ("What is the greatest common divisor of 24 and 18? What is the product of 2 and 9?", ["6", "18"]),
    ("Find $3/4$. Express your answer as a decimal. Find $3/4$.", ["0.75", r"\frac{3}{4}"]),
])
def test_every_question_in_order_with_its_own_output_type(text, outputs):
    inputs = read_mathematics(text)
    assert inputs
    assert work_out_mathematics(inputs)[1].splitlines() == [f"{i}. {v}" for i, v in enumerate(outputs, 1)]


@pytest.mark.parametrize("text, outputs", [
    ("If $x=3$, what is $x^2$? If $x=4$, what is $x^2$?", (9, 16)),
    ("Find $x^2$ when $x=3$ and find $x^2$ when $x=4$.", (9, 16)),
    ("Find $x^2$ where $x=3$. Given $x=4$, evaluate $x^2$.", (9, 16)),
    ("If $x=3$, what is $x^2$? And $x^3$?", (9, 27)),
    ("Let $y=2$. If $x=3$, what is $x+y$? If $x=4$, what is $x+y$?", (5, 6)),
    ("If $x=4$, what is $x^2/x$? If $x=0$, what is $x^2$?", (4, 0)),
    ("If $x=0$, what is $x^2$? If $x=4$, what is $x^2/x$?", (0, 4)),
])
def test_conditional_questions_share_declarations_and_keep_local_facts(text, outputs):
    assert result(text) == "\n".join(f"{i}. {value}" for i, value in enumerate(outputs, 1))


@pytest.mark.parametrize("text, expected", [
    ("Find $x/3$ as a decimal, given $x=9/2$.", "1.5"),
    ("Find $x/3$ given $x=9/2$, as a decimal.", "1.5"),
    ("Find $x+5$, provided that $x=6$, as a decimal.", "11"),
    ("As a decimal, what is $x/3$ when $x=9/2$?", "1.5"),
    ("Find $x+y$ such that $x=5$ and $y=9$.", "14"),
    ("Find the smallest positive integer $m$ such that $m>8$.", "9"),
    ("How many positive integers $n$ such that $n<7$ are even?", "3"),
    ("Find $p+1$ as a decimal if $p=1/4$. Find $p+1$ as a decimal if $p=3/4$.", "1. 1.25\n2. 1.75"),
    ("Find $x/3$ as a decimal, given $x=3$ and $x=0$.", None),
    ("Find $x/3$ as a decimal, given $x=3$ and tell me the weather.", None),
    ("Find $x/3$, given $x=3$, as a decimal or as a poem.", None),
    ("Find $x+y$ such that $x=5$.", None),
])
def test_case_and_format_occupy_separate_roles_regardless_of_order(text, expected):
    assert result(text) == expected


@pytest.mark.parametrize("text", [
    "If $x=0$, what is $x/x$?",
    "If $x^2=4$, what is $(x-2)/(x-2)$?",
    r"If $x=0$, what is $\frac{x^2}{x}$?",
    r"If $x=0$, what is $x x^{-1}$?",
    "If $x=0$, what is $x^0$?",
    "What is $x/x$?",
    "If $x=0$, what is $x/x$? What is $2+3$?",
    "What is $2+3$? If $x=0$, what is $x/x$?",
    "If $x=0$, what is $x/x$? If $x=4$, what is $x^2$?",
    "Find $x/x$ when $x=0$ and find $x$ when $x=4$.",
    "Let $x=3$. If $y=4$, what is $x+y$? If $x=5$, what is $x^2$?",
    "If $x=3$, what is $x^2$? If $y=4$, what is $x+y$?",
    "What is $m+n$? What is $6+7$?",
    "Never compute $3+4$.",
    "Approximately compute $3+4$.",
    "Find $2+3$. Do not find $7+9$.",
    "Find $2+3$ and send that to the printer.",
    "What is $2+3$? And open my messages?",
    "Find $2+3$. " * 9,
])
def test_undefined_or_unread_parts_cannot_leave_a_partial_answer(text):
    assert result(text) is None


def test_cancelled_denominators_are_checked_for_all_solutions():
    assert result("If $x^2=2$, what is $x/x$?") == "1"
    assert result("If $x=7$, what is $x^2/x$?") == "7"
    a, b = sp.symbols("a b")
    assert defined_on_every_solution((a, b), (sp.Eq(a*b, 6),))
    assert not defined_on_every_solution((b,), (sp.Eq(a*b, 0),))
    assert not defined_on_every_solution((b,), (sp.Eq(b, 5), sp.Eq(b, 6)))
    assert not defined_on_every_solution((sp.sin(b),), (sp.Eq(b, 1),))


def test_readings_must_agree_on_every_component_even_if_the_last_one_matches():
    final = State(asked=("value", sp.Integer(9)))
    earlier = State(asked=("value", sp.Integer(4)))
    x = replace(final, earlier=(earlier,))
    y = replace(final, earlier=(replace(earlier, asked=("value", sp.Integer(3))),))
    assert come_to(InNumbers((x, y))) is None
    assert come_to(InNumbers((x, final))) is None
    assert come_to(InNumbers((x, x)))[0] == "1. 4\n2. 9"


def test_a_literal_name_cannot_become_a_second_copy_of_a_formula():
    words = [w for part in words_of("Xb is a door. Find $2+3$.") for w in part]
    assert [w.tex for w in words if w.tag == "MATH"] == ["2+3"]
    assert any(w.text == "Xb" and w.tag != "MATH" for w in words)


@pytest.mark.parametrize("text, expected", [
    ("Find $3/4$. Write your answer as a decimal.", "0.75"),
    ("Find $9007199254740993$. Write your answer as a decimal.", "9007199254740993"),
    ("Find $9007199254740993/2$ in decimal form.", "4503599627370496.5"),
    ("Find $1/2^{40}$ in decimal form.", "0.0000000000009094947017729282379150390625"),
    ("Find $-1/5^{20}$ in decimal form.", "-0.00000000000001048576"),
    ("Find $9007199254740993/2$ and round it to the nearest hundredth.", "4503599627370496.50"),
    ("Find $-5/2$ and round it to the nearest integer.", "-3"),
    ("Find $1/3$ in decimal form.", None),
    ("Find $3/4$. Could you express your final result as a common fraction?", r"\frac{3}{4}"),
    ("Find $3/4$. Delete your answer as a decimal.", None),
    ("Find $3/4$. Express your answer of $2+3$ as a decimal.", None),
    ("Find $3/4$. Express your answer as a percentage and print.", None),
    ("Find $3/4$. Write your answer as a mixed fraction or any integer.", None),
    ("Find $3/4$. Express your answer as a short poem with a percentage.", None),
    ("Find $3/4$. Write your answer as a decimal 7.", None),
])
def test_answer_format_is_a_complete_request_about_the_previous_result(text, expected):
    assert result(text) == expected


@pytest.mark.parametrize("text, expected", [
    (r"What is $\sqrt{81}+8$ when expressed as a positive integer?", "17"),
    ("Give $3^3-5$ as an even integer.", "22"),
    ("Find $11+4$. Write the result as a multiple of three.", "15"),
    ("Find $4+7$ and give it as a prime number.", "11"),
    ("Find $1/2$, expressed as a positive rational number.", r"\frac{1}{2}"),
    ("Find $5+4$ as a perfect square.", "9"),
    ("Find $-2$ as a positive integer.", None),
    ("Find $3/2$ as an integer.", None),
    ("Find $5/2$. Your answer should be an integer.", None),
    ("Find $9$ as a prime number.", None),
    ("Find $10$ as a multiple of three.", None),
    ("Find $7$ as an integer. Write the answer as an even integer.", None),
    ("Find $7$ as an odd integer. Find $1/2$.", "1. 7\n2. \\frac{1}{2}"),
    ("Solve for $x$ if $x^2=4$. Express your answer as a positive integer.", None),
    ("Find $4$. Write it as a positive integer and open my inbox.", None),
])
def test_numeric_output_descriptions_are_checked_against_the_result(text, expected):
    assert result(text) == expected


@pytest.mark.parametrize("text, answer", [
    ("What is the maximum possible sum of two consecutive integers whose product is less than 90?", "17"),
    ("Determine the largest sum of two consecutive integers whose product is at most 90.", "19"),
    ("Find the least sum of two consecutive integers whose product is no more than 90.", "-19"),
    ("What is the greatest possible product of two consecutive positive even integers whose sum is less than 26?", "120"),
    ("What is the smallest possible sum of two consecutive positive integers whose product is greater than 40?", "13"),
    ("What is the greatest sum of three consecutive integers whose sum is less than 40 and whose product is greater than 20?", "39"),
    ("What is the greatest sum of two consecutive positive integers whose product is greater than 40?", None),
    ("What is the greatest sum of two consecutive positive integers whose product is less than 1?", None),
    ("What is the greatest sum of two consecutive integers whose product is less than 90 and whose winner is Mira?", None),
])
def test_relative_constraints_attach_to_the_collection_used_by_the_objective(text, answer):
    assert result(text) == answer


@pytest.mark.parametrize("text, answer", [
    (r"Solve $y<2\lor y\geq 7$.", r"(-\infty,2) \cup [7,\infty)"),
    (r"Solve for $y$ so that $y<2$ or $y\geq7$.", r"(-\infty,2) \cup [7,\infty)"),
    (r"Find $q^2$ if $q=-6 \text{ or } q=6$.", "36"),
    (r"If $q=-6$ or $q=6$, evaluate $q^2$.", "36"),
    (r"Solve for $r$ such that $r=-5$ or $r=5$.", "-5, 5"),
    (r"If $q=-6$ or $q=6$, what is $q$?", None),
    (r"If $q=-6$ and $q=6$, what is $q^2$?", None),
    (r"If $q=-6$ and $q=6$, what is $2+3$?", None),
    (r"Solve $q=2 \lor 3$.", None),
    (r"Solve for $r$ such that $r=1$ or I tell you later.", None),
])
def test_alternatives_keep_their_scope_from_prose_and_notation(text, answer):
    assert result(text) == answer


@pytest.mark.parametrize("text, answer", [
    ("What is the coefficient of $a^2 b$ in $(a-3b)^3$?", "-9"),
    ("In the expansion of $(a-3b)^3$, what is the coefficient of $a^2 b$?", "-9"),
    ("What degree does $(r^2+5)^4$ have?", "8"),
    ("Find the degree of the polynomial $(r^2+5)^4$.", "8"),
    ("Let $f(r)=(r^2+5)^4$. What is the degree of $f(r)$?", "8"),
    ("What constant term does $(t-5)^2$ have?", "25"),
    ("What is the sum of the coefficients in the expansion of $(1-x)^5$?", "0"),
    ("Find the coefficient of $a$ in $ab+a$.", None),
    ("Find the leading coefficient of $(a+b)^2$.", None),
    ("Find the degree of $x/x$.", None),
    ("Find the degree of $(t-5)^2$, and tell me who won the race.", None),
])
def test_mathematical_objects_bind_through_the_ordinary_grammar(text, answer):
    assert result(text) == answer


@pytest.mark.asyncio
async def test_the_chat_support_route_keeps_both_readings(monkeypatch):
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_supporting_evidence as support

    text = "Let $x=4$. What is $x^2$? What is $x^3$?"
    monkeypatch.setattr(support, "time_for_supporting_read", lambda _: 60.0)
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="numbers", turn_id=turn.turn_id):
        await support._keep_what_a_reader_of_the_field_works_out(text)
        reply = support.complete_supported_reply(text)
        assert "1. 16" in reply and "2. 64" in reply
