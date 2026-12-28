"""Exercise source-to-answer invariance across mathematical writing systems."""
from itertools import product

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.words_of_numbers import _tex_spans

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def _answer(text):
    packet = read_mathematics(text)
    if not packet:
        return None
    assert binds_to_its_words(packet)
    try:
        return work_out_mathematics(packet)[1]
    except ValueError:
        return None


@pytest.mark.parametrize("question,expected", [
    ("Given x:y:z=3:5:8, what is (x+z)/y?", r"\frac{11}{5}"),
    ("Given a:b:c = 2:1:4, what is (3a+2b)/(4c−a)?", r"\frac{4}{7}"),
    ("If P:Q:R=1:3:4, what is R/Q?", r"\frac{4}{3}"),
    ("If k = 4, what is k² + 3×k − 1?", "27"),
    ("Suppose p + q = 11 and p·q = 24. Find p² + q².", "73"),
    ("If $x$ = 3, what is $x$ + 4?", "7"),
    ("Given $x=3$, what is (x + $4$)*2?", "14"),
    ("If y = 5, what is y⁻²?", r"\frac{1}{25}"),
    ("If x = 2, what is (x³+1)÷3?", "3"),
    ("Let t = 2. What is t^12?", "4096"),
    ("If r=4, what is r^-2?", r"\frac{1}{16}"),
    ("How many integers satisfy 2 ≤ x < 7?", "5"),
    ("If f(t) = t² + 3, what is f(4)?", "19"),
    ("What is 3×(2+5)?", "21"),
    ("Waht is 3×(2+5)?", "21"),
    ("What is 3! + 4!?", "30"),
    ("What is 7! / 5!?", "42"),
    ("Find the greatest common divisor of 4! + 5! and 18.", "18"),
])
def test_connected_expression_parses_as_one_source_span(question, expected):
    assert _answer(question) == expected


def test_exponent_tokens_are_not_split_into_a_power_and_a_factor():
    for variable, exponent, value in product("kt", (10, 12), (2, 3)):
        raised = str(exponent).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
        written = (variable+raised, f"{variable}^{exponent}", f"${variable}^{{{exponent}}}$")
        for operand in written:
            assert _answer(f"If {variable}={value}, what is {operand}?") == str(value**exponent)


@pytest.mark.parametrize("formula", [
    "v^2^3", "v + 2 ×", "v² + (3", "v⁻", "v÷2(1+2)", "v/2v", "v**2", "v^-(2)", "v + 3!!", "v + 3 !",
])
def test_never_salvage_a_fragment_or_guess_at_division_scope(formula):
    source = f"Given $v=3$, what is {formula}?"
    assert [tex for _, _, tex in _tex_spans(source)] == ["v=3"]
    assert _answer(source) is None


@pytest.mark.parametrize("bare,marked", [
    ("If f(x) = 4x - 3, find f(f(3)).", "If $f(x) = 4x - 3$, find $f(f(3))$."),
    ("If g(t) = t^2 - 1 and h(t) = t + 2, what is g(h(4))?", "If $g(t) = t^2 - 1$ and $h(t) = t + 2$, what is $g(h(4))$?"),
    ("Solve for y: 9y - 4 = 2y + 31.", "Solve for $y$: $9y - 4 = 2y + 31$."),
    ("What is the remainder when 3^{40} is divided by 11?", "What is the remainder when $3^{40}$ is divided by 11?"),
    ("If x = 5, what is x^{-2}?", "If $x = 5$, what is $x^{-2}$?"),
    ("What is the slope of the line through (1, -2) and (4, 10)?", "What is the slope of the line through $(1, -2)$ and $(4, 10)$?"),
    ("What is the distance between the points (2,1) and (10,16)?", "What is the distance between the points $(2,1)$ and $(10,16)$?"),
])
def test_a_formula_needs_no_marks_to_be_the_same_question(bare, marked):
    assert _answer(bare) == _answer(marked) is not None


@pytest.mark.parametrize("remark", [
    "Take one of the two (either a, or b) along.", "I have (1) tea and (2) coffee.", "Give me a: b, c and d.",
    "The town (2, 5 km away) is small.", "The town has (4,321) people.", "Part (a) comes before part (b).",
])
def test_brackets_and_colons_of_a_sentence_are_no_formula(remark):
    assert not list(_tex_spans(remark))


def test_no_binding_power_changes_in_marked_formula_or_mixed_prose():
    source = "Suppose $p^{12} + 5=8$. What is the product of $p$ and 2?"
    assert [source[i:j] for i,j,_ in _tex_spans(source)] == ["$p^{12} + 5=8$", "$p$"]
    assert _answer("Given x=0, what is x⁻²?") is None
    assert _answer("Given x=2, what is x³? Also turn the lights on.") is None


@pytest.mark.asyncio
async def test_typed_exponent_survives_chat_support_and_worker_replay(monkeypatch):
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, read_native_request, work_out_native_problem
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_supporting_evidence as support

    text = "Let t = 2. What is t^12?"
    request = read_native_request(text, of_a_whole_field=True)
    assert request
    native = await work_out_native_problem(request, within_s=10, max_chars=OBSERVED_PROBLEM_CHARS)
    assert native and native.complete and native.receipt["status"] == "checked"
    assert native.receipt["asked"] == text and native.receipt["answer"] == "4096"
    monkeypatch.setattr(support, "time_for_supporting_read", lambda _: 60.0)
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="powers", turn_id=turn.turn_id):
        await support._keep_what_a_reader_of_the_field_works_out(text)
        assert "4096" in support.complete_supported_reply(text)
        assert not support.complete_supported_reply("Let t = 2. What is t^21?")
