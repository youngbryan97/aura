"""Keep connected premises, their question and the answer contract in the same turn."""
from hashlib import sha256

import pytest

from core.cognition.mathematics_asked import closed_quantity
from core.conversation.supporting_evidence import checked_specialist_observations, complete_supported_reply
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
from core.language.how_an_answer_is_to_be_given import problem_span
from core.runtime.turn_outcome import TurnOutcome, bind_turn
from interface.routes import chat_supporting_evidence as support

pytestmark = pytest.mark.usefixtures("grammars_loaded")

_LAYOUT = r"Put your answer within \boxed{}."
_QUESTION = "Let $x=3$. Let $y=2x+4$. What is $y-x$?"


@pytest.mark.parametrize("answer", [
    "12", "-0.125", r"\frac{11}{13}", "10101_2", r"\begin{pmatrix} 1 & 3 \\ 2 & -6 \end{pmatrix}",
])
def test_one_exact_value_keeps_its_shape_at_delivery(answer):
    assert closed_quantity(answer)


@pytest.mark.parametrize("answer", [
    "", "2, 5", r"\{3, 9\}", "x+5", "1/0", "x/x", r"\tan(1)", r"\sqrt[3]{17}", "12 and more",
    r"\begin{pmatrix} 1 & x \\ 2 & -6 \end{pmatrix}",
])
def test_a_collection_or_an_open_expression_needs_a_different_contract(answer):
    assert not closed_quantity(answer)


@pytest.mark.parametrize("prefix,suffix", [
    ("", _LAYOUT),
    ("Think step by step.", ""),
    ("Think step by step.", _LAYOUT),
])
def test_contiguous_problem_keeps_its_affixes_and_offsets(prefix, suffix):
    body = _QUESTION + " Express your answer as a common fraction."
    said = f"  {prefix}\n\n{body}  \n\n{suffix}   "
    span = problem_span(said)
    assert span and said[slice(*span)] == body


@pytest.mark.parametrize("said", [
    _QUESTION, _LAYOUT, f"{_QUESTION} Round your answer to three places.",
    f"{_QUESTION} Give your answer as an integer.",
    f"{_QUESTION} Put your answer within " + r"\boxed{5}.",
    f"{_QUESTION} Think step by step (use x=5).",
    f"Let $x=2$. {_LAYOUT} What is $x$?",
    f"{_QUESTION} Think about the other answer.",
])
def test_no_trim_of_a_premise_substantive_requirement_or_unfinished_task(said):
    assert problem_span(said) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("body,answer", [
    (_QUESTION, "7"),
    ("The sum of two numbers is 20 and their product is 91. What is the absolute value of their difference?", "6"),
    (r"Evaluate \[3^{2}+7.\]", "16"),
    ("Let $x=2$. Let $x=5$. What is $x$?", ""),
    ("Let $x=2$. What is $x$? And send the result to Ro.", ""),
    ('My notes say "Let $x=2$. What is $x$?"', ""),
])
async def test_field_worker_proves_the_intact_source_and_delivery_still_checks_coverage(body, answer):
    said = f"  {body}\n\n{_LAYOUT}"
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="s", turn_id=turn.turn_id):
        await support._keep_what_a_reader_of_the_field_works_out(said)
        reply = complete_supported_reply(said)
        if not answer:
            assert not reply
            return
        assert reply.splitlines()[-1] == r"\boxed{" + answer + "}"
        row, = checked_specialist_observations()
        # A sentence that stands by itself is kept by its words, and a problem of several by its place.
        assert said[slice(*row["source_span"])] == body if "source_span" in row else said.count(body) == 1
        assert row["source_sha256"] == sha256(body.encode()).hexdigest()
        assert row["request_sha256"] == sha256(said.encode()).hexdigest()
        assert not complete_supported_reply(said + " Also, what is $x+3$?")
