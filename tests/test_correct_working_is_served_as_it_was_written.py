"""Right working is served whole, and a slip in it is still found.

24 December 2026 the published solutions of 7,500 practice problems were put through her last checks as if they were her
replies. 181 were served with a note against arithmetic that was right, 82 sentences of one solution in four were taken out
as work announced and not done, 20 had a formula broken by the repair of damaged line breaks. The examples here are written
for the tests.
"""
from __future__ import annotations

import pytest

pytest.importorskip("spacy")

from core.conversation.escaped_controls import maths_blocks, repair_escaped_whitespace_artifacts
from core.conversation.response_reliability import shared_history_violations
from core.conversation.response_surface_checks import _has_function_word_starvation
from core.conversation.the_arithmetic_in_an_answer import (
    a_note_about_the_arithmetic,
    sums_that_do_not_hold,
)
from core.conversation.unbacked_work_claims import unbacked_work_claims
from core.dialogue import shared_history
from core.language.the_place_for_the_answer import answer_in_its_place
from core.phases.dialogue_policy import contains_corrupted_language

pytestmark = pytest.mark.usefixtures("grammars_loaded")

BOXED = "A shed has 6 rows of 7 pots. How many pots is that?\n\nReason step by step and put your answer in \\boxed{}."
CHOICE = 'Which of the options is a mammal? (A) trout (B) otter (C) wren\n\nThink it through and end with "the answer is (X)".'


@pytest.fixture
def her_abilities(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from core.container import ServiceContainer

    names = ("search_web", "file_operation", "email_adapter", "reminder", "run_code", "notify_user", "clock")
    register = SimpleNamespace(skills=dict.fromkeys(names))
    real = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda name, *given, **named: register if name == "capability_engine" else real(name, *given, **named)))


@pytest.mark.parametrize("reply", [
    "The areas are $4+9 = 13$ and $5 \\cdot 3 = 15$, so the larger is $15$.",
    "We get \\begin{align*} 3x + 4 &= 19 \\\\ 3x &= 15 \\\\ x &= 5. \\end{align*}",
    "That leaves $7\\frac{1}{2} - 2 = 5\\frac{1}{2}$ metres.",
    "The rows are $1, 2, 3$, so $x = 1, 2, 3$ all work.",
    "It rises by $12 / 80 = 15\\%$ in a week.",
    "The third side is $2x - 3 = 9$, which makes $x = 6$.",
    "The town has $4,200 + 800 = 5,000$ people.",
])
def test_working_that_holds_gets_no_note(reply: str) -> None:
    assert not sums_that_do_not_hold(reply), a_note_about_the_arithmetic(reply)


@pytest.mark.parametrize("reply,wrong", [
    ("The two sides come to $14 + 9 = 24$ metres.", "24"),
    ("So \\begin{align*} t &= 6 \\cdot 8 \\\\ &= 46. \\end{align*}", "46"),
    ("That is \\[\\frac{3}{4} \\cdot 20 = 16.\\]", "16"),
    ("The town has $4,200 + 800 = 5,100$ people.", "5,100"),
])
def test_a_slip_in_marked_mathematics_is_found(reply: str, wrong: str) -> None:
    assert [slip.said.replace(" ", "") for slip in sums_that_do_not_hold(reply)] == [wrong]


@pytest.mark.parametrize("request_text,line,rest", [
    (CHOICE, "Let me evaluate the options:", "Trout are fish and wrens are birds.\n\nThe answer is (B)."),
    (CHOICE, "I'll take the options one at a time.", "Trout are fish and wrens are birds.\n\nThe answer is (B)."),
    (BOXED, "We are looking for the number of pots.", "There are $6 \\cdot 7 = 42$ of them, so it is $\\boxed{42}$."),
    (BOXED, "We will multiply the rows by the pots in each.", "$6 \\cdot 7 = 42$\n\n$\\boxed{42}$"),
])
@pytest.mark.usefixtures("her_abilities")
def test_a_line_of_working_above_its_answer_is_kept(request_text: str, line: str, rest: str) -> None:
    assert unbacked_work_claims(f"{line}\n\n{rest}", user_message=request_text) == ()


@pytest.mark.parametrize("line", [
    "I'll search the web for the options.",
    "I'll open the file with the options first.",
    "I'm going to email you the options.",
    "I'll set a reminder about the answer.",
    "Let me run `date` for the answer.",
    "I'll ask her which of the options she likes.",
    "I'll read the options at https://example.org/otters.",
    "I'll say 'the options' out loud.",
    "Let me look in the garden for an otter.",
])
@pytest.mark.usefixtures("her_abilities")
def test_work_away_from_the_page_is_still_a_promise(line: str) -> None:
    reply = f"{line}\n\nTrout are fish and wrens are birds.\n\nThe answer is (B)."
    assert [claim.sentence for claim in unbacked_work_claims(reply, user_message=CHOICE)] == [line]


@pytest.mark.usefixtures("her_abilities")
def test_with_no_answer_below_it_the_same_line_is_a_promise() -> None:
    """The line is kept for the answer it led to. Alone, or after it, it has led to none."""
    assert unbacked_work_claims("Let me evaluate the options:", user_message=CHOICE)
    assert unbacked_work_claims("The answer is (B).\n\nLet me evaluate the options:", user_message=CHOICE)


def test_where_her_abilities_cannot_be_read_nothing_is_let_through(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.container import ServiceContainer

    monkeypatch.setattr(ServiceContainer, "get", staticmethod(lambda *_, **__: None))
    assert unbacked_work_claims("Let me evaluate the options:\n\nWrens are birds.\n\nThe answer is (B).", user_message=CHOICE)


@pytest.mark.parametrize("asked,reply,stands", [
    (BOXED, "It is $\\boxed{42}$.", True),
    (BOXED, "It is 42.", False),
    (BOXED, "It is $\\boxed{}$.", False),
    (CHOICE, "An otter has fur.\n\nThe answer is (B).", True),
    (CHOICE, "An otter has fur.\n\n**The answer is (B)**", True),
    (CHOICE, "An otter has fur.\n\nMy cat is (B).", False),
    ("What is an otter?", "A mammal.\n\nThe answer is (B).", False),
])
def test_where_an_answer_stands_is_read_from_the_request(asked: str, reply: str, stands: bool) -> None:
    assert (answer_in_its_place(asked, reply) is not None) is stands


def test_a_formula_is_no_run_of_words() -> None:
    lines = " \\\\ ".join(f"\\sin {turn} \\cos {turn} \\tan {turn} &= \\cos x \\sin y \\cot z \\sec w" for turn in "abcdefgh")
    assert not _has_function_word_starvation(f"The terms cancel in pairs.\n\\begin{{align*}} {lines} \\end{{align*}}\nSo the sum is zero.")
    starved = "signal lattice phase vector cortex pattern drift channel anchor kernel matrix node field pulse tensor " * 4
    assert _has_function_word_starvation(starved)


def test_a_formula_over_a_line_end_leaves_the_next_one_whole() -> None:
    whole = "The pairs are $2\\times\n5$, $3\\times 4$ and $6\\times 2$, and $\\triangle ABC$ has none."
    assert repair_escaped_whitespace_artifacts(whole) is None
    assert repair_escaped_whitespace_artifacts("Lunch was $5\nand tea was free.\\nThen $x$ went home.") == (
        "Lunch was $5\nand tea was free.\nThen $x$ went home.")


def test_a_reply_she_ended_is_not_trimmed_for_its_last_mark() -> None:
    from core.brain.her_turn_as_asked import a_turn_is_asked, her_draft_ended
    from interface.routes.chat_reply_repair import _what_to_serve_of_the_cleaned_reply

    reply = "An otter has fur and feeds its young on milk, and a trout and a wren do neither.\n\nThe answer is: (B) otter, of the"
    with a_turn_is_asked():
        her_draft_ended("eos", reply)
        served = _what_to_serve_of_the_cleaned_reply(CHOICE, reply, valid_cleaned=True, recent_user_messages=None,
                                                     needs_self_expression=False, requires_first_person_anchor=False)
    assert served in ("", reply), "whole or not at all: never without its answer"


@pytest.mark.parametrize("said, invented", [
    (r"We had: the expansion left terms in the kiln's radius, so \(r^2+4r=21\).", False),
    (r"We were left with $r^2=9$ after the second step gave nothing useful.", False),
    ("We had that long talk about the kiln and your sister's glaze.", True),
    ("We had $5 noodles that night, laughing about the glaze and your sister's $3 vase.", True),
    (r"You told me last week your sister wanted a kiln of radius \(r\).", True),
])
def test_the_we_of_a_sum_is_not_a_past_they_shared(monkeypatch, said, invented):
    monkeypatch.setattr(shared_history, "_surface_says_not_an_attribution", lambda _sentence: False)
    asked = "A round oven has an area of 21 more than its rim. Find its radius, step by step."
    assert bool(shared_history.fabricated_shared_history(said, asked, formulas=maths_blocks)) is invented
    assert bool(shared_history_violations(said, asked)) is invented, "her check of a reply hands the reader of formulas in"


def test_the_commands_of_a_formula_are_not_broken_words():
    working = r"We have \(\sqrt{8}\cdot\sqrt{2}=4\), \(\sqrt{18}\cdot\sqrt{2}=6\) and \(\sqrt{32}\cdot\sqrt{2}=8\)."
    assert not contains_corrupted_language(working)
    assert contains_corrupted_language("The answer is bldfgh sktrpl wrzxcv nmkljh and so on qsdfgh")
