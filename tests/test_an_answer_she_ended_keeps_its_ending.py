"""An answer her model finished reaches the person whole: its ending, its equations and the titles of its parts.

LIVE 21 December 2026, asked a competition question by the path her window uses, "A = LW = L(100-L) = 100L - L^2" was
taken out of her worked answer as work she had announced and not done. Endings with no full stop ("The answer is: (A)",
"\\boxed{81}", a plan's last step) were taken for sentences cut short and removed, which removes the answer.
"""
from __future__ import annotations

import pytest

from core.brain.her_turn_as_asked import a_turn_is_asked, as_asked, her_draft_ended, keep, she_ended_it_there
from core.conversation.escaped_controls import drawn_maths_spans
from core.conversation.response_reliability import (
    _has_truncated_tail,
    maths_for_a_surface_that_draws_none,
    normalize_user_facing_format,
)
from core.conversation.unbacked_work_claims import unbacked_work_claims
from core.epistemics.acts_she_claims import _parser
from interface.routes.chat_reply_repair import _what_she_finished

_WORKED = "We apply the rule three times, so f(81) = 11.\n\nTherefore the inverse takes 11 back to 81.\n\n"
_ENDINGS = (
    r"\[\boxed{81}\]", "The answer is: (A)", "The answer is: yes", "The answer is: 3, 1, unknown", "So the answer is B",
    "unstack c from a\nput down c\npick up b", "It is 15 m/s",
)


@pytest.mark.parametrize("ending", _ENDINGS)
def test_a_reply_her_model_ended_is_served_whole(ending: str) -> None:
    reply = _WORKED + ending
    with a_turn_is_asked("a conversation"):
        her_draft_ended("eos", reply)
        assert _what_she_finished(reply) == reply
    assert not _has_truncated_tail(_WORKED + "The answer is: (A)", generation_stop_reason="eos")


@pytest.mark.parametrize("stopped", ["max_tokens", "deadline_exceeded", "soft_cancelled", "sentinel_abort", ""])
def test_a_reply_the_runtime_stopped_still_ends_on_its_last_finished_sentence(stopped: str) -> None:
    reply = _WORKED + "The next thing to look at is the"
    with a_turn_is_asked("a conversation"):
        her_draft_ended(stopped, reply)
        assert _what_she_finished(reply) == _WORKED.strip()


def test_the_record_is_of_this_ending_and_this_turn() -> None:
    reply = _WORKED + "The answer is: (A)"
    with a_turn_is_asked("a conversation"):
        her_draft_ended("eos", reply)
        assert she_ended_it_there(reply.replace("(A)", " ( A ) ")), "spacing and marks are not her ending"
        assert not she_ended_it_there(_WORKED + "The next thing to look at is the"), "another text, cut elsewhere"
        keep(prompt="p", messages=[{"role": "user", "content": "q"}], system_prompt="", max_tokens=8)
        assert "ended" not in (as_asked() or {}), "how a draft ended is no part of what is asked again"
    assert not she_ended_it_there(reply), "nothing is carried past the turn"


def test_a_caller_that_was_not_told_judges_by_the_turns_record() -> None:
    from core.conversation.response_reliability import assess_user_facing_reply

    question, reply = "Which one of the options is right?", _WORKED + "The answer is: (B)"
    assert "truncated_tail" in assess_user_facing_reply(question, reply).reasons
    with a_turn_is_asked("a conversation"):
        her_draft_ended("eos", reply)
        assert "truncated_tail" not in assess_user_facing_reply(question, reply).reasons
        her_draft_ended("max_tokens", reply)
        assert "truncated_tail" in assess_user_facing_reply(question, reply).reasons


_LETTERS = ("Take them in turn.\n\n**Main question.** With no rudder the crew steers by pulling harder on one side, so B and D hold."
            "\n\n**Second question.** The cox steers, so only the first choice holds.\n\n")


@pytest.mark.parametrize("ending", ["BD, A", "BD,A", "A", "Main BD, second A", "**Final Answer**\n\nB, A", "BE", "B, OR", "C D"])
def test_letters_that_name_her_choices_are_no_words_cut_short(ending: str) -> None:
    from core.conversation.response_reliability import assess_user_facing_reply, complete_truncated_tail
    from interface.routes.chat_reply_shaping import _complete_repairable_truncated_reply

    question, reply = "Which of the choices hold for each question?", _LETTERS + ending
    assert not _has_truncated_tail(reply, generation_stop_reason="eos")
    with a_turn_is_asked("a conversation"):
        her_draft_ended("eos", reply)
        assert "truncated_tail" not in assess_user_facing_reply(question, reply).reasons
        assert _what_she_finished(reply) == reply
    # Nothing on record says how it ended. The letters stay all the same.
    if ending != "A":
        assert (_complete_repairable_truncated_reply(question, reply) or reply).rstrip(".").endswith(ending.split("\n")[-1])
    assert complete_truncated_tail(reply, generation_stop_reason="eos") == reply


@pytest.mark.parametrize("cut", ["They rowed on to a", "They rowed on. A", "The one who steers is I", "They rowed on, and", "WE ARE GOING TO"])
def test_a_sentence_cut_at_a_small_word_is_still_cut(cut: str) -> None:
    from core.conversation.response_surface_checks import ends_on_a_label

    assert not ends_on_a_label(cut)
    assert cut.isupper() or _has_truncated_tail(_LETTERS + cut, generation_stop_reason="max_tokens")


@pytest.mark.parametrize("said, whole", [
    ("Two coups d'etat and a plate of hors d'oeuvres.", True), ("It is called L'Heure d'or, l'hiver.", True),
    ("Well m'lol then.", False), ("I d'think so.", False), ("The crew's boat isn't theirs, y'all.", True),
])
def test_a_small_word_french_shortens_is_no_garbled_token(said: str, whole: bool) -> None:
    from core.conversation.response_reliability import has_malformed_contraction

    assert has_malformed_contraction(said, "") is not whole


def test_a_point_is_not_the_next_item_of_a_list() -> None:
    lines = "\n".join(f"{n}. (0, {n}.5) to (1, {n}.5)" for n in range(1, 21))
    reply = f"{lines}\n\nNo segment connects (0,8.21) to (15.12,8.21)."
    assert normalize_user_facing_format(reply) == reply
    assert normalize_user_facing_format("Here are the steps.1. Do X.2. Do Y.") == "Here are the steps.\n1. Do X.\n2. Do Y."


def test_an_equation_reaches_a_surface_that_draws_it_as_written() -> None:
    reply = "Each part is $77/7 = 11$, so\n\n$$4 \\times 11 = 44$$\n\nwith \\(x \\leq 3\\) and \\[\\frac{19}{66}\\]"
    assert normalize_user_facing_format(reply) == reply
    assert normalize_user_facing_format("It costs $5.Then it costs $10.") == "It costs $5. Then it costs $10."


@pytest.mark.parametrize(("text", "drawn"), [
    ("So $x$ is 3, by \\(c\\) and $$y$$.", ["$x$", "\\(c\\)", "$$y$$"]),
    ("It costs $5 and $6 today.", []),
    ("$5-$6 for the first, then $y+1$ each.", ["$y+1$"]),
    ("Type `$x$` to draw it. An opening \\[ alone draws nothing.", []),
])
def test_an_equation_is_told_from_money_and_from_code(text: str, drawn: list[str]) -> None:
    assert [text[start:end] for start, end in drawn_maths_spans(text)] == drawn


def test_a_surface_that_draws_none_gets_plain_characters() -> None:
    from core.voice.duplex.spoken_form import prepare_for_speech

    assert maths_for_a_surface_that_draws_none(r"\(x \leq 3\) and \(4 \times 11\)") == "x <= 3 and 4 x 11"
    assert "\\" not in prepare_for_speech(r"So the chance is \(\frac{19}{66}\).")


@pytest.mark.skipif(_parser() is None, reason="needs her parser")
@pytest.mark.parametrize("answer", [
    "The area is\n\n\\[\nA = LW = L(100-L) = 100L - L^2\n\\]\n\nThis is a parabola.",
    "# Finding the Remainder\n\n17 divided by 4 is 4 with 1 left over.",
    "**Checking all options:**\n\n- Rectangle: no, it is not closed.\n- Pentagon: yes.",
    "# Finding the Remainder\n\n## Setting up\n\nTake 17 and 4. The remainder is 1.",
    # Each of these was taken out of a right answer, or out of somebody's day, on 22 December 2026.
    "I'll write both equations in standard form ($Ax + By = C$):\n\n**Equation 1:** $3x + 2y = 8$\n\nBoth say the same line.",
    "Substituting $a = 4$ back into Equation 2:\n$$b = 2 \\cdot 4$$\n\nSo $b = 8$.",
    "Setting them equal: $2n = 6$\n\nThe solution is $n = 3$.",
    "I'll use the order of operations.\n\n**Step 1: Powers**\n$$3^4 = 81$$\n\nThe answer is 81.",
    "Ann's day:\n9am-1pm: waiting at the airport.\n1pm-4pm: free.\nShe could have gone from 1pm to 4pm.",
    "- $2(19) = 38$\n- $1 = 1$\n\nThe sum is 39.",
])
def test_a_part_of_the_page_is_no_promise(answer: str) -> None:
    assert not unbacked_work_claims(answer)


@pytest.mark.skipif(_parser() is None, reason="needs her parser")
@pytest.mark.parametrize("promise", [
    "I'll calculate `53 * 296`.", "Searching now.", "# Searching now", "## Running the tests\n\n```text\npytest\n```",
    "I'll run the command:\n```text\nls\n```", "I will run the test suite. $x = 2$ is settled.",
    "I'll solve this: $x^2 - 5x + 6 = 0$", "I'll solve this:\n$$x^2 - 5x + 6 = 0$$", "# Searching now\n\n## Running the tests", "**Searching now**", "**Running the tests:**\n```text\npytest\n```",
])
def test_a_promise_with_nothing_behind_it_is_still_found(promise: str) -> None:
    assert unbacked_work_claims(promise)


@pytest.mark.skipif(_parser() is None, reason="needs her parser")
def test_a_line_taken_out_leaves_the_equation_after_it_whole() -> None:
    equation = "$$\\frac{-229 \\times 780 \\times 5}{2} = -446550$$"
    draft = f"That is the plan. Computing the full product:\n{equation}"
    assert unbacked_work_claims(draft), "the line itself is still read as it was"
    assert all(claim.end <= draft.index(equation) and claim.sentence in draft for claim in unbacked_work_claims(draft))
