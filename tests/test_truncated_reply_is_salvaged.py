"""An answer cut off at the token budget is trimmed, not thrown away.

Live on the desktop surface 2026-07-26, in this order:

    Cortex response received (len=366)
    FAULT ... RuntimeError: desktop_quick_reply_midsentence_cutoff
    CognitiveEngine desktop chat reply failed reliability gate (truncated_tail)
    Skipping CognitiveEngine desktop repair retry; the foreground model owner
        already produced work for this turn.
    → "I couldn't get to an answer I'd stand behind on that one..."

She produced 366 characters. The token budget cut the last clause. The gate
read the dangling tail as `truncated_tail`, the retry was skipped because the
turn's work was already spent, and the person was handed a refusal instead of
the answer that existed.

`_trim_midsentence_cutoff` was supposed to prevent exactly this, but it only
cut when a sentence boundary fell in the last 40% of the draft — measuring the
salvage against what was GENERATED rather than what would SURVIVE. A reply that
answered early and then ran long kept its dangling clause and was discarded
whole.
"""
from __future__ import annotations

import pytest

from core.brain.cognitive_engine import (
    _MIN_SALVAGEABLE_REPLY_CHARS,
    _trim_midsentence_cutoff,
)


def test_the_live_failure_shape_is_salvaged() -> None:
    """A complete answer followed by a severed clause keeps the answer."""
    text, trimmed = _trim_midsentence_cutoff(
        "17 - 8 = 9. Then 9 x 3 = 27. So the answer is 27. Weighted against"
    )
    assert trimmed is True
    assert text == "17 - 8 = 9. Then 9 x 3 = 27. So the answer is 27."


def test_an_early_answer_survives_a_long_severed_tail() -> None:
    """The old 40%-of-draft rule discarded this entire reply."""
    text, trimmed = _trim_midsentence_cutoff(
        "The answer is 27. Now let me also mention that in general when you "
        "subtract and then multiply the order matters quite a lot and"
    )
    assert trimmed is True
    assert text == "The answer is 27."


@pytest.mark.parametrize(
    "reply",
    [
        "Complete sentence here.",
        "Everything finished cleanly!",
        "Did it work?",
    ],
)
def test_finished_replies_are_left_alone(reply: str) -> None:
    text, trimmed = _trim_midsentence_cutoff(reply)
    assert trimmed is False
    assert text == reply


@pytest.mark.parametrize(
    "reply",
    [
        "No boundary at all just a long dangling fragment that never ends",
        "Hi. and then",
        "Sure. blah",
        "",
    ],
)
def test_nothing_worth_keeping_is_left_untouched(reply: str) -> None:
    """A partial answer still beats an empty one — never trim to a stub."""
    text, trimmed = _trim_midsentence_cutoff(reply)
    assert trimmed is False
    assert text == reply.rstrip()


def test_the_floor_admits_a_real_short_answer() -> None:
    """"The answer is 27." must clear the floor; "Sure." must not."""
    assert _MIN_SALVAGEABLE_REPLY_CHARS <= len("The answer is 27.")
    assert _MIN_SALVAGEABLE_REPLY_CHARS > len("Sure.")


def test_code_blocks_are_never_cut() -> None:
    reply = "Here:\n```python\nprint(27)\n```"
    text, trimmed = _trim_midsentence_cutoff(reply)
    assert trimmed is False
    assert text == reply


def test_chat_last_resort_will_not_serve_a_known_partial_answer() -> None:
    """A preserved draft is evidence for retry, not a finished user answer."""
    from interface.routes.chat import _servable_draft_or_none

    partial = (
        "Let's reason through the code. It initializes a dictionary, updates each "
        "balance, and if a balance becomes zero it is deleted from the"
    )

    assert _servable_draft_or_none(partial, "Explain what this code does") == ""


_ASKED = ("Under core/brain in your own source, find the three largest Python files by line count. For each one, tell me "
          "its line count and how many functions it defines, counting methods and async functions too. Actually run "
          "something to get the numbers, then tell me which of the three has the most functions.")
_THE_TABLE = """Here are the results from actually running an AST walk over every `.py` file under `core/brain`:

| # | File | Lines | Functions |
|---|------|-------|-----------|
| 1 | `core/brain/llm/mlx_client.py` | 12,589 | 324 |
| 2 | `core/brain/inference_gate.py` | 11,227 | 199 |
| 3 | `core/brain/llm/latent_cortex/engine.py` | 10,397 | 133 |

`core/brain/llm/mlx_client.py` has the most functions of the three, with 324."""
_HER_WORDS = {"engine_authored_the_text": True, "final_requested_output_contract_proven": True}


def test_nothing_stands_against_her_right_table():
    """LIVE 18 November 2026: she ran the code and wrote this table, and it was held back for cue words it did not use."""
    from core.conversation.response_reliability import assess_user_facing_reply

    assert not assess_user_facing_reply(_ASKED, _THE_TABLE).reasons


def test_words_that_are_not_hers_do_not_stand():
    from interface.routes.chat_lane_bookkeeping import _her_own_words_can_serve

    assert _her_own_words_can_serve(_HER_WORDS)
    for not_hers in ("legacy_fallback_used", "authorship_replacement_applied", "bounded_contract_used"):
        assert not _her_own_words_can_serve({**_HER_WORDS, not_hers: True})
    assert not _her_own_words_can_serve({}) and not _her_own_words_can_serve(None)


def test_an_answer_that_leaves_a_part_out_is_served_where_nothing_better_is(monkeypatch):
    """23 December 2026: 4,215 characters of hers were put aside for two parts nobody could find in them, and another model answered."""
    from interface.routes import chat as chat_routes

    said = {}

    class Assessment:
        def __init__(self, reasons):
            self.reasons = reasons

    monkeypatch.setattr("core.conversation.response_reliability.assess_user_facing_reply", lambda _asked, reply, **_: Assessment(said[reply]))
    monkeypatch.setattr("core.conversation.surface_disposition.raw_model_draft", lambda: "")
    monkeypatch.setattr("core.conversation.surface_disposition.preserved_draft", lambda: _THE_TABLE)
    said.update({_TELESCOPES: ("unanswered_question_part", "missing_requested_phrase"), _THE_TABLE: ("unanswered_question_part", "raw_tool_result_fragment")})
    assert chat_routes._servable_draft_or_none(_TELESCOPES, _ASKED) == _TELESCOPES
    said[_THE_TABLE] = ()
    assert chat_routes._servable_draft_or_none(_TELESCOPES, _ASKED) == _THE_TABLE, "one with nothing against it comes first"
    said.update({_TELESCOPES: ("unanswered_question_part", "repetitive_phrase_loop"), _THE_TABLE: ("truncated_tail",)})
    assert chat_routes._servable_draft_or_none(_TELESCOPES, _ASKED) != _TELESCOPES, "one that goes round does not come at all"


_TELESCOPES = (
    'For a ten year old I\'d start with a tabletop Dobsonian. A 4.5" one shows Saturn\'s rings, and it sits on a chair.\n\n'
    'People call the big ones “light buckets", and that is fair: aperture is what gathers light.\n\n'
    "Skip anything sold by magnification. It wobbles, and she will give up on it.\n\n"
    "Does she have dark skies? That changes whether I'd push for the bigger one or keep it smaller."
)


def test_a_quotation_left_open_a_page_before_is_not_a_tail_that_was_cut() -> None:
    from core.conversation.response_surface_checks import _has_truncated_tail

    assert not _has_truncated_tail(_TELESCOPES)
    assert _has_truncated_tail(_TELESCOPES + '\n\nAs the shop puts it, "the rings are easy to see and')
    assert _has_truncated_tail("She told me “the rings are the first thing anybody sees when they look and")


def test_what_she_had_finished_is_served_before_a_smaller_models_answer(monkeypatch) -> None:
    """LIVE 25 November 2026, 02:24: three thousand characters of hers were put aside for the smaller model's answer."""
    from interface.routes import chat as chat_routes
    from interface.routes.chat_lane_bookkeeping import _as_far_as_it_was_finished

    cut = _TELESCOPES + " And one more thing to think"
    assert _as_far_as_it_was_finished(cut) == _TELESCOPES
    assert _as_far_as_it_was_finished("One sentence. And then a long stretch of words that never comes to any end at all and") == ""

    class Assessment:
        reasons = ("truncated_tail",)

    monkeypatch.setattr("core.conversation.response_reliability.assess_user_facing_reply", lambda *_args, **_kwargs: Assessment())
    assert chat_routes._servable_draft_or_none(cut, "What's a decent first telescope for a ten year old?") == _TELESCOPES
    import inspect

    from interface.routes import chat

    assert "_her_own_words_can_serve(salvage_contract)" in inspect.getsource(chat)
