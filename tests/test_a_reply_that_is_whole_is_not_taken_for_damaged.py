"""24 December 2026, two instruction questions: a whole short reply was called collapsed text, the second try was sent another prompt and said
nothing, and the next piece of a long reply was refused for the line breaks written in its code. A smaller model answered one of
them and nobody the other. Every text here was written for these tests."""
from __future__ import annotations

import asyncio
import inspect

import pytest

from core.conversation.escaped_controls import has_escaped_whitespace_artifact, left_open
from core.conversation.response_reliability import assess_model_text_integrity
from core.conversation.response_surface_checks import _has_function_word_starvation

SCRIPT = "The script reads your file and prints each row on a line of its own.\n\n```python\nimport csv\n\ndef rows(path):\n    with open(path) as f:\n"
GOES_ON = "        yield from csv.reader(f)\n\nfor row in rows('data.csv'):\n    print('\\t'.join(row), end='\\n')\n```\n\nPut the name of your own file in the last line."


@pytest.mark.parametrize("reply", [
    "Rain feeds rivers.\nRivers carve valleys.\nValleys shelter farms.\nFarms feed cities.",
    "Green Bay Packers. Tampa Bay Rays. San Diego Padres. Toronto Blue Jays.",
])
def test_short_sentences_need_no_small_words(reply):
    assert not _has_function_word_starvation(reply)


@pytest.mark.parametrize("reply", [
    "Rain feeds rivers. Signal coherence lattice manifold resonance pipeline aggregation drift telemetry substrate vector.",
    "harbour market crate fisher morning gull river bridge stone lamp window garden",
])
def test_a_long_run_of_words_with_none_is_still_no_language(reply):
    assert _has_function_word_starvation(reply)


@pytest.mark.parametrize("so_far, opened", [
    ("It ends in prose.", ""), ("", ""), (None, ""), (SCRIPT, "```python\n"), (SCRIPT + GOES_ON, ""), ("So $$a = b", "$$\n"), ("So $$a = b$$ and", ""),
    ("\\begin{align*} a &= b", "\\begin{align*}\n"), ("\\begin{align} a \\end{align} and", ""), ("Take $x + ", "$"), ("$5 and $x$, so", ""), ("Call `run the", "`"),
])
def test_what_a_piece_stops_inside_of_is_known(so_far, opened):
    assert left_open(so_far) == opened


def test_the_next_piece_is_judged_inside_the_block_it_goes_on_with():
    def refused(text):
        return "escaped_control_artifact" in assess_model_text_integrity(text, prompt="Write the script.", user_facing=True, generation_stop_reason="eos").reasons

    assert refused(GOES_ON) and not refused(left_open(SCRIPT) + GOES_ON)
    # A damaged line break in prose is refused as it was, after a block too.
    assert refused(left_open("It ends in prose.") + "First this.\\nThen that, and so it goes on to the end of the page.")
    assert has_escaped_whitespace_artifact(left_open(SCRIPT) + GOES_ON + "\\nThen run it.")


def test_the_gate_puts_a_piece_back_where_it_goes_on():
    from core.brain.inference_gate import InferenceGate
    from core.utils.deadlines import get_deadline

    class Writes:
        async def generate_text_async(self, prompt, **kwargs):
            return GOES_ON

    async def served(**so_far):
        gate = InferenceGate.__new__(InferenceGate)
        gate._record_client_generation_metadata = lambda *args, **kw: None
        return await gate._generate_with_client(Writes(), "Write the script.", "", [], get_deadline(20.0), "Cortex", foreground_request=True,
                                                origin="desktop_ui", user_surface_validation_prompt="Write the script.", **so_far)

    assert asyncio.run(served(user_surface_continuation_contract=True, user_surface_continuation_partial=SCRIPT)) == GOES_ON.strip()
    assert not asyncio.run(served())


def test_a_second_try_is_given_the_prompt_the_first_was():
    from core.brain.llm import mlx_worker

    source = inspect.getsource(mlx_worker._mlx_worker_loop)
    kept, first = source.index("first_prompt = prompt"), source.index("for internal_attempt in range(max_internal_retries + 1):")
    rendered, given_the_first = source.index("render_where_the_decode_begins("), source.index("her_retry_continues(job, first_prompt, original_messages")
    given_another = source.count("her_retry_continues(job, original_prompt")
    assert rendered < kept < first < given_the_first and not given_another


def test_a_reply_short_of_small_words_is_served_and_not_learned_from():
    from core.conversation.response_reliability import assess_conversation_learning_admission

    reply = "Rain feeds rivers.\nRivers carve valleys.\nValleys shelter farms.\nFarms feed cities."
    assert _has_function_word_starvation(reply, short_ones_too=True)
    assert "function_word_starvation" in assess_conversation_learning_admission("Tell me about rain in four short lines.", reply).reasons
