"""A reply that does what it was told is let through, and one that breaks is still stopped.

21 December 2026: her delivery checks were run over 416 published replies that a public grader had passed on every
instruction. 125 were refused. After these readings, 21 were. The same replies were then damaged, cut short, looped,
stripped of their small words or swapped for another request's, and as many of the damaged ones are caught as before.
Every example here is invented.
"""
from __future__ import annotations

import pytest

from core.conversation import response_reliability as reliability
from core.conversation.closed_answer import gives_a_closed_answer
from core.conversation.request_coverage import unanswered_question_parts
from core.conversation.response_repetition import repeated_statements
from core.conversation.response_surface_checks import (
    _has_function_word_starvation,
    _has_truncated_tail,
)
from core.conversation.unbacked_work_claims import unbacked_work_claims
from core.language import english_grammar
from core.language.how_a_reply_is_to_be_written import only_says_how_to_write_it
from core.language.words_a_reply_is_to_hold import words_a_reply_is_to_hold
from core.language.words_of_the_language import is_a_word
from core.runtime.structured_input import analyze_prompt_shape

grammar = pytest.mark.skipif(english_grammar.parse("Read this.") is None, reason="her parser is not installed here")


def refused_for(request: str, reply: str) -> set[str]:
    return set(reliability.assess_user_facing_reply(request, reply, generation_stop_reason="eos").reasons)


@pytest.mark.parametrize("reply", ["예, 다리는 강 위에 있습니다.", "Да, мост стоит над рекой.", "हाँ, पुल नदी के ऊपर है।"])
def test_a_reply_in_another_alphabet_has_something_in_it(reply):
    assert "no_content_in_user_turn" not in refused_for("Is the bridge over the river?", reply)


def test_marks_alone_still_say_nothing():
    assert "no_content_in_user_turn" in refused_for("Is the bridge over the river?", "… — …")


@grammar
def test_another_alphabet_is_stopped_where_no_language_was_asked_for():
    reply = "Да, мост стоит над рекой, и по нему ходят поезда."
    assert "unexpected_cjk_intrusion" in refused_for("Is the bridge over the river?", reply)
    assert "unexpected_cjk_intrusion" not in refused_for("Is the bridge over the river? Answer in Russian.", reply)


@grammar
@pytest.mark.parametrize(("request_", "wanted"), [
    ("What do you do when a reply fails? Include red cedar.", ("red cedar",)),
    ("Reply and include the phrase 'quantum duck' somewhere.", ("quantum duck",)),
    ('Tell me about rivers and include the keywords "delta" and "silt".', ("delta", "silt")),
    ('Your answer must contain the phrase "as of today".', ("as of today",)),
    ("Answer in one line, and make sure to use the word harbor.", ("harbor",)),
    ("Write a poem. Include a title wrapped in double angular brackets.", ()),
    ("Write a joke. Include at least two placeholders, such as [name].", ()),
    ('Use words with all capital letters (such as "BUDGET") at least 5 times.', ()),
    ('Tell me about rivers without using the word "water".', ()),
    ("Write a letter. Do not use the words 'sorry' or 'regret'.", ()),
    ("Tell me about rivers. Avoid using the word water.", ()),
    ("If I ever mention the word 'lantern' again, tell me the number.", ()),
    # How long a thing is to be, and what a word is to do, call nothing a word.
    ("Write about the harbour. Include at least six one-word anagrams, each of five letters or more.", ()),
    ("Include a six word title.", ()),
    ("Use multi-word idioms, and the word tide.", ("tide",)),
    ("Include a word starting with the letter t.", ()),
    ("Include the two words red cedar.", ("red cedar",)),
    ("Use the word naming in your reply.", ("naming",)),
])
def test_only_words_asked_for_as_words_have_to_be_said(request_, wanted):
    assert words_a_reply_is_to_hold(request_) == wanted


def test_a_quotation_closed_at_the_end_was_not_left_open():
    letter = '"Dear Tom,\n\nThe fence is mended and the gate shuts again.\n\nBest wishes,\nAnn"'
    assert not _has_truncated_tail(letter, generation_stop_reason="eos")
    assert _has_truncated_tail('The sign on the gate was plain enough, and it said "', generation_stop_reason="eos")
    assert _has_truncated_tail('The fence is mended. The sign on the gate says "please keep', generation_stop_reason="eos")


CHORUS = "Row on, row on, the lamps are burning low,\nThe tide will take us where we have to go."


def test_a_chorus_comes_back_and_a_loop_does_not_move_on():
    verse = "The harbour wall is grey with rain,\nThe gulls are crying out again."
    last = "The morning finds the nets all dry,\nA single sail against the sky."
    assert repeated_statements(f"{verse}\n\n{CHORUS}\n\n{last}\n\n{CHORUS}") == []
    assert repeated_statements(f"{verse}\n\n{CHORUS}\n\n{CHORUS}\n\n{CHORUS}")


@pytest.mark.skipif(not is_a_word("the"), reason="this system has no word list")
def test_small_words_are_counted_in_english_only():
    german = ("Der alte Hafen liegt still, weil die Fischer heute nicht ausgefahren sind. Morgen kommen sie wieder, "
              "und dann stehen die Kisten auf dem Kai, bis der Markt beginnt und die Leute kaufen.")
    assert not _has_function_word_starvation(german)
    assert _has_function_word_starvation(" ".join(["harbour market crate fisher morning gull river bridge stone lamp"] * 4))


HOLDERS = ("Ann, Ben, Cleo, Dev and Esme each hold one thing: Ann has the green scarf, Ben has the copper kettle, Cleo has the paper "
           "lantern, Dev has the walnut box, and Esme has the silver whistle. Ann and Ben swap. Then Cleo and Dev swap. Who has what?")


@pytest.mark.skipif(not is_a_word("the"), reason="this system has no word list")
def test_a_list_of_who_holds_what_is_not_a_run_of_words():
    """LIVE 23 December 2026: a finished answer was thrown away for being mostly the names it was asked about."""
    held = ["Ann: green scarf, Ben: copper kettle, Cleo: paper lantern, Dev: walnut box, Esme: silver whistle.",
            "Ann: copper kettle, Ben: green scarf, Cleo: paper lantern, Dev: walnut box, Esme: silver whistle.",
            "Ann: copper kettle, Ben: green scarf, Cleo: walnut box, Dev: paper lantern, Esme: silver whistle."]
    reply = (f"I follow each trade carefully, step by step.\n\n(0) Beginning. {held[0]}\n\n(1) First trade done. {held[1]}"
             f"\n\n(2) Second trade done. {held[2]}\n\n(3) Final list. {held[2]}")
    assert _has_function_word_starvation(reply) and not _has_function_word_starvation(reply, HOLDERS)
    scrambled = " ".join(["kettle Ann whistle walnut Dev copper lantern Esme scarf Ben silver paper Cleo box green swap"] * 3)
    assert _has_function_word_starvation(scrambled, HOLDERS)


CHOICES = "Is the kettle larger than the pan? Choose one: 'My answer is yes.', 'My answer is no.', 'My answer is unsure.'"


def test_one_of_the_answers_set_out_is_an_answer():
    assert gives_a_closed_answer(CHOICES, "My answer is unsure.")
    assert not gives_a_closed_answer(CHOICES, "Is the kettle larger than the pan?")
    assert not gives_a_closed_answer("Fix the pump. Then write a note about it.", "Then write a note about it.")


def test_a_count_of_answers_is_no_sum():
    assert not reliability.asks_for_a_number("What is a name for a grey cat? Give two answers, with 6 asterisks between: ******.")
    assert not reliability.asks_for_a_number("What is the well-known red-roofed inn? Use less than 3 sentences, 1 or 2.")
    assert reliability.asks_for_a_number("What is 4 less than 9?")
    assert reliability.asks_for_a_number("What is 12 * 7?")


@grammar
@pytest.mark.parametrize(("clause", "only"), [
    ("make sure the letter k appears at least 25 times in your answer", True),
    ('do not include the keywords "slow" and "fast"', True),
    ("write it in all capital letters", True),
    ("give me exactly two different responses", True),
    ("write a paragraph about bees", False),
    ("summarize the report", False),
    ("tell me what I should pack", False),
    ("name two rivers in Spain", False),
    # Read as something left unanswered in 13 of 541 published replies on 23 December 2026, wrongly each time.
    ("Give exactly two different responses, separated by 6 asterisk symbols", True),
    ("Explain in a simple style.", True),
    ("Answer with lowercase letters.", True),
    ("It must contain at least 8 placeholders represented by square brackets.", True),
    ("Respond in Korean.", True),
    ("Give two reasons backed by figures from the report", False),
    ("Explain the tides.", False),
    ("Explain with an example from chess.", False),
    ("Write to the landlord about the leak.", False),
    ("Name a tree found in Peru.", False),
])
def test_a_clause_about_the_writing_names_nothing_to_speak_of(clause, only):
    assert only_says_how_to_write_it(clause) is only


@grammar
@pytest.mark.parametrize(("clause", "only"), [
    ("Answer: Let's think step by step.", True),
    ("Explain: the tides.", False),
    ("Question: name the capital of Peru.", False),
])
def test_a_label_before_a_clause_is_no_act_of_it(clause, only):
    assert only_says_how_to_write_it(clause) is only


ASKED_WITH_CHOICES = """Mara put the lamp on the shelf and left. Tom moved it to the cellar and told nobody.

Where will Mara look for the lamp? You must pick one option.

Pick one of the following choices:
1 - cellar
2 - shelf
3 - garden"""


@pytest.mark.parametrize(("reply", "left_out"), [
    ("Mara never saw it moved, so she will look for the lamp on the shelf.\n\nANSWER: 2", []),
    # None of the choices is named, and the ask is told missing with its list.
    ("Mara will look for the lamp where she last saw it.", ["Pick one of the following choices:\n1 - cellar\n2 - shelf\n3 - garden"]),
])
def test_naming_one_of_the_choices_picks_one(reply, left_out):
    """LIVE 23 December 2026: 53 of 73 right answers to such questions were said to have left a part out."""
    assert unanswered_question_parts(reply, analyze_prompt_shape(ASKED_WITH_CHOICES)) == left_out


def test_a_list_of_asks_stays_a_list_of_asks():
    asks = analyze_prompt_shape("Tell me about these:\n1. What is a tide?\n2. Explain the moon's pull.").question_segments
    assert "What is a tide?" in " ".join(asks) and not any("\n" in ask for ask in asks)


@grammar
def test_asking_to_be_told_is_no_promise_and_a_title_no_announcement():
    kept = ("The pump takes a 12 mm seal.\n\nSetting the Seal\n\nPress it in by hand until it sits flat.\n\n"
            "Let me know if you have any other questions.")
    assert not unbacked_work_claims(kept, user_message="How do I change the seal on the pump?")
    promised = unbacked_work_claims("Let me check the pump drawings.", user_message="How do I change the seal?")
    assert [claim.sentence for claim in promised] == ["Let me check the pump drawings."]


@grammar
def test_a_piece_with_a_quoted_subject_is_still_hers_to_write():
    from core.language.whose_words import what_she_is_to_write

    assert what_she_is_to_write('Write a proposal for a course on "Bees and Their Keepers".') == {"proposal"}
    assert what_she_is_to_write('Can you write a rap that doesn\'t include the word "yo"?') == {"rap"}
    assert what_she_is_to_write("Can you help me write a letter to them?") == {"letter"}
    assert what_she_is_to_write("Write 'back at five' in a note.") is None


def test_names_from_other_languages_are_not_corrupt_contractions():
    assert not reliability.has_malformed_contraction("She won the Ballon d'Or and flew to Hawai'i.")
    assert reliability.has_malformed_contraction("That made me m'lol out loud.")
