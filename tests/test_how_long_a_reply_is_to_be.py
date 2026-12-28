"""The length a request allows its reply is read from its grammar, and a reply outside it is known to be."""
from __future__ import annotations

import math

import pytest

from core.cognition.how_much_is_allowed import how_long_a_reply_is_to_be


def _read(request):
    return {limit.of: (limit.fewest, limit.most) for limit in how_long_a_reply_is_to_be(request)}


@pytest.mark.parametrize(("request_", "of", "limits"), [
    ("Tell me about kelp in at least 300 words.", "word", (300, math.inf)),
    ("Tell me about kelp. Your answer should be no longer than 30 words.", "word", (0, 30)),
    ("Describe a lighthouse in fewer than five sentences.", "sentence", (0, 4)),
    ("Describe a lighthouse in 80 to 120 words.", "word", (80, 120)),
    ("Describe a lighthouse in more than 6 sentences.", "sentence", (7, math.inf)),
])
def test_a_limit_is_read_with_the_side_it_is_on(request_, of, limits):
    assert _read(request_)[of] == limits


@pytest.mark.parametrize("request_", [
    "Describe a lighthouse. Write at least 5 words in capital letters.",
    "Describe a lighthouse and have more than 4 words be in capital letters.",
    "Describe a lighthouse with 5 to 10 capitalized words.",
    "Write four paragraphs, and let each paragraph have at least 40 words.",
    "She wrote more than 300 letters that winter. Why?",
])
def test_a_count_of_some_of_the_words_is_no_length(request_):
    assert "word" not in _read(request_)


@pytest.mark.parametrize("request_", [
    "Would your answer about kelp be longer than 40 words?",
    "Is your last reply longer than 40 words?",
    "Did you write more than 300 words yesterday?",
    "How many of these notes have more than 300 words?",
])
def test_a_length_that_is_asked_about_is_not_asked_for(request_):
    assert _read(request_) == {}


@pytest.mark.parametrize("request_", [
    "Could you explain kelp in under 40 words?",
    "What is kelp, in under 40 words?",
    "Would you explain kelp in under 40 words?",
    "Can your answer be shorter than 40 words?",
])
def test_a_question_may_still_set_the_length_of_its_answer(request_):
    assert _read(request_) == {"word": (0, 39)}


def test_a_reply_outside_the_length_is_known_to_be():
    from core.conversation.response_request_coverage import _lengths_not_kept

    asked = "Tell me about kelp in at least 30 words."
    assert _lengths_not_kept(asked, "Kelp is a large brown seaweed.") == ["missing_requested_word_count"]
    assert _lengths_not_kept(asked, "Kelp grows fast in cold water. " * 6) == []
    few = "Describe a lighthouse in fewer than three sentences."
    assert _lengths_not_kept(few, "It stands tall. It turns. It warns ships.") == ["missing_requested_sentence_count"]


def test_counters_that_differ_leave_the_length_alone():
    from core.conversation.response_request_coverage import _lengths_not_kept

    # Six words by the spaces, and more by the hyphens.
    assert _lengths_not_kept("Name the tide in at most 6 words.", "A slow-moving, wind-driven, moon-led spring tide") == []


@pytest.mark.parametrize("request_", [
    "Give three reasons to learn to cook. Keep each under 12 words.",
    "Name four birds. Keep every one under 12 words.",
    "Give each reason in under 12 words.",
    "Each must be under 12 words.",
])
def test_a_limit_on_each_is_not_a_limit_on_the_whole(request_):
    assert _read(request_) == {}


def test_a_limit_on_it_is_a_limit_on_the_whole():
    assert _read("Keep it under 12 words.") == {"word": (0, 11)}


@pytest.mark.parametrize("request_", [
    "Write a 300-word story about a lighthouse. Every paragraph must be exactly two sentences.",
    "Write three paragraphs about kelp, each with exactly two sentences.",
    "Give me five tips on sleep, with two sentences for each.",
    "List four rivers and describe each in one sentence.",
    "For each planet, reply with one sentence.",
    "Write a letter where the first paragraph has exactly two sentences.",
    "Write an email. The opening must be in exactly two sentences.",
    "Give a summary in two sentences, then list three tips.",
    "Write a haiku and explain it in two sentences.",
    "Give me one sentence on kelp and one on eels.",
])
def test_the_length_of_a_part_is_not_the_length_of_the_reply(request_):
    from core.conversation.response_reliability import repair_instruction_shape, requested_sentence_count

    assert requested_sentence_count(request_) is None
    reply = "The lamp was lit at dusk. It turned all night.\n\nA letter lay on the step. It was from the sea.\n\nHe read it twice. He wrote back."
    assert "He wrote back." in repair_instruction_shape(request_, reply)


@pytest.mark.parametrize(("request_", "count"), [
    ("Write exactly three sentences about the sea.", 3),
    ("Reply with two short sentences.", 2),
    ("Your answer must be exactly three sentences.", 3),
    ("Explain tides and answer in two sentences.", 2),
    ("Tell me about tides. Use exactly four sentences.", 4),
    ("Write an article on kelp. The article must be exactly four sentences.", 4),
    ("Write exactly three sentences. Each sentence must have ten words.", 3),
    ("In one sentence, what is a tide?", 1),
    ("Answer in one short sentence that names the harbor.", 1),
])
def test_the_length_of_the_whole_reply_is_still_read(request_, count):
    from core.conversation.response_reliability import requested_sentence_count

    assert requested_sentence_count(request_) == count


def test_words_are_counted_for_the_part_they_are_said_of():
    from core.conversation.response_reliability import _requested_word_count_range

    assert _requested_word_count_range("Write four paragraphs about kelp, each with exactly 40 words.") is None
    assert _requested_word_count_range("Write a story. Its title must be exactly six words.") is None
    assert _requested_word_count_range("Describe kelp in exactly 40 words.") == (40, 40)
    assert _requested_word_count_range("In exactly five words, state why kelp matters.") == (5, 5)


def test_where_a_text_stands_is_no_limit():
    assert _read("Sum up the story below in three sentences.") == {}
    assert _read("Tell me about kelp in under 40 words.") == {"word": (0, 39)}


@pytest.mark.parametrize(("asked", "good", "bad"), [
    ("Describe kelp in three sentences or fewer.", "Kelp is a large brown seaweed. It grows in cold, shallow water.",
     "Kelp is brown. It is a seaweed. It is large. It grows in cold water. It floats."),
    ("Describe kelp in 10 words or more.", "Kelp is a large brown seaweed that grows in cold, shallow water near rocky coasts.", "A brown seaweed."),
    ("Describe kelp in ten words or fewer.", "Kelp is a large brown seaweed.",
     "Kelp is a large brown seaweed that grows in cold, shallow water near rocky coasts."),
])
def test_or_fewer_and_or_more_are_limits_and_no_exact_count(asked, good, bad):
    """LIVE 27 December 2026: two sentences were refused for "three sentences or fewer", and so was anything over ten words for
    "10 words or more". "Ten words or fewer" was not read at all."""
    from core.conversation.response_reliability import assess_user_facing_reply

    missed = {"missing_requested_word_count", "missing_requested_sentence_count"}
    assert not missed & set(assess_user_facing_reply(asked, good).reasons)
    assert missed & set(assess_user_facing_reply(asked, bad).reasons)


def test_a_floor_sets_no_ceiling_and_words_or_phrases_no_limit():
    from core.conversation.response_reliability import requested_output_contract

    assert requested_output_contract("Describe kelp in 50 words or more.").word_max is None
    assert requested_output_contract("Describe kelp in exactly 20 words.").word_max == 20
    assert _read("List ten words or phrases that sailors use.") == {}


@pytest.mark.parametrize(("asked", "sentences", "words"), [
    # Set off at the end, a length is said of all that was asked. LIVE 27 December 2026: it was given to the last act alone.
    ("Compare a kayak with a canoe and pick one for a beginner, in exactly two sentences.", 2, None),
    ("Compare a kayak with a canoe, pick one, and tell me why, in exactly 40 words.", None, 40),
    # "Sum it up" is not "up to".
    ("List three tips for growing kelp and then sum it up in two sentences.", 2, None),
    # Another act comes after it, so it is the first one's.
    ("Give a summary of kelp in two sentences, then list three tips for growing it.", None, None),
    ("Describe the ferry, in two sentences, and list its crew.", None, None),
])
def test_a_length_at_the_end_is_said_of_all_that_was_asked(asked, sentences, words):
    from core.conversation.response_reliability import requested_output_contract

    contract = requested_output_contract(asked)
    assert (contract.sentence_count, contract.word_max) == (sentences, words)


@pytest.mark.parametrize(("request_", "limits"), [
    ("Write a 300+ word story about a ferry.", {"word": (300, math.inf)}),
    ("The post should be 600+ words long and polite.", {"word": (600, math.inf)}),
    ("Have more than 30 sentences in your response.", {"sentence": (31, math.inf)}),
    ("Use fewer than a total of 10 sentences in your entire answer.", {"sentence": (0, 9)}),
    ("The number of sentences in your answer should be in the range of 40 to 60.", {"sentence": (40, 60)}),
    ("Describe a ferry in 5 or 6 sentences.", {"sentence": (5, 6)}),
    ("Your answer must be at least 300 words and in lowercase letters.", {"word": (300, math.inf)}),
    ("Your letter must have fewer than 80 words and exactly 3 dates.", {"word": (0, 79)}),
    ("Your answer should have fewer than 10 sentences and no commas.", {"sentence": (0, 9)}),
    ("Use at least 12 sentences, but less than 200 words.", {"sentence": (12, math.inf), "word": (0, 199)}),
])
def test_a_length_is_read_beside_other_demands_and_in_other_shapes(request_, limits):
    """Fourteen limits of the public IFEval prompts, which are practice material here, were not read before 27 December 2026."""
    assert _read(request_) == limits


@pytest.mark.parametrize("request_", [
    "Put fewer than 10 words in your title.",
    "Have fewer than 5 sentences in your introduction.",
    "Use fewer than 12 words in your first sentence.",
    "The number of words in capitals should be at least 7.",
    "At least 5 words in your answer should rhyme.",
    "Write at most 3 sentences for each river.",
    "Write two sentences on kelp and fewer than 20 words on eels.",
])
def test_a_length_put_in_a_part_or_shared_out_is_not_the_reply_s(request_):
    """The first and the sixth were taken for the length of the whole reply."""
    assert _read(request_) == {}


def test_the_length_of_what_is_there_already_is_not_asked_for():
    assert _read("I wrote an essay of at least 500 words. Can you check it?") == {}
    assert _read("I have written more than 900 words so far. Can you check them?") == {}
    assert _read("My essay has to be under 300 words. Can you shorten it?") == {"word": (0, 299)}
    assert _read("Our teacher said it had to be at least 250 words. Write the essay.") == {"word": (250, math.inf)}
