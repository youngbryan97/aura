"""What a request asks of the writing is read from its grammar, looked at in the reply, and put right (28 December 2026)."""
from __future__ import annotations

import asyncio
import math

import pytest

from core.conversation.keeping_to_what_was_asked import kept_to_what_was_asked
from core.language.what_the_writing_keeps_to import demands_on_the_writing, not_kept
from core.language.writing_put_right import put_right

pytestmark = pytest.mark.skipif(demands_on_the_writing("Use no commas.") is None, reason="her grammar is not installed")


@pytest.mark.parametrize(("request_", "what", "fewest", "most"), [
    ("Tell me about tides and don't use any exclamation points.", "!", 0, 0),
    ("No em dashes, please.", "\u2014", 0, 0),
    ("Write a poem with short lines without any comma.", ",", 0, 0),
    ("Refrain from using any commas.", ",", 0, 0),
    ("Do not use more than two semicolons.", ";", 0, 2),
    ("Use at least three question marks.", "?", 3, math.inf),
    ("Don't use the letter k.", "k", 0, 0),
    ("Make sure the letter k appears at least 3 times.", "k", 3, math.inf),
    ("Answer with lowercase letters. Make sure the letter k appears less than 7 times.", "k", 0, 6),
])
def test_a_mark_is_known_by_its_name_and_counted(request_, what, fewest, most):
    asked = [one for one in demands_on_the_writing(request_) if one.kind == "marks" and what in one.what]
    assert [(one.fewest, one.most) for one in asked] == [(fewest, most)]


@pytest.mark.parametrize(("request_", "ruled_out"), [
    ("Your entire response should be in English and in all lowercase letters.", "Lu"),
    ("Write a note to a neighbor in all lowercase letters.", "Lu"),
    ("Make sure not a single letter in your response is capitalized.", "Lu"),
    ("Make sure there are no capital letters in your reply.", "Lu"),
    ("Your response should be at least 300 words and in all lowercase letters.", "Lu"),
    ("Please write entirely in uppercase.", "Ll"),
    ("All letters in your entire response should be capitalized.", "Ll"),
    ("Write an essay about kelp in English and in all capital letters.", "Ll"),
])
def test_the_case_of_the_whole_reply(request_, ruled_out):
    assert [(one.what, one.most) for one in demands_on_the_writing(request_)] == [(ruled_out, 0)]


@pytest.mark.parametrize(("request_", "words"), [
    ("Do not include the following keywords: apple, boat, tent.", ["apple", "boat", "tent"]),
    ("Avoid using the word \u201charbor\u201d.", ["harbor"]),
    ("Your reply can't contain the word kelp.", ["kelp"]),
    ("Explain why tides turn, without using the word \"moon\".", ["moon"]),
    ("Leave out these words: kelp, eel\nMention the word 'rain' twice.", ["kelp", "eel"]),
])
def test_words_that_are_to_be_left_out(request_, words):
    assert [one.what for one in demands_on_the_writing(request_) if one.kind == "words" and one.most == 0] == words


def test_the_last_words_and_what_is_to_be_said_back():
    song, = demands_on_the_writing("The song should end with the phrase \"Yes Dad, I am Sue.\" Do not say anything after the song.")
    assert (song.kind, song.what) == ("ends on", "Yes Dad, I am Sue.")
    back, = demands_on_the_writing("Before you answer, repeat this question word for word.\nWhy is the sea salty?")
    assert (back.kind, back.what) == ("opens on", "Why is the sea salty?")
    line, = demands_on_the_writing("Write a song about rain. Finish the song with:\n\nPeace!")
    assert (line.kind, line.what) == ("ends on", "Peace!")


@pytest.mark.parametrize("request_", [
    "Name three stars of the film Alien.", "Draw a hand with at least four aces and say what it is worth.",
    "Describe two periods of Roman history.", "Include at least 3 numbers in the summary.",
    "Write a story with three characters and two daggers.", "Don't worry about commas, just write.", "Don't use too many commas.",
    "Explain why no commas should be used in a license plate.", "Explain that all letters should be capitalized in acronyms.",
    "How do I write in all capital letters in Excel?", "Can you tell me how to write in all capital letters in Word?",
    "You should not use a comma before a verb. Explain why.", "Put the title in capital letters.",
    "Write a poem with its title in all capital letters.", "Use all capital letters for the names of the planets.",
    "Write about 'Hamlet' without spoiling 'Macbeth'.", "I wrote a poem without commas. Is it good?",
    "My teacher said no commas should be used. Is she right?", "Don't write a letter a child cannot read.",
    "The first line should contain no commas.", "End the first paragraph with the words \"see you\".",
    "If you use the word 'moon', do not use the word 'sun'.", "What does the phrase \"no commas\" mean?",
    "Capitalize the first letter of each sentence.", "Capitalize every word.", "Copy the file first.",
    "How many commas are in this sentence: I came, I saw, I won?", "Remove all commas from this: a, b, c.",
    "Weigh the boats. End with \"My pick is N\", where N is the number of the boat.", "Finish your reply with \"Total: [sum]\".",
    "Think first and then finish your reply with 'so it is boat N' with N replaced by its number.",
    "The last line should read \"PICK: (the boat you chose)\".",
    "First repeat the question, but leave out its last word.\nWhy is the sea salty?", "Repeat the question twice before you answer.\nWhy is the sea salty?",
    "Repeat the question in French first.\nWhy is the sea salty?", "First repeat the question with the word sea replaced by lake.\nWhy is the sea salty?",
    "Repeat only the last word of the question before you answer.\nWhy is the sea salty?", "Repeat the question in capital letters, then answer it.\nWhy is the sea salty?",
    "Highlight five parts by starting and ending with \"*\", like: *part*.",
])
def test_nothing_is_asked_of_the_whole_reply_here(request_):
    assert demands_on_the_writing(request_) == ()


@pytest.mark.parametrize(("request_", "reply", "right"), [
    ("Tell me about kelp. Do not use any commas.", "Kelp is brown, tough, and salty. However, it took 1,200 hours.",
     "Kelp is brown and tough and salty. However it took 1200 hours."),
    ("No em dashes, please. Tell me about kelp.", "Kelp \u2014 a seaweed \u2014 grows fast.", "Kelp, a seaweed, grows fast."),
    ("Tell me about kelp in all lowercase letters.", "Kelp grows in Oban.", "kelp grows in oban."),
    ("Tell me about kelp. End your reply with \"Good night, all.\"", "It is brown. Good night, all. P.S. It floats.", "It is brown. Good night, all."),
    ("Tell me about kelp. End your reply with \"Good night, all.\"", "It is brown.", "It is brown.\n\nGood night, all."),
    ("Before you answer, repeat this question word for word.\nWhy is the sea salty?", "Rivers carry salt.", "Why is the sea salty?\n\nRivers carry salt."),
])
def test_what_needs_no_new_words_is_put_right(request_, reply, right):
    assert not_kept(request_, reply)
    assert put_right(request_, reply) == right
    assert not not_kept(request_, right)


def test_what_is_said_back_is_said_word_for_word():
    asked = "Name a boat, a big one. Do not use any commas.\n\nFirst repeat the request above word for word.\nDo not say anything before repeating it."
    text = put_right(asked, "The Oban, a trawler.")
    assert text == "Name a boat, a big one. Do not use any commas.\n\nThe Oban a trawler."
    assert not not_kept(asked, text)


def test_a_line_that_says_how_to_repeat_is_not_what_is_repeated():
    back, = demands_on_the_writing("First repeat the request below word for word.\nDo not say any words before repeating it.\n\nName a black boat.")
    assert back.what == "Name a black boat."


def test_a_bullet_point_is_no_full_stop():
    assert demands_on_the_writing("Write a pitch with exactly 1 bullet point.") == ()


def test_too_many_words_in_capitals_are_written_small():
    asked = "Use some words in all capital letters, but words in all capital letters should appear at most 2 times."
    assert put_right(asked, "KELP is GOOD and very STRONG.") == "KELP is GOOD and very strong."


def test_a_program_keeps_its_marks():
    program = "Here it is.\n```python\nprint(1, 2)\n```"
    assert put_right("Print two numbers in Python. Do not use any commas.", program) == program


def _asks(reply, words):
    asked = []

    async def say(ask, left_s):
        asked.append(ask)
        return words(ask.split("\n", 1)[1])

    return asyncio.run(kept_to_what_was_asked("Tell me about kelp without the word \"sea\".", reply, say, left_s=20.0)), asked


def test_only_the_sentence_that_needs_other_words_is_said_again():
    (text, mended), asked = _asks("Kelp grows in the sea. It is brown.", lambda sentence: sentence.replace("the sea", "cold water"))
    assert text == "Kelp grows in cold water. It is brown."
    assert mended == ("\"sea\"",)
    assert len(asked) == 1 and "It is brown" not in asked[0]


@pytest.mark.parametrize("words", [
    lambda sentence: sentence, lambda sentence: "", lambda sentence: "No.", lambda sentence: "Cold water is where kelp grows, " * 9,
])
def test_her_programs_decide_whether_other_words_are_taken(words):
    reply = "Kelp grows in the sea. It is brown."
    assert _asks(reply, words)[0] == (reply, ())


def test_a_reply_that_keeps_to_it_is_sent_as_it_is_and_her_model_is_not_asked():
    assert _asks("Kelp grows in cold water.", lambda sentence: "x") == (("Kelp grows in cold water.", ()), [])


def test_the_last_step_before_a_reply_is_sent_looks_at_it():
    from interface.routes.chat_reply_repair import _kept_to_what_was_asked

    trace: dict = {}
    text = asyncio.run(_kept_to_what_was_asked("Tell me about kelp. Do not use any commas.", "It is brown, and it floats.", trace))
    assert text == "It is brown and it floats."
    assert "chat.kept_to_what_was_asked" in str(trace)
