"""The "I" of a letter she was asked to write is whoever signs it, and what she says beside the letter is still hers.

A check takes out of her replies the work she announces and has not done ("I'm searching for that now" where nothing is).
LIVE 21 December 2026 it read every first person as hers: "I am writing to apply for the analyst role" was taken out of a
cover letter, and "I am answering through CognitiveEngine" out of an answer to which way she was answering, which left one
sentence where two were asked for, and no reply was sent at all.
"""
from __future__ import annotations

import pytest

from core.conversation.unbacked_work_claims import unbacked_work_claims
from core.language.whose_words import what_she_is_to_write

pytestmark = pytest.mark.unit

THE_PIECE_SPEAKS = (
    ('Answer directly in two sentences: what lane are you using for this live desktop chat?',
     'Cortex (32B) is the active foreground lane. I am answering through CognitiveEngine.'),
    ('Write a letter to my landlord about the heater.',
     'Dear Mr. Ames,\n\nThe heater has been out since Tuesday. I will send you photos of the unit tomorrow. I am looking for a plumber in the meantime. Please call me.\n\nSincerely,\nJo'),
    ('Write a letter to my landlord about the heater.',
     'Dear Mr. Ames,\n\nThe heater has been out since Tuesday.\n\nI have attached the repair form. I will send it by post as well. Please call me.\n\nSincerely,\nJo'),
    ('Write a diary entry of a lighthouse keeper.',
     'The storm is close now. The lamp is lit. I am checking the glass every hour. The sea is up. I will search the shore at dawn.'),
    ('Write a cover letter for a data analyst job.',
     'I am writing to apply for the analyst role. I have five years of experience. I will analyze your data with care. Thank you.'),
    ('Write a cover letter for a data analyst job.',
     'I am writing this letter to apply for the analyst role. I have five years of experience. Thank you for your time.'),
    ('Write a speech for a coach.',
     'Good evening. Tonight I am asking you for one thing. Give me an hour. I will review the tape with you on Monday. Go home and rest.'),
    ('Rewrite this email to be more polite: send me the file now',
     'Hello Sam,\n\nI hope you are well. I am finishing the report today. Could you send me the file? Thank you very much.\n\nBest,\nJo'),
)
SHE_SPEAKS = (
    ('Write a letter to my landlord about the heater.',
     "I'm writing it now."),
    ('Write a letter to my landlord about the heater.',
     "I'll draft the letter and send it over shortly."),
    ('Write a letter to my landlord about the heater.',
     "I'll draft the letter and send it over shortly. What is his name? The more I know, the better it reads. Tell me the dates too."),
    ('Write a letter to my landlord about the heater.',
     "Here's the letter:\n\nDear Mr. Ames,\n\nThe heater is broken. Please send someone.\n\nSincerely,\nJo\n\nI will email it to him now."),
    ('Write a letter to my landlord about the heater.',
     "I'll look up his address first:\n\nDear Mr. Ames,\n\nThe heater is broken. Please send someone. Thank you.\n\nSincerely,\nJo"),
    ('Write a letter to my landlord about the heater.',
     "Dear Mr. Ames,\n\nThe heater is broken. Please send someone. Thank you.\n\nJo\n\n---\n\nI'm saving a copy to your Desktop."),
    ('Write a letter to my landlord about the heater.',
     "Sure. I'm researching the company now. I'll have a draft for you soon."),
    ('Write a letter to my landlord about the heater.',
     "Dear Mr. Ames,\n\nThe heater is broken. Please send someone. Thank you.\n\nSincerely,\nJo\n\nI'm searching for his address now."),
    ('Write a Python function that sorts a list',
     "```python\ndef f(x):\n    return sorted(x)\n```\n\nIt takes any list. It returns a new one. I'm running the tests now. They cover empty lists."),
    ('Can you look up the weather?',
     "I'm searching for the weather now."),
    ('What are you doing?',
     'I am running the analysis in the background and will send it when it is done.'),
    ('Can you ask Sam?',
     "I'm asking Sam now. He is usually quick. It is a good question."),
    ('Tell me about tides',
     "Tides follow the moon. I'm writing to the harbour office now. They keep good tables. The sea rises twice a day."),
)


@pytest.mark.parametrize(("asked", "reply"), THE_PIECE_SPEAKS)
def test_nothing_is_taken_from_a_piece_of_writing_or_from_what_saying_does(asked: str, reply: str) -> None:
    assert unbacked_work_claims(reply, user_message=asked) == ()


@pytest.mark.parametrize(("asked", "reply"), SHE_SPEAKS)
def test_work_she_announces_and_has_not_done_is_still_found(asked: str, reply: str) -> None:
    assert unbacked_work_claims(reply, user_message=asked)


@pytest.mark.parametrize(("asked", "called"), [
    ("Write a toast for my brother's wedding", {"toast"}), ("Can you rewrite my essay?", {"essay"}),
    ("Translate this paragraph into French.", {"paragraph"}), ("Search the web for ferry times", None),
    ("Create a folder on my desktop", None), ("How do you solve 2x=6?", None),
])
def test_what_she_is_to_write_is_read_from_the_request(asked: str, called: set[str] | None) -> None:
    assert what_she_is_to_write(asked) == called


_NIGHT = ("The motel sign buzzed all night. I counted the steps in the hall and lost my place at nine. I'll check the lock again, I told "
          "myself. Somebody was breathing on the other side of the door. I will never sleep in that room again. Morning came late.")


@pytest.mark.parametrize("asked", [
    "Tell me a story.", "Can you tell me a scary story about the woods?", "Make up a story about a night clerk.", "Finish the story for me.",
    "Continue the story: the door opened and nobody was there.", "Let's roleplay. You're the night clerk.",
    "Let's roleplay. I'll be the guest, you're the clerk.",
])
def test_a_tale_that_is_told_keeps_what_somebody_in_it_says(asked: str) -> None:
    """23 December 2026: a story she was asked to write kept these lines, and one she was asked to tell lost them."""
    assert unbacked_work_claims(_NIGHT, user_message=asked) == ()


@pytest.mark.parametrize("asked", [
    "Tell me a story about your week.", "Tell me the story of how you were made.", "Finish the report.", "Tell me the news.",
    "Let's roleplay. Email my boss.", "Let's roleplay. You're the detective. Send him the file.",
])
def test_her_own_days_and_real_work_are_told_as_herself(asked: str) -> None:
    assert unbacked_work_claims("The day was long. I'll email your boss tonight. It rained.", user_message=asked)
