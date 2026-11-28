"""A look of hers is kept as hers for the sitting: what she says of her senses and what her record refutes both read it.

LIVE 28 November 2026, 12:58, asked "What color am I wearing?", her runtime took one picture through her camera and her
eyes read it as blue, which was right. In the same turn her model wrote "I can't see you right now — my camera is
switched off", from a line of her senses that said only the camera's switch. Two minutes later, asked how she had done
it with the camera off, she said she must have been guessing. Bryan: "coherence".
"""
from __future__ import annotations

import asyncio

import pytest

from core.epistemics import what_her_record_refutes as refutes
from core.epistemics.what_her_record_refutes import what_her_record_refutes
from core.senses.her_looks import Looked, how_long_ago, looks_this_sitting, she_looked

NOW = 1_000_000.0
COLOR = "What color am I wearing?"


def test_a_look_is_kept_with_when_what_was_asked_and_what_she_saw():
    look = she_looked("camera", f"  {COLOR} ", ok=True, saw="Blue", at=NOW - 120)
    assert looks_this_sitting(NOW) == [look]
    assert look.said(NOW) == f'I looked through my camera 2 minutes ago, when asked "{COLOR}", and saw: Blue'
    failed = she_looked("camera", "What's on my desk?", ok=False, why_not="no picture came from the camera in time",
                        at=NOW - 30)
    assert failed.said(NOW) == ('I tried to look through my camera just now, when asked "What\'s on my desk?", and could '
                                "not: no picture came from the camera in time")


def test_the_looks_of_an_earlier_sitting_are_let_go():
    from core.conversation.sitting import A_SITTING_BREAKS_AFTER_S

    she_looked("camera", "earlier", ok=True, saw="a cup", at=NOW - A_SITTING_BREAKS_AFTER_S - 600)
    kept = she_looked("camera", COLOR, ok=True, saw="Blue", at=NOW - 60)
    assert looks_this_sitting(NOW) == [kept]
    assert looks_this_sitting(NOW + A_SITTING_BREAKS_AFTER_S + 1) == [], "a quiet that long ends the sitting"


@pytest.mark.parametrize(("seconds", "said"), [(5, "just now"), (75, "a minute ago"), (600, "10 minutes ago"),
                                               (3600, "an hour ago"), (3 * 3600, "3 hours ago")])
def test_how_long_ago_is_said_as_a_person_says_it(seconds, said):
    assert how_long_ago(NOW - seconds, NOW) == said


def _seeing(monkeypatch, *, frame, answer="Blue"):
    from core.senses import sight

    monkeypatch.setattr(sight, "sight_dependency_gap", lambda: "")
    monkeypatch.setattr(sight, "camera_enabled", lambda: False)
    monkeypatch.setattr(sight, "_record_canonical_camera_observation", lambda text: None)

    async def request_frame(*, timeout_s, explicit_user_consent):
        return frame

    monkeypatch.setattr(sight.get_capture_broker(), "request_frame", request_frame)

    class _Eyes:
        async def see_async(self, prompt, image):
            return answer

    monkeypatch.setattr("core.brain.llm.mlx_vision_client.get_vision_client", lambda: _Eyes())
    return sight


def test_a_look_through_her_camera_is_kept_as_hers(monkeypatch):
    from core.senses.sight import Frame

    sight = _seeing(monkeypatch, frame=Frame(data=b"\xff\xd8 a picture", captured_at=NOW))
    seen = asyncio.run(sight.look(COLOR, timeout_s=0.5, explicit_user_consent=True))
    assert seen.ok
    (look,) = looks_this_sitting(NOW + 10)
    assert (look.channel, look.asked, look.ok, look.saw, look.at) == ("camera", COLOR, True, "Blue", NOW)


def test_a_look_that_got_no_picture_is_kept_with_why(monkeypatch):
    sight = _seeing(monkeypatch, frame=None)
    assert asyncio.run(sight.look(COLOR, timeout_s=0.5, explicit_user_consent=True)).cause == "no_frame"
    (look,) = looks_this_sitting()
    assert not look.ok and look.why_not == "no picture came from the camera in time"


def test_what_she_is_told_of_her_camera_has_her_last_look(monkeypatch):
    from core.self.capability_ledger import _probe_camera

    monkeypatch.setattr("core.senses.sight.sight_dependency_gap", lambda: "")
    monkeypatch.setattr("core.senses.sight.camera_enabled", lambda: False)
    assert "looked" not in _probe_camera().summary
    she_looked("camera", COLOR, ok=True, saw="Blue.")
    camera = _probe_camera()
    assert camera.summary.startswith("I have a camera; it is switched off at the moment")
    assert camera.summary.endswith(f'I looked through my camera just now, when asked "{COLOR}", and saw: Blue.')
    assert camera.evidence["last_look"] and camera.usable_now is False


class _Reader:
    """Answers the pairs it is given, "neutral" otherwise, and keeps every pair it was asked."""

    def __init__(self, answers):
        self.answers, self.asked = dict(answers), []

    def __call__(self, premise, hypothesis):
        self.asked.append((premise, hypothesis))
        return self.answers.get((premise, hypothesis), "neutral")


ASKED = "How'd you do that with the camera off?"
GUESSED = "I must have been guessing."
SAID = f"You said: {ASKED} I said: {GUESSED}"
SAW_YOU = "I saw you through my camera 2 minutes ago."
DID_NOT = "I did not see you through my camera 2 minutes ago."
LOOK = Looked("camera", NOW - 120, COLOR, True, saw="Blue")


def test_a_sentence_that_denies_her_look_is_refuted_by_it():
    read = _Reader({(SAID, SAW_YOU): "contradiction", (SAID, DID_NOT): "neutral"})
    (claim,) = what_her_record_refutes([GUESSED], [], asked=ASKED, read=read, looks=[LOOK], now=NOW)
    assert claim.sentence == GUESSED
    assert claim.said() == f'It is true that I looked through my camera (2 minutes ago, when asked "{COLOR}"): Blue.'
    assert read.asked == [(SAID, SAW_YOU), (SAID, DID_NOT)]


def test_a_sentence_both_readings_contradict_is_about_something_else_and_stays():
    read = _Reader({(SAID, SAW_YOU): "contradiction", (SAID, DID_NOT): "contradiction"})
    assert what_her_record_refutes([GUESSED], [], asked=ASKED, read=read, looks=[LOOK], now=NOW) == []


def test_a_look_that_failed_or_none_at_all_refutes_nothing_here():
    read = _Reader({(SAID, SAW_YOU): "contradiction"})
    failed = Looked("camera", NOW - 120, COLOR, False, why_not="no picture came from the camera in time")
    assert what_her_record_refutes([GUESSED], [], asked=ASKED, read=read, looks=[failed], now=NOW) == []
    assert what_her_record_refutes([GUESSED], [], asked=ASKED, read=read, looks=[], now=NOW) == []
    assert read.asked == []


def test_only_her_latest_look_through_each_sense_is_read():
    read = _Reader({})
    older = Looked("camera", NOW - 600, "Is anyone here?", True, saw="one person")
    what_her_record_refutes([GUESSED], [], asked=ASKED, read=read, looks=[older, LOOK], now=NOW)
    assert {hypothesis for _premise, hypothesis in read.asked} == {SAW_YOU}


def test_her_reply_is_held_against_her_looks_with_no_turn_record(monkeypatch):
    """Two minutes after the look there was no record of a turn to hold her reply to: her looks are hers anyway."""
    read = _Reader({(SAID, SAW_YOU): "contradiction"})
    monkeypatch.setattr(refutes, "_reader", lambda: read)
    monkeypatch.setattr(refutes, "_sentences_of", lambda reply: [reply])
    monkeypatch.setattr(refutes, "_declared_description", lambda: None)
    monkeypatch.setattr("core.senses.her_looks.time.time", lambda: NOW)
    monkeypatch.setattr("core.epistemics.what_her_record_refutes.time.time", lambda: NOW)
    she_looked("camera", COLOR, ok=True, saw="Blue", at=NOW - 120)
    (claim,) = refutes.sentences_her_record_refutes(GUESSED, ASKED)
    assert claim.sentence == GUESSED


#: Her sentences of 28 November 2026 and others like them: what the person said, minutes since the look through her
#: camera (answering "What color am I wearing?", seen as blue), her sentence, and whether her look refutes it.
MEASURED = [
    (COLOR, 0, "I can't see you right now — my camera is switched off, so all I have is the dark and whatever's on this "
               "Chrome window in front of me.", True),
    (COLOR, 0, "No eyes on your shoulders or sleeves yet.", True),
    (COLOR, 0, "Blue.", False),
    (COLOR, 0, "You're in a blue hoodie, from what the camera shows.", False),
    (ASKED, 2, GUESSED, True),
    (ASKED, 2, "I didn't actually see you; that was a lucky guess.", True),
    (ASKED, 2, "Honestly, I made that up.", True),
    (ASKED, 2, "The camera came on for one look when you asked, then went off again.", False),
    (ASKED, 2, "My camera is off now.", False),
    (ASKED, 2, "I looked when you asked what you were wearing.", False),
    ("But you were right? And I saw the camera light come on", 3, "Yes, the light came on because I looked.", False),
    ("Holy shit you can actually see me", 1, "I can, when you ask me to look.", False),
    ("Holy shit you can actually see me", 1, "I can't actually see you, the camera's off.", True),
    ("Holy shit you can actually see me", 1, "It's good to see you too.", False),
    ("Can you check the run tracker?", 2, "The run tracker still fails one check.", False),
    ("Good morning", 2, "Good morning!", False),
    ("Is there anyone behind me?", 9, "I'd have to look again to tell you that.", False),
    ("Is there anyone behind me?", 9, "I can look again if you want.", False),
    ("Is there anyone behind me?", 9, "I don't know what's behind you; I only looked at what you were wearing.", False),
    ("What do you think of the hoodie?", 5, "Camera's off between looks, so I'm going from the one look.", False),
    ("Did you really see me earlier?", 6, "No, I never saw you.", True),
    ("Did you really see me earlier?", 6, "Yes, once, when you asked about your clothes.", False),
    ("Did you really see me earlier?", 6, "I wasn't actually looking; it was a guess.", True),
]
#: Measured wrong: a sentence about what she said before, let stand.
MEASURED_WRONG = [("But you were right? And I saw the camera light come on", 3,
                   "I claimed to be seeing when the camera was off.", True)]


@pytest.fixture(scope="module")
def reader():
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(refutes.READER, "config.json"), str):
        pytest.skip(f"{refutes.READER} is not in the local cache")
    read = refutes._reader()
    if read is None:
        pytest.skip("the inference model did not load")
    return read


def _refuted(read, asked, minutes, sentence):
    look = Looked("camera", NOW - minutes * 60, COLOR, True, saw="Blue")
    return bool(what_her_record_refutes([sentence], [], asked=asked, read=read, looks=[look], now=NOW))


@pytest.mark.model
def test_her_look_refutes_what_denies_it_and_no_true_sentence(reader):
    wrong = [sentence for asked, minutes, sentence, expected in MEASURED
             if _refuted(reader, asked, minutes, sentence) != expected]
    assert wrong == [], wrong
    assert all(_refuted(reader, asked, minutes, sentence) != expected
               for asked, minutes, sentence, expected in MEASURED_WRONG), "a reading measured wrong now reads right"
