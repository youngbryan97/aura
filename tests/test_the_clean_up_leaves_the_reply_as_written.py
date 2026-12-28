"""The last clean-up of a reply takes out what is not hers to say, and nothing the person asked for.

27 December 2026: run over 541 published replies to open practice requests, it made 39 right ones wrong and one wrong one
right. It took off quotation marks that had been asked for, lines such as "[Your Name]" in a letter, a question the request
said to end on, and everything after "Operating" in "Operating System: macOS".
"""
from __future__ import annotations

import pytest

from core.conversation.response_reliability import _normalize_prose_format
from core.runtime.what_this_turn_asks import begin_request_reading
from core.synthesis import stabilize_user_facing_response, strip_meta_commentary, strip_role_artifacts
from core.utils import labels_of_her_instructions as labels
from core.utils.whose_turn_a_label_opens import where_another_turn_begins

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _no_labels_shown(monkeypatch):
    monkeypatch.setattr(labels, "_SHOWN", {})
    close = begin_request_reading()
    yield
    close()


@pytest.mark.parametrize("reply", [
    "Spec sheet\n\nOperating System: macOS 26\nMemory: 64 GB",
    "Roles\n\nAdmin User: can change anything.\nGuest User: can only look.",
    "The Digestive System: how it works.\nFood goes in at the top.",
    "These people have access.\n\nUser accounts expire after a year.",
    "Dear Ms. Hale,\n\nThank you for the tour.\n\n[Your Name]\n[Phone Number]",
    "Lesson plan\n\nObjectives:\nLearn to float.\n\nMaterials:\nA towel.",
    '"The tide was out and the boats lay on their sides."',
])
def test_what_belongs_to_the_reply_stays(reply):
    said = "Write it for me, please."
    assert strip_meta_commentary(reply, said) == reply
    assert stabilize_user_facing_response(reply, said) == reply


@pytest.mark.parametrize(("reply", "kept"), [
    ("It is done.User: And what now?", "It is done."),
    ("It is done.\nAssistant: Anything else?", "It is done."),
    ("Aura: It is done.", "It is done."),
    ("180 User: next one", "180"),
    ("<|im_start|>assistant\nIt is done.<|im_end|>\n<|im_start|>user\nMore", "It is done."),
])
def test_a_turn_that_is_someone_elses_still_goes(reply, kept):
    assert strip_role_artifacts(reply, "Is it done?") == kept


def test_a_talk_between_speakers_the_person_named_is_kept_whole():
    talk = "User: My screen is black.\nAssistant: Hold the power button down.\nUser: That did it."
    assert strip_role_artifacts(talk, "Write a short talk between a user and an assistant.") == talk
    assert strip_role_artifacts("Fine.\nUser: And now?", "Is it fine?") == "Fine."


def test_a_label_goes_only_when_her_instructions_carried_it():
    reply = "[Current Focus]\nThe boat leaves at nine."
    assert strip_meta_commentary(reply, "When does it leave?") == reply
    labels.note_the_labels_in([{"role": "system", "content": "[CURRENT FOCUS]\nthe harbor"}])
    assert strip_meta_commentary(reply, "When does it leave?") == "The boat leaves at nine."
    assert strip_meta_commentary(reply, "Put [Current Focus] at the top.") == reply


def test_what_the_person_wrote_is_not_taken_for_her_label():
    labels.note_the_labels_in([{"role": "user", "content": "[Your Name]"}, {"role": "system", "content": None}])
    labels.note_the_labels_in(None, "<|im_start|>system\n[Harbor Notes]\ncalm<|im_end|>\n<|im_start|>user\n[Your Name]<|im_end|>")
    assert not labels.is_one_of_hers("[Your Name]")
    assert labels.is_one_of_hers("[HARBOR NOTES]")


def test_a_list_inside_a_list_keeps_its_indent():
    text = "Packing:\n\n- Clothes:\n  - socks\n  - a coat\n- Food"
    assert _normalize_prose_format(text) == text
    assert _normalize_prose_format("Let's break this down:- Total: nine") == "Let's break this down:\n- Total: nine"


def test_code_is_not_read_for_speakers():
    reply = "Use this.\n\n```yaml\nUser: root\nHuman: no\n```\n\nThen restart."
    assert where_another_turn_begins(reply) is None


def test_an_ending_the_request_holds_word_for_word_stays():
    from core.conversation.a_piece_asked_for import without_a_question_of_her_own_at_the_end

    reply = "The shop opens at ten. Is there anything else I can help with?"
    asked = "When does it open? Finish with this exact phrase: Is there anything else I can help with?"
    assert without_a_question_of_her_own_at_the_end(reply, asked) == reply
