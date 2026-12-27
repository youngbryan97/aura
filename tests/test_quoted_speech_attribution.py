"""Speech claims keep their speaker and their status as literal evidence."""

import pytest

from core.conversation.quoted_speech_attribution import (
    quoted_speech_attribution_conflicts,
    unfinished_quoted_speech_attribution,
)
from core.dialogue.referents import AURA, OWNER

OWNER_WORDS = "I am anxious because my orchid wilted."


@pytest.mark.parametrize("prior_quoting", [False, True])
def test_explicit_self_quote_of_an_owner_utterance_keeps_actual_speaker(prior_quoting):
    dialogue = [{"role": "user", "content": OWNER_WORDS}]
    if prior_quoting:
        dialogue.append({"role": "assistant", "content": f'You said "{OWNER_WORDS}".'})
    reply = 'The topic matters to me. When I said “I’m anxious because my orchid wilted,” I meant it. My next point follows.'
    conflict, = quoted_speech_attribution_conflicts(reply, dialogue)
    assert conflict.reason == "other_speaker"
    assert (conflict.claimed_speaker, conflict.evidence_role) == (AURA, OWNER)
    assert conflict.evidence == OWNER_WORDS
    assert reply[conflict.start:conflict.end] == 'I said “I’m anxious because my orchid wilted,”'
    assert reply[conflict.sentence_start:conflict.sentence_end] == conflict.sentence
    assert conflict.sentence == 'When I said “I’m anxious because my orchid wilted,” I meant it.'


def test_repeated_attribution_cannot_stand_in_for_the_original_utterance():
    prior_attribution = f'I said "{OWNER_WORDS}" earlier.'
    dialogue = [{"role": "user", "content": OWNER_WORDS}, {"role": "assistant", "content": prior_attribution}]
    reply = f'When I said "{OWNER_WORDS}" I was describing my situation.'
    conflict, = quoted_speech_attribution_conflicts(reply, dialogue)
    assert conflict.reason == "other_speaker" and conflict.evidence_role == OWNER
    dialogue.append({"role": "assistant", "content": OWNER_WORDS})
    assert not quoted_speech_attribution_conflicts(reply, dialogue)


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("report", [
    '“I am anxious because my orchid wilted,” I whispered.',
    '“I am anxious because my orchid wilted” was written by me.',
    'I murmured, “I am anxious because my orchid wilted.”',
])
def test_reporting_constructions_bind_the_speaker_on_either_side(report):
    dialogue = [{"role": "user", "content": OWNER_WORDS}, {"role": "assistant", "content": report}]
    conflict, = quoted_speech_attribution_conflicts(report, dialogue)
    assert conflict.contradicted
    assert (conflict.claimed_speaker, conflict.evidence_role) == (AURA, OWNER)


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("reply", [
    '“I am anxious because my orchid wilted,” I would whisper.',
    '“I am anxious because my orchid wilted,” I never whispered.',
    '“I am anxious because my orchid wilted,” I whispered if you are right.',
    '“I am anxious because my orchid wilted,” I imagined.',
])
def test_a_scoped_or_nonreporting_predicate_does_not_bind_the_speaker(reply):
    assert not quoted_speech_attribution_conflicts(reply, [{"role": "user", "content": OWNER_WORDS}])


def test_prior_assistant_address_can_prove_a_reversed_speech_frame():
    earlier = "You were worried about your climbing class."
    reply = 'I wrote “I was worried about my climbing class”.'
    conflict, = quoted_speech_attribution_conflicts(reply, [{"role": "assistant", "content": earlier}])
    assert conflict.reason == "opposite_perspective"
    assert conflict.evidence == earlier


def test_multiple_related_other_person_descriptions_leave_a_quote_unverified():
    dialogue = [
        {"role": "assistant", "content": "You've spent months nurturing that fragile cactus. You can feel relieved tonight."},
    ]
    reply = 'If that holds, then when I said “I’m relieved because my cactus survived,” that was true.'
    conflict, = quoted_speech_attribution_conflicts(reply, dialogue)
    assert conflict.reason == "unverified_direct_quote"
    assert not conflict.contradicted
    assert conflict.evidence_role == AURA
    assert "cactus" in conflict.evidence and "relieved" in conflict.evidence


@pytest.mark.parametrize("reply", [
    'If I said “I’m anxious because my orchid wilted,” that would be odd.',
    'Suppose that I said “I’m anxious because my orchid wilted”.',
    'I think I said “I’m anxious because my orchid wilted”.',
    'Did I say “I’m anxious because my orchid wilted”?',
    'Do you think I said “I’m anxious because my orchid wilted”?',
    'I never said “I’m anxious because my orchid wilted”.',
    'You said “I’m anxious because my orchid wilted”.',
    'I might say “I’m anxious because my orchid wilted”.',
    'For example: `I said "I am anxious because my orchid wilted".`',
    '```text\nI said "I am anxious because my orchid wilted".\n```',
    '> I said "I am anxious because my orchid wilted".',
    'When I said "I am anxious"...',
])
def test_hypothetical_short_and_correctly_attributed_quotations_are_preserved(reply):
    assert not quoted_speech_attribution_conflicts(reply, [{"role": "user", "content": OWNER_WORDS}])


def test_same_quote_from_both_speakers_cannot_establish_a_reversal():
    dialogue = [{"role": "user", "content": OWNER_WORDS}, {"role": "assistant", "content": OWNER_WORDS}]
    assert not quoted_speech_attribution_conflicts('When I said “I’m anxious because my orchid wilted,” I meant it.', dialogue)


def test_other_speakers_embedded_quote_and_unrelated_history_are_not_conflict_evidence():
    reply = 'When I said “I’m anxious because my orchid wilted,” I meant it.'
    assert not quoted_speech_attribution_conflicts(reply, [
        {"role": "user", "content": f'Aura told me "{OWNER_WORDS}".'},
        {"role": "assistant", "content": "It's an interesting topic."},
        {"role": "tool", "content": OWNER_WORDS},
    ])


@pytest.mark.parametrize("delivered", [False, True])
def test_relaying_somebody_elses_words_does_not_make_them_the_owners(delivered):
    relay = f"From Rowan: {OWNER_WORDS}"
    reply = f'I said “{OWNER_WORDS}” earlier.'
    history = [{"role": "assistant", "content": "We discussed plants earlier."}]
    if delivered:
        history.insert(0, {"role": "user", "content": relay})
    assert not quoted_speech_attribution_conflicts(reply, history, user_message="Who said that?" if delivered else relay)


@pytest.mark.parametrize(("reply", "unfinished"), [
    ('When I said “I’m anxious. The orchid wilted', True),
    ('When I said “', True),
    ('When I said “I’m anxious.”', False),
    ('If I said “I’m anxious.', False),
    ('She wrote “I’m anxious.', False),
    ('```text\nI said "I am anxious.', False),
])
def test_streaming_quote_admission_waits_for_the_literal_boundary(reply, unfinished):
    assert unfinished_quoted_speech_attribution(reply) is unfinished


def test_explicit_literal_or_fictional_request_retains_authored_quotation():
    reply = 'When I said “I’m anxious because my orchid wilted,” I meant it.'
    dialogue = [{"role": "user", "content": OWNER_WORDS}]
    for request in (f'Reply exactly with: "{reply}"', 'Write a scene about a gardener.'):
        assert not quoted_speech_attribution_conflicts(reply, dialogue, user_message=request)
        assert not unfinished_quoted_speech_attribution(reply[:30], user_message=request)


@pytest.mark.parametrize("request_text", [
    'She said “Write a scene.” What did you do?',
    'You told me to write a story.',
    'Don’t write a scene.',
    'Do you know how to write a story?',
    'My friend calls this roleplay. What did you send?',
    'Write a scene and email it.',
    'Write a monologue then send it.',
    'Write a monologue and a report.',
    'Write a story. Did you send it?',
    'Write a poem about roleplay.',
    'Roleplay as the doctor and email my file.',
    '> Write dialogue between two pilots.',
    'Can we talk about “roleplay”?',
    'I wish I could write a monologue.',
    'Suppose you write a story.',
])
def test_relayed_or_mixed_authorship_never_excuses_real_promises_or_reassigned_speech(request_text):
    from core.conversation.unbacked_work_claims import requests_authored_dialogue, unbacked_work_claims

    assert not requests_authored_dialogue(request_text)
    assert unbacked_work_claims("I will send the document later today.", user_message=request_text)
    dialogue = [{"role": "user", "content": OWNER_WORDS}]
    reply = 'When I said “I’m anxious because my orchid wilted,” I meant it.'
    assert quoted_speech_attribution_conflicts(reply, dialogue, user_message=request_text)
    assert unfinished_quoted_speech_attribution(reply[:30], user_message=request_text)


@pytest.mark.parametrize("request_text", [
    "Could you write me a short story?", "Write a scene about a gardener who sends an email.",
    "Write dialogue between two pilots.", "Write a monologue for the witness.",
    "Roleplay as a courier.", "Can you roleplay a guide?", "Let’s roleplay.",
])
def test_a_character_can_still_speak_in_a_request_for_one_piece(request_text):
    from core.conversation.unbacked_work_claims import requests_authored_dialogue, unbacked_work_claims

    assert requests_authored_dialogue(request_text)
    assert not unbacked_work_claims("I will send the document later today.", user_message=request_text)
