"""An answer that names one of the things the request offered is an answer, though every word of it was in the request."""
from __future__ import annotations

import pytest

from core.conversation.response_reliability import assess_user_facing_reply
from tests.test_a_long_reply_is_written_to_its_end import _asked, _Writes

pytestmark = pytest.mark.usefixtures("grammars_loaded")

REFUSED = "adds_nothing_beyond_the_question"


@pytest.mark.parametrize("request_, reply", [
    ("Was the treaty signed in Paris or Vienna?", "Vienna."),
    ("Which is heavier, the anvil or the pillow?", "The anvil"),
    ("Who would win a race between a hare and a snail?", "A hare"),
    ("Is it better to boil or steam broccoli?", "Steam"),
    ("Anna gave Ben the red ball. Who has the ball now?", "Ben"),
    ("We could leave at dawn, at noon or after supper. When is the traffic lightest?", "At dawn"),
    ("Pick tea or coffee.", "Tea"),
    ("Say whether the shop is open or shut on Mondays.", "Shut"),
    # The parser hangs the order on the clause it leads up to.
    ("Answer with one of these phrases: I agree or I do not agree.", "I agree"),
])
def test_one_of_the_things_offered_is_an_answer(request_, reply):
    """LIVE 23 December 2026: she gave her answer twice, it was refused twice, and a smaller model's words were sent."""
    assert REFUSED not in assess_user_facing_reply(request_, reply).reasons


@pytest.mark.parametrize("request_, reply", [
    ("The road was closed because the bridge had flooded. The boss wants the reason gone. Edit the sentence to drop it.", "The road was closed"),
    ("The harbour is quiet and the boats are in. Shorten the sentence.", "The harbour is quiet."),
    ("Rewrite this sentence without its second half: The harbour is quiet and the boats are in.", "The harbour is quiet"),
    ("Shorten \"The dog barked loudly at the cat\" to three words.", "The dog barked"),
    ("A gull stole my lunch. The ferry was late. Find the sentence that names a bird.", "A gull stole my lunch."),
    ("The harbour, which is small, is quiet. Remove the clause between the commas.", "The harbour is quiet"),
])
def test_a_piece_of_a_text_she_was_given_is_an_answer_to_what_is_done_with_it(request_, reply):
    """24 December 2026, 03:47: asked to change a sentence she gave the part of it that was left, and a smaller model's words were sent."""
    assert REFUSED not in assess_user_facing_reply(request_, reply).reasons


@pytest.mark.parametrize("request_, reply", [
    ("The road was closed because the bridge had flooded. Explain the sentence.", "The road was closed."),
    ("The road was closed because the bridge had flooded. Edit the sentence to drop the reason.", "Edit the sentence."),
    ("The road was closed because the bridge had flooded. Edit the sentence.", "The road was closed because the bridge had flooded."),
    ("My dog is brown. Write the story of my dog.", "My dog is brown."),
    ("My budget is large. Cut the budget.", "My budget"),
    ("The road was closed because the bridge had flooded. Why was it closed? Explain the sentence.", "The road was closed."),
])
def test_what_she_was_given_is_no_answer_where_nothing_is_done_with_it(request_, reply):
    assert REFUSED in assess_user_facing_reply(request_, reply).reasons


@pytest.mark.parametrize("request_, reply", [
    ("There is a bug in the parser. What would you check first before patching it?", "Check it."),
    ("How does the kettle work?", "The kettle."),
    ("How do I choose between a cello and a viola?", "A cello and a viola."),
    ("Which is heavier, the anvil or the pillow?", "The anvil or the pillow."),
    ("What do you think of the green shirt?", "The green shirt"),
    ("Tell me about tea or coffee.", "Tea."),
    ("Write a poem or a song.", "A song."),
    ("Answer in French or German.", "French."),
    ("Fix the heading, or the caption, of my report.", "The caption."),
])
def test_the_question_handed_back_is_still_no_answer(request_, reply):
    assert REFUSED in assess_user_facing_reply(request_, reply).reasons


@pytest.mark.parametrize("request_, reply", [
    ("Change every \"cat\" to \"dog\" in this sentence and give only the new sentence: The cat sat by the cat flap.", "The dog sat by the dog flap."),
    ("Swap the two names: Anna phoned Ben.", "Ben phoned Anna."),
    ("Put these words in the order of the alphabet: pear, apple, fig", "apple, fig, pear"),
    ("Make one sentence of these: The boat leaked. The boat was old.", "The old boat leaked."),
    ("The boat leaked. The boat was old. Join the sentences.", "The boat leaked and was old."),
    ("Rearrange the words \"home going am I\" so that they make sense.", "I am going home."),
    ("Exchange the two animals: The hare chased the snail. Give only the new sentence.", "The snail chased the hare."),
])
def test_a_text_made_over_is_an_answer_to_the_order_that_changes_it(request_, reply):
    """LIVE 24 December 2026: her right answer was refused twice, for a sentence with its words changed round has no new word in it."""
    assert REFUSED not in assess_user_facing_reply(request_, reply).reasons


@pytest.mark.parametrize("request_, reply", [
    ("Suggest a fix for this: My build is failing after the update.", "Fix the build."),
    ("My build is failing after the update. Tell me what to check first.", "Check the build."),
    ("Swap the two names: Anna phoned Ben.", "Anna phoned Ben."),
    ("Swap the two names: Anna phoned Ben.", "Swap the names."),
    ("Explain why the old boat in the harbour leaks.", "The boat leaks."),
    ("How would the words \"home going am I\" come to make sense?", "The words make sense."),
])
def test_a_few_words_of_it_are_not_the_text_made_over(request_, reply):
    assert REFUSED in assess_user_facing_reply(request_, reply).reasons


LISTED = "Copper, wood, glass: which one conducts electricity?"


@pytest.mark.asyncio
@pytest.mark.parametrize("request_, first, again, stands", [
    (LISTED, "Copper", "Copper.", True),
    # Another part of the question the second time, or the whole of it, settles nothing.
    (LISTED, "Copper", "Wood", False),
    ("Which metal conducts electricity?", "Which metal conducts electricity.", "Which metal conducts electricity.", False),
    ("How does the kettle in the kitchen work?", "The kettle.", "The kettle.", False),
])
async def test_an_answer_she_gives_again_stands(monkeypatch, request_, first, again, stands):
    """Asked again, and told it added nothing to the question, she gave the same answer."""
    from core.conversation.adds_no_answer import _STOOD_BY

    _STOOD_BY.set(("", ""))
    assert REFUSED in assess_user_facing_reply(request_, first).reasons
    engine = _Writes([first, again, again, again], ["eos"] * 4)
    reply, _trace = await _asked(monkeypatch, engine, request_)
    assert len(engine.contexts) > 1, "the first is still refused, and she is asked again"
    assert (reply == again) is stands
    assert (REFUSED not in assess_user_facing_reply(request_, again).reasons) is stands, "the later checks of this turn read it the same way"
    assert REFUSED in assess_user_facing_reply("Which of copper and wood did you mean by it?", "Did you mean.").reasons


HARBOUR = "The harbour lights are lit at dusk by the old keeper. Some boats come home after the tide has turned. "


@pytest.mark.parametrize("request_, reply", [
    (HARBOUR + "Copy the first four words of the text.", "The harbour lights are"),
    (HARBOUR + "Copy the words from the second to the tenth.", "harbour lights are lit at dusk by the old"),
    # Out of the end of one sentence and the beginning of the next.
    (HARBOUR + "Copy the stretch of words that lies between the eighth and the twelfth, the words are counted from one.", "the old keeper. Some boats"),
    (HARBOUR + "Copy the second sentence.", "Some boats come home after the tide has turned."),
    ("Repeat this sentence: The ferry leaves at noon.", "The ferry leaves at noon."),
    ("Copy the first five words of \"The gulls follow the boats in\".", "The gulls follow the boats"),
])
def test_a_copy_that_was_asked_for_is_the_answer_and_ends_where_it_was_told_to(request_, reply):
    """LIVE 24 and 25 December 2026: her copy was refused as nothing new, then taken for a reply that was cut off."""
    assert assess_user_facing_reply(request_, reply, generation_stop_reason="eos").reasons == ()


@pytest.mark.parametrize("request_, reply", [
    (HARBOUR + "Copy the first four words of the text.", "Copy the first four words of the text."),  # the order handed back
    (HARBOUR + "Copy the first four words of the text.", "The boats are home"),  # her own words for it
    (HARBOUR + "Explain what the keeper does.", "The harbour lights are"),  # nothing is to be copied
    (HARBOUR + "Copy the keeper and light a lamp.", "Some boats come home."),
])
def test_what_is_no_copy_or_was_not_to_be_one_is_judged_as_before(request_, reply):
    from core.language.picks_an_answer import is_the_copy_asked_for

    assert not is_the_copy_asked_for(request_, reply)


def test_a_copy_cut_from_outside_is_still_cut():
    reasons = assess_user_facing_reply(HARBOUR + "Copy the first ten words of the text.", "The harbour lights are lit at dusk by the", generation_stop_reason="max_tokens").reasons
    assert "truncated_tail" in reasons
