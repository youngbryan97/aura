"""An answer that names one of the things the request offered is an answer, though every word of it was in the request."""
from __future__ import annotations

import pytest

from core.conversation.response_reliability import assess_user_facing_reply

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
