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
