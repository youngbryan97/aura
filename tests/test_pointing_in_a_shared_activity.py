import json
from types import SimpleNamespace

import pytest

from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.conversation.session_scope import conversation_session_scope, conversation_turn_var
from core.runtime.principal_context import relational_principal_scope
from core.together.a_with import Together
from core.together.taking_it_up import TakingItUp

SESSION = "127.0.0.1"
WHO = "person:ines"


@pytest.fixture
def activity(monkeypatch):
    monkeypatch.setattr("core.together.a_with._prior_timing", lambda *_: {})
    monkeypatch.setattr("core.together.a_with._on_her_record", lambda *_: None)
    with conversation_session_scope(SESSION), relational_principal_scope("ines"):
        token = conversation_turn_var.set("one")
        try:
            together = Together()
            yield together, together.begin(WHO, "looking", at=1)
        finally:
            conversation_turn_var.reset(token)


def test_marked_shared_view_reaches_the_correct_person_turn_and_activity(activity):
    together, held = activity
    held.shown("a compass", 3, shared=True)
    held.shown("a wheel", 7, shared=True)
    held.shown("a wheel", 8, shared=True)
    held.shown("a mast", 20, shared=True)
    record = SimpleNamespace(about=SimpleNamespace(read_already=lambda _: ()))
    taking = TakingItUp(together=together, record=record)
    said = "What did you think of the previous one?"
    taking.read(said, who=WHO, at=9)
    reading = json.loads(taking.of_this_turn(said))
    assert reading["observation"] == "a compass" and not reading["attention_confirmed"]
    assert reading["authority"] == "interpretation_only"
    assert "a wheel" in together.pointed_view(held, "That one?", at=9)
    with relational_principal_scope("lee"):
        assert not taking.of_this_turn(said)
        assert not together.pointed_view(held, "That one?", at=9)
    with conversation_session_scope("elsewhere"):
        assert not together.pointed_view(held, "That one?", at=9)
    together.begin(WHO, "a new activity", at=10)
    assert not taking.of_this_turn(said)


def test_two_temporal_references_keep_their_spans_and_observation_order(activity):
    together, held = activity
    held.shown("a gauge", 3, shared=True)
    held.shown("a lever", 5, shared=True)
    held.shown("a lever", 7, shared=True)
    held.shown("a lamp", 12, shared=True)
    question = "What changed between the previous image and this one?"
    data = json.loads(together.pointed_view(held, question, at=9))
    assert data["authority"] == "interpretation_only"
    references = data["references"]
    assert [question[slice(*entry["span"])] for entry in references] == ["the previous image", "this one"]
    assert [entry["observation"] for entry in references] == ["a gauge", "a lever"]
    assert all(not entry["attention_confirmed"] for entry in references)
    assert not together.pointed_view(held, "Compare that thing with this one.", at=9)
    held.shown("private", 8)
    assert not together.pointed_view(held, question, at=9)


def test_a_shared_title_does_not_make_a_new_observation_public(activity):
    together, held = activity
    held.shown("blue", 3, shared=True)
    held.shown("blue", 5)
    assert not together.pointed_view(held, "That one?", at=6)
    held.shown("green", 7, shared=True)
    assert not together.pointed_view(held, "The previous one?", at=8)
    assert not together.pointed_view(held, "That one?", at=48)
    held.shown("red", 7, shared=True)
    assert not together.pointed_view(held, "That one?", at=9)


@pytest.mark.parametrize("said", ["They asked “that one?”", "This one or that one?", "Which one?", "The scene is odd."])
def test_no_unique_point(activity, said):
    together, held = activity
    held.shown("first", 2, shared=True)
    assert not together.pointed_view(held, said, at=3)


def test_playback_reading_requires_the_same_observed_player_and_an_owner_scope(activity):
    from core.skills.watching_the_screen import OnTheirScreen
    from core.skills.watching_together import _seen_on_display

    together, held = activity
    player = object.__new__(OnTheirScreen)
    player.window = {"kCGWindowNumber": 51}
    scene = "a lighthouse"
    assert not _seen_on_display(player, {}, scene)
    assert not _seen_on_display(player, {"observed_player_window": 8}, scene)
    with bind_shared_past_scope(SharedPastScope(SESSION, "ines", "owner", desktop_continuity=True)):
        visible = _seen_on_display(player, {"observed_player_window": 51}, scene)
        held.shown("a lighthouse and other audio", 3, on_display=visible)
        assert not held.in_common(scene)
        data = json.loads(together.pointed_view(held, "That scene?", at=5))
        assert data["observation"] == scene
        assert data["source"] == "observed_playback_window" and not data["attention_confirmed"]
    assert not together.pointed_view(held, "That scene?", at=5)
    with bind_shared_past_scope(SharedPastScope(SESSION, "ines", "guest")):
        assert not together.pointed_view(held, "That scene?", at=5)


def _taking(together):
    record = SimpleNamespace(about=SimpleNamespace(read_already=lambda _: ()))
    return TakingItUp(together=together, record=record)


def test_playback_is_scoped_at_delivery_and_never_part_of_status(activity):
    together, held = activity
    held.shown("private audio", 2, on_display="display contents")
    taking = _taking(together)
    said = "That scene?"
    owner = SharedPastScope(SESSION, "ines", "owner", desktop_continuity=True)
    with bind_shared_past_scope(owner):
        taking.read(said, who=WHO, at=4)
        assert "display contents" in taking.of_this_turn(said)
        status = json.dumps(taking.status())
        assert "display contents" not in status and "private audio" not in status
        with bind_shared_past_scope(SharedPastScope(SESSION, "ines", "guest")):
            assert not taking.of_this_turn(said)
        assert "display contents" in taking.of_this_turn(said)
        held.shown("later delivery", 3)
        assert not taking.of_this_turn(said)
    assert not taking.of_this_turn(said)


def test_single_line_and_block_quote_are_not_the_same_reference(activity):
    together, held = activity
    held.shown("a boat", 2, shared=True)
    taking = _taking(together)
    line = "She wrote > That one?"
    quoted = "She wrote\n> That one?"
    taking.read(line, who=WHO, at=4)
    assert "a boat" in taking.of_this_turn(line)
    assert not taking.of_this_turn(quoted)
    taking.read(quoted, who=WHO, at=5)
    assert not taking.of_this_turn(quoted)


@pytest.mark.asyncio
async def test_guest_cannot_trigger_a_desktop_read_via_a_shared_activity(activity, monkeypatch):
    from core.together import taking_it_up

    together, _ = activity
    taking = _taking(together)

    async def senses():
        return {}

    async def forbidden():
        pytest.fail("a guest triggered a desktop read")

    monkeypatch.setattr(taking_it_up, "_her_senses_now", senses)
    monkeypatch.setattr(taking_it_up, "_the_screen_now", forbidden)
    with bind_shared_past_scope(SharedPastScope(SESSION, "ines", "guest")):
        await taking.take_what_it_needs(taking.read("That one?", who=WHO, at=4))
