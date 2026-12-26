"""In the bubble she is keeping the person company, and what is on screen reaches her as it does in any with.

Bryan, 15 November 2026: "unprompted advice and commentary. that's agency. just giving thoughts on the screen she
should be seeing when she feels its appropriate or has something to add ... the idea ultimately is for aura to always
have presence". Her remark at the desk was gated on a list of fault words, so the job application he was filling in
never reached her; in a with, whether to say something is her interest and the with's expected utility
(core/together/remarks.py, core/together/when_to_say_something.py).
"""
from __future__ import annotations

import asyncio
import time

import pytest

pytestmark = pytest.mark.unit

PERSON = "person:bryan"


@pytest.fixture
def presence(monkeypatch):
    from core.perception import ambient_presence
    from core.perception.observation_evidence import Observation, ObservationKind
    from core.together import a_with

    monkeypatch.setattr(a_with, "_TOGETHER", a_with.Together())
    monkeypatch.setattr("core.together.taking_it_up.the_person_she_is_with", lambda: PERSON)
    monkeypatch.setattr(ambient_presence, "_proactivity_suppressed", lambda: False)
    routed: dict[str, object] = {"seen": Observation(ObservationKind.SCREEN_TEXT, "Five layers", source="Editor")}

    async def in_a_with(held, _observation, **kwargs):
        routed["with"] = held
        routed["kwargs"] = kwargs
        words = "That second question wants the five layers of one thing you built, not five things."
        def displayed(at):
            routed.setdefault("displayed", []).append(at)
        return words if kwargs["offer"](words, displayed) else ""

    monkeypatch.setattr("core.together.remarks.remark_in_a_with", in_a_with)

    async def kept(words, *, origin, remark_id, at):
        routed.setdefault("kept", []).append((words, origin, remark_id))
        routed.setdefault("kept_at", []).append(at)
        return True

    monkeypatch.setattr("core.conversation.said_unasked.she_said_unasked", kept)
    held = ambient_presence.AmbientPresence()
    monkeypatch.setattr(held, "_current_screen_observation", lambda **_kwargs: routed.get("seen"))
    return held, routed


def test_in_the_bubble_what_she_sees_goes_to_the_company_she_is_keeping(presence):
    from core.perception.ambient_presence import KEEPING_COMPANY, PresenceMode

    held, routed = presence
    held.set_mode(PresenceMode.BUBBLE)

    asyncio.run(held._consider_speaking(None))

    assert routed["with"].who == PERSON and routed["with"].what == KEEPING_COMPANY
    from core.perception.ambient_utterance import compose_at_the_desk

    assert routed["kwargs"]["against_usual"] is True and routed["kwargs"]["compose"] is compose_at_the_desk
    assert held.state()["has_utterance"] is True


def test_what_she_says_in_the_bubble_is_kept_in_her_conversation(presence):
    """LIVE 15 November 2026: a remark in the bubble was shown and kept nowhere, so her next turn could not see it."""
    from core.perception.ambient_presence import PresenceMode

    held, routed = presence
    held.set_mode(PresenceMode.BUBBLE)

    asyncio.run(held._consider_speaking(None))

    receipt = held.state()["utterance_id"]
    assert "kept" not in routed and "displayed" not in routed
    assert asyncio.run(held.acknowledge_utterance(receipt))
    assert asyncio.run(held.acknowledge_utterance(receipt))
    assert routed["kept"] == [(
        "That second question wants the five layers of one thing you built, not five things.", "ambient_remark", receipt)]
    assert len(routed["displayed"]) == 1
    assert routed["displayed"] == routed["kept_at"]


@pytest.mark.parametrize("change", ["conversation", "screen", "window", "quiet"])
def test_queued_shared_remark_cannot_be_presented_after_its_context_changes(presence, monkeypatch, change):
    from core.conversation import sitting
    from core.perception import ambient_presence
    from core.perception.observation_evidence import Observation, ObservationKind

    host, routed = presence
    now = time.time()
    original = sitting.DeskConversation("first-session", "bryan", "first-turn", now)
    current = [original]
    monkeypatch.setattr(sitting, "current_desk_conversation", lambda: current[0])
    host.set_mode(ambient_presence.PresenceMode.BUBBLE)
    host._last_context = ambient_presence.ScreenContext(app="Editor", title="First document", owner_pid=42)
    asyncio.run(host._consider_speaking(None))
    receipt = host.state(surface="native-bubble")["utterance_id"]
    assert receipt

    if change == "conversation":
        current[0] = sitting.DeskConversation("second-session", "bryan", "second-turn", now + 1)
    elif change == "screen":
        routed["seen"] = Observation(ObservationKind.SCREEN_TEXT, "Another document", source="Editor")
    elif change == "window":
        host._last_context = ambient_presence.ScreenContext(app="Editor", title="Second document", owner_pid=42)
    else:
        monkeypatch.setattr(ambient_presence, "_proactivity_suppressed", lambda: True)

    if change == "conversation":
        assert not asyncio.run(host.acknowledge_utterance(receipt))
    state = host.state(surface="native-bubble")
    assert not state["has_utterance"] and state["utterance"] == state["utterance_id"] == ""
    assert not asyncio.run(host.acknowledge_utterance(receipt))
    assert "displayed" not in routed and "kept" not in routed


def test_hiding_her_ends_the_company_kept_at_the_desk_and_her_window_does_not(presence):
    """Her window up, the person is still there and so is she; hidden, she observes nothing and says nothing."""
    from core.perception.ambient_presence import PresenceMode
    from core.together.a_with import get_together

    held, _routed = presence
    held.set_mode(PresenceMode.BUBBLE)
    asyncio.run(held._consider_speaking(None))
    held.set_mode(PresenceMode.WINDOW)
    assert get_together().current(PERSON) is not None

    held.set_mode(PresenceMode.HIDDEN)

    assert get_together().current(PERSON) is None


def test_with_her_window_up_what_she_sees_goes_to_the_company_she_is_keeping(presence):
    """With her window up her remark was gated on a list of fault words (core/perception/ambient_utterance.py, removed
    17 November 2026): a form, a draft or a conversation on screen never reached her, and two of her own earlier
    replies with "failed:" in them did."""
    from core.perception.ambient_presence import KEEPING_COMPANY, PresenceMode

    held, routed = presence
    held.set_mode(PresenceMode.WINDOW)

    asyncio.run(held._consider_speaking(None))

    assert routed["with"].who == PERSON and routed["with"].what == KEEPING_COMPANY


def test_her_own_window_in_front_is_not_something_she_remarks_on(presence):
    """LIVE 17 November 2026, 09:50: her own window in front, her remark described her own window."""
    from types import SimpleNamespace

    from core.perception.ambient_presence import PresenceMode

    held, routed = presence
    held.set_mode(PresenceMode.WINDOW)
    routed["seen"] = SimpleNamespace(capture="This did not complete: read screen text failed", source="Python",
                                     detail={"drawn_by_her": True})

    asyncio.run(held._consider_speaking(None))

    assert "with" not in routed and held.state()["has_utterance"] is False


def test_a_remark_cannot_follow_its_screen_into_another_observation(presence, monkeypatch):
    from core.perception.observation_evidence import Observation, ObservationKind

    held, routed = presence

    async def remark_after_screen_moves(_with, observation, *, offer, **_kwargs):
        assert observation is routed["seen"]
        routed["seen"] = Observation(ObservationKind.SCREEN_TEXT, "Another document", source="Editor")
        assert not offer("I saw five layers.", lambda at: pytest.fail("stale offer was displayed"))
        return ""

    monkeypatch.setattr("core.together.remarks.remark_in_a_with", remark_after_screen_moves)
    asyncio.run(held._consider_speaking(None))
    assert not held.state()["has_utterance"]
    assert "kept" not in routed


def test_a_window_is_hers_when_her_process_or_one_it_started_owns_it(resource_observer):
    import os

    from core.perception.ambient_presence import ScreenContext
    from core.runtime.resource_observation import ProcessObservation

    aura_pid = os.getpid()
    child_pid, other_pid = aura_pid + 1, aura_pid + 2
    resource_observer.configure_processes([
        ProcessObservation(resource_observer.provenance, child_pid, aura_pid, 1.0, "running",
                           "child", (), 0, ancestor_pids=(aura_pid, 1)),
        ProcessObservation(resource_observer.provenance, other_pid, 1, 1.0, "running",
                           "other", (), 0, ancestor_pids=(1,)),
    ])
    assert ScreenContext(app="Python", owner_pid=aura_pid).drawn_by_her is True
    assert ScreenContext(app="Python", owner_pid=child_pid).drawn_by_her is True
    assert ScreenContext(app="Python", owner_pid=other_pid).drawn_by_her is False
    assert ScreenContext(app="Python", owner_pid=aura_pid + 3).drawn_by_her is None
    assert ScreenContext(app="Aura").drawn_by_her is False


def test_the_person_at_the_desk_is_someone_she_knows_by_name():
    """LIVE 15 November 2026: the company she kept was held with "person:someone at desktop_email_reply"."""
    from types import SimpleNamespace

    from core.together.taking_it_up import who_she_is_with

    def person(key, last):
        return SimpleNamespace(kind="person", key=key, last=last, under_way={})

    record = SimpleNamespace(_things={
        "a": person("person:bryan", 2580),
        "b": person("person:someone at desktop_email_reply", 2593),
    })
    assert who_she_is_with(record, by_name=True) == "person:bryan"
    assert who_she_is_with(record) == "person:someone at desktop_email_reply"
    nobody_named = SimpleNamespace(_things={"b": person("person:someone at desktop_ui", 10)})
    assert who_she_is_with(nobody_named, by_name=True) == "person:someone at desktop_ui"


def test_a_with_begun_without_a_word_carries_on_from_the_sitting_going_on_now(monkeypatch):
    """LIVE 15 November 2026: she judged a remark worth making twice, and nothing was composed."""
    from core.together import remarks
    from core.together.a_with import With

    monkeypatch.setattr(remarks, "said_since", lambda began: [] if began > 0 else [
        (time.time() - 60.0, "user", "Not bad, slept okay."), (time.time() - 30.0, "assistant", "Glad to hear it.")])
    seen: dict[str, object] = {}

    class Router:
        async def think(self, _prompt, *, messages, **_kwargs):
            seen["messages"] = messages
            return "That second question wants one thing you built, five levels down."

    monkeypatch.setattr("core.container.ServiceContainer.get", lambda name, default=None: Router() if name == "llm_router" else default)
    held = With(who=PERSON, what="keeping company at the desk", began=100.0)

    said = asyncio.run(remarks._her_remark(held, "Describe something you built from scratch.", "TextEdit"))

    assert said.startswith("That second question")
    assert [m["role"] for m in seen["messages"]] == ["user", "assistant", "assistant", "tool"]
    assert seen["messages"][-2]["tool_calls"][0]["function"]["name"] == "computer_use", "her look is her own call"
    assert seen["messages"][-1]["content"] == "TextEdit\nDescribe something you built from scratch."


def test_a_highlight_nobody_asked_for_or_invited_is_still_refused():
    from core.perception.screen_highlight import highlight

    result = asyncio.run(highlight("Submit application"))

    assert not result.shown and "asked for" in result.reason


def test_at_the_desk_an_ordinary_look_is_worth_nothing_against_the_ones_before_it(monkeypatch):
    """LIVE 15 November 2026: a still screen cost nothing, and a remark worth 0.058 was made."""
    from core.together import remarks
    from core.together.a_with import With

    monkeypatch.setattr(remarks, "_interest", lambda capture, change: (0.058, ""))
    monkeypatch.setattr("core.together.taking_it_up._how_much_changed", lambda held, capture: 0.0)
    monkeypatch.setattr("core.together.taking_it_up._what_is_in_front", lambda capture: "TextEdit")
    composed: list[str] = []

    async def compose(_observation):
        composed.append("asked")
        return "A remark."

    held = With(who=PERSON, what="keeping company at the desk", began=0.0)
    for seen in (0.058, 0.058, 0.058):
        held.interests.append(seen)
    from types import SimpleNamespace

    said = asyncio.run(remarks.remark_in_a_with(held, SimpleNamespace(capture="ordinary", source="TextEdit"),
                                               now=100.0, compose=compose, against_usual=True))
    assert said == "" and composed == []
    assert held.in_view(100.0).what == "TextEdit"
    assert not held.in_common("TextEdit")


def test_her_own_recent_turn_said_again_is_not_a_remark(monkeypatch):
    from core.together import remarks

    monkeypatch.setattr(remarks, "said_since", lambda began: [
        (1.0, "user", "I slept badly last night, maybe four hours."),
        (2.0, "assistant", "I\u2019m sorry you\u2019re waking up on so little rest. That can make everything feel heavier today."),
    ])
    assert remarks._said_already("I\u2019m sorry you\u2019re waking up on so little rest.  That can make everything feel heavier today.")
    assert not remarks._said_already("That second question wants one thing you built, five levels down.")


def test_after_her_answer_what_she_notices_is_the_turn_before_hers_and_not_a_tool_she_called(monkeypatch):
    """LIVE 16 November 2026, 12:46 local: after "Can you highlight the back button?" and her answer, the reading of her
    host went in as runtime evidence, which her template writes as a tool's response, and she answered the question
    again: "I don't have the ability to visually highlight or draw on the screenshot." She had drawn the ring."""
    from core.brain.her_unprompted_turn import her_conversation_now_with
    from core.together import remarks
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

    now = time.time()
    answered = [(now - 960.0, "user", "Can you highlight the back button?"),
                (now - 959.0, "assistant", "There: the arrow at the top left of Chrome.")]
    monkeypatch.setattr(remarks, "said_since", lambda began: list(answered))

    messages = her_conversation_now_with("THE HOST, READ NOW", "processor in use: 12%")

    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert "THE HOST, READ NOW" in messages[-1]["content"]

    monkeypatch.setattr(remarks, "said_since", lambda began: list(answered[:1]))
    waiting = her_conversation_now_with("THE HOST, READ NOW", "processor in use: 12%")
    assert waiting[-1]["role"] == RUNTIME_EVIDENCE_ROLE, "words still waiting for her keep the reading beside them"
