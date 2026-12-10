"""Continuing an action must be requested, not merely mentioned."""

import json

import pytest

from core.conversation.request_mood import assess_request_mood
from core.runtime.desktop_objective_intent import looks_like_desktop_objective
from core.runtime.watched_goal import read_watched_goal
from core.skills.desktop_task import DesktopTaskSkill


DISCUSSION = (
    "Doesn't an async lock let other tasks keep running? Would a short critical "
    "section with no awaits change your choice?",
    "Can an event loop keep running while a coroutine waits?",
    "Why would someone keep refreshing until a build passes?",
    "Can you explain how to keep refreshing until the build passes?",
    "Tell me why an installer keeps on waiting for input.",
    "I was playing a puzzle until I reached 256.",
    '"Keep refreshing until the build passes."',
    "Don't keep refreshing the page until the build passes.",
)


@pytest.mark.parametrize("message", DISCUSSION)
def test_discussion_does_not_create_a_watched_goal(message):
    assert read_watched_goal(message) is None
    assert not looks_like_desktop_objective(message)


@pytest.mark.parametrize("message", DISCUSSION)
def test_planner_cannot_turn_discussion_into_a_pursuit(message):
    steps = DesktopTaskSkill()._derive_single_objective_steps(message, {})
    assert all(step.action != "pursue_on_screen" for step in steps)


@pytest.mark.parametrize("message", (
    "Keep refreshing the page until it says passed.",
    "Just keep playing forever.",
    "Can you keep refreshing the page until it says passed?",
    "Monitor the installer until it says Finished.",
    "Wait until the download is done.",
    "Step through the installer until it says Finished.",
    "Carry on until you reach 512.",
))
def test_actual_continuation_requests_still_reach_the_planner(message):
    assert assess_request_mood(message).asks_for_action
    assert read_watched_goal(message) is not None
    steps = DesktopTaskSkill()._derive_single_objective_steps(message, {})
    assert [step.action for step in steps] == ["pursue_on_screen"]


def test_an_unrelated_directive_does_not_authorize_a_discussed_continuation():
    message = "Does the installer keep running until it is done? Open Notes."
    assert assess_request_mood(message).asks_for_action
    assert read_watched_goal(message) is None


def test_a_discussion_does_not_suppress_a_separate_continuation_request():
    message = "Would that let the build keep running? Keep refreshing its page until passed."
    assert read_watched_goal(message) is not None


def test_resume_is_carried_by_the_plan_for_a_requested_board_session(monkeypatch):
    from core.runtime import watched_goal

    monkeypatch.setattr(watched_goal, "_an_application_here", lambda *_args, **_kwargs: "boardroom")
    planner = DesktopTaskSkill()
    steps = planner._derive_single_objective_steps("Resume playing the game in Boardroom.", {})
    target = json.loads(steps[0].target)
    assert steps[0].action == "pursue_on_screen" and target["resume"] is True and target["target_app"] == "boardroom"
    fresh = planner._derive_single_objective_steps("Play a fresh game in the Boardroom app.", {})
    assert "resume" not in json.loads(fresh[0].target)
    assert read_watched_goal("Can you explain how to resume playing a game?") is None


def test_shared_mood_preserves_explanation_and_action_clause_ownership():
    message = "Can you explain how to keep playing? Then keep refreshing the build page."
    mood = assess_request_mood(message)
    assert mood.asks_for_action
    assert mood.actionable_clauses == ("Then keep refreshing the build page",)
    assert mood.non_action_clauses == ("Can you explain how to keep playing",)


def test_live_followup_cannot_bypass_cognition_into_desktop_execution():
    from interface.routes.chat import _desktop_objective_self_sufficient_without_cognitive_text

    assert not _desktop_objective_self_sufficient_without_cognitive_text(DISCUSSION[0])



@pytest.mark.asyncio
async def test_resume_reaches_governed_existing_board_without_a_second_read(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.runtime.what_this_turn_asks import Asked, hold, in_request_reading
    from core.state.stopping_and_starting_again import WhyItStopped
    from core.understanding.requests_of_her import RequestsOfHer, SET_ASIDE
    from core.understanding.taking_up import settle
    from interface.routes import chat_desktop_objective as route

    message = "Sorry. Continue on. Keep playing"
    app = "Example Board"
    window = SimpleNamespace(owner=app, pid=12, number=34)
    monkeypatch.setattr("core.memory.what_she_was_asked_to_keep.the_owner_is_speaking", lambda: True)
    monkeypatch.setattr("core.understanding.what_is_meant.names_something", lambda _message: False)
    ledger = RequestsOfHer()
    launch = ledger.asked("Build a calculator", effect="program", conversation="owner")
    launch.stands = SET_ASIDE
    stopped_at = max(launch.opened_at, launch.changed_at) + 1
    interruption = SimpleNamespace(what=f"her game in {app}", at=stopped_at, was_about_to=None)
    monkeypatch.setattr("core.state.stopping_and_starting_again.latest_resumable",
                        lambda reason: interruption if reason is WhyItStopped.SOMEONE_CAME else None)
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda name: window if name == app else None)
    monkeypatch.setattr("core.skills.retained_board_session.kept_for",
                        lambda key: ((12, 34), {"target_app": app, "practice": True}) if key == app.casefold() else None)
    run = AsyncMock(return_value={"ok": False, "status": "require_fresh_user_auth"})
    monkeypatch.setattr(route._chat_capability_inventory, "_execute_governed_live_skill", run)
    monkeypatch.setattr("core.skills.watching_together.stop_for_the_next", AsyncMock())
    with in_request_reading():
        reading = Asked(said=message, effect="resume", decision="act")
        hold(reading)
        assert route._interrupted_board_for(message) is None
        settled = settle(reading, ledger, conversation="owner", hers_stopped_at=stopped_at)
        assert settled.what == "hers_goes_on"
        hold(settled.asked)
        target, goal = route._interrupted_board_for(message)
        assert target == app and goal.resume
        answer = await route._execute_desktop_objective_from_chat(message, cognitive_reply="", retained_board=goal)
        assert answer["status"] == "approval_required"
        skill, params = run.await_args.args
        assert skill == "desktop_task"
        [step] = params["steps"]
        assert step["action"] == "pursue_on_screen"
        selected = json.loads(step["target"])
        assert selected["resume"] is True and selected["target_app"] == app

        interruption.was_about_to = {"kind": "retained_board", "target_app": app, "window": [12, 34]}
        assert route._interrupted_board_for(message)[1] == goal
        window.number = 55
        assert route._interrupted_board_for(message) == (app, None)
        hold(Asked(said=message, effect="resume", decision="act", request_id="other-work"))
        assert route._interrupted_board_for(message) is None
        hold(settled.asked)
        monkeypatch.setattr("core.memory.what_she_was_asked_to_keep.the_owner_is_speaking", lambda: False)
        assert route._interrupted_board_for(message) is None
