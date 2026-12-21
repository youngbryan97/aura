"""A task she stopped for want of being told something is answered by her own turn on what she needs, not by the lane.

Bryan, 6 December 2026: where she is stuck she should ask direct, specific questions about where she is stuck and what
she needs to do, not give a blurb. A pursuit that ran out of ways on ended as "nothing on screen offered a move", and the
person was given the desktop lane's own sentence, "This did not complete: ... I am not claiming it was done." Her turn is
a stand-in here, so the test is of what reaches it and what goes out, not of her words.
"""
from __future__ import annotations

import pytest

from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

NEED = "How do I choose Export in tide charts? It is step 2 of 3 of how to export a chart, as docs.example.org gives it"

STOPPED = {
    "ok": False,
    "status": "failed",
    "error": NEED,
    "steps_requested": 1,
    "steps_completed": 0,
    "receipts": [{"action": "pursue_on_screen", "ok": False,
                  "result": {"ok": False, "outcome": "needs_person", "needs_person": NEED}}],
    "failures": [{"action": "pursue_on_screen", "ok": False,
                  "result": {"ok": False, "outcome": "needs_person", "needs_person": NEED}}],
}


def _engine(result):
    class _Engine:
        async def execute(self, skill_name, params, context=None):
            assert skill_name == "desktop_task"
            return dict(result)

    return _Engine()


def test_what_she_needs_is_read_from_the_pursuit_that_stopped_and_from_nothing_else():
    from interface.routes import chat_desktop_objective as route

    assert route._what_she_needs_to_be_told(STOPPED) == NEED
    assert route._what_she_needs_to_be_told({"ok": False, "failures": [
        {"action": "pursue_on_screen", "result": {"outcome": "out_of_time", "needs_person": ""}}]}) == ""
    assert route._what_she_needs_to_be_told({"ok": False, "outcome": "needs_person", "needs_person": NEED}) == NEED


@pytest.mark.asyncio
async def test_a_press_not_confirmed_does_not_hide_what_she_needs():
    """LIVE 21 December 2026 her run ended needing to be told how to begin, and "I couldn't verify what changed. Check
    the desktop before retrying this action." was what she said."""
    from interface.routes import chat_desktop_objective as route

    async def came_to(result):
        return await route._what_a_desktop_objective_came_to(
            result, user_message="export the chart", objective="export the chart", cognitive_reply="",
            her_reply_first=False, her_reply_stands=False, retained_board=None, turn_began_at=0.0)

    stopped = await came_to({**STOPPED, "manual_reconciliation_required": True})
    assert stopped["response"] == NEED and stopped["result"]["retry_safe"] is False
    assert stopped["status"] == "desktop_objective_awaiting_reconciliation"
    unknown = await came_to({"ok": False, "manual_reconciliation_required": True})
    assert unknown["response"].startswith("I couldn't verify what changed.")


@pytest.mark.asyncio
async def test_a_task_stopped_to_be_told_something_is_answered_by_her_turn_on_what_she_needs(monkeypatch):
    from interface.routes import chat as chat_routes
    from interface.routes import chat_desktop_objective as route

    heard: list[tuple[str, str]] = []

    async def her_turn(request, observation, said, **_kw):
        heard.append((request, observation))
        return "Where is Export in tide charts? The guide's second step names it, and I cannot find it on the screen."

    async def as_it_is(objective, response, steps):
        return response

    monkeypatch.setattr("core.skills.watching_along.her_turn", her_turn)
    monkeypatch.setattr(route, "_what_her_steps_leave", as_it_is)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(
        lambda name, default=None: _engine(STOPPED) if name == "capability_engine" else default))
    # Which turns are desktop work is decided before this, and is not what is tested.
    monkeypatch.setattr(route._chat_preflight, "_looks_like_desktop_objective", lambda message: True)
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        result = await chat_routes._execute_desktop_objective_from_chat("Export the tide chart for Tuesday",
                                                                        cognitive_reply="On it.", her_reply_first=True)
    assert result["status"] == "desktop_objective_needs_person" and result["ok"] is False
    assert result["response"].startswith("Where is Export in tide charts?")
    assert "I am not claiming" not in result["response"]
    assert heard and heard[0][0] == "Export the tide chart for Tuesday" and NEED in heard[0][1]


@pytest.mark.asyncio
async def test_where_her_turn_gives_nothing_the_lane_still_gives_its_account(monkeypatch):
    from interface.routes import chat as chat_routes
    from interface.routes import chat_desktop_objective as route

    async def silent(request, observation, said, **_kw):
        return ""

    monkeypatch.setattr("core.skills.watching_along.her_turn", silent)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(
        lambda name, default=None: _engine(STOPPED) if name == "capability_engine" else default))
    # Which turns are desktop work is decided before this, and is not what is tested.
    monkeypatch.setattr(route._chat_preflight, "_looks_like_desktop_objective", lambda message: True)
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        result = await chat_routes._execute_desktop_objective_from_chat("Export the tide chart for Tuesday",
                                                                        cognitive_reply="On it.", her_reply_first=True)
    assert result["status"] == "desktop_objective_failed"
    assert route._what_she_needs_to_be_told(result["result"]) == NEED


TASK = "Export the tide chart for Tuesday"
ANSWER = "It's under the File menu, then Export as."


@pytest.fixture(autouse=True)
def conversation():
    with bind_shared_past_scope(SharedPastScope("s", "owner", "owner")):
        yield


@pytest.fixture
def nothing_waits():
    from core.runtime.what_this_turn_asks import clear
    from core.state.stopping_and_starting_again import forget_everything

    forget_everything()
    yield
    forget_everything()
    clear()


def _recording(result, given: list[str]):
    class _Engine:
        async def execute(self, skill_name, params, context=None):
            given.append(str((params or {}).get("objective") or ""))
            return dict(result)

    return _Engine()


def _route_to(monkeypatch, engine, *, looks_like_desktop_work: bool):
    from interface.routes import chat as chat_routes
    from interface.routes import chat_desktop_objective as route

    async def her_turn(request, observation, said, **_kw):
        return "Where is Export in tide charts?"

    async def as_it_is(objective, response, steps):
        return response

    monkeypatch.setattr("core.skills.watching_along.her_turn", her_turn)
    monkeypatch.setattr(route, "_what_her_steps_leave", as_it_is)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(
        lambda name, default=None: engine if name == "capability_engine" else default))
    monkeypatch.setattr(route._chat_preflight, "_looks_like_desktop_objective", lambda message: looks_like_desktop_work)
    return chat_routes, route


@pytest.mark.asyncio
async def test_a_task_stopped_to_ask_them_something_waits_on_their_answer(monkeypatch, nothing_waits):
    from core.state.stopping_and_starting_again import WhyItStopped, latest_resumable

    chat_routes, route = _route_to(monkeypatch, _recording(STOPPED, []), looks_like_desktop_work=True)
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        await chat_routes._execute_desktop_objective_from_chat(TASK, cognitive_reply="On it.", her_reply_first=True)
    waiting = latest_resumable(WhyItStopped.ASKED_A_PERSON, scope=route._desktop_question_scope())
    assert waiting is not None and waiting.what == route.WAITS_ON_THEM + TASK
    assert waiting.was_about_to == {"asked": NEED}


@pytest.mark.asyncio
async def test_their_answer_goes_on_with_the_task_that_asked_with_its_words_added(monkeypatch, nothing_waits):
    from core.runtime.what_this_turn_asks import Asked, hold
    from core.state.stopping_and_starting_again import WhyItStopped, interrupt, what_was_interrupted

    given: list[str] = []
    chat_routes, route = _route_to(monkeypatch, _recording(STOPPED, given), looks_like_desktop_work=False)
    interrupt(
        route.WAITS_ON_THEM + TASK, WhyItStopped.ASKED_A_PERSON, was_about_to={"asked": NEED},
        scope=route._desktop_question_scope(),
    )
    # Her reading of the turn, with her question before it: it goes on with work already asked for.
    hold(Asked(said=ANSWER, effect="resume", decision="act", sure=0.8))
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        result = await chat_routes._execute_desktop_objective_from_chat(ANSWER, cognitive_reply="", her_reply_first=True)
    assert result is not None
    assert given == [f"{TASK}\n{ANSWER}"], "the task was not taken up with their answer added"
    # Taken up once: the task waits again only as what it is now, stopped again with their answer in it.
    assert set(what_was_interrupted(scope=route._desktop_question_scope())["each"]) == {route.WAITS_ON_THEM + f"{TASK}\n{ANSWER}"}


@pytest.mark.asyncio
async def test_talk_after_her_question_leaves_the_task_waiting(monkeypatch, nothing_waits):
    from core.runtime.what_this_turn_asks import Asked, hold
    from core.state.stopping_and_starting_again import WhyItStopped, interrupt, latest_resumable

    given: list[str] = []
    chat_routes, route = _route_to(monkeypatch, _recording(STOPPED, given), looks_like_desktop_work=False)
    interrupt(
        route.WAITS_ON_THEM + TASK, WhyItStopped.ASKED_A_PERSON, was_about_to={"asked": NEED},
        scope=route._desktop_question_scope(),
    )
    said = "Ha, that program confuses everybody."
    hold(Asked(said=said, effect="talk", decision="talk"))
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        result = await chat_routes._execute_desktop_objective_from_chat(said, cognitive_reply="", her_reply_first=True)
    assert result is None and given == []
    assert latest_resumable(WhyItStopped.ASKED_A_PERSON, scope=route._desktop_question_scope()).what == route.WAITS_ON_THEM + TASK


@pytest.mark.asyncio
async def test_a_turn_her_ledger_took_for_other_work_is_not_an_answer(monkeypatch, nothing_waits):
    from core.runtime.what_this_turn_asks import Asked, hold
    from core.state.stopping_and_starting_again import WhyItStopped, interrupt

    given: list[str] = []
    chat_routes, route = _route_to(monkeypatch, _recording(STOPPED, given), looks_like_desktop_work=False)
    interrupt(
        route.WAITS_ON_THEM + TASK, WhyItStopped.ASKED_A_PERSON, was_about_to={"asked": NEED},
        scope=route._desktop_question_scope(),
    )
    said = "Keep going with it."
    hold(Asked(said=said, effect="resume", decision="act", sure=0.8, request_id="r-the-garden-planner"))
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        result = await chat_routes._execute_desktop_objective_from_chat(said, cognitive_reply="", her_reply_first=True)
    assert result is None and given == []


def test_work_stopped_to_ask_them_is_what_a_turn_going_on_goes_on_with(nothing_waits):
    from core.state.stopping_and_starting_again import WhyItStopped, interrupt
    from interface.routes import chat_carrying_out
    from interface.routes import chat_desktop_objective as route

    assert chat_carrying_out._hers_stopped_at() == 0.0
    waiting = interrupt(
        route.WAITS_ON_THEM + TASK, WhyItStopped.ASKED_A_PERSON, was_about_to={"asked": NEED},
        scope=route._desktop_question_scope(),
    )
    assert chat_carrying_out._hers_stopped_at() == waiting.at


def test_scoped_questions_survive_restart_without_crossing_conversation_or_principal(nothing_waits):
    from core.runtime.what_this_turn_asks import Asked, hold
    from core.state.stopping_and_starting_again import reload_from_disk
    from interface.routes import chat_carrying_out, chat_desktop_objective as route

    route._kept_until_they_answer(TASK, NEED)
    first = route._desktop_question_waiting()
    assert first is not None
    hold(Asked(said=ANSWER, effect="resume", decision="act"))

    with bind_shared_past_scope(SharedPastScope("other-session", "owner", "owner")):
        assert chat_carrying_out._hers_stopped_at() == 0.0
        assert route._the_task_this_turn_answers(ANSWER) == ""
        route._kept_until_they_answer(TASK, "Which menu opens the export controls?")

    with bind_shared_past_scope(SharedPastScope("s", "paired-device", "paired")):
        assert route._the_task_this_turn_answers(ANSWER) == ""

    assert reload_from_disk() == 2
    assert route._desktop_question_waiting().was_about_to == {"asked": NEED}
    assert route._the_task_this_turn_answers(ANSWER) == TASK
    assert route._desktop_question_waiting() is None
    with bind_shared_past_scope(SharedPastScope("other-session", "owner", "owner")):
        assert route._desktop_question_waiting().was_about_to == {"asked": "Which menu opens the export controls?"}
