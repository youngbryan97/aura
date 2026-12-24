"""Where the executor stops to be told it may go on, that question is what the person gets."""
from __future__ import annotations

import pytest

from interface.routes.chat_desktop_evidence import _status_represents_governed_action_result


@pytest.mark.parametrize(("status", "its_own"), [("approval_required", True), ("desktop_objective_failed", True), ("cognitive_engine", False), ("", False), (None, False)])
def test_a_status_of_the_executor_is_told_from_an_answer(status, its_own):
    assert _status_represents_governed_action_result(status) is its_own


def test_the_executors_question_has_that_status():
    """23 December 2026 a request was stopped for confirmation. The check of answers refused the question as an answer to the request, and
    another model answered it."""
    import asyncio

    from interface.routes import chat_desktop_objective as desk

    told = asyncio.run(desk._what_a_desktop_objective_came_to(
        {"ok": False, "status": "approval_required", "approval": {"id": "a"}}, user_message="Empty the folder.", objective="Empty the folder.",
        cognitive_reply="", her_reply_first=False, her_reply_stands=False, retained_board=None, turn_began_at=0.0))
    assert told["status"] == "approval_required" and told["response"] and _status_represents_governed_action_result(told["status"])
