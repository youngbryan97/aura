from __future__ import annotations

import pytest

from core.conversation.action_episode import (
    ActionEpisode,
    action_episode_from_execution,
    action_episode_grounding,
    action_episode_reply,
    select_action_episode,
)
from core.conversation.request_mood import RequestMood, assess_request_mood
from core.language.action_outcome import action_outcome_question
from core.runtime.turn_analysis import analyze_turn


@pytest.mark.parametrize(
    ("text", "failure"),
    [
        ("What went wrong there?", True),
        ("Do you know why it broke?", True),
        ("Could you explain why the wallpaper attempt failed?", True),
        ("How did that go?", False),
        ("What happened with the export?", False),
        ("Did the export work?", False),
    ],
)
def test_action_outcome_questions_are_retrospective_chat(
    text: str,
    failure: bool,
) -> None:
    relation = action_outcome_question(text)

    assert relation.asks_about_outcome is True
    assert relation.asks_about_failure is failure
    mood = assess_request_mood(text)
    assert mood.mood is RequestMood.MENTION
    assert mood.temporal_scope == "retrospective"
    assert analyze_turn(text).intent_type == "CHAT"


@pytest.mark.parametrize(
    "text",
    [
        "The build failed overnight.",
        "Can you fix the broken export tool?",
        "Why would a browser fail in theory?",
        "Suppose the task failed; what would happen?",
    ],
)
def test_action_outcome_language_abstains_without_a_prior_outcome_question(
    text: str,
) -> None:
    assert action_outcome_question(text).asks_about_outcome is False


def test_governed_execution_becomes_a_bounded_action_episode() -> None:
    episode = action_episode_from_execution(
        "Find an image and set it as my wallpaper.",
        {
            "ok": False,
            "status": "desktop_objective_failed",
            "response": "The browser step did not complete.",
            "result": {
                "ok": False,
                "status": "desktop_task_failed",
                "error": "active browser target could not be verified",
                "steps_requested": 2,
                "steps_completed": 0,
                "receipts": [{"receipt_id": "receipt-1"}],
            },
        },
        capability="desktop_task",
    )

    assert episode is not None
    assert episode.succeeded is False
    assert episode.failure_kind == "error"
    assert episode.failure_detail == "active browser target could not be verified"
    assert episode.steps_completed == 0
    assert episode.steps_requested == 2
    assert episode.evidence_refs == ("receipt-1",)
    grounding = action_episode_grounding(episode)
    assert "objective: Find an image and set it as my wallpaper." in grounding
    assert "failure_detail: active browser target could not be verified" in grounding


def test_failure_question_selects_relevant_failed_episode_not_latest_success() -> None:
    failed_wallpaper = ActionEpisode(
        objective="Find an image online and set it as my wallpaper.",
        capability="desktop_task",
        status="desktop_objective_failed",
        succeeded=False,
        failure_kind="error",
        failure_detail="browser target unavailable",
        recorded_at=1.0,
    )
    failed_export = ActionEpisode(
        objective="Export the research synthesis as a PDF.",
        capability="desktop_task",
        status="desktop_objective_failed",
        succeeded=False,
        failure_kind="error",
        failure_detail="PDF renderer unavailable",
        recorded_at=2.0,
    )
    later_success = ActionEpisode(
        objective="Open Notes.",
        capability="desktop_task",
        status="desktop_objective_completed",
        succeeded=True,
        recorded_at=3.0,
    )

    selected = select_action_episode(
        "Why did the wallpaper attempt fail?",
        [failed_wallpaper, failed_export, later_success],
    )

    assert selected is failed_wallpaper
    assert select_action_episode("Did the export work?", [failed_wallpaper, failed_export, later_success]) is failed_export
    assert select_action_episode("What happened with the archive?", [failed_wallpaper, later_success]) is None
    assert select_action_episode("Why did Notes fail?", [failed_wallpaper, later_success]) is later_success


def test_verified_failure_episode_projects_the_exact_cause_without_generation() -> None:
    episode = ActionEpisode(
        objective="Open DefinitelyNotInstalledAuraProbe.",
        capability="desktop_task",
        status="desktop_objective_failed",
        succeeded=False,
        failure_kind="error",
        failure_detail=(
            "open_app failed: No installed application matches "
            "'DefinitelyNotInstalledAuraProbe'"
        ),
        recorded_at=1.0,
        authority_kind="governed_action_episode",
        authority_proven=True,
        authority_reason="governed_executor_reported_failure",
    )

    assert action_episode_reply("Do you know why that broke?", episode) == (
        "It failed because no installed application matches "
        "'DefinitelyNotInstalledAuraProbe'."
    )
    assert action_episode_reply("Can you try opening it again?", episode) is None


def test_unverified_action_episode_cannot_author_a_state_projection() -> None:
    episode = ActionEpisode(
        objective="Open an application.",
        capability="desktop_task",
        status="desktop_objective_failed",
        succeeded=False,
        failure_detail="application not found",
    )

    assert action_episode_reply("Why did that fail?", episode) is None


def test_unverified_success_episode_cannot_author_a_state_projection() -> None:
    episode = ActionEpisode(
        objective="Change the wallpaper.",
        capability="desktop_task",
        status="desktop_objective_completed",
        succeeded=True,
        summary="Done.",
        authority_kind="governed_action_episode",
        authority_proven=False,
        authority_reason="step_1_effect_unverified",
    )

    assert action_episode_reply("How did that go?", episode) is None
    assert ActionEpisode.from_dict({**episode.to_dict(), "succeeded": "false"}) is None


def test_an_unreconciled_effect_cannot_be_remembered_as_failure_or_success() -> None:
    from interface.routes.chat_desktop_objective import _verified_desktop_task_result

    result = {
        "ok": True, "steps_requested": 1, "steps_completed": 1,
        "receipts": [{"ok": True, "effect_verified": True, "effect_evidence": "destination observed"}],
    }
    assert _verified_desktop_task_result(result) == (True, "verified")
    result["manual_reconciliation_required"] = True
    assert _verified_desktop_task_result(result) == (False, "effect_requires_reconciliation")
    episode = action_episode_from_execution("Export the draft", {"ok": False, "result": result},
                                            capability="desktop_task", authority_proven=True)
    assert episode is not None and not episode.authority_proven
    assert action_episode_reply("Did the export work?", episode) is None


def test_a_bare_outcome_question_needs_the_previous_exchange():
    old = ActionEpisode("Build a warehouse schedule.", "build_app", "completed", True)
    unrelated = ActionEpisode("Organize the scanned receipts.", "desktop_task", "failed", False)
    question = "Why did that fail?"
    assert select_action_episode(question, [old, unrelated]) is None
    assert select_action_episode(question, [old, unrelated], previous=old) is old


def test_deferred_execution_cannot_author_a_past_failure():
    episode = action_episode_from_execution(
        "Prepare the archive.",
        {"ok": False, "result": {"status": "running", "deferred": True}},
        capability="archive", authority_proven=True,
    )
    assert episode is not None
    assert not episode.authority_proven
    assert episode.authority_reason == "action_outcome_unconfirmed"
    assert action_episode_reply("Why did that fail?", episode) is None


@pytest.mark.parametrize("execution", [
    {"ok": True, "status": "failed", "result": {"ok": True}},
    {"ok": True, "status": "completed", "result": {"ok": False}},
    {"ok": True, "status": "completed", "result": {"status": "denied"}},
    {"ok": False, "status": "failed", "result": {"ok": True}},
])
def test_an_action_episode_withholds_authority_from_contradictory_outcomes(execution):
    episode = action_episode_from_execution(
        "Prepare the archive.", execution, capability="archive", authority_proven=True,
    )
    assert episode is not None
    assert not episode.authority_proven
    assert episode.authority_reason == "conflicting_action_outcomes"
    assert action_episode_reply("Did it work?", episode, bound=True) is None


def test_a_result_already_true_at_the_start_is_not_an_observed_action():
    from core.conversation.action_episode import recorded_action_account

    receipt = {
        "ok": True, "effect_verified": True,
        "result": {"already_true_at_the_start": True,
                   "action_account": {"outcome": "complete", "paragraphs": ["I made the change."]}},
    }
    assert recorded_action_account({"receipts": [receipt]}) == ("", ())


@pytest.mark.asyncio
async def test_owner_keeps_a_verified_action_across_desktop_epochs(monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from interface.routes import chat_lane_bookkeeping, chat_memory_state

    current = "127.0.0.1:aaaaaaaa:bbbbbbbb"
    episode = ActionEpisode(objective="Export the draft", capability="desktop_task", status="failed",
                            succeeded=False, failure_detail="destination folder was unavailable", authority_proven=True)
    unverified = ActionEpisode(objective="Export the draft", capability="desktop_task", status="completed",
                               succeeded=True)

    async def previous(**where):
        if not where["allow_cross_session"]:
            return []
        assert where["session_id"] == current
        return [{"action_episode": episode.to_dict()}, {"action_episode": unverified.to_dict()}]

    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", previous)
    for surface in ("owner", "paired_device"):
        with bind_shared_past_scope(SharedPastScope(current, surface, surface, desktop_continuity=True)):
            found = await chat_lane_bookkeeping._resolve_action_episode("Why did the export fail?", session_id=current)
            assert await chat_lane_bookkeeping._resolve_action_episode("Did the export work?", session_id=current) is None
        assert found == (episode if surface == "owner" else None)


@pytest.mark.asyncio
async def test_exchange_metadata_reaches_recent_context_and_unified_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.conversation.unified_transcript import UnifiedTranscript
    from interface.routes import chat, chat_common, chat_memory_state, chat_preflight

    chat_common._conversation_log.clear()
    transcript = UnifiedTranscript.get_instance()
    monkeypatch.setattr(transcript, "_entries", [])
    monkeypatch.setattr(chat_preflight, "_persist_pending_conversation_user", _committed)
    monkeypatch.setattr(chat_preflight, "_persist_completed_conversation_exchange", _committed_exchange)
    monkeypatch.setattr(chat_preflight, "_conversation_memory_outbox_available", lambda: False)

    exchange_id = await chat_preflight._begin_logged_exchange(
        "Set the wallpaper.",
        session_id="action-episode-test",
    )
    episode = ActionEpisode(
        objective="Set the wallpaper.",
        capability="desktop_task",
        status="desktop_objective_failed",
        succeeded=False,
        failure_kind="error",
        failure_detail="browser target unavailable",
        recorded_at=1.0,
        authority_kind="governed_action_episode",
        authority_proven=True,
        authority_reason="governed_executor_reported_failure",
    )
    assert await chat_preflight._attach_logged_exchange_metadata(
        exchange_id,
        {"action_episode": episode.to_dict()},
    )
    await chat_preflight._complete_logged_exchange(
        exchange_id,
        "Set the wallpaper.",
        "I could not complete it.",
        record_experience=False,
    )

    recent = await chat_memory_state._recent_completed_conversation_exchanges(
        current_user_message="Why did it fail?",
        session_id="action-episode-test",
        limit=4,
        allow_cross_session=False,
    )
    assert recent[-1]["action_episode"]["failure_detail"] == "browser target unavailable"
    grounding = await chat._resolve_action_episode_grounding(
        "Do you know why that broke?",
        session_id="action-episode-test",
    )
    assert "failure_detail: browser target unavailable" in grounding
    projected_grounding, projected_reply = await chat._resolve_action_episode_projection(
        "Do you know why that broke?",
        session_id="action-episode-test",
    )
    assert projected_grounding == grounding
    assert projected_reply == "It failed because browser target unavailable."
    aura_entries = [
        entry
        for entry in transcript.get_context_window(
            4,
            conversation_id="action-episode-test",
        )
        if entry.role == "aura"
    ]
    assert aura_entries[-1].metadata["action_episode"]["status"] == "desktop_objective_failed"


@pytest.mark.asyncio
async def test_action_episode_projection_survives_empty_live_state_and_new_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat, chat_common, chat_memory_state

    db_path = tmp_path / "action-restart.db"
    writer = ConversationPersistence(db_path)
    session_id = writer.start_session()
    episode = ActionEpisode(
        objective="Open MissingApp.",
        capability="desktop_task",
        status="desktop_objective_failed",
        succeeded=False,
        failure_kind="error",
        failure_detail="No installed application matches 'MissingApp'",
        recorded_at=1.0,
        authority_kind="governed_action_episode",
        authority_proven=True,
        authority_reason="governed_executor_reported_failure",
    )
    writer.record_exchange(
        "Open MissingApp.",
        "The application was not found.",
        origin="desktop_ui",
        cid="action-before-restart",
        session_id=session_id,
        exchange_metadata={"action_episode": episode.to_dict()},
    )
    chat_common._conversation_log.clear()
    reader = ConversationPersistence(db_path)
    monkeypatch.setattr(
        chat_memory_state.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: reader if name == "persistence" else default
        ),
    )

    grounding, reply = await chat._resolve_action_episode_projection(
        "Do you know why that broke?",
        session_id=session_id,
    )

    assert "failure_detail: No installed application matches 'MissingApp'" in grounding
    assert reply == "It failed because no installed application matches 'MissingApp'."


@pytest.mark.asyncio
async def test_reopened_conversation_reports_reconciliation_without_claiming_an_outcome(tmp_path, monkeypatch):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat, chat_common, chat_memory_state

    db_path = tmp_path / "unconfirmed-action-restart.db"
    writer = ConversationPersistence(db_path)
    session_id = writer.start_session()
    other = writer.start_session()
    episode = action_episode_from_execution(
        "Export the draft",
        {"ok": False, "result": {"ok": False, "manual_reconciliation_required": True,
                                 "error": "Effect status unavailable after dispatch."}},
        capability="desktop_task", authority_kind="governed_action_episode", authority_proven=True,
    )
    assert episode is not None and episode.recorded_open_outcome
    writer.record_exchange(
        "Export the draft", "The outcome is open.", origin="desktop_ui", cid="export-draft",
        session_id=session_id, exchange_metadata={"action_episode": episode.to_dict()},
    )
    chat_common._conversation_log.clear()
    reader = ConversationPersistence(db_path)
    monkeypatch.setattr(
        chat_memory_state.ServiceContainer, "get",
        staticmethod(lambda name, default=None: reader if name == "persistence" else default),
    )

    grounded, reply = await chat._resolve_action_episode_projection("Why did the export fail?", session_id=session_id)
    assert "status: unconfirmed" in grounded and "succeeded:" not in grounded
    assert "failure_detail:" not in grounded
    assert reply == "The effect is still unconfirmed. It needs reconciliation before the operation can be retried."
    assert await chat._resolve_action_episode_projection("Why did the export fail?", session_id=other) == ("", "")


async def _committed(*_args, **_kwargs) -> str:
    return "committed"


async def _committed_exchange(**_kwargs) -> str:
    return "committed"



@pytest.mark.asyncio
async def test_a_named_past_outcome_gets_one_complete_verified_account(monkeypatch, tmp_path):
    from core.conversation.persistence import ConversationPersistence
    from core.language.action_outcome import past_action_reference
    from interface.routes import chat_common, chat_lane_bookkeeping, chat_memory_state

    paragraphs = [
        "The game ended in a draw after 82 of my moves.",
        "I read the board from its window and clicked the squares I played.",
        "I checked my movement rules against the choices the board offered.",
        "My search reused stored results for billions of visits.",
        "I anticipated 42 of the other side's 82 replies.",
    ]
    executed = {"ok": True, "response": "My mood led me to victory.", "result": {"receipts": [
        {"ok": True, "effect_verified": True,
         "result": {"action_account": {"outcome": "draw", "paragraphs": paragraphs}}},
        {"ok": False, "effect_verified": False,
         "result": {"action_account": {"outcome": "win", "paragraphs": ["An unconfirmed result."]}}},
    ]}}
    episode = action_episode_from_execution(
        "Play a game of chess against Stockfish in En Croissant.",
        executed, capability="desktop_task", authority_proven=True,
    )
    unrelated = action_episode_from_execution(
        "Play against Salmon in another window.", executed, capability="desktop_task", authority_proven=True,
    )

    db_path = tmp_path / "draw.db"
    writer = ConversationPersistence(db_path)
    session_id = writer.start_session()
    for index, played in enumerate((episode, unrelated)):
        writer.record_exchange(played.objective, "Game played.", origin="desktop_ui", cid=f"game-{index}",
                               session_id=session_id, exchange_metadata={"action_episode": played.to_dict()})
    monkeypatch.setattr(chat_common, "_conversation_log", [])
    reader = ConversationPersistence(db_path)
    monkeypatch.setattr(chat_memory_state.ServiceContainer, "get", staticmethod(
        lambda name, default=None: reader if name == "persistence" else default,
    ))

    question = "Do you realize you got a draw with Stockfish"
    grounding, answer = await chat_lane_bookkeeping._resolve_action_episode_projection(question, session_id=session_id)
    assert answer.split("\n\n") == paragraphs
    assert all(line in grounding for line in paragraphs)
    assert "mood" not in answer and "unconfirmed" not in answer
    assert past_action_reference("Do you think you can beat Stockfish?") is None
    assert past_action_reference("Do you realize you got a draw with Stockfish, and will you play again?") is None
    assert await chat_lane_bookkeeping._resolve_action_episode_projection(
        "Do you realize you drew with Komodo in En Croissant?", session_id=session_id,
    ) == ("", "")
    assert await chat_lane_bookkeeping._resolve_action_episode_projection(
        "How did the Komodo game go in En Croissant?", session_id=session_id,
    ) == ("", "")
    assert await chat_lane_bookkeeping._resolve_action_episode_projection(
        "How did the game against En Croissant go in Stockfish?", session_id=session_id,
    ) == ("", "")
    assert (await chat_lane_bookkeeping._resolve_action_episode_projection(
        "How did the Stockfish game go in En Croissant?", session_id=session_id,
    ))[1].split("\n\n") == paragraphs


def test_observed_episode_needs_an_unambiguous_event_or_a_bound_previous_exchange():
    from dataclasses import replace

    episode = ActionEpisode(
        objective="Run a backup of the contact database in Archive.",
        capability="desktop_task", status="completed", succeeded=True, authority_proven=True,
        observed_outcome="complete", account=("I matched every copied record to the original.",),
    )
    newer = replace(episode, recorded_at=20)
    assert select_action_episode("How did the backup go?", [episode, newer]) is None
    assert select_action_episode("How did that go?", [episode, newer]) is None
    assert select_action_episode("How did that go?", [episode, newer], previous=newer) is newer



@pytest.mark.asyncio
@pytest.mark.parametrize("ask_for_reaction", [False, True])
async def test_chat_delivers_the_whole_grounded_episode_on_the_first_request(monkeypatch, ask_for_reaction):
    import json
    from datetime import UTC, datetime
    from uuid import uuid4

    from starlette.requests import Request

    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_memory_state

    session = f"action-account-{uuid4().hex}"
    question = ("How’d you feel about that game?" if ask_for_reaction
                else "Do you realize you got a draw with Stockfish")
    reaction = "The result was better than my last recorded estimate for this game."
    episode = ActionEpisode(
        objective="Play chess against Stockfish in En Croissant.",
        capability="desktop_task", status="completed", succeeded=True, authority_proven=True,
        observed_outcome="draw", account=(
            "The game ended in a draw.", "I read the window.",
            "I tested possible moves with my learned rules.", "I reused prior search results.",
            "I checked the actual replies against my forecasts.", reaction,
        ),
        activity="game", reaction=(reaction,), appraisal_event_id="ending-1",
    )
    monkeypatch.setattr(chat_memory_state, "_conversation_log", [{
        "id": "played", "session_id": session, "timestamp": datetime.now(UTC).isoformat(), "status": "complete",
        "user": episode.objective, "aura": "I finished the game.",
        "metadata": {"action_episode": episode.to_dict()},
    }])

    async def fail_if_generated(*args, **kwargs):
        pytest.fail("Chat went to model fallback with an exact episode available.")

    monkeypatch.setattr(chat, "_answer_from_fallback_ladder", fail_if_generated)
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    request = Request({
        "type": "http", "method": "POST", "path": "/api/chat", "scheme": "http",
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        "headers": [
            (b"host", b"127.0.0.1:8000"), (b"origin", b"http://127.0.0.1:8000"),
            (b"x-aura-surface", b"desktop-ui"), (b"x-aura-require-cognitiveengine", b"required"),
            (b"x-idempotency-key", session.encode()),
        ],
    })
    response = await chat.api_chat(chat.ChatRequest(message=question, session_id=session), request, None, None)
    payload = json.loads(response.body)
    assert payload["status"] == "verified_action_episode"
    if ask_for_reaction:
        assert payload["response"] == f"{episode.account[0]} {reaction}"
    else:
        assert payload["response"].split("\n\n") == list(episode.account)
    contract = payload["live_turn_contract"]
    assert contract["answer_delivery_proven"] and contract["foreground_model_generation_count"] == 0


def test_a_past_reaction_requires_an_event_and_rejects_an_extra_request():
    from dataclasses import replace

    from core.conversation.action_episode import select_reaction_episode
    from core.language.action_outcome import past_reaction_target

    episode = ActionEpisode(
        objective="Play the position in TheBoard against Salmon.",
        capability="desktop_task", status="completed", succeeded=True, authority_proven=True,
        observed_outcome="draw", account=("The game ended in a draw.",),
        activity="game",
    )
    other = replace(episode, objective="Play a game against Comet.")
    assert past_reaction_target("How would you feel about that game?") is None
    assert past_reaction_target("You asked, ‘How did you feel about that game?’") is None
    assert past_reaction_target("How did you feel about that game and will you play again?") is None
    assert past_reaction_target("What was your reaction to that game?") == "that game"
    assert select_reaction_episode("that game", [episode], previous=None) is None
    assert select_reaction_episode("that workshop", [episode], previous=episode) is None
    assert select_reaction_episode("it", [episode], previous=episode) is episode
    assert select_reaction_episode("the game against Salmon", [episode, other], previous=other) is episode
    assert select_reaction_episode("the game", [episode, other], previous=other) is None
    assert action_episode_reply("How did you feel about that game?", episode, bound=True) == (
        "The game ended in a draw. I don’t have an appraisal recorded for that event."
    )
