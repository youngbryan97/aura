"""Conversation reads the same work and design as the Work tab."""

from __future__ import annotations

import contextlib

import pytest

from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.runtime.what_this_turn_asks import Asked
from core.understanding.requests_of_her import HERSELF, PARTLY, Part, RequestsOfHer
from core.understanding.work_awareness import observe_work
from core.understanding.workbench import Workbench
from interface.routes import chat, chat_carrying_out

SESSION = "127.0.0.1:aaaaaaaa:bbbbbbbb"


@pytest.mark.asyncio
async def test_deferred_work_remains_visible_without_its_cached_bench(monkeypatch, tmp_path):
    import json

    from core.understanding.requests_of_her import UNMET, WORKING
    from interface.routes import work as routes

    ledger = RequestsOfHer(tmp_path / "requests.json")
    bench = Workbench()
    request = ledger.asked("Read the database.", effect="found", conversation=SESSION)
    request.stands, request.deferred_until = UNMET, 0.0
    monkeypatch.setattr(routes, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(routes, "get_workbench", lambda: bench)
    monkeypatch.setattr(routes, "QUIET_S", 0)
    catalogue = json.loads((await routes.works()).body)["works"]
    assert [(row["id"], row["progress"], row["can_resume"]) for row in catalogue] == [(request.id, "deferred", True)]
    restored = routes._the(request.id)
    assert bench.get(request.id) is None

    async with contextlib.aclosing(routes._as_it_goes(restored, 17)) as stream:
        first = json.loads((await anext(stream)).split("data: ", 1)[1])
        assert first["progress"] == "deferred" and first["happened"] == []
        live = bench.begin(request.id, request.said, request.effect)
        request.stands = WORKING
        live.step("Reading the saved source")
        resumed = json.loads((await anext(stream)).split("data: ", 1)[1])
        assert resumed["event_sequence_restarted"] is True and resumed["state"] == "going"
        assert resumed["happened"][-1]["title"] == "Reading the saved source"


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["say", "again"])
async def test_work_stays_stopped_when_a_new_attempt_is_not_admitted(monkeypatch, tmp_path, command):
    import json

    from core.understanding import carrying_out, project_lifecycle
    from interface.routes import work as routes

    ledger = RequestsOfHer(tmp_path / "requests.json")
    bench = Workbench()
    request = ledger.asked("Find the dated logs.", effect="found", conversation=SESSION)
    request.stands = PARTLY
    prior = bench.begin(request.id, request.said, request.effect)
    prior.finished("done")
    original_events = prior.seen()["happened"]
    for module in (routes, chat_carrying_out):
        monkeypatch.setattr(module, "get_requests_of_her", lambda: ledger)
    for module in (routes, chat_carrying_out, carrying_out):
        monkeypatch.setattr(module, "get_workbench", lambda: bench)
    monkeypatch.setattr(project_lifecycle, "project_edit_is_active", lambda _request: True)

    if command == "say":
        response = await routes.say(request.id, routes.Said(words="Use the archive first."))
        saved = RequestsOfHer(tmp_path / "requests.json").get(request.id)
        assert saved is not None and saved.added == ["Use the archive first."]
    else:
        response = await routes.told(request.id, "again")
    assert json.loads(response.body)["what"] == "not begun"
    seen = json.loads((await routes.work_seen(request.id)).body)
    assert seen["state"] == "done" and seen["progress"] == PARTLY
    assert seen["happened"] == original_events
    assert not carrying_out.is_under_way(request)


@pytest.mark.asyncio
async def test_workbench_hold_survives_restart_and_only_go_on_releases_it(monkeypatch, tmp_path):
    import json

    from core.understanding import carrying_out
    from core.understanding.requests_of_her import CUT_SHORT, WORKING, RequestsOfHer
    from core.understanding.workbench import Workbench
    from interface.routes import chat_carrying_out, work as routes

    path = tmp_path / "requests.json"

    async def save(snapshot):
        path.write_text(json.dumps(snapshot), encoding="utf-8")

    ledger = RequestsOfHer(path)
    monkeypatch.setattr(ledger, "_write_snapshot", save)
    request = ledger.asked("Find an entry in the local archive.", effect="found", conversation="owner")
    request.stands = WORKING
    bench = Workbench()
    bench.begin(request.id, request.said, request.effect)
    monkeypatch.setattr(routes, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(routes, "get_workbench", lambda: bench)
    held = await routes._control_work(request.id, "hold")
    assert json.loads(held.body)["state"] == "held"

    # The request was held even if the separate Work log did not have time to flush.
    ledger = RequestsOfHer(path)
    monkeypatch.setattr(ledger, "_write_snapshot", save)
    bench = Workbench()
    request = ledger.get(request.id)
    assert request is not None and request.stands == CUT_SHORT and request.user_held
    assert ledger.left_off() == []
    assert not carrying_out.begin(request, carrier=lambda *_: None, tell=None, told=None, ledger=ledger)
    assert routes._the(request.id).state == "held"
    resumed = []
    monkeypatch.setattr(chat_carrying_out, "resume_held_work", lambda one: resumed.append(one) or True)
    continued = await routes._control_work(request.id, "go_on")
    assert json.loads(continued.body)["state"] == "going"
    assert resumed == [request] and not request.user_held
    assert RequestsOfHer(path).get(request.id).user_held is False


@pytest.mark.asyncio
@pytest.mark.parametrize("save_fails", [False, True])
async def test_work_control_matches_the_durable_hold_after_delivery_breaks(monkeypatch, tmp_path, save_fails):
    import asyncio
    import json

    from fastapi import HTTPException

    from core.understanding.requests_of_her import WORKING
    from interface.routes import work as routes

    path = tmp_path / "requests.json"
    ledger = RequestsOfHer(path)
    request = ledger.asked("Read the archive.", effect="found", conversation="owner")
    request.stands = WORKING
    bench = Workbench()
    work = bench.begin(request.id, request.said, request.effect)
    writing, release = asyncio.Event(), asyncio.Event()

    async def save(snapshot):
        writing.set()
        await release.wait()
        if save_fails:
            raise OSError("test disk unavailable")
        path.write_text(json.dumps(snapshot), encoding="utf-8")

    monkeypatch.setattr(ledger, "_write_snapshot", save)
    monkeypatch.setattr(routes, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(routes, "get_workbench", lambda: bench)
    control = asyncio.create_task(routes.told(request.id, "hold"))
    try:
        await asyncio.wait_for(writing.wait(), 3)
        assert work.state == "held"
        if not save_fails:
            control.cancel()
    finally:
        release.set()
    if save_fails:
        with pytest.raises(HTTPException) as failure:
            await control
        assert failure.value.status_code == 503
        assert work.state == "going" and not request.user_held
    else:
        with pytest.raises(asyncio.CancelledError):
            await control
        assert work.state == "held" and request.user_held
        assert RequestsOfHer(path).get(request.id).user_held is True


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    ledger = RequestsOfHer(tmp_path / "requests.json")
    bench = Workbench(tmp_path / "workbench.json")
    own = ledger.asked("Explore how a computer works.", effect="program", conversation=HERSELF)
    own.stands = PARTLY
    own.parts = [Part("step a program", "met"), Part("restore debugger state", "unmet")]
    own.experiment = True
    work = bench.begin(own.id, own.said, own.effect)
    work.state = "done"
    work.happened("design", design={"name": "Little Virtual Computer", "about": "An offline simulator with a step debugger."})
    work.kept(3, 4)
    work.tried("An improvement that was discarded", [{"name": "build", "ok": False}])
    other = ledger.asked("Track what I watch.", effect="program", conversation=SESSION)
    other.project_name = "Watchlist"
    bench.begin(other.id, other.said, other.effect).state = "done"
    monkeypatch.setattr(chat_carrying_out, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(chat_carrying_out, "get_workbench", lambda: bench)
    return ledger, bench, own, other


def test_work_design_wins_over_the_latest_different_request(catalogue):
    ledger, bench, own, _ = catalogue
    found = observe_work("What's the “Little Virtual Computer” for?", conversation=SESSION, ledger=ledger, bench=bench)
    (observation,) = found.named
    assert observation.request.id == own.id
    evidence = observation.evidence(details=True)
    assert evidence["requirements_unmet"] == 1
    assert evidence["saved_program_checks"] == {"passing": 3, "total": 4}
    context = found.prompt_block()
    assert "offline simulator with a step debugger" in context
    assert "Watchlist" not in context


def test_named_work_distinguishes_runtime_deferral_from_checked_failure(catalogue):
    ledger, bench, own, _ = catalogue
    own.deferred_until = 0.0
    own.parts[1].stands = "unknown"
    found = observe_work("What is the progress of Little Virtual Computer?", conversation=SESSION, ledger=ledger, bench=bench)
    (observed,) = found.named
    assert observed.phase == "deferred" and found.active == ()
    evidence = observed.evidence(details=True)
    assert evidence["awaiting_runtime_admission"] is True
    assert (evidence["requirements_met"], evidence["requirements_unmet"], evidence["requirements_unresolved"]) == (1, 0, 1)
    assert "A remaining step is waiting for runtime admission." in observed.runtime_summary()


def test_work_summary_uses_the_durable_pause_when_the_bench_is_absent(catalogue):
    from core.understanding.requests_of_her import CUT_SHORT

    ledger, _, _, request = catalogue
    request.stands = CUT_SHORT
    request.user_held = True
    message = "What is the progress of Watchlist?"
    found = observe_work(message, conversation=SESSION, ledger=ledger, bench=Workbench())
    (observation,) = found.named

    assert observation.phase == "held"
    assert "Work is paused." in observation.runtime_summary()


@pytest.mark.parametrize(("saved_checks", "line"), [
    (None, "I found no saved program checks for this project."),
    ((0, 0), "The saved program record lists zero checks."),
    ((0, 3), "Saved program checks — 0 of 3 passing."),
])
def test_work_summary_distinguishes_missing_empty_and_failing_checks(catalogue, saved_checks, line):
    ledger, bench, _, request = catalogue
    if saved_checks is not None:
        bench.get(request.id).kept(*saved_checks)
    found = observe_work("How many checks pass for Watchlist?", conversation=SESSION, ledger=ledger, bench=bench)
    (observation,) = found.named
    assert line in observation.runtime_summary()


@pytest.mark.asyncio
async def test_named_status_reads_her_project_without_resuming_any_work(catalogue, monkeypatch):
    from core.brain import reasoning_amplifier_v2 as amplifier
    from core.brain.observable_registry import _matches_corpus
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.conversation.turn_evidence_custody import (
        bind_turn_evidence_custody,
        record_turn_work_subjects,
    )
    from core.runtime.begun_early import in_a_turn
    from core.understanding import work_awareness
    from interface.routes import chat_no_reply

    _, _, own, other = catalogue
    message = "What was Little Virtual Computer built to do, and how many of its saved checks pass?"
    reads = []
    read = work_awareness.observe_work

    def counted(*args, **kwargs):
        reads.append(args[0])
        return read(*args, **kwargs)

    monkeypatch.setattr(work_awareness, "observe_work", counted)
    monkeypatch.setattr(chat_carrying_out, "hold", lambda *_: None)
    monkeypatch.setattr(amplifier, "classify_task_type", lambda _text: pytest.fail("search reopened a settled Work read"))
    monkeypatch.setattr(chat, "_known_answer_for_this_turn", lambda: "")
    monkeypatch.setattr(chat, "_what_the_tools_found", lambda: "")
    monkeypatch.setattr(chat._chat_conversation_repair, "_self_health_answer_or_empty", lambda _text: "")
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="observed-work-status"),
        in_a_turn(),
    ):
        await chat_carrying_out.owner_work_awareness(message, session_id=SESSION)
        assert _matches_corpus(message)
        assert await chat_carrying_out._take_up(
            Asked(message, "status", "act"), message, session_id=SESSION, attachments=[],
            his=True, on_admitted=lambda *_: pytest.fail("reading the work must not start it"),
        )
        assert not _matches_corpus(message)
        assert amplifier.is_amplifiable(message) is None
        held = chat_no_reply.what_the_runtime_held(message)
        assert "Recorded design — An offline simulator with a step debugger." in held
        assert "Saved program checks — 3 of 4 passing." in held
        assert "Recorded requirements — 1 met, 1 unmet, 0 unresolved." in held
        assert chat_no_reply.what_the_runtime_held("How many checks does Watchlist pass?") == ""
        assert _matches_corpus("How does a physical computer interpret an instruction?")
        (receipt,) = turn_tool_receipts()
        assert receipt["action"] == "read_work_record" and receipt["ok"] and not receipt["effect_observed"]
        assert own.id in receipt["observed_content"]
        assert reads == [message]
        record_turn_work_subjects((other.id,))
        await chat_carrying_out.owner_work_awareness(message, session_id=SESSION)
        assert chat_no_reply.what_the_runtime_held(message) == ""
    assert _matches_corpus(message)
    assert chat_no_reply.what_the_runtime_held(message) == ""
    assert own.stands == PARTLY


@pytest.mark.asyncio
async def test_exact_named_progress_remains_available_through_status(catalogue, monkeypatch):
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_work_status_summary
    from core.runtime.begun_early import in_a_turn

    monkeypatch.setattr(chat_carrying_out, "hold", lambda *_: None)
    _, _, own, _ = catalogue
    message = "What is Little Virtual Computer's recorded progress?"
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="exact-work-progress"),
        in_a_turn(),
    ):
        assert await chat_carrying_out._take_up(
            Asked(message, "status", "act"), message, session_id=SESSION, attachments=[],
            his=True, on_admitted=lambda *_: pytest.fail("reading the work must not start it"),
        )
        assert "3 of 4 passing" in turn_work_status_summary(message)
    assert own.stands == PARTLY


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [
    "How many of Little Virtual Computer's saved checks pass in Safari?",
    "What was Little Virtual Computer built to do, and how would you use it to teach microprocessors?",
])
async def test_named_status_classification_cannot_complete_unchecked_questions(catalogue, monkeypatch, message):
    from types import SimpleNamespace

    from core.cognition import evidence_relevance
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_work_status_summary
    from core.runtime.begun_early import in_a_turn
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    checked = SimpleNamespace(measured=True, relevant=True, score=1.0)
    monkeypatch.setattr(evidence_relevance, "assess_evidence_cohort",
                        lambda qs, refs: [[checked] * len(refs) for _ in qs])
    monkeypatch.setattr(chat_carrying_out, "hold", lambda *_: None)
    _, _, own, _ = catalogue
    turn = TurnOutcome(origin="test")
    with (
        bind_turn(turn),
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
        bind_turn_evidence_custody(session_id=SESSION, turn_id=turn.turn_id) as custody,
        in_a_turn(),
    ):
        taken_up = await chat_carrying_out._take_up(
            Asked(message, "status", "act"), message, session_id=SESSION, attachments=[],
            his=True, on_admitted=lambda *_: pytest.fail("reading the work must not start it"),
        )
        assert turn_work_status_summary(message) == ""
        assert custody.complete_answer(message) is None
        assert not taken_up
        support = supporting_reply_evidence(message, producer="work_record")
        assert "3 of 4 passing" in support
        assert "remaining requested details need their own evidence" in support
    assert own.stands == PARTLY


@pytest.mark.asyncio
async def test_named_desktop_project_takes_precedence_over_another_conversations_antecedent(catalogue, monkeypatch):
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.begun_early import in_a_turn
    from core.understanding.requests_of_her import Try
    from core.understanding import work_awareness

    ledger, _, _, other = catalogue
    dinner = ledger.asked("Plan a dinner party.", effect="program", conversation="earlier-owner-work")
    dinner.project_name = "Dinner Planner"
    dinner.project_about = "Track guests and dietary restrictions."
    dinner.made["page"] = "/retained/program/index.html"
    dinner.tries.append(Try(at=1.0, how="checked", came_to="Five requirements verified."))

    async def previous(**where):
        return [{"user": "How did Watchlist turn out?", "work_subject_id": other.id}]

    monkeypatch.setattr(chat._chat_memory_state, "_recent_completed_conversation_exchanges", previous)
    monkeypatch.setattr(work_awareness, "recorded_work_question_coverage",
                        lambda *args, **kwargs: (work_awareness.WorkRecordMatch.DESIGN, work_awareness.WorkRecordMatch.PROGRESS))
    message = "What is Dinner Planner for, and what was the last result you recorded for it?"
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner", desktop_continuity=True)),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="desktop-project-from-before"),
        in_a_turn(),
    ):
        result = await chat_carrying_out.read_named_work_record(message, session_id=SESSION)
        assert result is not None and result.complete
        assert result.summary.startswith("Dinner Planner\n")
        assert "Track guests and dietary restrictions." in result.summary
        assert "Latest recorded result — Five requirements verified." in result.summary
        assert not (await chat_carrying_out.owner_work_awareness(message, session_id=SESSION)).previous_exchange
        assert not (await chat_carrying_out.owner_work_awareness(
            message.replace("Dinner Planner", "Rainfall Atlas"), session_id=SESSION,
        )).named
    with bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")):
        assert not (await chat_carrying_out.owner_work_awareness(message, session_id=SESSION)).named


@pytest.mark.asyncio
@pytest.mark.parametrize("effect", ["resume", "program_changed"])
async def test_work_admission_keeps_duplicate_names_ambiguous(catalogue, monkeypatch, effect):
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime import watched_goal
    from core.understanding import carrying_out

    ledger, _, own, other = catalogue
    other.project_name = "Little Virtual Computer"
    other.made["page"] = "/owned/page"
    message = "Go on with Little Virtual Computer."

    async def no_previous(*args, **kwargs):
        return None

    monkeypatch.setattr(watched_goal, "read_named_continuation", lambda _: None)
    monkeypatch.setattr(chat_carrying_out, "_the_exchange_before", no_previous)
    monkeypatch.setattr(carrying_out, "begin", lambda *_, **__: pytest.fail("an ambiguous reference started work"))
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="ambiguous-work"),
    ):
        assert await chat_carrying_out._take_up(
            Asked(message, effect, "act"), message, session_id=SESSION, attachments=[],
            his=True, on_admitted=lambda *_: pytest.fail("an ambiguous reference admitted work"),
        )
        (receipt,) = turn_tool_receipts()
        assert receipt["action"] == "read_work_record" and not receipt["effect_observed"]
        assert own.id in receipt["observed_content"] and other.id in receipt["observed_content"]
        assert len(ledger.all()) == 2 and own.stands == PARTLY


@pytest.mark.asyncio
async def test_chat_amendment_uses_its_own_subject_and_action(catalogue, monkeypatch):
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime import watched_goal
    from core.understanding import carrying_out

    _, _, own, other = catalogue
    own.made["page"] = "/projects/debugger/index.html"
    other.made["page"] = "/projects/watchlist/index.html"
    begun = []

    async def previous(*args, **kwargs):
        return {"user": "What does Watchlist show?", "aura": "Films.", "work_subject_id": other.id}

    monkeypatch.setattr(watched_goal, "read_named_continuation", lambda _: None)
    monkeypatch.setattr(chat_carrying_out, "_the_exchange_before", previous)
    monkeypatch.setattr(carrying_out, "begin", lambda request, **_: begun.append(request.id) or True)

    async def take(message):
        with (
            bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
            bind_turn_evidence_custody(session_id=SESSION, turn_id="amendment"),
        ):
            return await chat_carrying_out._take_up(
                Asked(message, "program_changed", "act"), message, session_id=SESSION,
                attachments=[], his=True, typed=message,
            )

    assert not await take("Could warp drives exist in general relativity?")
    assert not begun and not own.added and not other.added
    assert await take("Resize Little Virtual Computer. Warp drives require a different kind of analysis.")
    assert begun == [own.id]
    assert own.added == ["Resize Little Virtual Computer"] and not other.added


@pytest.mark.asyncio
@pytest.mark.parametrize("reading", [None, Asked("A request", "program_changed", "act")])
async def test_a_question_can_be_answered_from_its_work_record(catalogue, monkeypatch, reading):
    from types import SimpleNamespace

    from core.cognition import evidence_relevance
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.begun_early import in_a_turn
    from core.runtime import what_this_turn_asks

    seen = []

    def measure(questions, descriptions):
        seen.extend(questions)
        return [[SimpleNamespace(
            measured=True,
            relevant=("checks" in question and "checks" in description
                      or "built" in question and "built" in description),
            score=0.9,
        ) for description in descriptions] for question in questions]

    monkeypatch.setattr(evidence_relevance, "assess_evidence_cohort", measure)
    message = "What was Little Virtual Computer built to do, and how many of its saved checks pass?"
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="work-record-question"),
        what_this_turn_asks.in_request_reading(),
        in_a_turn(),
    ):
        if reading is None:
            what_this_turn_asks.not_read(message)
        else:
            what_this_turn_asks.hold(Asked(message, reading.effect, reading.decision))
        result = await chat_carrying_out.read_named_work_record(message, session_id=SESSION)
        assert result is not None and result.complete
        assert "An offline simulator with a step debugger." in result.summary and "3 of 4 passing" in result.summary
        assert seen == []
        (receipt,) = turn_tool_receipts()
        assert receipt["action"] == "read_work_record" and not receipt["effect_observed"]
        for unrelated in (
            "Does Little Virtual Computer have a cat?",
            "What was Little Virtual Computer built to do, and how many cats does it have?",
            message + " Open the project.",
        ):
            assert await chat_carrying_out.read_named_work_record(unrelated, session_id=SESSION) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("surface", "expected"), [("owner", True), ("paired_device", False)])
async def test_named_work_contributes_to_a_mixed_question_without_completing_it(catalogue, monkeypatch, surface, expected):
    from types import SimpleNamespace

    from core.cognition import evidence_relevance
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_grounding_evidence
    from core.runtime.begun_early import in_a_turn
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    def measure(questions, descriptions):
        return [[SimpleNamespace(measured=True, relevant="built" in question and "built" in description, score=0.95)
                 for description in descriptions] for question in questions]

    monkeypatch.setattr(evidence_relevance, "assess_evidence_cohort", measure)
    message = "What was Little Virtual Computer built to do, and how would you use it to teach microprocessors?"
    turn = TurnOutcome(origin="test")
    with (
        bind_turn(turn),
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", surface)),
        bind_turn_evidence_custody(session_id=SESSION, turn_id=turn.turn_id) as custody,
        in_a_turn(),
    ):
        assert await chat_carrying_out.run_bound_work_read(message) is None
        assert custody.complete_answer(message) is None
        support = supporting_reply_evidence(message, producer="work_record")
        if expected:
            assert "An offline simulator with a step debugger." in support
            assert "3 of 4 passing" in support
            assert "remaining requested details need their own evidence" in support
            assert support in turn_grounding_evidence()
        else:
            assert not support
        assert not supporting_reply_evidence("How would you use it to teach microprocessors?")


@pytest.mark.parametrize(("rows", "columns"), [(0, 4), (1, 4), (2, 3), (2, 5)])
def test_named_work_cannot_claim_an_incomplete_measurement_as_a_complete_reply(monkeypatch, rows, columns):
    from types import SimpleNamespace

    from core.cognition import evidence_relevance
    from core.understanding.work_awareness import WorkRecordMatch, recorded_work_question_coverage

    checked = SimpleNamespace(measured=True, relevant=True, score=1.0)
    monkeypatch.setattr(evidence_relevance, "assess_evidence_cohort", lambda *_: [[checked] * columns for _ in range(rows)])
    request = "What was Little Virtual Computer designed to do, and how many of its checks still pass?"
    matches = recorded_work_question_coverage(request, observed_name="Little Virtual Computer")
    assert matches == (WorkRecordMatch.UNCOVERED, WorkRecordMatch.UNCOVERED)


@pytest.mark.asyncio
async def test_similar_work_question_cannot_certify_a_qualified_check_count(catalogue, monkeypatch):
    from types import SimpleNamespace

    from core.cognition import evidence_relevance
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.begun_early import in_a_turn
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    checked = SimpleNamespace(measured=True, relevant=True, score=1.0)
    monkeypatch.setattr(evidence_relevance, "assess_evidence_cohort", lambda qs, refs: [[checked] * len(refs) for _ in qs])
    message = "How many of Little Virtual Computer's saved checks pass in Safari?"
    turn = TurnOutcome(origin="test")
    with (
        bind_turn(turn),
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
        bind_turn_evidence_custody(session_id=SESSION, turn_id=turn.turn_id),
        in_a_turn(),
    ):
        result = await chat_carrying_out.read_named_work_record(message, session_id=SESSION, keep_support=True)
        assert result is None
        assert "3 of 4 passing" in supporting_reply_evidence(message, producer="work_record")


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_checks", [False, True])
async def test_owner_ingress_reads_the_named_project_before_opening_a_model_lane(catalogue, monkeypatch, tmp_path, missing_checks):
    import json
    from types import SimpleNamespace

    from starlette.requests import Request

    from core.cognition import evidence_relevance
    from core.ethics.conscience import Verdict
    from core.runtime.chat_delivery_journal import ChatDeliveryJournal
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat_delivery

    _, _, own, _ = catalogue
    journal = ChatDeliveryJournal(tmp_path / "chat.sqlite3")
    monkeypatch.setattr(chat_delivery, "get_chat_delivery_journal", lambda: journal)
    monkeypatch.setattr("interface.auth.local_owner_principal_id", lambda: "project-probe-owner")
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *args, **kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))

    def measured(questions, readings):
        return [[SimpleNamespace(measured=True, relevant="built" in reading, score=0.95)
                 for reading in readings] for _ in questions]

    monkeypatch.setattr(evidence_relevance, "assess_evidence_cohort", measured)

    async def no_model(*args, **kwargs):
        pytest.fail("the named project read reached the model's request reader")

    monkeypatch.setattr(chat, "read_what_this_turn_asks", no_model)
    question = ("How many of Watchlist's saved checks pass?" if missing_checks
                else "What was Little Virtual Computer built to do?")
    body = chat.ChatRequest(message=question)
    request = Request({
        "type": "http", "method": "POST", "path": "/api/chat", "scheme": "http",
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        "headers": [
            (b"host", b"127.0.0.1:8000"), (b"origin", b"http://127.0.0.1:8000"),
            (b"x-aura-surface", b"desktop-ui"), (b"x-idempotency-key", b"read-own-project"),
        ],
    })
    response = await chat.api_chat(body, request, None, None)
    payload = json.loads(response.body)
    assert payload["status"] == ("observed_named_work_gap" if missing_checks else "verified_named_work_record"), payload
    assert payload["delivery_state"] == "completed"
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is not missing_checks
    expected = "I found no saved program checks for this project." if missing_checks else "An offline simulator with a step debugger."
    assert expected in payload["response"]
    assert own.stands == PARTLY


@pytest.mark.asyncio
async def test_ordinary_chat_passes_project_evidence_to_cognition(catalogue, monkeypatch):
    from core.brain.llm.mlx_client import _bounded_surface_grounding_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    async def empty(*args, **kwargs):
        return None

    monkeypatch.setattr(chat._chat_memory_state, "_what_the_conversation_holds_for", empty)
    monkeypatch.setattr(chat, "_build_retained_memory_evidence_context", empty)
    monkeypatch.setattr(chat, "_collect_named_url_evidence", empty)
    message = "What is the purpose of Little Virtual Computer?"
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="work-evidence"),
    ):
        effective, _, _ = await chat._api_chat_turn_crash_safe_persistence(
            SESSION, False, message, "", False, False, None,
        )
        (work_evidence,) = _bounded_surface_grounding_evidence()
    assert effective == message
    assert "An offline simulator with a step debugger." in work_evidence
    assert '"progress": "partly"' in work_evidence
    assert "Watchlist" not in work_evidence
    assert _bounded_surface_grounding_evidence() == []
    with bind_shared_past_scope(SharedPastScope(SESSION, "paired", "paired_device")):
        assert await chat_carrying_out.owner_work_awareness(message, session_id=SESSION) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "includes_work"), [("What's dusk like on Mars?", False), ("What work is queued?", True)])
async def test_the_background_catalogue_reaches_only_turns_about_it(catalogue, monkeypatch, message, includes_work):
    from core.brain.llm.mlx_client import _bounded_surface_grounding_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    _, bench, _, other = catalogue
    bench.get(other.id).state = "going"

    async def empty(*args, **kwargs):
        return None

    monkeypatch.setattr(chat._chat_memory_state, "_what_the_conversation_holds_for", empty)
    monkeypatch.setattr(chat, "_build_retained_memory_evidence_context", empty)
    monkeypatch.setattr(chat, "_collect_named_url_evidence", empty)
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="work-catalogue-focus"),
    ):
        await chat._api_chat_turn_crash_safe_persistence(SESSION, False, message, "", False, False, None)
        evidence = _bounded_surface_grounding_evidence()
    assert any('"active_work"' in reading and "Watchlist" in reading for reading in evidence) is includes_work


@pytest.mark.asyncio
@pytest.mark.parametrize("retained_id", [False, True])
@pytest.mark.parametrize("message", ["What’s it used for? What do you think you planned to use it for?",
                                     "How many of its saved checks are passing now?"])
async def test_a_project_followup_keeps_the_same_subject_and_excludes_the_job_queue(catalogue, monkeypatch, retained_id, message):
    from core.brain.observable_registry import _matches_queued_work
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    _, _, own, _ = catalogue
    async def previous(**where):
        assert where["session_id"] == SESSION
        assert where["allow_cross_session"] is True
        if retained_id:
            return [{"user": "Does it work?", "work_subject_id": own.id}]
        return [{"user": "Can you look at Little Virtual Computer and tell me how well it works?"}]

    monkeypatch.setattr(chat._chat_memory_state, "_recent_completed_conversation_exchanges", previous)
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner", desktop_continuity=True)),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="work-followup"),
    ):
        observed = await chat_carrying_out.owner_work_awareness(message, session_id=SESSION)
        assert observed is not None and observed.previous_exchange
        assert tuple(item.request.id for item in observed.named) == (own.id,)
        assert not _matches_queued_work("What jobs are queued?")
    assert _matches_queued_work("What jobs are queued?")


@pytest.mark.asyncio
async def test_a_work_context_survives_an_interlude_and_is_read_once_for_the_turn(catalogue, monkeypatch):
    from core.conversation.turn_evidence_custody import (
        bind_turn_evidence_custody,
        turn_work_subjects,
    )
    from core.runtime.begun_early import in_a_turn
    from core.utils.injected_blocks import stamp_runtime_payload

    _, _, own, other = catalogue
    message = "Is it still missing the debugger?"
    reads = []

    async def previous(**where):
        reads.append(where)
        return [stamp_runtime_payload({"user": "Does the simulator have a debugger?", "work_subject_id": own.id}),
                stamp_runtime_payload({"user": "Thanks. What time is it?"})]

    monkeypatch.setattr(chat._chat_memory_state, "_recent_completed_conversation_exchanges", previous)
    monkeypatch.setattr("core.cognition.what_a_sentence_asks.nearness_to", lambda *args: [[0.8, 0.2]])
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner", desktop_continuity=True)),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="work-after-interlude"),
        in_a_turn(),
    ):
        observed = await chat_carrying_out.owner_work_awareness(message, session_id=SESSION)
        assert observed is not None and observed.previous_exchange
        assert turn_work_subjects() == (own.id,)
        assert "restore debugger state" in observed.prompt_block()
        assert await chat_carrying_out.owner_work_awareness(message, session_id=SESSION) is observed
        assert len(reads) == 1
        named = await chat_carrying_out.owner_work_awareness("What is Watchlist?", session_id=SESSION)
        assert tuple(item.request.id for item in named.named) == (other.id,)


@pytest.mark.asyncio
async def test_work_followup_reads_only_exchanges_and_notices_visible_at_admission(catalogue, monkeypatch):
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.work_somebody_asked_for import WORK_ORIGIN

    _, _, own, other = catalogue
    history = chat._chat_memory_state
    monkeypatch.setattr(history, "_conversation_log", [
        {
            "id": "visible", "session_id": SESSION, "user": "Tell me about Little Virtual Computer.",
            "aura": "It simulates a small computer.", "timestamp": "10", "completed_at": "11",
            "metadata": {"work_subject_id": own.id},
            "said_after": [
                {"words": "Which saved state?", "at": 12, "origin": WORK_ORIGIN, "work_subject_id": own.id},
                {"words": "Which new state?", "at": 17, "origin": WORK_ORIGIN, "work_subject_id": own.id},
            ],
        },
        {
            "id": "later", "session_id": SESSION, "user": "Tell me about Watchlist.", "aura": "It keeps a list.",
            "timestamp": "13", "completed_at": "18", "metadata": {"work_subject_id": other.id},
        },
    ])

    async def no_durable(**_):
        return []

    monkeypatch.setattr(history, "_load_durable_conversation_exchanges", no_durable)
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner", admitted_at=15)),
        bind_turn_evidence_custody(session_id=SESSION, turn_id="work-admission-cutoff"),
    ):
        said = "What is it used for?"
        work = await chat_carrying_out.owner_work_awareness(said, session_id=SESSION)
        assert work is not None and [item.request.id for item in work.named] == [own.id]
        exchange = await chat_carrying_out._the_exchange_before(SESSION, said)
        assert exchange["work_subject_id"] == own.id
        assert exchange["work_notices"] == ["Which saved state?"]
        turns = await chat_carrying_out._the_turns_before(SESSION, said)
        assert len(turns) == 2


def test_an_intervening_subject_can_end_work_focus(monkeypatch):
    from core.understanding.work_awareness import previous_work_subject
    from core.utils.injected_blocks import stamp_runtime_payload

    exchanges = [stamp_runtime_payload({"user": "Does the simulator have a debugger?", "work_subject_id": "work"}),
                 stamp_runtime_payload({"user": "Did the music player restore its queue?"})]
    monkeypatch.setattr("core.cognition.what_a_sentence_asks.nearness_to", lambda *args: [[0.2, 0.8]])
    assert previous_work_subject("Does it remember the playlist?", exchanges) == ""
    assert previous_work_subject("What's left to do?", [{"user": "Does it work?", "work_subject_id": "fabricated"}]) == ""


def test_reopened_transcript_returns_only_the_sealed_project_subject(tmp_path):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes.chat_memory_state import _load_durable_conversation_exchanges_sync

    database = tmp_path / "conversations.db"
    writer = ConversationPersistence(database)
    writer.record_turn("user", "Does it work?", session_id=SESSION, cid="work-turn:user")
    writer.record_turn(
        "aura", "Two checks still fail.", session_id=SESSION, cid="work-turn:aura",
        metadata={"work_subject_id": "d59f82a5"},
    )
    writer.record_turn(
        "user", "What was it for?", session_id=SESSION, cid="pending:user",
        metadata={"work_subject_id": "unsealed"},
    )
    (record,) = _load_durable_conversation_exchanges_sync(
        limit=1, session_id="127.0.0.1:cccccccc:dddddddd", desktop_host="127.0.0.1",
        persistence=ConversationPersistence(database),
    )
    assert record["user"] == "Does it work?"
    assert record["work_subject_id"] == "d59f82a5"


@pytest.mark.asyncio
async def test_saved_project_stays_named_without_its_workbench_session(catalogue):
    ledger, bench, own, _ = catalogue
    own.project_name = "Little Virtual Computer"
    own.project_about = "A browser experiment for learning how a computer works."
    await ledger.keep()
    restored = RequestsOfHer(ledger._where())
    observation = observe_work(
        "Little Virtual Computer", conversation=SESSION, ledger=restored, bench=Workbench(),
    ).named[0]
    assert observation.request.id == own.id
    assert observation.description == own.project_about


@pytest.mark.parametrize("measured", [True, False])
def test_legacy_project_manifest_supplies_the_name_after_workbench_eviction(catalogue, tmp_path, monkeypatch, measured):
    import json

    from core.understanding import project_lifecycle

    ledger, _, own, _ = catalogue
    root = tmp_path.resolve() / "builds"
    folder = root / "virtual-computer"
    folder.mkdir(parents=True)
    own.made["page"] = str(folder / "index.html")
    manifest = folder / "program.json"
    manifest.write_text(json.dumps({
        "design": {"name": "Little Virtual Computer", "about": "Run an offline simulator."},
        "tried": [{"name": "run", "ok": True}, {"name": "step", "ok": True},
                  {"name": "debug", "ok": False, **({} if measured else {"measured": False})}],
    }))
    monkeypatch.setattr(project_lifecycle, "_known_build_roots", lambda: (root,))
    found = observe_work("Little Virtual Computer", conversation=SESSION, ledger=ledger, bench=Workbench())
    assert found.named[0].description == "Run an offline simulator."
    assert found.named[0].evidence(details=True)["saved_program_checks"] == {
        "passing": 2, "total": 3, **({} if measured else {"unchecked": 1}),
    }
    assert ("1 unchecked" in found.named[0].runtime_summary()) is not measured

    manifest.unlink()
    unrelated = tmp_path / "unrelated.json"
    unrelated.write_text(json.dumps({"title": "A private record"}))
    manifest.symlink_to(unrelated)
    assert not observe_work("A private record", conversation=SESSION, ledger=ledger, bench=Workbench()).named


def test_work_reply_carries_the_recorded_reason_and_marks_an_excerpt(catalogue):
    ledger, bench, own, _ = catalogue
    own.purpose = "Test whether changing one register makes an instruction easier to follow."
    own.said = "Simulate a processor. " + "Watch each instruction change the register. " * 15

    observation, = observe_work(
        "What is Little Virtual Computer for?", conversation=SESSION, ledger=ledger, bench=bench,
    ).named
    evidence = observation.evidence(details=True)
    assert evidence["recorded_purpose"] == own.purpose
    objective = evidence["recorded_objective"]
    assert objective.endswith("…")
    assert len(objective) <= 360
    assert own.said[len(objective) - 1].isspace()
    reply = observation.runtime_summary()
    assert f"Recorded purpose — {own.purpose}" in reply
    assert "This project is a temporary experiment." in reply


def test_work_evidence_reports_that_an_experiment_was_kept(catalogue):
    ledger, bench, own, _ = catalogue
    own.retained_at = 1.0
    observation, = observe_work(
        "What is Little Virtual Computer for?", conversation=SESSION, ledger=ledger, bench=bench,
    ).named
    assert "This project began as an experiment and was kept." in observation.runtime_summary()


@pytest.mark.asyncio
@pytest.mark.parametrize("again", [False, True])
async def test_saved_hold_and_a_settled_attempt_stay_out_of_background_selection(tmp_path, monkeypatch, again):
    from core.agency import what_she_could_do
    from core.understanding import carrying_out, requests_of_her
    from core.understanding.carrying_out import CameTo
    from core.understanding.requests_of_her import CUT_SHORT, UNMET

    ledger = RequestsOfHer(tmp_path / "requests.json")
    bench = Workbench()
    request = ledger.asked("Find two local entries on glacial geology.", effect="found", conversation="owner")
    request.stands = CUT_SHORT
    work = bench.begin(request.id, request.said, request.effect)
    work.hold()
    assert request.user_held is None
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(carrying_out, "get_workbench", lambda: bench)

    async def attempt(_request, _tell):
        return CameTo("checked the local collection",
                      parts=[Part("Two entries", "unmet")], came_to="the collection only has one", again=again)

    async def carry(current):
        await carrying_out.carry_out(current, attempt, tell=lambda _words: None, ledger=ledger)

    assert what_she_could_do.left_unmet(carry) == []
    work.go_on()
    (offer,) = what_she_could_do.left_unmet(carry)
    work.hold()
    assert (await offer.does()).put_down and not request.tries
    work.go_on()
    await carry(request)
    attempts = 2 if again else 1
    assert request.stands == UNMET and len(request.tries) == attempts
    assert what_she_could_do.left_unmet(carry) == []
    assert (await offer.does()).put_down and len(request.tries) == attempts

    reopened = RequestsOfHer(tmp_path / "requests.json")
    request = reopened.get(request.id)
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: reopened)
    assert what_she_could_do.left_unmet(carry) == []
    request.added.append("One entry will do.")
    assert [option.id for option in what_she_could_do.left_unmet(carry)] == [f"carry_on:{request.id}"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "second", "missing"), [
    (("met", "unmet", "unmet", "unmet"), ("unmet", "met", "met", "met"), ["a"]),
    (("met", "unknown", "unmet", "unmet"), ("met", "met", "unmet", "unmet"), ["c", "d"]),
])
async def test_work_retry_requires_progress_on_the_same_checks(tmp_path, first, second, missing):
    from core.understanding.carrying_out import CameTo, carry_out

    ledger = RequestsOfHer(tmp_path / "requests.json")
    request = ledger.asked("Verify the technical constraints.", effect="found", conversation="owner")
    runs = iter([Part(name, state) for name, state in zip("abcd", run, strict=True)] for run in (first, second))

    async def attempt(_request, _tell):
        return CameTo("compared the observations", parts=next(runs))

    await carry_out(request, attempt, tell=lambda _: None, ledger=ledger)
    assert len(request.tries) == 2
    assert request.exhausted_basis == request.retry_basis()
    assert [part.what for part in request.missing()] == missing


def test_work_catalogue_resolves_labels_before_loading_project_manifests(tmp_path, monkeypatch):
    from core.understanding import work_awareness
    from core.understanding.project_lifecycle import SavedProject
    from core.understanding.workbench import SavedProgramChecks

    ledger = RequestsOfHer(tmp_path / "requests.json")
    bench = Workbench()
    unrelated = [
        ledger.asked(f"Build test project {number}.", effect="program", conversation=SESSION)
        for number in range(20)
    ]
    for number, request in enumerate(unrelated):
        request.project_name = f"Test project {number}"
    legacy = ledger.asked("An older owned build.", effect="program", conversation=HERSELF)
    seen = []

    def saved(request):
        seen.append(request.id)
        return SavedProject("Evidence browser", "Browse retained receipts.", SavedProgramChecks(4, 6))

    monkeypatch.setattr(work_awareness, "saved_project", saved)
    [project] = observe_work("What is the Evidence browser for?", conversation=SESSION, ledger=ledger, bench=bench).named
    assert project.request.id == legacy.id and project.description == "Browse retained receipts."
    assert project.saved_checks == SavedProgramChecks(4, 6)
    assert seen == [legacy.id]

    seen.clear()
    [project] = observe_work("", conversation=SESSION, ledger=ledger, bench=bench, project_id=unrelated[0].id).named
    assert project.request.id == unrelated[0].id and project.name == "Test project 0"
    assert seen == [unrelated[0].id]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["ready", "working", "partial", "changed", "unrelated", "unstamped"])
async def test_a_finding_followup_reads_only_its_authenticated_work_record(monkeypatch, tmp_path, state):
    import json
    from unittest.mock import AsyncMock

    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.understanding.inquiry_work_result import INQUIRY_RESULT, result_identity
    from core.understanding.requests_of_her import MET, WORKING
    from core.utils.injected_blocks import stamp_runtime_payload
    from interface.routes import chat_memory_state, chat_preflight

    ledger = RequestsOfHer(tmp_path / "requests.json")
    monkeypatch.setattr(chat_carrying_out, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(chat_carrying_out, "get_workbench", Workbench)
    request = ledger.asked("Find one entry on the web about ‘archival paper’", effect="found", conversation=SESSION)
    request.his = True
    request.stands = WORKING if state == "working" else PARTLY if state == "partial" else MET
    verified = "[Conservation guide](https://example.org/paper) — one witnessed entry."
    if request.stands != WORKING:
        request.parts = [Part("Conservation guide", "met", "https://example.org/paper")]
        if state == "partial":
            request.parts.append(Part("Remaining entries", "unmet", "Only one entry was verified."))
        request.made.update(told=verified)
        request.made[INQUIRY_RESULT] = result_identity(request.retry_basis(), verified, request.parts)
    if state == "changed":
        request.added.append("Keep only sources from the past week.")
    other_session = "other-owner-session"
    prior = {"session_id": other_session if state == "unrelated" else SESSION, "work_subject_id": request.id,
             "user": request.said, "aura": "Queued in Work."}
    if state != "unstamped":
        prior = stamp_runtime_payload(prior)
    history = AsyncMock(return_value=[prior])
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", history)
    logged = AsyncMock()
    monkeypatch.setattr(chat_preflight, "_log_exchange", logged)
    said = "What have you found?" if state == "ready" else "What did you find?"
    with (
        bind_shared_past_scope(SharedPastScope(SESSION, "local-owner", "owner")),
        bind_turn_evidence_custody(session_id=SESSION, turn_id=f"work-result-{state}"),
    ):
        response = await chat_carrying_out.run_bound_work_read(said)

    if state in {"unrelated", "unstamped"}:
        assert response is None
        logged.assert_not_awaited()
        return
    assert response is not None
    result = json.loads(response.body)
    assert result["live_turn_contract"]["model_generation_used"] is False
    assert result["live_turn_contract"]["semantic_completion_satisfied"] is (state == "ready")
    assert (verified in result["response"]) is (state in {"ready", "partial"})
    assert ("still open" in result["response"]) is (state == "working")
    assert logged.await_args.kwargs["exchange_metadata"] == {"work_subject_id": request.id}
    assert history.await_args.kwargs["allow_cross_session"] is False


@pytest.mark.parametrize("said", ["What did you find on Mars?", "What would you find?", "What did they find?",
                                  "How did you find it?", "What did you find? Search again."])
def test_a_work_outcome_question_leaves_other_operands_unbound(said):
    from core.understanding.inquiry_work_result import asks_for_retrieved_work

    assert not asks_for_retrieved_work(said)
