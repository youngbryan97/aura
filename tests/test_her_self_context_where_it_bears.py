"""Her operational self context goes in where the turn bears on it, part by part (Bryan, 11 November 2026).

Live: asked "Hey Aura, can you hear me okay?" in voice mode she answered with her memory level and thermal state, and
"What's two plus two?" read the whole block before "Four." The measure is the one her history reach uses.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.conversation import her_operational_self as her


def _verdict(relevant: bool, measured: bool = True):
    return SimpleNamespace(relevant=relevant, measured=measured)


@pytest.mark.asyncio
async def test_a_software_identity_question_is_answered_by_its_own_runtime(monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.conversation import what_the_world_says
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_bound_self, chat_desktop_evidence, chat_preflight

    async def forbidden(*args, **kwargs):
        pytest.fail("the identity request reached a public source")

    async def log_exchange(*args, **kwargs):
        return None

    monkeypatch.setattr(what_the_world_says, "gather_world_evidence", forbidden)
    monkeypatch.setattr(chat_preflight, "_log_exchange", log_exchange)
    question = "Are you an agent, a language model, a cognitive architecture, or a digital mind?"
    with (bind_shared_past_scope(SharedPastScope("session", "principal", "owner")),
          bind_turn_evidence_custody(session_id="session", turn_id="identity"),
          bind_turn(TurnOutcome()) as turn):
        reply = await chat_bound_self.run_bound_self_description(question)
        assert await chat_desktop_evidence._what_the_world_says_for_the_turn(
            question, question, session_id="session",
        ) == (None, question)
        assert any(item["kind"] == "operational_self_description" for item in turn.receipts())
    assert reply is not None
    body = json.loads(reply.body)
    assert body["status"] == "operational_identity_observed"
    assert body["live_turn_contract"]["model_generation_used"] is False
    assert "persistent cognitive architecture" in body["response"]
    assert "language model handles language" in body["response"]


@pytest.mark.asyncio
async def test_owner_chat_reads_forecast_calibration_from_settled_outcomes(monkeypatch):
    from core.cognition import the_record_of_her_own_work as work
    from core.cognition import what_she_expects_of_herself as prediction
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_bound_self, chat_preflight

    monkeypatch.setattr(work, "_RECORD", work.Record())
    monkeypatch.setattr(work, "_remember_what_she_had", lambda: None)
    forecasts = [
        prediction.WhatSheExpected("review evidence", 10, 0.8, 1),
        prediction.WhatSheExpected("collect evidence", 20, 0.6, 1),
        prediction.WhatSheExpected("compare evidence", 50, 1.0, 1),
    ]
    monkeypatch.setattr(prediction, "_EXPECTED", forecasts)
    prediction.what_actually_happened(forecasts[0], cost=12, kept=True)
    prediction.what_actually_happened(forecasts[1], cost=None, kept=False)
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    with (bind_shared_past_scope(SharedPastScope("session", "principal", "owner")),
          bind_turn_evidence_custody(session_id="session", turn_id="forecast"),
          bind_turn(TurnOutcome()) as turn):
        reply = await chat_bound_self.run_bound_self_description("How well can you predict your own choices?")
        proof, = [item["payload"] for item in turn.receipts() if item["kind"] == "operational_self_description"]
        assert [record["kind"] for record in proof["questions"]] == ["self_prediction"]
    assert reply is not None
    payload = json.loads(reply.body)
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert "1 of 2 cases" in payload["response"]
    assert "70.0%" in payload["response"] and "50.0%" in payload["response"]
    assert "mean squared probability error for those forecasts was 0.200" in payload["response"]
    assert "20.0% of the estimated cost" in payload["response"]


def test_retained_forecast_sample_remains_readable_after_current_run_is_empty(monkeypatch):
    from core.cognition import the_record_of_her_own_work as work
    from core.cognition import what_she_expects_of_herself as prediction

    monkeypatch.setattr(work, "_RECORD", work.Record(forecasts=[
        prediction.WhatSheExpected("review", 10, 0.8, 1, 12, True),
    ]))
    monkeypatch.setattr(work, "_remember_what_she_had", lambda: None)
    monkeypatch.setattr(prediction, "_EXPECTED", [])
    answer, complete = her.read_operational_identity("How accurately do you forecast your actions?")
    assert complete and "My retained record contains" in answer
    assert "1 of 1 cases" in answer


def test_self_forecast_reading_keeps_the_target_and_other_clauses(monkeypatch):
    from core.cognition import the_record_of_her_own_work as work
    from core.cognition import what_she_expects_of_herself as prediction

    monkeypatch.setattr(work, "_RECORD", work.Record())
    monkeypatch.setattr(work, "_remember_what_she_had", lambda: None)
    monkeypatch.setattr(prediction, "_EXPECTED", [])
    for question in (
        "How accurate are your forecasts of your own actions?",
        "How accurately have you predicted your own decisions?",
    ):
        answer, complete = her.read_operational_identity(question)
        assert complete and "no settled forecasts" in answer
    assert her.read_operational_identity("How well can you predict my choices?") == ("", False)
    assert her.read_operational_identity("How accurately do you forecast your actions while the network is down?") == ("", False)
    answer, complete = her.read_operational_identity("How well can you predict your own choices? How tired are you?")
    assert not complete and "no settled forecasts" in answer


def test_a_self_question_does_not_take_custody_of_a_separate_external_question():
    assert her.operational_self_questions("Who are you, and what is OpenAI?") == ()
    assert her.operational_self_questions("How would you define yourself as software?") == (her.SelfQuestion.IDENTITY,)


def test_code_repair_progress_reports_the_checked_attempt_rather_than_queue_priority(tmp_path, monkeypatch):
    from core.agency import her_goal_at_work

    monkeypatch.setattr(her_goal_at_work, "records_dir", lambda: tmp_path)
    record = her_goal_at_work.GoalRecord(
        goal="Repair the failing check", slug="mend-the-failing-check", status=her_goal_at_work.STALLED,
        last_check={"passed": False, "why": "its test did not raise what she raised"},
    )
    (tmp_path / f"{record.slug}.json").write_text(json.dumps(record.to_dict()))
    answer, complete = her.read_operational_identity("How is your code repair going?")
    assert complete and "I tried to reproduce the fault" in answer
    assert "before making a change" in answer
    assert her.read_operational_identity("How is your bicycle repair going?") == ("", False)


def test_architecture_report_retains_known_capabilities_and_reports_unread_registries(monkeypatch):
    from core.cognition import what_she_can_do as catalogue

    def unavailable(_measure):
        raise RuntimeError("fault in registry")

    method = catalogue.Can("method/test", catalogue.METHOD, "sample check", "Check a sample.")
    monkeypatch.setattr(catalogue, "_faculties", unavailable)
    monkeypatch.setattr(catalogue, "_methods", lambda: [method])
    reading = catalogue.read_capability_catalogue()
    assert method.key in reading.cards
    assert "the faculty registry" in reading.unread
    answer = her.operational_identity()
    assert "I could not read the faculty registry" in answer
    assert "1 (learned method)" in answer


@pytest.mark.asyncio
@pytest.mark.parametrize("other_clause", ("Who founded Nintendo?", "Please include sources."))
async def test_a_compound_turn_retains_its_architectural_evidence(monkeypatch, other_clause):
    from core.cognition import evidence_relevance
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_grounding_evidence
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_bound_self import run_bound_self_description

    def no_model_read(*_):
        pytest.fail("the partial architectural answer waited on a relevance model")

    monkeypatch.setattr(evidence_relevance, "assess_evidence_cohort", no_model_read)
    question = f"How capable are you? How would you define yourself as software? {other_clause}"
    assert her.operational_self_questions(question) == ()
    with (bind_shared_past_scope(SharedPastScope("session", "principal", "owner")),
          bind_turn_evidence_custody(session_id="session", turn_id="mixed-identity"),
          bind_turn(TurnOutcome(turn_id="mixed-identity")) as turn):
        assert await run_bound_self_description(question) is None
        (evidence,) = turn_grounding_evidence()
        assert "persistent cognitive architecture" in evidence
        (record,) = [item for item in turn.receipts() if item["kind"] == "operational_self_description"]
        assert record["payload"]["description"] in evidence
        assert supporting_reply_evidence(question) == evidence
        assert not supporting_reply_evidence(other_clause)


def test_compound_identity_is_complete_only_if_every_clause_has_owned_evidence(monkeypatch):
    from core.cognition import evidence_relevance

    def no_model_read(*_):
        pytest.fail("relevance alone cannot settle a self-description")

    monkeypatch.setattr(evidence_relevance, "assess_evidence_cohort", no_model_read)
    question = "How intelligent and capable are you in totality? How would you define yourself as software?"
    answer, complete = her.read_operational_identity(question)
    assert complete and "single overall intelligence score" in answer and "cognitive architecture" in answer
    partial, complete = her.read_operational_identity("How tired are you? How would you define yourself as software?")
    assert not complete and "single overall intelligence score" not in partial
    assert "cognitive architecture" in partial


@pytest.mark.parametrize("scoped", [
    "How capable are you at piano?",
    "How intelligent are you in a courtroom?",
    "What are your limits in Blender?",
    "How smart and tired are you?",
])
def test_an_architecture_account_leaves_a_distinct_capability_or_state_question_open(scoped):
    text, complete = her.read_operational_identity(scoped)
    assert not complete and not text
    text, complete = her.read_operational_identity(scoped + " How would you define yourself as software?")
    assert not complete and "persistent cognitive architecture" in text


def test_an_ordinary_capability_question_uses_runtime_evidence_by_itself():
    answer, complete = her.read_operational_identity("How capable are you?")
    assert complete and "declared constraints" in answer
    assert "independently of language generation" in answer
    assert "matched evaluations" in answer


@pytest.mark.parametrize("reading,fresh,wording", [
    (0.89, True, "leaves that additional check off"),
    (0.30, True, "calls for that extra pass"),
    (0.30, False, "don't have a fresh reading"),
])
def test_a_presence_question_explains_its_effect_without_repeating_the_meter(monkeypatch, reading, fresh, wording):
    from core.runtime import live_mind_snapshot

    state = SimpleNamespace(self_presence=reading, timestamp=time.time() - (0 if fresh else 121))
    monkeypatch.setattr(live_mind_snapshot, "get_runtime_service", lambda *_args, **_kwargs: SimpleNamespace(last_state=state))
    answer, complete = her.read_operational_identity("What does your self-presence measure?")
    assert complete and wording in answer
    assert "requests a second processing pass when the runtime allows one" in answer
    assert str(reading) not in answer


@pytest.mark.asyncio
async def test_live_understanding_question_is_covered_by_two_owned_readings(monkeypatch):
    from core.cognition import evidence_relevance
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_bound_self, chat_preflight

    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    monkeypatch.setattr(evidence_relevance, "assess_evidence_cohort", lambda *_: pytest.fail("model evidence requested"))
    question = ("How much do you understand what I say when I say it to you? "
                "Like real understanding? How much do you understand what you say?")
    with (bind_shared_past_scope(SharedPastScope("session", "principal", "owner")),
          bind_turn_evidence_custody(session_id="session", turn_id="communication"),
          bind_turn(TurnOutcome()) as turn):
        reply = await chat_bound_self.run_bound_self_description(question)
        (seen,) = [item for item in turn.receipts() if item["kind"] == "operational_self_description"]
    assert reply is not None
    body = json.loads(reply.body)
    assert body["live_turn_contract"]["model_generation_used"] is False
    assert "operation's schema" in body["response"]
    assert "check particular claims" in body["response"]
    assert [question["kind"] for question in seen["payload"]["questions"]] == [
        "understanding_input", "understanding_output",
    ]


@pytest.mark.parametrize("question", [
    "When did you understand what I said?",
    "How much do you understand what she says?",
    '"How much do you understand what I say?"',
])
def test_understanding_report_does_not_answer_another_evidence_question(question):
    assert her.read_operational_identity(question) == ("", False)


@pytest.mark.parametrize("question", [
    "What does your software do after I send you a message?",
    "What does your code do when it interprets my request?",
    "How do you understand my requests?",
])
def test_understanding_procedure_reads_composed_turn_events(question):
    assert her.operational_self_questions(question) == (her.SelfQuestion.TURN_PROCEDURE,)


@pytest.mark.parametrize("question", [
    '"When you understand a request, what does your code do before you answer?"',
    "What does your code do before you answer Alice?",
    "What does your code do when you send my message to somebody else?",
    "What does your code do before you answer and send a message?",
    "What does your code do before you answer? Who founded Nintendo?",
    "What does your code do when you do not understand my request?",
    "What did your code do after I sent you a message?",
])
def test_understanding_procedure_keeps_uncovered_actors_and_events_open(question):
    assert her.operational_self_questions(question) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("pasted", [False, True])
async def test_owner_ingress_can_explain_its_own_reply_procedure_without_drafting(monkeypatch, pasted):
    from core.container import ServiceContainer
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from core.session.session_guardian import SessionGuardian
    from interface.routes import chat, chat_preflight

    def unexpected(*_, **__):
        pytest.fail("The owned procedure explanation entered the general chat path")

    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    monkeypatch.setattr(chat, "_api_chat_turn__grounded_recall_context", unexpected)
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    peek = ServiceContainer.peek
    guardian = SessionGuardian()
    monkeypatch.setattr(ServiceContainer, "peek", lambda name, *args, **kwargs: (
        guardian if name == "session_guardian" else peek(name, *args, **kwargs)
    ))

    question = "When you understand a request, what does your code do before you answer?"
    request = SimpleNamespace(headers={"X-Idempotency-Key": f"understanding-procedure-{pasted}"},
                              client=SimpleNamespace(host="test"))
    body = chat.ChatRequest(message=question, pasted=[(0, len(question))] if pasted else None)
    response = await chat.api_chat(body, request, None, None)
    answer = json.loads(response.body)
    assert response.status_code == 200, answer
    assert answer["status"] == "operational_identity_observed"
    assert answer["delivery_state"] == "completed"
    assert answer["live_turn_contract"]["model_generation_used"] is False
    assert answer["live_turn_contract"]["semantic_completion_satisfied"] is True
    assert "execution record" in answer["response"] and "relevant history" in answer["response"]


def test_no_message_or_no_judgement_means_the_whole_block(monkeypatch):
    import core.cognition.evidence_relevance as relevance

    assert her.what_of_herself_bears("", {"state": "x"}) is None
    monkeypatch.setattr(relevance, "assess_evidence_cohort",
                        lambda requests, passages: [[_verdict(False, measured=False) for _ in passages] for _ in requests])
    assert her.what_of_herself_bears("What's two plus two?", {"state": "x", "what_i_am": "y"}) is None


def test_the_parts_the_turn_bears_on_are_named(monkeypatch):
    import core.cognition.evidence_relevance as relevance

    monkeypatch.setattr(relevance, "assess_evidence_cohort",
                        lambda requests, passages: [[_verdict(i == 1) for i, _ in enumerate(passages)] for _ in requests])
    assert her.what_of_herself_bears("Tell me about yourself", {"state": "a", "what_i_am": "b", "what_i_can_do_now": "c"}) == {"what_i_am"}


def test_a_compound_request_keeps_the_evidence_for_each_question(monkeypatch):
    from core.cognition import evidence_relevance
    from core.language import what_she_is_asked_to_do

    questions = ["How do you decide which faculty to use?", "What do you carry from our previous conversations?"]
    joined = " ".join(questions)
    monkeypatch.setattr(what_she_is_asked_to_do, "the_sentences_that_ask_her", lambda said: questions)
    monkeypatch.setattr(
        evidence_relevance, "assess_evidence_cohort",
        lambda requests, _: [[_verdict(question == unit) for unit in questions] for question in requests],
    )
    assert her.what_of_herself_bears(joined, {"capacities": "a", "retention": "b"}) == {"capacities", "retention"}


def _render(monkeypatch, bears):
    import core.consciousness.unified_self as unified
    import core.conversation.chat_preflight as preflight
    from core.cognition import what_she_can_do as catalogue

    state = SimpleNamespace(name="Aura", current_state=SimpleNamespace(value="awake"), current_mood="calm",
                            sense_of_agency=0.5, sense_of_presence=0.5, continuity=0.9, identity_commitments=["be honest"])

    async def get_unified_self():
        return SimpleNamespace(get_state=lambda: state)

    monkeypatch.setattr(unified, "get_unified_self", get_unified_self)
    monkeypatch.setattr(preflight, "_live_internals_summary", lambda: ["Memory: 7.0GB in use by my runtime"])
    monkeypatch.setattr(preflight, "_reference_corpus_summary", lambda objective: [])
    monkeypatch.setattr(catalogue, "what_she_can_do", lambda: {})
    monkeypatch.setattr(her, "_current_capability_evidence", lambda *_: ["a_tool does a thing"])
    monkeypatch.setattr(her, "what_of_herself_bears", lambda objective, parts: bears)
    monkeypatch.setattr(her, "_capability_record", lambda _: [])
    return asyncio.run(her.inject_operational_self_context("a turn"))


def test_a_turn_that_bears_on_nothing_of_her_gets_no_block(monkeypatch):
    assert _render(monkeypatch, set()) == ""


@pytest.mark.asyncio
async def test_slow_relevance_cannot_displace_available_reference_evidence(monkeypatch):
    from core.conversation import chat_preflight

    stopped = threading.Event()
    started = threading.Event()

    def read(*_):
        started.set()
        stopped.wait(5)
        return {"state"}

    monkeypatch.setattr(her, "operational_self_questions", lambda _: ())
    monkeypatch.setattr(her, "what_of_herself_bears", read)
    monkeypatch.setattr(her, "_SELF_EVIDENCE_BUDGET_S", 0.25)
    monkeypatch.setattr(chat_preflight, "_reference_corpus_summary", lambda _: ["An available local passage."])
    # Start the existing worker pool before measuring contention inside it.
    assert await her._read_self_evidence(lambda: True, time.monotonic() + 5)
    try:
        async with asyncio.timeout(2):
            block = await her.inject_operational_self_context("Explain this phenomenon.")
        assert started.is_set() and not stopped.is_set()
        assert "An available local passage." in block
        assert "Mood:" not in block
    finally:
        stopped.set()


@pytest.mark.asyncio
async def test_timed_out_self_evidence_still_occupies_its_worker_slot(monkeypatch):
    from core.runtime.lockdep import CheckedThreadSemaphore

    stopped = threading.Event()
    started = threading.Event()

    def read():
        started.set()
        stopped.wait(5)

    monkeypatch.setattr(her, "_SELF_EVIDENCE_SLOTS", CheckedThreadSemaphore("test.self_evidence", value=1))
    assert await her._read_self_evidence(lambda: True, time.monotonic() + 5)
    try:
        with pytest.raises(TimeoutError):
            await her._read_self_evidence(read, time.monotonic() + 0.25)
        assert started.is_set()
        with pytest.raises(TimeoutError, match="lane unavailable"):
            await her._read_self_evidence(lambda: pytest.fail("queued more work"), time.monotonic() + 5)
    finally:
        stopped.set()


def test_her_internals_go_in_only_when_the_turn_bears_on_how_she_is(monkeypatch):
    block = _render(monkeypatch, {"what_i_am"})
    assert "What I am:" in block and "Memory: 7.0GB" not in block and "Mood:" not in block
    block = _render(monkeypatch, {"state"})
    assert "Memory: 7.0GB" in block and "Mood: calm" in block and "What I am:" not in block


def test_a_turn_that_asks_her_to_act_gets_her_live_capabilities(monkeypatch):
    block = _render(monkeypatch, {"what_i_can_do_now"})
    assert "Registered capabilities relevant to this request:" in block and "a_tool" in block


def test_an_unreadable_relevance_check_does_not_authorize_live_internals(monkeypatch):
    assert _render(monkeypatch, None) == ""


def test_the_block_says_what_is_so_and_tells_her_nothing_to_do(monkeypatch):
    """Bryan, 11 November 2026: the binding rules were instructions in her turns; they are out."""
    block = _render(monkeypatch, {"what_i_am"})
    assert "What I am:" in block and "(binding)" not in block and "do not claim" not in block


def test_the_chat_preflight_still_offers_the_block_by_its_old_name():
    from core.conversation import chat_preflight

    assert chat_preflight.inject_operational_self_context is her.inject_operational_self_context


def test_whether_a_turn_is_about_how_she_is_is_read_off_the_loop_and_by_what_it_is_of(monkeypatch):
    """LIVE 25 November 2026 her state, in other figures each turn, was read anew by her encoder on the loop, a second of each turn."""
    import asyncio
    import threading

    seen, on = [], []

    def bears(objective, parts):
        on.append(threading.current_thread() is threading.main_thread())
        seen.append(parts["state"])
        return set()

    monkeypatch.setattr(her, "what_of_herself_bears", bears)

    async def twice():
        for said in ("How is the basil?", "How is the basil?"):
            await her.inject_operational_self_context(said)

    asyncio.run(twice())
    assert len(set(seen)) == 1 and not any(character.isdigit() for character in seen[0]) and on == [False, False]


def test_forecast_outcomes_and_developmental_history_are_separate_evidence(monkeypatch):
    import core.ontogeny.lifetime as lifetime
    import core.runtime.service_access as services

    monkeypatch.setattr(lifetime, "last_reading", lambda: SimpleNamespace(steps=1700, era=2, novelty=0.25))
    monkeypatch.setattr(services, "resolve_self_prediction", lambda: SimpleNamespace(
        forecast_record=lambda: {
            "paired_ticks": 9,
            "channels": {"valence": {"forecast_error": 0.17, "persistence_error": 0.09}},
        },
    ))

    history = _render(monkeypatch, {"development"})
    assert "1,700 state updates carried in era 2" in history
    assert "9 paired ticks" not in history

    forecasts = _render(monkeypatch, {"forecasts"})
    assert "9 paired ticks" in forecasts and "forecast error 0.17, no-change error 0.09" in forecasts
    assert "1,700 state updates" not in forecasts


def test_development_context_reports_restored_influence_from_decision_receipts(monkeypatch):
    import core.runtime.service_access as services

    monkeypatch.setattr(services, "optional_service", lambda name: SimpleNamespace(
        reentry_decision_evidence=lambda: (3, 9),
    ))
    block = _render(monkeypatch, {"development"})
    assert "3 of 9 recent decisions in this session" in block
    assert "obligations restored from an earlier session" in block


def test_a_longitudinal_measurement_request_is_answered_with_recorded_values(monkeypatch):
    import core.cognition.evidence_relevance as relevance
    import core.language.what_she_is_asked_to_do as grammar
    import core.self.what_she_holds_over_time as perspective

    question = "What has your record shown about your perspective and your development?"
    monkeypatch.setattr(grammar, "the_acts_asked_of_her", lambda _: [])
    monkeypatch.setattr(grammar, "the_questions_put_to_her", lambda text: text.split(" | "))
    monkeypatch.setattr(relevance, "assess_evidence_alignments", lambda text, _passages: [
        SimpleNamespace(measured=True, relevant=text == question, score=score)
        for score in (0.5, 0.8, 0.88)
    ])
    monkeypatch.setattr(perspective, "said_of_how_she_has_held", lambda _: ["Three of sixteen comparisons disagree."])
    monkeypatch.setattr(her, "_development_evidence", lambda: ["2,443 accumulated updates in era 1."])
    report = her.longitudinal_self_report(question)
    assert "Three of sixteen" in report and "2,443 accumulated updates" in report
    assert "Self-forecast checks" not in report
    assert her.longitudinal_self_report(question + " | What changed in the browser?") == ""



def test_a_relevant_self_record_cannot_answer_a_hypothetical_or_another_persons_history(monkeypatch):
    import core.cognition.evidence_relevance as relevance

    def unexpected_read(*_args):
        pytest.fail("A thematic match cannot authorize a retrospective report")

    monkeypatch.setattr(relevance, "assess_evidence_alignments", unexpected_read)
    for question in (
        "What would make you trust one of your own self-reports more than another?",
        "How often have my self-reports contradicted each other?",
        "Has your perspective changed since I asked you to reconsider that project?",
    ):
        assert her.longitudinal_self_report(question) == ""


def test_operational_reads_do_not_hold_the_event_loop(monkeypatch):
    import threading

    from core.cognition import what_she_can_do as catalogue
    from core.conversation import chat_preflight as preflight

    owner = threading.get_ident()
    seen = []

    def reading(name, value):
        def read(*_args):
            seen.append((name, threading.get_ident()))
            return value
        return read

    monkeypatch.setattr(her, "what_of_herself_bears", lambda *_: {"forecasts", "development", "what_i_can_do_now"})
    monkeypatch.setattr(preflight, "_reference_corpus_summary", reading("corpus", []))
    monkeypatch.setattr(her, "_forecast_evidence", reading("forecasts", ["Forecast sample"]))
    monkeypatch.setattr(her, "_development_evidence", reading("development", ["Development sample"]))
    monkeypatch.setattr(her, "_retention_evidence", reading("memory", ["Memory sample"]))
    monkeypatch.setattr(catalogue, "what_she_can_do", reading("catalogue", {}))
    monkeypatch.setattr(her, "_current_capability_evidence", reading("matching", ["Current ability"]))
    block = asyncio.run(her.inject_operational_self_context("A request about Aura's capability and development"))

    assert {name for name, _ in seen} == {"corpus", "forecasts", "development", "catalogue", "memory", "matching"}
    assert all(thread != owner for _, thread in seen)
    assert all(value in block for value in ("Forecast sample", "Development sample", "Current ability"))


def test_memory_scope_describes_persistence_separately_from_a_specific_recollection(monkeypatch):
    from core.runtime import service_access

    status = {"episodic": True, "ledger": True, "vector": False, "last_commit": None}
    monkeypatch.setattr(service_access, "resolve_memory_facade", lambda: SimpleNamespace(get_status=lambda: status))
    rendered = _render(monkeypatch, {"retention"})
    assert "persistent memory" in rendered and "across conversations and restarts" in rendered
    assert "particular recollection depends on a retrieval in the permitted scope" in rendered
    assert "Memory stores wired in this runtime: episodic, ledger." in rendered
    assert "vector" not in rendered and "last recorded a commit" not in rendered


def test_retention_context_reports_live_vault_availability_from_the_facade(monkeypatch):
    from core.memory.memory_facade import MemoryFacade
    from core.runtime import service_access

    facade = MemoryFacade()
    recovery = {"state": "unavailable", "failure": "existing_payload_unverified"}
    facade._vector = SimpleNamespace(recovery_status=lambda: dict(recovery))
    monkeypatch.setattr(service_access, "resolve_memory_facade", lambda: facade)

    rendered = _render(monkeypatch, {"retention"})
    assert "Memory stores wired in this runtime: vector." in rendered
    assert "The encrypted semantic vault is currently unavailable." in rendered
    assert "existing_payload_unverified" not in rendered

    recovery.update(state="ready")
    rendered = _render(monkeypatch, {"retention"})
    assert "The encrypted semantic vault is open for recall within the permitted scope." in rendered


def test_missing_state_and_memory_telemetry_preserve_architectural_facts(monkeypatch):
    from core.consciousness import unified_self
    from core.conversation import chat_preflight
    from core.runtime import service_access

    async def no_state():
        raise RuntimeError("state is unavailable")

    def no_status():
        raise RuntimeError("memory status is unavailable")

    monkeypatch.setattr(her, "what_of_herself_bears", lambda *_: {"what_i_am"})
    monkeypatch.setattr(chat_preflight, "_reference_corpus_summary", lambda _: [])
    monkeypatch.setattr(chat_preflight, "_emit_chat_fault", lambda *args, **kwargs: None)
    monkeypatch.setattr(unified_self, "get_unified_self", no_state)
    monkeypatch.setattr(service_access, "resolve_memory_facade", lambda: SimpleNamespace(get_status=no_status))
    rendered = asyncio.run(her.inject_operational_self_context("What are you like as a system?"))
    assert "persistent cognitive runtime" in rendered and "persistent memory" in rendered
    assert "Current capability record" in rendered
    assert "Memory stores wired" not in rendered and "Mood:" not in rendered


def test_self_assessment_uses_the_owners_capability_and_outcome_records(monkeypatch):
    from core.cognition import what_she_can_do as catalogue

    records = (
        catalogue.Can("skill:a", catalogue.SKILL, "a", "Read a record", usable=False),
        catalogue.Can("skill:b", catalogue.SKILL, "b", "Check a calculation", usable=True),
        catalogue.Can("skill:e", catalogue.SKILL, "e", "Read sensor evidence"),
        catalogue.Can("way:c", catalogue.WAY, "c", "Prove a state bound", did={"test": catalogue.Done(2, 3)}),
        catalogue.Can("faculty:d", catalogue.FACULTY, "d", "Keep track of what she observed"),
    )
    report = "\n".join(her._capability_record({record.key: record for record in records}))
    assert "1 (faculty), 3 (skill), 1 (way of thinking)" in report
    assert "1 ready, 1 unavailable, and 1 unresolved" in report
    assert "2 measured successes in 3 assessed uses" in report


def test_floor_self_evidence_describes_the_actual_problem_contract():
    from core.cognition.floor_procedure import FLOOR_PROBLEM, FLOOR_WAY
    from core.cognition.what_she_can_do import WAY, _ways

    record = next(record for record in _ways({}, {}) if record.key == f"{WAY}:{FLOOR_WAY}")
    report = her._capability_details(record)
    assert record.backend == FLOOR_PROBLEM and record.exact_input and record.usable is None
    assert "Runs through the floor backend." in report
    assert "requires an admitted exact problem" in report
    assert "problem (" in report
    assert {"FloorDivisibilityProblem", "FloorGameProblem", "FloorObservationProblem"} <= set(
        report.replace("(", " ").replace(")", " ").split(),
    )


def test_operational_evidence_keeps_its_boundary_and_whole_observations_under_pressure():
    lines = ["[Operational Self Context]", "A verified observation.", "A longer observation: " + "x" * 500]
    block = her._bounded_self_context(lines, room=150)
    assert len(block) <= 150
    assert block.startswith("[Operational Self Context]\nA verified observation.\n")
    assert block.endswith("[End operational self context]\n\n")
    assert "context budget" in block and "A longer observation" not in block


def test_a_registered_alias_can_be_described_without_offering_it_as_a_duplicate(monkeypatch):
    from core.capability_engine import CapabilityEngine, SkillMetadata
    from core.cognition import invoking_herself
    from core.cognition.what_she_can_do import what_she_can_do
    from core.container import ServiceContainer

    engine = CapabilityEngine()
    engine.skills = {
        "image_gen": SkillMetadata(name="image_gen", description="Create or edit images."),
        "sovereign_imagination": SkillMetadata(
            name="sovereign_imagination", description="Create an image through the smaller compatibility interface.",
        ),
    }
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: engine if name == "capability_engine" else default)
    monkeypatch.setattr(her, "what_of_herself_bears", lambda *_: set())
    monkeypatch.setattr("core.conversation.chat_preflight._reference_corpus_summary", lambda _: [])

    assert "skill:sovereign_imagination" not in what_she_can_do()
    assert "sovereign_imagination" not in invoking_herself.discoverable_skills()
    named = her._named_registered_skills("How does sovereign_imagination work?")
    assert named == ("sovereign_imagination",)
    assert {"skill:image_gen", "skill:sovereign_imagination"} <= what_she_can_do(named_skills=named).keys()
    rendered = asyncio.run(her.inject_operational_self_context("How does sovereign_imagination work?"))
    assert "sovereign_imagination (skill)" in rendered
    assert "smaller compatibility interface" in rendered
