"""Owner chat can learn, retain and replay a typed procedure without a file."""

import json
import re
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
from interface.routes import chat, chat_floor_analysis, chat_observed_procedure, chat_preflight

OBSERVATIONS = (
    "When the hinge load is 9 and the shore offset is 3, the marker shift is 6.\n"
    "The marker shift was -3 when the shore offset was 5 and the hinge load was 2.\n"
    "When the hinge load is 11 and the shore offset is -2, the marker shift is 13.\n"
    "The marker shift was 1 when the hinge load was -3 and the shore offset was -4."
)
LEARN = "Learn and keep a procedure from these observations:\n" + OBSERVATIONS
INPUTS = "The shore offset is 4 and the hinge load is 17."


@contextmanager
def scoped_turn(principal, session, surface="owner"):
    with (
        bind_shared_past_scope(SharedPastScope(session, principal, surface)),
        bind_turn_evidence_custody(session_id=session, turn_id=uuid4().hex),
    ):
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize("from_previous", [False, True])
async def test_chat_learns_and_applies_a_procedure_without_repeating_the_source(
    tmp_path, monkeypatch, from_previous,
):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("reached generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *args, **kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))

    session = "keep-rule-" + uuid4().hex

    async def ask(words, session_id=session):
        request = SimpleNamespace(headers={"X-Idempotency-Key": f"kept-{uuid4().hex}"},
                                  client=SimpleNamespace(host="test"))
        res = await chat.api_chat(chat.ChatRequest(message=words, session_id=session_id), request, None, None)
        reply = json.loads(res.body)
        assert reply["live_turn_contract"]["model_generation_used"] is False, reply
        return reply

    if from_previous:
        question = OBSERVATIONS + "\nWhen the hinge load is 17 and the shore offset is 4, what is the marker shift?"
        solved = await ask(question)
        assert solved["status"] == "native_problem_checked" and "yielded 13." in solved["response"]
        foreign = await ask("Keep that rule.", session + "-other")
        assert foreign["status"] == "native_problem_unresolved"
        assert not (tmp_path / "data" / "owner_observed_procedures.sqlite3").exists()
        learned = await ask("Could you keep that rule?")
    else:
        learned = await ask(LEARN)
    assert learned["status"] == "native_problem_checked", learned
    ref = re.search(r"\b[0-9a-f]{64}\b", learned["response"]).group()
    assert "all 2 distinct check cases" in learned["response"]

    # Another specialist invocation and a fresh store handle. No program,
    # observations, or conversation reference are supplied by the caller.
    applied = await ask(f"Apply procedure {ref} to {INPUTS}")
    assert applied["status"] == "native_problem_checked", applied
    assert "computes 13" in applied["response"] and "outcome hasn't been observed" in applied["response"]
    omitted = await ask(f"Apply procedure {ref} to The shore offset is 4.")
    assert omitted["status"] == "native_problem_unresolved"
    assert "account for each retained input name" in omitted["response"]
    assert "“hinge load” (whole number)" in omitted["response"]


@pytest.mark.asyncio
async def test_kept_procedures_are_scoped_and_admission_is_required(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    with scoped_turn("owner-one", "first"):
        assert await chat_floor_analysis.run_explicit_native_problem(LEARN, allow_named=False) is None
        result = await chat_observed_procedure.run_chat_procedure(LEARN)
    learned = json.loads(result.body)
    assert learned["status"] == "native_problem_checked", learned
    ref = re.search(r"\b[0-9a-f]{64}\b", learned["response"]).group()
    command = f"Apply procedure {ref} to {INPUTS}"
    with scoped_turn("owner-two", "second"):
        denied = await chat_observed_procedure.run_chat_procedure(command)
        assert json.loads(denied.body)["status"] == "native_problem_unresolved"
        assert "couldn't find" in json.loads(denied.body)["response"]
    with scoped_turn("owner-one", "guest", "guest"):
        assert await chat_observed_procedure.run_chat_procedure(command) is None
    with scoped_turn("owner-one", "new session"):
        replay = await chat_observed_procedure.run_chat_procedure(command)
    assert "computes 13" in json.loads(replay.body)["response"]


@pytest.mark.asyncio
async def test_an_observed_counterexample_leaves_no_kept_procedure(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    with scoped_turn("owner-one", "first"):
        reply = await chat_observed_procedure.run_chat_procedure(
            LEARN.replace("the marker shift is 13", "the marker shift is 14"),
        )
    content = json.loads(reply.body)
    assert content["status"] == "native_problem_unresolved"
    assert "refutes the frozen procedure" in content["response"]
    assert not (tmp_path / "data" / "owner_observed_procedures.sqlite3").exists()


def test_procedure_request_does_not_read_a_mention_or_an_unbalanced_reference():
    read = chat_observed_procedure.read_procedure_request
    ref = "a" * 64
    assert read(f'I saw "Apply procedure {ref} to {INPUTS}"') is None
    assert read(f"Apply procedure `{ref} to {INPUTS}") is None
    assert read(f"Apply procedure `{ref}` to {INPUTS}").source == INPUTS


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["checked", "contradictory", "preview"])
async def test_governed_file_learning_keeps_only_a_complete_checked_observation(tmp_path, monkeypatch, scenario):
    from core.container import ServiceContainer
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from core.skills.file_operation import FileOperationSkill
    from tests.test_chat_binding_clarification import _registration, _registry

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path / "state"))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("reached generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *args, **kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    skill = FileOperationSkill()
    skill.root_dir = str(tmp_path)
    _registry(monkeypatch, _registration(FileOperationSkill, "state_mutation"))
    path = tmp_path / "hinge measurements.txt"
    text = OBSERVATIONS
    if scenario == "contradictory":
        text = text.replace("the marker shift is 13", "the marker shift is 14")
    if scenario == "preview":
        text += " " * 61_000
    path.write_text(text)
    reads = []

    async def execute(name, arguments, *, context):
        assert (name, arguments["action"], arguments["path"]) == (FileOperationSkill.name, "read", str(path))
        assert context["authorised_effect_scope"] == "read_only"
        reads.append(arguments["path"])
        return await skill.execute(arguments, context)

    async def run(proposal, *, perceive, simulate, execute, assess):
        result = await execute(proposal, {}, None)
        return SimpleNamespace(outcome_assessment=await assess(proposal, {}, result))

    services = {"capability_engine": SimpleNamespace(execute=execute), "agency_orchestrator": SimpleNamespace(run=run)}
    get_service = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", lambda name, *args, **kwargs:
                        services[name] if name in services else get_service(name, *args, **kwargs))

    async def ask(words):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        message = chat.ChatRequest(message=words, session_id=uuid4().hex)
        reply = json.loads((await chat.api_chat(message, request, None, None)).body)
        assert reply["live_turn_contract"]["model_generation_used"] is False, reply
        return reply

    request = f"Learn and keep a procedure from the measurements in `{path}`."
    outcome = await ask(request)
    assert reads == [str(path)], outcome
    if scenario != "checked":
        assert outcome["status"] == "native_problem_unresolved", outcome
        assert not (tmp_path / "state" / "data" / "owner_observed_procedures.sqlite3").exists()
        return
    assert outcome["status"] == "native_problem_checked", outcome
    ref = re.search(r"\b[0-9a-f]{64}\b", outcome["response"]).group()
    path.write_text("These are different contents.")
    replay = await ask(f"Apply procedure {ref} to {INPUTS}")
    assert "computes 13" in replay["response"] and reads == [str(path)]


@pytest.mark.asyncio
async def test_an_outcome_name_can_reopen_only_a_unique_procedure_for_the_same_owner(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    with scoped_turn("first-owner", "learning"):
        learned = await chat_observed_procedure.run_chat_procedure(LEARN)
    learned_body = json.loads(learned.body)
    ref = re.search(r"\b[0-9a-f]{64}\b", learned_body["response"]).group()
    from core.runtime.chat_delivery_journal import canonical_request_hash

    owner = canonical_request_hash({"principal": "first-owner", "surface": "owner"})
    storage_key = chat_observed_procedure._key(owner, ref)
    store = chat_observed_procedure._memory()
    earlier_recipe = store.get(storage_key)
    assert earlier_recipe and store.keep(storage_key, earlier_recipe)  # A record from before result indexing.
    command = f"Apply the kept procedure for “marker shift” to {INPUTS}"
    with scoped_turn("first-owner", "later"):
        applied = await chat_observed_procedure.run_chat_procedure(command)
    assert "computes 13" in json.loads(applied.body)["response"]
    with scoped_turn("another-owner", "later"):
        hidden = await chat_observed_procedure.run_chat_procedure(command)
    assert "couldn't find" in json.loads(hidden.body)["response"]

    rival = (
        LEARN.replace("the marker shift is 6.", "the marker shift is 12.")
        .replace("The marker shift was -3", "The marker shift was 7")
        .replace("the marker shift is 13.", "the marker shift is 9.")
        .replace("The marker shift was 1 ", "The marker shift was -7 ")
    )
    with scoped_turn("first-owner", "rival"):
        another = await chat_observed_procedure.run_chat_procedure(rival)
        assert json.loads(another.body)["status"] == "native_problem_checked"
        ambiguous = await chat_observed_procedure.run_chat_procedure(command)
        explicit = await chat_observed_procedure.run_chat_procedure(f"Apply procedure {ref} to {INPUTS}")
    assert json.loads(ambiguous.body)["status"] == "native_problem_unresolved"
    assert "More than one kept procedure" in json.loads(ambiguous.body)["response"]
    assert "computes 13" in json.loads(explicit.body)["response"]


@pytest.mark.asyncio
async def test_result_name_uses_the_supplied_type_when_the_field_name_is_shared(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    prefix = "Learn and keep a procedure from these observations:\n"
    first = "load=2 -> reading=4. load=3 -> reading=6. load=5 -> reading=10. load=-7 -> reading=-14."
    second = (
        "load=[2,5,11] -> reading=18. load=[-7,2,4,9] -> reading=8. "
        "load=[4,1,4] -> reading=9. load=[-8,8] -> reading=0."
    )

    async def ask(words):
        with scoped_turn("shared-label-owner", uuid4().hex):
            response = await chat_floor_analysis.run_explicit_native_problem(words)
        payload = json.loads(response.body)
        assert not payload["live_turn_contract"]["model_generation_used"]
        return payload

    for observed in (first, second):
        learned = await ask(prefix + observed)
        assert learned["status"] == "native_problem_checked", learned["response"]
    for values, computed in (("load=-9", -18), ("load=[-9,4,4]", -1)):
        answer = await ask(f'Apply the kept procedure for “reading” to {values}.')
        assert answer["status"] == "native_problem_checked"
        assert f"computes {computed} " in answer["response"]
    unresolved = await ask('Apply the kept procedure for “reading” to load=true.')
    assert unresolved["status"] == "native_problem_unresolved"
    assert "More than one kept procedure" in unresolved["response"]
    # Total is partial on the empty list in the native and Floor vocabularies.
    empty = await ask('Apply the kept procedure for “reading” to load=[].')
    assert empty["status"] == "native_problem_unresolved"
    assert "total(in0) cannot produce a checked value" in empty["response"]
