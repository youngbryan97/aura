"""An owner can select a trial account, then check its reading in a different conversation."""
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from interface.routes import chat_observed_procedure as procedures
from tests.test_chat_observed_procedure import scoped_turn
from tests.test_constrained_wording import report
from tests.test_transfer_trial_syntax import new_account


@pytest.fixture
def ask_trial(tmp_path, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *a, **kw: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **kw: SimpleNamespace(verdict=Verdict.APPROVE)))

    async def ask(words, session):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        response = await chat.api_chat(chat.ChatRequest(message=words, session_id=session), request, None, None)
        answer = json.loads(response.body)
        assert answer["live_turn_contract"]["model_generation_used"] is False, answer
        return answer

    return ask


@pytest.mark.asyncio
async def test_reopen_a_learned_field_order_in_another_session(tmp_path, ask_trial):
    ask = ask_trial
    here = uuid4().hex
    assert (await ask(report(), here))["status"] == "native_problem_checked"
    assert (await ask("Keep that trial account.", uuid4().hex))["status"] == "native_problem_unresolved"
    assert not (tmp_path / "data" / "owner_observed_procedures.sqlite3").exists()
    kept = await ask("Keep that trial account.", here)
    assert kept["status"] == "native_problem_checked", kept
    ref = re.search(r"\b[0-9a-f]{64}\b", kept["response"])[0]
    use = f"Apply procedure {ref} to "
    target = new_account()
    result = await ask(use + target, uuid4().hex)
    assert result["status"] == "native_problem_checked", result
    assert 'An optimal first action is "ask".' in result["response"]
    assert '"stored"' not in result["response"] and '"arm"' not in result["response"]
    failure = await ask(use + target.replace("welp, inside", "welp, outside"), uuid4().hex)
    assert failure["status"] == "native_problem_unresolved"
    contrary = 'At “outside” the trial ended. ' + target.replace("welp, inside", "welp, outside")
    assert "No policy guarantees" in (await ask(use + contrary, uuid4().hex))["response"]
    assert (await ask("Keep that trial account.", here))["status"] == "native_problem_unresolved"
    with scoped_turn("outsider", uuid4().hex):
        other = await procedures.run_chat_procedure(use + target)
        assert json.loads(other.body)["status"] == "native_problem_unresolved"
    with scoped_turn("owner", uuid4().hex, "guest"):
        assert await procedures.run_chat_procedure(use + target) is None


@pytest.mark.asyncio
async def test_reply_to_a_kept_account_rechecks_the_application_and_each_new_question(ask_trial, monkeypatch):
    from interface.routes import chat_floor_analysis as route
    from tests.test_mixed_trial_transfer import accounts

    source, target = accounts()
    first, second = uuid4().hex, uuid4().hex
    assert (await ask_trial(source, first))["status"] == "native_problem_checked"
    kept = await ask_trial("Keep that trial account.", first)
    ref = re.search(r"\b[0-9a-f]{64}\b", kept["response"])[0]
    target = target.replace(
        'At “boxed” the trial ended.',
        'At “boxed” I could only “dispatch”. At “dock” I could only “weigh”. '
        'At “cleared” the trial ended. At “held” the trial ended.',
    ).replace('reaching “boxed”', 'reaching “cleared”')
    command = f"Apply the kept procedure `{ref}` to\n{target}"
    pending = await ask_trial(command, second)
    assert pending["status"] == "native_problem_unresolved" and "'dispatch' at 'boxed'" in pending["response"]
    read = route._continued_trials
    lengths = []

    def check(history, words, session):
        result = read(history, words, session)
        assert result is not None
        inputs = json.loads(result[0])["inputs"]
        assert inputs["wording_source"] == source and inputs["text"].startswith(target)
        assert read(history, words, first) is None
        assert read(history, "idk weigh / boxed / dock.", session) is None
        assert read(history, "idk dispatch / boxed / pinned.", session) is None
        if len(history) > 1:
            assert read(history[1:], words, session) is None
            assert read(history[::-1], words, session) is None
        for index in range(len(history)):
            for field, value in (("answer_provenance", {}), ("measurement_problem_sha256", "a" * 64),
                                 ("principal_id", "other"), ("work_notices", ["other"]), ("aura", "Which state?")):
                edited = history.copy()
                edited[index] = {**edited[index], field: value}
                assert read(edited, words, session) is None, (index, field)
        with monkeypatch.context() as patch:
            patch.setattr(procedures, "_memory", lambda: SimpleNamespace(get=lambda key: None))
            assert read(history, words, session) is None
        lengths.append(len(history))
        return result

    monkeypatch.setattr(route, "_continued_trials", check)
    following = await ask_trial("idk dispatch / boxed / dock.", second)
    assert following["status"] == "native_problem_unresolved" and "'weigh' at 'dock'" in following["response"]
    final = await ask_trial("I reached “held”.", second)
    assert final["status"] == "native_problem_checked" and "No policy guarantees" in final["response"]
    assert lengths == [1, 2]


@pytest.mark.asyncio
async def test_kept_wording_can_follow_an_unseen_destination_in_the_new_session(ask_trial):
    first, second = uuid4().hex, uuid4().hex
    await ask_trial(report(), first)
    kept = await ask_trial("Keep that trial account.", first)
    reference = re.search(r"\b[0-9a-f]{64}\b", kept["response"])[0]
    target = new_account().replace(
        'At “inside” the trial ended.',
        'At “inside” I could only “submit”. At “issued” the trial ended.',
    ).replace('reaching “inside”', 'reaching “issued”')
    prompt = await ask_trial(f"Apply procedure {reference} to {target}", second)
    assert "'submit' at 'inside'" in prompt["response"]
    follow_up = await ask_trial("I reached “review”.", second)
    assert "Which controls were available at 'review'" in follow_up["response"]
    missing = await ask_trial("Only “approve”.", second)
    assert "'approve' at 'review'" in missing["response"]
    final = await ask_trial("welp, issued offa review w/ approve.", second)
    assert final["status"] == "native_problem_checked", final
    assert "in 4 actions" in final["response"]


@pytest.mark.asyncio
async def test_reopen_a_continuous_run_without_reusing_its_states_or_answer(ask_trial):
    from tests.test_anchored_trial_wording import SHORT_RUN, TEXT

    first = uuid4().hex
    assert (await ask_trial(TEXT, first))["status"] == "native_problem_checked"
    kept = await ask_trial("Keep that trial account.", first)
    assert "Entry 2 means" in kept["response"]
    ref = re.search(r"\b[0-9a-f]{64}\b", kept["response"])[0]
    request = f"Apply procedure {ref} to {SHORT_RUN}"
    result = await ask_trial(request, uuid4().hex)
    assert result["status"] == "native_problem_checked", result
    assert "in 3 actions" in result["response"] and "earlier field order" in result["response"]
    changed = await ask_trial(request.replace("pack via loaded", "pack via dock"), uuid4().hex)
    assert "No policy guarantees" in changed["response"]
    missing = request.replace('Entry 2 means At “queue” I tried “weigh” and reached “bin”. ', '')
    assert (await ask_trial(missing, uuid4().hex))["status"] == "native_problem_unresolved"


@pytest.mark.asyncio
async def test_adjacent_run_rechecks_its_translation_in_chat(ask_trial):
    from tests.test_anchored_trial_wording import SHORT_RUN, TEXT

    session = uuid4().hex
    assert (await ask_trial(TEXT, session))["status"] == "native_problem_checked"
    result = await ask_trial(SHORT_RUN, session)
    assert result["status"] == "native_problem_checked", result
    assert "earlier field order" in result["response"] and "in 3 actions" in result["response"]


@pytest.mark.asyncio
async def test_storage_cannot_substitute_another_admissible_field_order():
    from interface.routes.chat_trial_transfer import _report_id, apply_trial_report

    owner, origin = uuid4().hex, "3" * 64
    ref = _report_id(owner, report(), origin)
    record = {"schema": "aura.trial_report.v1", "receipt_sha256": ref, "text": report((0, 1, 2)), "origin": origin}
    result = await apply_trial_report(record, owner, ref, new_account((0, 1, 2)), "a" * 64)
    assert not result.complete and not result.computation_evidence
