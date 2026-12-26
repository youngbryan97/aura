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


@pytest.mark.asyncio
async def test_reopen_a_learned_field_order_in_another_session(tmp_path, monkeypatch):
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
async def test_storage_cannot_substitute_another_admissible_field_order():
    from interface.routes.chat_trial_transfer import _report_id, apply_trial_report

    owner, origin = uuid4().hex, "3" * 64
    ref = _report_id(owner, report(), origin)
    record = {"receipt_sha256": ref, "text": report((0, 1, 2)), "origin": origin}
    result = await apply_trial_report(record, owner, ref, new_account((0, 1, 2)), "a" * 64)
    assert not result.complete and not result.computation_evidence
