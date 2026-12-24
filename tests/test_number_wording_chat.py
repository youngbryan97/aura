"""The owner's new wording can reopen a checked rule in another conversation."""

import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from tests.test_number_wording import APPLY, LEDGER
from tests.test_parallel_wording import MEASUREMENTS, SHORT_MEASUREMENTS


@pytest.mark.asyncio
@pytest.mark.parametrize("ledger", [LEDGER, MEASUREMENTS + SHORT_MEASUREMENTS])
async def test_a_kept_phrase_is_available_to_the_same_owner_only(tmp_path, monkeypatch, ledger):
    from interface.routes import chat_observed_procedure, chat_preflight
    from tests.test_chat_observed_procedure import scoped_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())

    async def ask(words, owner="operator"):
        with scoped_turn(owner, uuid4().hex):
            response = await chat_observed_procedure.run_chat_procedure(words)
        assert response is not None
        result = json.loads(response.body)
        assert result["live_turn_contract"]["model_generation_used"] is False
        return result

    learned = await ask("Learn and keep a procedure from these observations:\n" + ledger)
    assert learned["status"] == "native_problem_checked", learned
    assert "(_ in the tin off 7 with 3 skimmed)" in learned["response"]
    request = f'Apply procedure for "surplus" to {APPLY}'
    answer = await ask(request)
    assert answer["status"] == "native_problem_checked" and "computes -10" in answer["response"]
    assert (await ask(request, "unrelated"))["status"] == "native_problem_unresolved"
    assert (await ask(request.replace("skimmed", "added")))["status"] == "native_problem_unresolved"
