"""Measure how new observations narrow competing predictions over multiple fields."""
from __future__ import annotations

import pytest

from core.cognition.observation_prediction import measurement_reply, predict_from_observations
from core.cognition.worked_apart import passes_required_replay
from core.learning.active_procedure import compile_observation_pool
from core.learning.procedure_induction import TaskInstance
from core.learning.separating_measurement import _MAX_TRIALS, _neighborhood, separating_measurement

SHEET = (
    "When the size is 4 and trim is 0, the echo is 4. "
    "When trim is 0 and size is 3, echo is 3. "
    "size=2, trim=0 -> echo=2. size=5, trim=0 -> echo=5. "
    "When trim is 2 and size is 10, what is the echo?"
)
TRIALS = ((4, 0), (3, 0), (2, 0), (5, 0))
TARGET = (10, 2)


def test_selection_limits_the_number_of_possible_answers_among_all_fitting_rules():
    # Reconstruct every observation partition without using the planner's selection.
    from itertools import islice

    claim = predict_from_observations({"text": SHEET})
    proposal = claim[3]["proposed_observation"]
    assert proposal["fields"] == ["size", "trim"] and claim[3]["status"] == "unresolved"
    selected = tuple(proposal["inputs"])
    assert selected not in (*TRIALS, TARGET)
    assert all(f"{k} = {v}" in claim[2] for k, v in zip(proposal["fields"], selected, strict=True))
    scores = {}
    for case in islice(_neighborhood(TARGET, TRIALS), _MAX_TRIALS):
        pool = compile_observation_pool((*TRIALS, TARGET, case))
        branches = {}
        for predictions, _ in pool.hypotheses:
            if predictions[:-2] == (4, 3, 2, 5):
                branches.setdefault(predictions[-1], set()).add(predictions[-2])
        if pool.complete and len(set().union(*branches.values())) == claim[3]["prediction_count"]:
            scores[case] = max(map(len, branches.values()))
    assert scores[selected] == min(scores.values()) == proposal["worst_remaining_predictions"]
    assert scores[selected] < claim[3]["prediction_count"]
    assert passes_required_replay("prediction from observations", {"text": SHEET}, claim)
    assert measurement_reply(SHEET, claim[2].replace("trim =", "paint ="), sum(selected)) is None
    proposal["inputs"].reverse()
    assert not passes_required_replay("prediction from observations", {"text": SHEET}, claim)


@pytest.mark.parametrize("inputs", [(1,), (1, (2,)), (False, 0), (4, 0)])
def test_types_arity_and_newness_are_required(inputs):
    observations = tuple(TaskInstance(row, row[0]) for row in TRIALS)
    assert separating_measurement(observations, inputs, predictions=frozenset({1, 2}), depth=2) is None


@pytest.mark.parametrize("measured, expected", [(1, 9), (5, 6)])
def test_a_list_and_a_number_are_rebound_together(measured, expected):
    source = (
        "size=[4,1,8], trim=0 -> echo=4. size=[7,2,5], trim=0 -> echo=7. "
        "size=[9,-6,1], trim=0 -> echo=9. size=[3,0,2,1], trim=0 -> echo=3. "
        "What is the echo when trim=1 and size=[5,9,6]?"
    )
    _, _, query, evidence = predict_from_observations({"text": source})
    assert evidence["proposed_observation"]["inputs"] == [[4, 1, 8], 1]
    assert not measurement_reply(source, query, (measured,))
    combined = measurement_reply(source, query, measured)
    answer = predict_from_observations({"text": combined})[3]
    assert answer["result"] == expected and answer["observations"] == 5


@pytest.mark.asyncio
async def test_a_short_measurement_can_complete_a_question_from_separate_notes(monkeypatch):
    import json
    import time
    from copy import deepcopy
    from hashlib import sha256
    from unittest.mock import AsyncMock

    from core.conversation.delivered_history import delivered_history_metadata
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from core.utils.injected_blocks import stamp_runtime_payload
    from interface.routes import chat_floor_analysis as route, chat_memory_state, chat_preflight
    from tests.test_observation_prediction import _split_observation_history
    from tests.test_separating_measurement import MAGNITUDE

    session, owner = "a-series", "operator"
    history, question = _split_observation_history(MAGNITUDE, session)
    logged = AsyncMock()
    monkeypatch.setattr(chat_preflight, "_log_exchange", logged)
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", AsyncMock(return_value=history))
    at = time.time() - 1
    turn = TurnOutcome(origin="user_chat")
    with (bind_turn(turn), bind_turn_evidence_custody(session_id=session, turn_id=turn.turn_id),
          bind_shared_past_scope(SharedPastScope(session, owner, "owner"))):
        response = await route.run_explicit_native_problem(question)
    payload = json.loads(response.body)
    assert payload["status"] == "native_problem_unresolved" and "load = -10" in payload["response"]
    metadata = dict(logged.await_args.kwargs["exchange_metadata"], delivery_turn_id=turn.turn_id,
                    delivered_response_sha256=sha256(payload["response"].encode()).hexdigest())
    visible = delivered_history_metadata(metadata, original_answer=True, reader=(session, owner, "owner", question))
    assert "measurement_problem_sha256" not in delivered_history_metadata(
        metadata, original_answer=False, reader=(session, owner, "owner", question),
    )
    history.append(stamp_runtime_payload(dict(visible, session_id=session, exchange_id="asked",
                                            user=question, aura=payload["response"], opened_at=at, timestamp=at)))
    with bind_shared_past_scope(SharedPastScope(session, owner, "owner")):
        notation, _ = route._answered_measurement(history, 10, session, "another")
        assert predict_from_observations(json.loads(notation)["inputs"])[3]["result"] == 9
        other = deepcopy(history)
        other[0]["user"] = other[0]["user"].replace("5", "7")
        assert route._answered_measurement(other, 10, session, "another") is None
        assert route._answered_measurement(history[1:], 10, session, "another") is None
