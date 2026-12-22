"""The whole-of-her arm of G12: which requests it asks, and what counts as a reply that broke."""
from __future__ import annotations

import json
from argparse import Namespace

import pytest

from tools import run_g12_whole as arm

pytestmark = pytest.mark.unit


def _cases(n: int) -> list[dict[str, object]]:
    return [{"benchmark": benchmark, "id": f"{benchmark}-{at}", "group": f"task {at % 5}", "truth": "4", "request": f"{at}?"}
            for benchmark in ("math500", "ifbench", "bbeh") for at in range(n)]


def test_a_shorter_run_is_the_start_of_a_longer_one() -> None:
    cases = _cases(60)
    longer = arm.chosen(cases, math=20, ifbench=20, bbeh_per_task=3)
    shorter = arm.chosen(list(reversed(cases)), math=10, ifbench=10, bbeh_per_task=1)
    assert [case for case in longer if case in shorter] == shorter
    assert len(longer) == 20 + 20 + 3 * 5 and len({case["group"] for case in shorter if case["benchmark"] == "bbeh"}) == 5


ANSWERED = {"http_status": 200, "status": "cognitive_engine", "response": "The answer is 4.", "response_confidence": "high",
            "live_turn_contract": {"generation_stop_reason": "eos"}}


@pytest.mark.parametrize("payload", [
    ANSWERED, {**ANSWERED, "response_confidence": "degraded"}, {**ANSWERED, "live_turn_contract": None},
    # Settled by a solver: no generation, so there is no way for one to have stopped.
    {**ANSWERED, "live_turn_contract": {"foreground_model_generation_consumed": False}},
])
def test_an_answer_stands_whatever_it_says(payload: dict[str, object]) -> None:
    assert arm.what_broke(payload) == ""


@pytest.mark.parametrize("change", [
    {"error": "TimeoutError: no reply in the time she was given"}, {"http_status": 503}, {"response": "  "},
    {"response_confidence": "fallback", "status": "cognitive_engine_fallback_ladder"},
    {"live_turn_contract": {"surface": [{"generation_stop_reason": "deadline_exceeded"}]}},
    {"live_turn_contract": {"foreground_model_generation_consumed": True}},
])
def test_a_reply_that_is_no_answer_of_hers_broke(change: dict[str, object]) -> None:
    assert arm.what_broke({**ANSWERED, **change})


@pytest.mark.parametrize("sent", [{}, {"response": ""}, {"response_confidence": "fallback"}])
def test_a_request_that_spent_every_token_is_wrong_and_did_not_break(sent: dict[str, object]) -> None:
    spent = {"receipt": {"generation_stop_reason": "max_tokens", "generated_tokens": 31163, "generation_max_tokens": 31163}}
    assert arm.what_broke({**ANSWERED, "live_turn_contract": spent, **sent}) == ""
    early = {"receipt": {"generation_stop_reason": "max_tokens", "generated_tokens": 900, "generation_max_tokens": 31163}}
    assert arm.what_broke({**ANSWERED, "live_turn_contract": early, **sent}), "stopped with most of her allowance left"


def test_the_record_a_reply_carries_says_how_it_ended() -> None:
    from interface.routes.chat_turn_contract import (
        _build_live_turn_contract_payload_raw_surface_control_receipt as built,
    )

    receipt, _ = built({"live_mind_surface_control_receipt": {"generation_stop_reason": "eos", "ended_by_the_model": True}})
    assert receipt["generation_stop_reason"] == "eos" and receipt["ended_by_the_model"] is True


def test_only_what_broke_is_asked_again_and_it_is_kept(tmp_path, monkeypatch) -> None:
    replies = {"1?": [{"error": "OSError: refused"}, ANSWERED], "2?": [ANSWERED]}
    cases = [{"benchmark": "math500", "id": at, "group": "", "truth": "4", "request": f"{at}?"} for at in ("1", "2")]
    monkeypatch.setattr(arm, "every_request", lambda: cases)
    monkeypatch.setattr(arm, "her_reply", lambda _base, request, _session: replies[request].pop(0))
    args = Namespace(output=tmp_path, math=2, ifbench=0, bbeh_per_task=0, base="", commit="abc", again=[], because="",
                     stop_after=3)
    assert arm.ask(args) == 0
    with pytest.raises(SystemExit):
        arm.ask(Namespace(**{**vars(args), "again": ["2"], "because": "def"}))
    assert arm.ask(Namespace(**{**vars(args), "again": ["1"], "because": "def"})) == 0
    kept = [json.loads(path.read_text()) for path in (tmp_path / "broken").glob("*.json")]
    assert [(row["id"], row["repaired_by"], bool(row["broke"])) for row in kept] == [("1", "def", True)]
    assert {json.loads(path.read_text())["broke"] for path in (tmp_path / "rows").glob("*.json")} == {""}
