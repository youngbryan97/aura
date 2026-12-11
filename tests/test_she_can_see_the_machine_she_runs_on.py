"""Load is a fact about her condition, and it was measured where she could not read it.

LIVE 2026-08-29, asked whether slow turns were the machine or the code: "tell
me if there's a system-stats command or monitoring tool available in this
environment and I'll run it — otherwise those numbers are genuinely invisible
to me." Her own feed was printing "processor 5%, memory 62%" every few seconds
at the time.

There is a reader for it and a matcher that decides when to staple its answer
on, and the matcher recognises "how hard is the machine working" and not "why
are you slow". Adding a phrase fixes that question and not the next one, so the
reading goes where she reasons from instead.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_the_reading_is_in_her_state_snapshot() -> None:
    from interface.routes.chat import _host_condition

    condition = _host_condition()
    assert isinstance(condition, dict)
    for name, value in condition.items():
        assert isinstance(value, float), name


def test_a_reading_that_did_not_answer_is_absent_not_zero() -> None:
    """A load reported as 0% because nothing answered is worse than a gap."""

    from chat_lane_support import chat_lane_source

    source = chat_lane_source()
    assert "Absent rather than zero" in source
    assert "if load is not None and load.present:" in source


def test_both_compactions_carry_it() -> None:
    """Which branch a turn takes must not decide whether she sees her body."""

    source = Path("core/brain/cognitive_engine.py").read_text(encoding="utf-8")
    assert source.count('"host": live_mind_context.get("host"),') == 2


def test_the_payload_offers_it() -> None:
    from chat_lane_support import chat_lane_source

    source = chat_lane_source()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name != "_build_live_mind_context_payload":
            continue
        assert '"host": _host_condition()' in ast.unparse(node).replace("'", '"')
        return
    raise AssertionError("the live mind payload is gone")


class TestWhereATurnsTimeGoes:
    """She named the gap herself and the runtime was measuring it.

    LIVE 2026-08-29, after the host reading reached her: "The honest limit: I
    don't have per-turn timing in what you're seeing, so I can say 'not a
    machine overload right now,' but not yet prove exactly where the delay is
    coming from. To isolate it cleanly, we'd want to compare one slow turn
    against a fast one and break the time into: send → model start → first
    token/tool call → final response."

    The runtime measures the first part of that on every turn and logged it
    away. It measures the rates the rest follows from.
    """

    def test_worker_rates_reach_the_next_turn_only_with_matching_foreground_evidence(self, monkeypatch) -> None:
        import time

        from core.brain.llm import mlx_client
        from core.runtime import generation_timing
        from interface.routes.chat import _turn_timing

        monkeypatch.setattr(generation_timing, "_latest", None)
        monkeypatch.setattr(mlx_client, "record_generation", lambda **kwargs: None)
        monkeypatch.setattr(mlx_client, "_HOST_RATES", {"prefill": 0.0, "decode": 0.0})
        monkeypatch.setattr(mlx_client, "_HOST_PREFILL_TPS", {})
        client = object.__new__(mlx_client.MLXLocalClient)
        client.model_path = "/checkpoints/test-model"
        client._current_request_id = "active-generation"
        client._current_request_started_at = time.time() - 10.0
        data = {
            "id": "wrong-generation",
            "action": "generate",
            "status": "ok",
            "tokens_used": 50,
            "generation_performance": {
                "prompt_tokens": 120, "prompt_tps": 47.25, "prefill_seconds": 120 / 47.25,
                "generation_tokens": 50, "generation_tps": 16.5, "decode_seconds": 50 / 16.5,
            },
        }
        assert "decode_tokens_per_second" not in _turn_timing()
        client._record_throughput_sample(data)
        assert "decode_tokens_per_second" not in _turn_timing()
        data["id"] = "active-generation"
        client._record_throughput_sample(data, foreground_request=False)
        assert "decode_tokens_per_second" not in _turn_timing()
        client._record_throughput_sample(data)

        timing = _turn_timing()
        assert timing["generation_model"] == "test-model"
        assert timing["generation_observed_at_unix"] >= client._current_request_started_at
        assert timing["decode_tokens_per_second"] == 16.5
        assert timing["prefill_tokens_per_second"] == round(47.25, 1)

    def test_the_last_turn_preparation_is_kept_for_the_next_one(self) -> None:
        from interface.routes.chat import _LAST_TURN_PREPARATION, _turn_timing

        _LAST_TURN_PREPARATION.clear()
        assert "last_turn_preparation_ms" not in _turn_timing()
        _LAST_TURN_PREPARATION.update({"total_ms": 361.44})
        assert _turn_timing()["last_turn_preparation_ms"] == 361.4
        _LAST_TURN_PREPARATION.clear()

    def test_it_reaches_both_compactions(self) -> None:
        source = Path("core/brain/cognitive_engine.py").read_text(encoding="utf-8")
        assert source.count('"turn_timing": live_mind_context.get("turn_timing"),') == 2

    def test_it_carries_measurements_and_no_arithmetic_on_top(self) -> None:
        """Two measured things. What they imply is hers to work out."""

        from interface.routes.chat import _turn_timing

        for field, value in _turn_timing().items():
            assert isinstance(value, str if field == "generation_model" else float)
