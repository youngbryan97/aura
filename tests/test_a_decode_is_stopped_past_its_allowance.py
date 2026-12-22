"""The stop behind a decode's allowance sits past it, so a turn given the measured window can use it.

LIVE 21 December 2026: 29,554 tokens were given and a fixed stop ended the decode at 8,192, mid-thought, with nothing said.
"""

from __future__ import annotations

import ast
import inspect
import types

import pytest

from core.brain.llm import mlx_worker
from core.brain.llm.how_much_one_decode_may_write import (
    MOST_WITH_NO_WINDOW_MEASURED,
    most_one_decode_may_write,
)


def test_an_allowance_inside_the_measured_window_is_never_cut_short() -> None:
    assert most_one_decode_may_write(29_554, 29_554) == 29_555
    assert most_one_decode_may_write(9_000, 29_554) == 9_001


@pytest.mark.parametrize("allowance", [1, 512, 8_192, 16_384, 1_000_000])
def test_with_no_window_measured_the_stop_is_where_it_was(allowance: int) -> None:
    assert most_one_decode_may_write(allowance, 0) == MOST_WITH_NO_WINDOW_MEASURED == 8_192


def test_an_allowance_the_window_does_not_hold_is_still_stopped() -> None:
    assert most_one_decode_may_write(40_000, 29_554) == 8_192
    assert most_one_decode_may_write(0, 29_554) == 8_192


def test_the_settled_allowance_of_a_waiting_asker_is_inside_the_stop(monkeypatch) -> None:
    """The three owners of the number, in the order the worker asks them."""
    name = "Some-Model-9B"
    lane = types.SimpleNamespace(name="foreground_standard", max_output_tokens=8_192)
    limits = types.SimpleNamespace(served_context_tokens=32_768, profile_sha256="0" * 64, lane=lambda _name: lane)
    monkeypatch.setattr(mlx_worker, "_qualified_serving_limits_for_model", lambda path: limits)
    monkeypatch.setattr(mlx_worker, "_seconds_left_on", lambda job: 100_000.0)
    tokenizer = types.SimpleNamespace(encode=lambda text: [0] * 3_150)
    for job, reaches_the_window in (({"the_asker_waits": True}, True), ({}, False)):
        left = mlx_worker._window_left_for(job, name, "a puzzle", tokenizer)
        _channel, room = mlx_worker._channel_and_room(job, 1_536, name, left)
        allowance = mlx_worker._serving_lane_output_cap(name, "foreground_standard", room, left)
        stop = most_one_decode_may_write(allowance, left)
        assert (allowance > 8_192) is reaches_the_window
        assert stop > allowance if reaches_the_window else stop == 8_192


def test_the_worker_compares_what_it_wrote_with_no_number_of_its_own() -> None:
    tree = ast.parse(inspect.getsource(mlx_worker))
    stops = [node for node in ast.walk(tree) if isinstance(node, ast.Compare)
             and isinstance(node.left, ast.Name) and node.left.id == "token_count"]
    fixed = [ast.unparse(node) for node in stops
             if any(isinstance(side, ast.Constant) and isinstance(side.value, int) and side.value > 1_000
                    for side in node.comparators)]
    assert not fixed, f"a number the turn was never given: {fixed}"
    assert sum("_most_tokens" in ast.unparse(node) for node in stops) >= 3
