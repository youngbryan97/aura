"""Where she works something out before she answers, saying a number again costs nothing.

Her mood sets a penalty on what was said lately, which keeps conversation from circling. It reached her private working too,
where every step repeats the one before it and the answer is a number just said.
"""
from __future__ import annotations

import logging
from typing import Any

import pytest

pytestmark = pytest.mark.unit
pytest.importorskip("mlx_lm")

from core.brain.llm import mlx_worker  # noqa: E402

JOB = {"repetition_penalty": 1.14, "repetition_context_size": 64, "presence_penalty": 0.2, "min_p": 0.05}


def _penalties(processors: list[Any]) -> list[str]:
    return [name for name in (getattr(one, "__qualname__", "") for one in processors) if "penalty" in name]


def _whole(thinking: bool | None) -> list[str]:
    return _penalties(mlx_worker._mlx_worker_loop_v11_hardening_logits(
        dict(JOB), logging.getLogger("test"), 1.14, None, thinking))


def _streamed(thinking: bool | None) -> list[str]:
    return _penalties(mlx_worker._mlx_worker_loop_min_p(
        dict(JOB), logging.getLogger("test"), None, 64, 1.0, None, 0.8, thinking)[1])


@pytest.mark.parametrize("processors", [_whole, _streamed])
def test_the_penalty_is_off_while_she_works_and_on_when_she_only_speaks(processors) -> None:
    assert processors(True) == []
    assert processors(False) and processors(None)
