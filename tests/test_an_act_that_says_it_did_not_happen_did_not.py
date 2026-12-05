"""An act that returns False has said it did not happen, and a loop of them stalls.

LIVE 5 December 2026, 01:42 to 02:00 local: her restart of En Croissant's game "did not take" 43 times. Each press
returned False, the executor counted each a step done, every one was progress to the pursuit, and nothing could stall,
so the same act was chosen again and again.
"""
from __future__ import annotations

import pytest

from core.skills.fluid_executor import FluidExecutor, Step


async def _no_wait(_seconds):
    return None


class _Allowed:
    def approve(self, _name):
        return True


@pytest.mark.asyncio
async def test_an_act_that_returns_false_is_not_done() -> None:
    async def did_not_take() -> bool:
        return False

    receipt = await FluidExecutor(gateway=_Allowed(), sleep=_no_wait).run(
        "begin again", [Step("begin again", did_not_take, max_retries=0)])
    assert not receipt.completed
    assert not receipt.steps[0].ok and not receipt.steps[0].action_completed
    assert receipt.steps[0].detail == "the act said it did not happen"


@pytest.mark.asyncio
async def test_a_pursuit_of_acts_that_do_not_happen_stalls() -> None:
    pressed: list[int] = []

    async def did_not_take() -> bool:
        pressed.append(1)
        return False

    async def decide(_seen):
        return Step("begin again", did_not_take, max_retries=0)

    receipt = await FluidExecutor(gateway=_Allowed(), sleep=_no_wait, stall_window=3).pursue(
        "play a game", observe=lambda: _seen(), decide=decide, is_satisfied=lambda _seen: False, max_cycles=50)
    assert receipt.stalled and receipt.outcome == "stalled"
    assert len(pressed) == 3


@pytest.mark.asyncio
async def test_an_act_that_returns_nothing_keeps_its_old_contract() -> None:
    async def done_without_saying() -> None:
        return None

    receipt = await FluidExecutor(gateway=_Allowed(), sleep=_no_wait).run(
        "press", [Step("press", done_without_saying, max_retries=0)])
    assert receipt.completed


async def _seen() -> dict:
    return {"ok": True}
