"""A second answer is written only where some check of hers could say it is right.

LIVE 21 December 2026: a stacking puzzle had its plan at 188 s, and a second plan was written until 392 s. Nothing of hers
can say that a plan is right, so the second could never have been put in the first one's place.
"""
from __future__ import annotations

import ast
import inspect
import sys

import pytest

from core.brain.reasoning_amplifier_v2 import NO_CHECK_REACHES, amplify_turn
from core.brain.verifiers import get_verifier_registry
from core.brain.verifiers.base import VerificationResult, could_reach_the_answer

PLAN = "Three crates stand in a row. Give the steps that put the red crate on the blue one and the green crate on the red one."
DRAFT = "1. Lift the red crate.\n2. Set the red crate on the blue crate.\n3. Lift the green crate.\n4. Set it on the red crate."


def _counted():
    asked: list[str] = []

    async def generate(prompt: str, temperature: float) -> str:
        asked.append(prompt)
        return "1. Do nothing.\n2. Check that nothing was done."
    return asked, generate


async def _over(question: str, draft: str, kind: str, generate, **more):
    return await amplify_turn(question, generate, task_type=kind, time_budget_s=20.0, extra_context={
        "seed_candidates": [draft], "live_response_phase": True, "skip_cache": True, "read_only_evaluation": True,
        "disable_batched_candidates": True, **more})


@pytest.mark.asyncio
async def test_a_plan_is_not_written_twice():
    asked, generate = _counted()
    out = await _over(PLAN, DRAFT, "planning", generate)
    assert not asked
    assert out.answer.strip() == DRAFT
    assert not out.verified
    assert NO_CHECK_REACHES in out.receipt.fallbacks_used


@pytest.mark.asyncio
async def test_a_wrong_answer_with_an_exact_value_is_still_searched_past():
    asked, generate = _counted()
    out = await _over("What is 7 to the power of 5 mod 13?", "It comes to 4.", "math", generate)
    assert NO_CHECK_REACHES not in out.receipt.fallbacks_used


@pytest.mark.asyncio
async def test_a_search_with_no_draft_behind_it_goes_on():
    asked, generate = _counted()
    await amplify_turn(PLAN, generate, task_type="planning", time_budget_s=20.0,
                       extra_context={"skip_cache": True, "read_only_evaluation": True, "disable_batched_candidates": True})
    assert asked


def test_what_each_check_needs_before_it_can_vouch():
    registry = get_verifier_registry()
    assert registry.could_reach("math", {"objective": "What is 7 to the power of 5 mod 13?"})
    assert not registry.could_reach("math", {"objective": "How tall is the taller of two trees that differ by 3 m?"})
    assert registry.could_reach("code", {"function_examples": [{"arguments": [1], "expected": 2}]})
    assert not registry.could_reach("code", {"objective": "Write a function that doubles a number."})
    assert registry.could_reach("engineering", {"findings": [{"name": "mass", "value": {"si": "kg", "value": 2.0}}]})
    assert not registry.could_reach("planning", {"objective": PLAN})


def test_a_checker_that_does_not_say_is_taken_to_be_able():
    class Unsaid:
        async def verify(self, candidate, *, context=None):
            return VerificationResult(domain="x", ok=True, checked=False)
    assert could_reach_the_answer(Unsaid(), {})


@pytest.mark.parametrize("kind", ["planning", "math", "code", "factual", "architecture", "writing", "prediction", "engineering"])
def test_an_engine_that_says_it_never_vouches_never_does(kind):
    for engine in get_verifier_registry().select(kind):
        if getattr(engine, "could_reach", True) is False:
            written = ast.parse(inspect.getsource(sys.modules[type(engine).__module__]))
            assert not [node for node in ast.walk(written) if isinstance(node, ast.keyword) and node.arg == "reaches_the_answer"]
