"""Needing two generations is a different fact from needing a long answer.

The clock that extends a turn's deadline to cover its own decoding sat entirely
behind a completion floor — an entitlement that says "this ANSWER must be
long". Needing two generations says "this TURN has two phases": one to make the
call and one to say what came back. A turn with the second and not the first
was timed as though it had one phase.

LIVE, 2026-08-28: the same request ran twice. With a floor it was given 516
seconds and read three files. Without one it was given 148, its tool loop was
squeezed to the floor below which no call completes, and the answer — over a
prompt its own worker measured at 120 seconds to read — was cancelled with
nothing said.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_GATE = Path("core/brain/inference_gate.py")


def _the_clock_gate() -> ast.If:
    """The `if` that decides whether the deadline is extended for decoding.

    Found in the tree rather than by matching source text. The first version of
    this looked for the literal
    ``if 0 < _answer_floor_final or _generations > 1:`` and went red when a
    third entitlement was added in front of it — a change that widened the gate,
    which is the direction this file exists to protect.
    """
    from source_support import inlined_module_source

    # the gate as it runs: a block the size gate moved into a helper is read
    # back at its call site, so the gate's body holds what it executes
    tree = ast.parse(inlined_module_source(_GATE))
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        names = {
            inner.id for inner in ast.walk(node.test) if isinstance(inner, ast.Name)
        }
        if {"_answer_floor_final", "_generations"} <= names:
            return node
    raise AssertionError("no gate tests both the completion floor and the phase count")


def test_the_clock_runs_for_either_entitlement() -> None:
    gate = _the_clock_gate()
    # Either, not both: an `or` at the top, so one entitlement is enough.
    assert isinstance(gate.test, ast.BoolOp) and isinstance(gate.test.op, ast.Or)
    # And each one is a disjunct in its own right. Naming them somewhere under
    # the `or` is not the same as either of them opening the gate alone.
    said = {ast.unparse(one) for one in gate.test.values}
    assert "0 < _answer_floor_final" in said
    assert "_generations > 1" in said


@pytest.mark.asyncio
@pytest.mark.parametrize(("asked", "least", "most"), [
    ("Why do boats float?", 1.0, 160.0),
    ("What is wrong with the page at https://example.org/ferries?", 200.0, 480.0),   # one to go and look, one to answer
])
async def test_a_turn_that_has_to_go_and_look_has_time_for_both(monkeypatch, asked, least, most) -> None:
    """At a speed where one answer fits the ordinary clock, and two do not."""
    from core.brain.inference_gate import InferenceGate
    from core.brain.llm import thinking_reserve

    seen: list[float] = []

    class _Client:
        async def generate_text_async(self, prompt, **kwargs):
            seen.append(kwargs["deadline"].remaining)
            return "They push aside more water than they weigh, and the water pushes back."

    name = "a-model-timed-here"
    monkeypatch.setattr(InferenceGate, "_model_now_serving", lambda *_a, **_k: name)
    thinking_reserve.forget()
    try:
        for _ in range(12):
            thinking_reserve.record_decode_rate(generated_tokens=1000, elapsed_s=100.0, model=name)
        gate = InferenceGate()
        gate._mlx_client = _Client()
        await gate.generate(asked, context={
            "origin": "desktop_quick_user", "foreground_request": True, "prefer_tier": "primary", "visible_user_message": asked,
            "messages": [{"role": "user", "content": asked}], "semantic_completion_contract": True, "allow_tools": False,
            "protected_foreground_lane": True, "allow_mesh_cognition": False, "max_tokens": 1_000})
    finally:
        thinking_reserve.forget()
    assert seen and least < seen[0] <= most


def test_the_extension_is_still_measured_rather_than_invented() -> None:
    """An unmeasured decode rate must extend nothing, as before."""

    gate = _the_clock_gate()
    inside = ast.unparse(ast.Module(body=gate.body, type_ignores=[]))
    # What is decoded is measured, not assumed. The argument is no longer
    # max_tokens — a thinking model adds a reasoning reserve on the far side of
    # this calculation, so the clock has to pay for more than the gate asked
    # for — and what this test is about is that a rate is measured at all.
    assert "_seconds_to_decode(" in inside
    assert "_decode_s > 0.0" in inside, "an unmeasured rate must extend nothing"
