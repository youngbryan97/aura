"""How a reply ended is said in one place and kept for every generation of the turn.

LIVE 21 December 2026, a competition question typed into her chat came back without its "\\boxed{2500}", and a letter
asked to close on the word "Regards" came back without it. She had written both and ended both herself. Her gate kept
how a draft ended only where it took the draft for a reply, and desktop chat reaches it marked as her own reasoning.
"""
from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest

from core.brain.her_turn_as_asked import a_turn_is_asked, her_draft_ended, she_ended_it_there
from core.brain.inference_gate import InferenceGate
from core.brain.llm.mlx_worker_surface_quality import (
    _classify_generation_stop_reason,
    the_model_ended_its_turn,
)
from core.conversation.how_a_reply_ended import (
    ENDED_BY_HER_MODEL,
    her_model_ended_it,
    it_was_finished,
)
from core.utils.deadlines import get_deadline
from interface.routes.chat_reply_repair import _what_she_finished

_ROOT = Path(__file__).resolve().parents[1]
_LETTER = ("Dear Hiring Committee,\n\nI have kept a small town's records for nine years, and I would like to keep "
           "yours.\n\nThank you for reading this.\n\nRegards")
#: Her reply of that evening, as she wrote it.
_SUM = r"""# Maximizing the Area of a Rectangular Playground

## Setting Up the Problem

Let the rectangle have length $L$ and width $W$ (in feet).

**Perimeter constraint:** The fencing must entirely enclose the playground, so

$$2L + 2W = 200 \implies L + W = 100$$

**Area to maximize:**

$$A = L \cdot W$$

## Solving

From the constraint, express $W$ in terms of $L$:

$$W = 100 - L$$

Substitute into the area formula:

$$A(L) = L(100 - L) = 100L - L^2$$

## Finding the Maximum

Take the derivative and set it to zero:

$$\frac{dA}{dL} = 100 - 2L = 0 \implies L = 50$$

Check the second derivative: $\frac{d^2A}{dL^2} = -2 < 0$, confirming a maximum.

Then $W = 100 - 50 = 50$.

## Result

The maximum area is a **square** with side 50 ft:

$$A_{\max} = 50 \times 50 = 2500 \text{ sq ft}$$

$$\boxed{2500}$$"""


class _Client:
    def __init__(self, text: str) -> None:
        self.text = text

    async def generate_text_async(self, prompt: str = "", **kwargs: object) -> str:
        return self.text


def _through_the_gate(text: str, stopped: str, **marks: object) -> None:
    """One generation by the call her chat makes, with the worker's receipt saying how it stopped."""
    gate = InferenceGate.__new__(InferenceGate)
    gate._record_client_generation_metadata = lambda *args, **kwargs: None
    gate.get_last_surface_control_receipt = lambda: {"generation_stop_reason": stopped}
    asyncio.run(gate._generate_with_client(
        _Client(text), "p", "", [], get_deadline(20.0), "Cortex", messages=[{"role": "user", "content": "q"}],
        origin="desktop_quick_user", foreground_request=True, **marks))


@pytest.mark.parametrize("marks", [{}, {"internal_inference": True}, {"web_interlocutor_contract": True}])
@pytest.mark.parametrize("reply", [_LETTER, _SUM])
def test_what_she_ended_is_served_whole_however_the_call_was_marked(reply: str, marks: dict) -> None:
    with a_turn_is_asked("a conversation"):
        _through_the_gate(reply, "eos", **marks)
        assert _what_she_finished(reply) == reply


def test_with_nothing_on_record_both_would_lose_their_ending() -> None:
    with a_turn_is_asked("a conversation"):
        assert "Regards" not in _what_she_finished(_LETTER) and "boxed" not in _what_she_finished(_SUM)


def test_what_the_runtime_stopped_still_ends_on_a_finished_sentence() -> None:
    cut = "Both sides are 50 feet, which makes it a square. The largest area is therefore the"
    with a_turn_is_asked("a conversation"):
        _through_the_gate(cut, "max_tokens", internal_inference=True)
        assert _what_she_finished(cut) == "Both sides are 50 feet, which makes it a square."


def test_the_reply_is_matched_to_the_generation_it_came_from() -> None:
    with a_turn_is_asked("a conversation"):
        her_draft_ended("eos", _SUM)
        her_draft_ended("max_tokens", "A second attempt that ran out of room at the")
        assert she_ended_it_there(_SUM)
        assert not she_ended_it_there("A second attempt that ran out of room at the")
        assert not she_ended_it_there("words no generation of this turn ended on")
        assert not she_ended_it_there("")


def test_every_stop_the_worker_can_name_is_hers_or_the_runtimes() -> None:
    nothing = dict(soft_cancelled=False, deadline_hit=False, sentinel_aborted=False, role_continuation_hit=False,
                   configured_stop_hit=False, hard_token_limit_hit=False, semantic_contract_satisfied=False,
                   generated_tokens=5, max_tokens=10)
    hers = {_classify_generation_stop_reason(**{**nothing, **hit})
            for hit in ({}, {"configured_stop_hit": True}, {"role_continuation_hit": True})}
    the_runtimes = {_classify_generation_stop_reason(**{**nothing, **hit})
                    for hit in ({"soft_cancelled": True}, {"deadline_hit": True}, {"sentinel_aborted": True},
                                {"hard_token_limit_hit": True}, {"generated_tokens": 10})}
    assert hers < ENDED_BY_HER_MODEL and not the_runtimes & ENDED_BY_HER_MODEL
    assert all(her_model_ended_it(stop) and the_model_ended_its_turn(stop) and it_was_finished(stop) for stop in hers)
    assert not any(it_was_finished(stop) for stop in the_runtimes | {"", None})
    assert it_was_finished("semantic_contract_satisfied") and not her_model_ended_it("semantic_contract_satisfied")


def test_no_other_module_keeps_a_list_of_its_own() -> None:
    kept = []
    for path in [*(_ROOT / "core").rglob("*.py"), *(_ROOT / "interface").rglob("*.py")]:
        source = path.read_text(encoding="utf-8")
        if path.name == "how_a_reply_ended.py" or '"configured_stop"' not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
                names = {item.value for item in node.elts if isinstance(item, ast.Constant)}
                if "configured_stop" in names and names & ENDED_BY_HER_MODEL - {"configured_stop"}:
                    kept.append(f"{path.relative_to(_ROOT)}:{node.lineno}")
    assert not kept, f"how a reply ended is said in core/conversation/how_a_reply_ended.py: {kept}"
