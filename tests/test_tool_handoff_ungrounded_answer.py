"""A forced tool handoff that called no tool has not grounded anything.

LIVE, 2026-08-19. Asked to run Python for a real number, the handoff fired
and the worker rendered a tool template — the model was genuinely handed
``code_repl``. It declined to call it, wrote a snippet, and stated
``Output: 7``. Nothing executed.

That invention was served for two compounding reasons. The handoff returned
any non-empty text as a success even when no tool had been called, and it
returned EARLY, so the reply never reached ``_generate_core`` where the
user-facing integrity checks run — including the one that exists precisely to
catch a quoted result with no executor behind it.

The handoff is only forced when the turn cannot be answered without the
capability, so an answer produced without it is ungrounded by construction.

Since fc2383087 (2 December 2026) the handoff runs the capability itself before
anything is asked of the model (``prepare_capability_handoff``) and hands the
ordinary lane what it found. It never reports success of its own: either the
runtime's notice that nothing grounded the turn, or a fall-through.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROUTER = ROOT / "core/brain/llm_health_router.py"


@pytest.fixture(scope="module")
def handoff_block() -> str:
    src = ROUTER.read_text()
    start = src.index('if should_force_tool_handoff(')
    end = src.index("from core.consciousness.state_freeze import state_freeze", start)
    return src[start:end]


def test_the_handoff_never_reports_success_of_its_own(handoff_block: str):
    """`if text:` alone is what served the invention; now no text of the handoff's is ever a success."""
    assert '"ok": True' not in handoff_block, "the handoff must not report success on text alone"
    assert re.search(r'"ok": False,\s*"text": handoff\.notice', handoff_block)


def test_only_the_runtimes_notice_returns_early(handoff_block: str):
    """Falling through is what puts the reply in front of the integrity gate.

    Returning here with a reply is what skipped `_generate_core`. The one return left is the runtime's notice that
    nothing grounded the turn; everything else goes on to the ordinary lane, with no tools left to invent a call to.
    """
    assert handoff_block.count("return {") == 1
    after_the_notice = handoff_block[handoff_block.index('"string_surface_fallback": True'):]
    assert "return" not in after_the_notice.split("}", 1)[1], "a reply must fall through to the ordinary lane"
    assert 'kwargs["allow_tools"] = False' in after_the_notice


def test_an_empty_result_still_reports_the_grounding_failure(handoff_block: str):
    assert "grounding_required_no_tool_result" in handoff_block


def test_the_quoted_output_gate_catches_the_live_reply():
    """The reply that reached the screen, against the check it never met."""
    from core.conversation.response_reliability import (
        _has_unfounded_tool_execution_claim,
    )

    served = (
        "Here's a real number printed from running Python code:\n\n"
        "import random\n\nprint(random.randint(1, 10))\n\nOutput: 7"
    )
    assert _has_unfounded_tool_execution_claim(served)
    assert not _has_unfounded_tool_execution_claim(
        served,
        tool_receipts=[{"tool": "code_repl", "action": "execute", "ok": True}],
    )
