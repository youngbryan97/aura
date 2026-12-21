"""An answer written through the tool loop was still written by the model.

LIVE 2026-08-29: six tool calls, the last returning the trial balance, an
answer composed from them and trimmed — and then "missing:
foreground_model_generation_ownership_unproven" with generations=0
consumed=False. Ownership is proven by a surface-control receipt carrying a
token count, and this path recorded that a tool loop had run and nothing about
the generation inside it. The turn failed closed on bookkeeping for work it
had done. The loop itself went on 2 December 2026 (73a3b1607); what proves who wrote a reply is still read so.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_a_receipt_with_tokens_proves_the_foreground_owner() -> None:
    from interface.routes.chat import _generation_metadata_consumed_foreground_owner

    assert _generation_metadata_consumed_foreground_owner(
        {
            "tool_loop": True,
            "live_mind_surface_control_receipt": {"generated_tokens": 412},
        }
    )


def test_the_record_without_a_receipt_proves_nothing() -> None:
    """Which is the state that failed the turn, kept as the thing being fixed."""

    from interface.routes.chat import _generation_metadata_consumed_foreground_owner

    assert not _generation_metadata_consumed_foreground_owner(
        {"tool_loop": True, "tool_calls": 6}
    )


def test_a_receipt_that_generated_nothing_still_proves_nothing() -> None:
    from interface.routes.chat import _generation_metadata_consumed_foreground_owner

    assert not _generation_metadata_consumed_foreground_owner(
        {
            "tool_loop": True,
            "live_mind_surface_control_receipt": {"generated_tokens": 0},
        }
    )
