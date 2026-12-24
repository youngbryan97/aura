"""A whole reply of hers that the proof of authorship turns away is still there when the choice is between it and a smaller model's."""
from __future__ import annotations

import pytest

from core.conversation.surface_disposition import clear_preserved_draft, preserved_draft

pytestmark = pytest.mark.usefixtures("grammars_loaded")

HERS = {"engine_authored_the_text": True, "full_mind_missing_proofs": ["authored_answer_incomplete:semantically_short", "final_output_contract_unsatisfied"]}
ASKED = "Describe how a harbour wakes up in the morning in exactly 20 words."
WRITTEN = (
    "The first boats leave the harbour while it is still dark, and their lights move slowly past the wall. An hour later the fish market "
    "opens and the gulls arrive in a crowd. By seven the cranes are turning, the ferry has sounded its horn, and the cafes along the quay "
    "are putting out their chairs for the morning."
)


@pytest.mark.parametrize(("contract", "kept"), [(HERS, True), ({**HERS, "legacy_fallback_used": True}, False), ({}, False)])
def test_what_is_turned_away_is_kept_where_it_is_hers(contract, kept):
    """23 December 2026: a long reply she had written in six pieces missed a requested count. It was dropped at the proof and kept
    nowhere, so the last exit had nothing of hers to weigh and a smaller model answered."""
    from interface.routes.chat import _api_chat_turn_part_7
    from interface.routes.chat_lane_bookkeeping import _servable_draft_or_none

    clear_preserved_draft()
    try:
        assert _api_chat_turn_part_7([], contract, WRITTEN) == ("", None)
        assert (preserved_draft() == WRITTEN) is kept
        assert _servable_draft_or_none("", ASKED) == (WRITTEN if kept else "")
    finally:
        clear_preserved_draft()


@pytest.mark.parametrize(("asked", "goes_on"), [
    ("Describe a harbour in the morning in exactly 20 words.", False),
    ("Describe a harbour in the morning in at most 30 words.", False),
    ("Describe a harbour in the morning in under 30 words.", False),
    ("Describe a harbour in the morning in 20 to 30 words.", False),
    ("Describe a harbour in the morning in 40 to 90 words.", True),
    ("Describe a harbour in the morning in at least 20 words.", True),
    ("Describe a harbour in the morning in exactly 200 words.", True),
    ("Describe a harbour in the morning.", True),
])
def test_a_reply_past_its_count_is_not_asked_for_more(asked, goes_on):
    from interface.routes.chat_common import _continuation_made_semantic_progress

    first, *_ = WRITTEN.partition(" By seven")
    assert _continuation_made_semantic_progress(first, WRITTEN, None, asked=asked) is goes_on
