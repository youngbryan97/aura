"""A question matches the words of a memory, never a piece of an identifier kept beside it.

On 28 December 2026 two replays of one saved moment recalled different
memories about once in 400 times. The question held the number of the turn,
140, and one record's random id was ``unity_9c1400b54469``.
"""
from __future__ import annotations

import json

from core.memory.gateway_record_index import GatewayRecordIndex, _words_about


def _entry(tmp_path, name: str, content: str, metadata: dict):
    from core.memory.gateway_record_index import GatewayRecordEntry

    return GatewayRecordEntry(
        path=str(tmp_path / name), revision=None, written_at=1.0, memory_id=name, content=content,
        haystack=f"{content}\n{json.dumps(metadata, sort_keys=True)}".lower(), metadata=metadata,
        pin_boost=False, words_about=_words_about(metadata),
    )


def test_an_identifier_that_happens_to_hold_the_number_does_not_raise_the_score(tmp_path):
    terms = GatewayRecordIndex.extract_terms("What did the lamp do on turn 140?")
    plain = _entry(tmp_path, "a", "The lamp went out.", {"unity_id": "unity_080012613ad0", "worth": 0.52})
    chance = _entry(tmp_path, "b", "The lamp went out.", {"unity_id": "unity_9c1400b54469", "worth": 0.5214035})
    assert GatewayRecordIndex._score(plain, terms) == GatewayRecordIndex._score(chance, terms) > 0.0


def test_a_word_kept_about_the_memory_still_counts(tmp_path):
    terms = GatewayRecordIndex.extract_terms("Which color would Dana like, 140 or 75?")
    bare = _entry(tmp_path, "a", "A note about paint.", {})
    about = _entry(tmp_path, "b", "A note about paint.", {"favorite_color": 140, "people": ["Dana"]})
    found = GatewayRecordIndex._score(about, terms) - GatewayRecordIndex._score(bare, terms)
    assert found * len(terms) == 3  # color, dana and 140


def test_part_of_a_word_in_the_memory_itself_still_counts(tmp_path):
    entry = _entry(tmp_path, "a", "She was repainting the kitchen.", {})
    assert GatewayRecordIndex._score(entry, ["paint"]) == 1.0


def test_no_identifier_at_all_can_answer_a_number(tmp_path):
    import uuid

    for _ in range(5000):
        made = uuid.uuid4()
        entry = _entry(tmp_path, "a", "Nothing with a number.", {"unity_id": f"unity_{made.hex[:12]}", "event": str(made)})
        assert GatewayRecordIndex._score(entry, ["140", "1400"]) == 0.0
