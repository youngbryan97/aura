"""Work nobody waits for gives the encoder up to one somebody waits for (core/memory/vector_memory_engine.py).

LIVE 5 December 2026, 14:36 to 14:44 UTC, her practice sat at En Croissant's start page for eight minutes. Her read of
what the page's controls meant was one encode of a few labels. The stall dumps of 14:37:27 and 14:42:35 show it waiting
for the encoder, as were four reply contracts. The encoder was held by the idle warm of every language surface
(``learned_matcher.warm_all``), each surface reading all its examples in one hold. The engine already stopped a
background batch at its next boundary when somebody waited, and the warm reached it by a path that never said it was
background.
"""
from __future__ import annotations

import asyncio
import zlib
from collections import OrderedDict
from types import SimpleNamespace

import pytest

import core.cognition.evidence_relevance as evidence_relevance
import core.language.learned_matcher as learned_matcher
from core.language.learned_matcher import LearnedMatcher
from core.memory import vector_memory_engine
from core.memory.vector_memory_engine import (
    EmbeddingEngine,
    EmbeddingWorkDeferredError,
    encoding_in_the_background,
    encoding_is_in_the_background,
)

pytestmark = pytest.mark.unit


def _bare_engine() -> EmbeddingEngine:
    from core.runtime.lockdep import LockRank, checked_lock

    engine = EmbeddingEngine.__new__(EmbeddingEngine)
    engine._encode_lock = checked_lock("test.encode", rank=LockRank.LEAF)
    engine._encode_queue_lock = checked_lock("test.encode_queue", rank=LockRank.LEAF)
    engine._encode_queue = 0
    return engine


def test_an_encode_made_inside_the_scope_is_background(monkeypatch) -> None:
    engine = _bare_engine()
    asked_as: list[bool] = []

    def batches(self, model, texts, batches, owners, vectors, weights, cursor, release, *, background, query_task):
        asked_as.append(background)
        return []

    monkeypatch.setattr(EmbeddingEngine, "_encode_batches", batches)
    monkeypatch.setattr(vector_memory_engine.embedding_model, "operational_views",
                        lambda text, tokenizer, prefix="": [SimpleNamespace(text=text, token_count=1)])
    monkeypatch.setattr(vector_memory_engine.embedding_model, "embedding_microbatches", lambda views: [views])
    model = SimpleNamespace(tokenizer=object())

    engine._encode_views_with_model(model, ["a sentence"], background=False)
    with encoding_in_the_background():
        engine._encode_views_with_model(model, ["a sentence"], background=False)
    engine._encode_views_with_model(model, ["a sentence"], background=False)
    assert asked_as == [False, True, False]


def test_a_thread_started_inside_the_scope_carries_it() -> None:
    async def asked() -> tuple[bool, bool]:
        with encoding_in_the_background():
            inside = await asyncio.to_thread(encoding_is_in_the_background)
        outside = await asyncio.to_thread(encoding_is_in_the_background)
        return inside, outside

    assert asyncio.run(asked()) == (True, False)


class _Encoder:
    """Vectors by the words a text has, read one call at a time, and a person who may be waiting for it."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.somebody_waiting_after = -1

    def embed_batch_by_meaning(self, texts: list[str]):
        if encoding_is_in_the_background() and 0 <= self.somebody_waiting_after <= len(self.calls):
            raise EmbeddingWorkDeferredError("foreground_inference_active")
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            row = [0.0] * 64
            for word in text.lower().split():
                row[zlib.crc32(word.encode()) % 64] += 1.0
            rows.append(row)
        return rows


@pytest.fixture
def encoder(monkeypatch) -> _Encoder:
    held = _Encoder()
    monkeypatch.setattr(evidence_relevance, "semantic_routing_ready", lambda: True)
    monkeypatch.setattr(evidence_relevance, "_embedder", lambda initialize=True: held)
    monkeypatch.setattr(evidence_relevance, "_CACHE_ENGINE_TOKEN", evidence_relevance._engine_token(held))
    monkeypatch.setattr(evidence_relevance, "_MEANT", OrderedDict())
    monkeypatch.setattr(LearnedMatcher, "save", lambda self: False)
    monkeypatch.setattr(LearnedMatcher, "load", lambda self: False)
    return held


def _a_surface(name: str, about: str) -> LearnedMatcher:
    surface = LearnedMatcher(
        name=name,
        positives=(f"the {about} is open now", f"I opened the {about}", f"the {about} came up"),
        negatives=(f"the {about} is closed", f"nothing about any {about} here", f"I left the {about} shut"),
    )
    surface._pending.add(f"is the {about} open")
    return surface


def test_the_warm_gives_the_encoder_up_and_keeps_what_it_read(monkeypatch, encoder: _Encoder) -> None:
    first, second = _a_surface("first", "window"), _a_surface("second", "drawer")
    monkeypatch.setattr(learned_matcher, "_SURFACES", (first, second))
    encoder.somebody_waiting_after = 2

    assert learned_matcher.warm_all(limit=1) == 0, "it stopped rather than raised"
    assert all(len(call) == 1 for call in encoder.calls), "in the background a text is read at a time"
    assert len(encoder.calls) == 2
    assert not any("drawer" in text for call in encoder.calls for text in call), "it stopped at the first surface"
    assert first._pending and second._pending, "what was not settled waits for the next idle tick"
    read_already = [call[0] for call in encoder.calls]

    encoder.somebody_waiting_after = -1
    encoder.calls.clear()
    learned_matcher.warm_all(limit=1)
    again = [text for call in encoder.calls for text in call]
    assert not set(read_already) & set(again), "nothing read before it gave way is read again"
    assert any("drawer" in text for text in again), "the next tick goes on to the rest"


def test_a_read_somebody_waits_for_is_not_split_or_deferred(encoder: _Encoder) -> None:
    encoder.somebody_waiting_after = 0
    texts = ["the window is open now", "I opened the window", "the window came up"]
    vectors = evidence_relevance.vectors_if_ready(texts)
    assert len(vectors) == 3 and encoder.calls == [texts]


def test_a_deferral_is_not_answered_by_another_encoder(monkeypatch, encoder: _Encoder) -> None:
    """The shared runtime is the fallback for an encoder not loaded; one that gave way is loaded and busy."""
    asked_elsewhere: list[str] = []

    def elsewhere(owner: str):
        asked_elsewhere.append(owner)
        raise AssertionError("asked another encoder")

    monkeypatch.setattr("core.memory.embedding_runtime.acquire_shared_embedding_engine", elsewhere)
    encoder.somebody_waiting_after = 0
    with encoding_in_the_background(), pytest.raises(EmbeddingWorkDeferredError):
        learned_matcher.embed_sentences(["the window is open now"])
    assert asked_elsewhere == []
