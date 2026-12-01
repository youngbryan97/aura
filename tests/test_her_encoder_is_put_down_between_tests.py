"""Whether a test has her real encoder does not depend on which tests ran before it (tests/conftest.py)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.cognition.evidence_relevance as relevance
import core.memory.embedding_runtime as runtime
from tests.conftest import _put_her_encoder_down

pytestmark = pytest.mark.unit


class _Encoder:
    def __init__(self, model) -> None:
        self._model, self.closed = model, 0

    def close(self) -> None:
        self.closed += 1


def _held(monkeypatch: pytest.MonkeyPatch, model) -> _Encoder:
    """An encoder in her runtime, with a lease on it and things read with it."""
    encoder = _Encoder(model)
    monkeypatch.setattr(runtime, "_RUNTIME", runtime.SharedEmbeddingRuntime(lambda: encoder))
    monkeypatch.setattr(relevance, "_SHARED_ENGINE_LEASE", runtime.acquire_shared_embedding_engine("a test"))
    monkeypatch.setattr(relevance, "_CACHE_ENGINE_TOKEN", ("an", "earlier", 1, 1))
    for cache in ("_ANCHOR_CACHE", "_REQUEST_CACHE", "_ALIGNMENT_QUERY_CACHE", "_DOCUMENT_CACHE", "_MEANT"):
        monkeypatch.setitem(getattr(relevance, cache), "read by an earlier test", SimpleNamespace())
    return encoder


def test_one_an_earlier_test_loaded_is_let_go_of_with_all_that_was_read_with_it(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = _held(monkeypatch, object())
    assert relevance._embedder(initialize=False) is not None

    _put_her_encoder_down()

    assert encoder.closed == 1 and runtime._RUNTIME.snapshot()["engine_live"] is False
    assert relevance._SHARED_ENGINE_LEASE is None and relevance._CACHE_ENGINE_TOKEN is None
    assert not any((relevance._ANCHOR_CACHE, relevance._REQUEST_CACHE, relevance._ALIGNMENT_QUERY_CACHE,
                    relevance._DOCUMENT_CACHE, relevance._MEANT))
    assert relevance.semantic_routing_ready() is False and relevance.vectors_if_ready(["anything"]) == []


def test_one_that_is_not_loaded_is_left_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = _held(monkeypatch, None)
    _put_her_encoder_down()
    assert encoder.closed == 0 and relevance._SHARED_ENGINE_LEASE is not None


def test_one_with_no_mark_begins_without_it(request: pytest.FixtureRequest) -> None:
    assert request.node.get_closest_marker("model") is None
    assert "_her_encoder_is_not_left_loaded_by_an_earlier_test" in request.fixturenames
    engine = runtime._RUNTIME._engine
    assert engine is None or getattr(engine, "_model", None) is None
