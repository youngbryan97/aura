from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from core.memory import static_meaning_cache as cache


def test_static_meaning_vectors_reuse_only_the_same_contract_and_authored_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "config", SimpleNamespace(paths=SimpleNamespace(data_dir=tmp_path)))
    fingerprint = {"model": "local", "revision": "abc"}
    engine = SimpleNamespace(VECTOR_DIM=2, static_embedding_space=lambda: fingerprint)
    measure = Mock(return_value=[np.array([1., 0.], dtype=np.float32), np.array([0., 1.], dtype=np.float32)])
    original = cache.measure_static_evidence(("first", "second"), engine, measure)
    recovered = cache.measure_static_evidence(("first", "second"), engine, measure)
    np.testing.assert_array_equal(recovered, original)
    assert measure.call_count == 1
    cache.measure_static_evidence(("second", "first"), engine, measure)
    assert measure.call_count == 2
    fingerprint = {"model": "local", "revision": "changed"}
    cache.measure_static_evidence(("second", "first"), engine, measure)
    assert measure.call_count == 3


def test_static_meaning_recomputes_corrupted_or_unpinned_vectors(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "config", SimpleNamespace(paths=SimpleNamespace(data_dir=tmp_path)))
    engine = SimpleNamespace(VECTOR_DIM=2, static_embedding_space=lambda: {"pinned": True})
    measure = Mock(return_value=[np.array([0., 1.], dtype=np.float32)])
    cache.measure_static_evidence(("anchor",), engine, measure)
    path = tmp_path / "evidence-anchor-vectors-v1.json"
    data = json.loads(path.read_text())
    data["rows"] = [[1, 0]]
    path.write_text(json.dumps(data))
    np.testing.assert_array_equal(cache.measure_static_evidence(("anchor",), engine, measure), [[0, 1]])
    assert measure.call_count == 2
    engine.static_embedding_space = lambda: None
    cache.measure_static_evidence(("anchor",), engine, measure)
    cache.measure_static_evidence(("anchor",), engine, measure)
    assert measure.call_count == 4
