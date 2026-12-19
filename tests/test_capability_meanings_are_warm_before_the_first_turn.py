"""The catalogue's meanings are embedded at boot, not on the first turn.

LIVE 15 November 2026: the first typed turn after a boot spent 8.6 s reading
its request by meaning, embedding every capability's description while the
person waited. The turn after it spent 0.05 s on the same step.
"""

from __future__ import annotations

import inspect

import numpy as np

from core.intent.capability_by_meaning import Meanings


class _Skill:
    def __init__(self, description: str) -> None:
        self.description = description


def test_a_warm_index_embeds_only_the_request():
    calls: list[list[str]] = []

    def embed(texts: list[str]) -> np.ndarray:
        calls.append(list(texts))
        return np.random.default_rng(len(calls)).normal(size=(len(texts), 8))

    meanings = Meanings(embed, None, lambda _text: np.ones(8, dtype=np.float32))
    skills = {
        "open_file": _Skill("Opens a file on this machine. Reads what it holds."),
        "send_message": _Skill("Sends a message to a person."),
        "play_music": _Skill("Plays music from the library."),
    }

    warmed = meanings.warm(skills)

    assert warmed == sum(len(said) for said in meanings.meanings_of(skills).values())
    calls.clear()
    assert meanings.nearest("open my notes", skills)
    assert calls == [], "a request read after the warm embedded the catalogue again"


def test_boot_warms_the_meanings_after_the_embedding_model():
    from interface import server

    source = inspect.getsource(server)
    stage = source[source.index('"semantic_projection"'):]
    stage = stage[: stage.index(")\n", stage.index('("self_condition"'))]
    assert "prewarm_capability_meanings" in stage


def test_capability_warmup_releases_the_encoder_between_bounded_cohorts():
    submissions = []

    def embed(texts):
        submissions.append(texts)
        return np.ones((len(texts), 8), dtype=np.float32)

    meanings = Meanings(embed, embed_query=lambda _text: np.ones(8, dtype=np.float32))
    skills = {str(index): _Skill(f"Capability number {index} has its own description.") for index in range(29)}
    assert meanings.warm(skills) == 29
    assert list(map(len, submissions)) == [12, 12, 5]
    assert meanings.nearest("anything", skills)
    assert len(submissions) == 3


def test_boot_reuses_authored_vectors_but_not_learned_or_runtime_text(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from core.brain import requests_by_meaning
    from core.container import ServiceContainer
    from core.memory import embedding_runtime, static_meaning_cache
    from core.runtime import state_ownership

    calls = []

    class Encoder:
        VECTOR_DIM = 2

        def static_embedding_space(self):
            return {"model": "example", "revision": "one"}

        def embed_batch_by_meaning(self, texts):
            calls.append(list(texts))
            return np.tile([1, 0], (len(texts), 1))

    core = "Reads records about the working environment."
    learned = "A privately recorded request for those records."
    dynamic = "A runtime skill description from this session."
    skills = {
        "reader": SimpleNamespace(description=core, source_kind="core", source_sha256="source-digest"),
        "runtime": SimpleNamespace(description=dynamic, source_kind="runtime", source_sha256="runtime-digest"),
    }
    (tmp_path / "capability_meanings.json").write_text(json.dumps({"reader": [learned]}))
    monkeypatch.setattr(requests_by_meaning, "_SHARED", {})
    monkeypatch.setattr(embedding_runtime, "shared_embedding_runtime_snapshot", lambda: {"engine_live": True})
    monkeypatch.setattr(embedding_runtime, "acquire_shared_embedding_engine", lambda _owner: Encoder())
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    monkeypatch.setattr(static_meaning_cache, "config", SimpleNamespace(paths=SimpleNamespace(data_dir=tmp_path)))
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(lambda *_args, **_kwargs: SimpleNamespace(skills=skills)))

    assert requests_by_meaning.prewarm_capability_meanings()["embedded"] == 3
    assert calls == [[core], [learned, dynamic]]
    record = json.loads((tmp_path / "core-capability-vectors-v1.json").read_text())
    assert len(record["rows"]) == 1
    assert not (tmp_path / "evidence-anchor-vectors-v1.json").exists()

    calls.clear()
    requests_by_meaning._SHARED.clear()
    assert requests_by_meaning.prewarm_capability_meanings()["embedded"] == 3
    assert calls == [[learned, dynamic]]


def test_capability_ranking_cannot_use_hashed_fallback_vectors(monkeypatch, tmp_path):
    from core.brain import requests_by_meaning
    from core.memory import embedding_runtime
    from core.runtime import state_ownership

    class Encoder:
        ready = False

        def embed_batch_by_meaning(self, texts):
            return np.ones((len(texts), 8), dtype=np.float32) if self.ready else None

        def embed_query_by_meaning(self, _text, *, task):
            return np.ones(8, dtype=np.float32) if self.ready else None

        def embed_batch(self, _texts):
            raise AssertionError("hashed catalogue vector")

        def embed_query(self, _text, *, task):
            raise AssertionError("hashed request vector")

    encoder = Encoder()
    monkeypatch.setattr(requests_by_meaning, "_SHARED", {})
    monkeypatch.setattr(embedding_runtime, "shared_embedding_runtime_snapshot", lambda: {"engine_live": True})
    monkeypatch.setattr(embedding_runtime, "acquire_shared_embedding_engine", lambda _owner: encoder)
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    described = {"a": "a valid description of this capability"}
    assert requests_by_meaning.nearest_by_meaning("locate it", described) == []
    encoder.ready = True
    assert requests_by_meaning.nearest_by_meaning("locate it", described) == ["a"]
