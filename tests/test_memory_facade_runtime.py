import asyncio
import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from core.container import ServiceContainer
from core.memory.black_hole import BlackHoleDecodeError, decode_payload
from core.memory.black_hole_vault import BlackHoleVault
from core.memory.memory_facade import MemoryFacade
from core.runtime.atomic_writer import atomic_write_json
from core.skills.memory_ops import MemoryOpsInput, MemoryOpsSkill
from interface.routes.memory import (
    _build_episodic_memory_response,
    api_memory_goals,
    api_memory_semantic,
)


class AsyncCallFixture:
    def __init__(self, return_value=None):
        self.return_value = return_value
        self.calls = []

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.return_value


class MemoryWriteGatewayFixture:
    def __init__(self):
        self.requests = []
        self.quarantines = []

    async def write(self, request):
        self.requests.append(request)
        return SimpleNamespace(
            record_id=f"record-{len(self.requests)}",
            receipt_id=f"receipt-{len(self.requests)}",
            bytes_written=len(request.content.encode("utf-8")),
            schema_version=1,
        )

    async def quarantine(self, record_id, reason):
        self.quarantines.append((record_id, reason))


def install_memory_gateway_fixture(monkeypatch):
    gateway = MemoryWriteGatewayFixture()
    monkeypatch.setattr(
        "core.memory.memory_write_gateway.get_memory_write_gateway",
        lambda: gateway,
    )
    monkeypatch.setattr(
        "core.runtime.action_executor.get_memory_write_gateway",
        lambda: gateway,
    )
    return gateway


def test_memory_facade_ready_requires_actual_memory_backend():
    ServiceContainer.clear()
    try:
        ServiceContainer.register_instance(
            "state_repository",
            SimpleNamespace(is_initialized=lambda: True),
        )
        facade = MemoryFacade()

        assert facade.is_ready() is False

        ServiceContainer.register_instance(
            "vector_memory",
            SimpleNamespace(
                is_ready=lambda: True,
                add_memory=lambda *_args, **_kwargs: True,
                search=lambda *_args, **_kwargs: [],
            ),
        )

        assert facade.is_ready() is True
    finally:
        ServiceContainer.clear()


def test_memory_facade_ready_rejects_unhealthy_memory_backend():
    ServiceContainer.clear()
    try:
        ServiceContainer.register_instance(
            "vector_memory",
            SimpleNamespace(
                is_ready=lambda: False,
                add_memory=lambda *_args, **_kwargs: True,
                search=lambda *_args, **_kwargs: [],
            ),
        )

        assert MemoryFacade().is_ready() is False
    finally:
        ServiceContainer.clear()


@pytest.mark.asyncio
async def test_memory_facade_search_supports_sync_vector_and_graph():
    facade = MemoryFacade()
    facade._vector = SimpleNamespace(
        search_similar=lambda query, limit=5: [
            {"id": "vec-1", "content": f"vector memory about {query}", "metadata": {"source": "vector"}}
        ]
    )
    facade._graph = SimpleNamespace(
        search_knowledge=lambda query, limit=5: [
            {"id": "kg-1", "content": f"graph memory about {query}", "metadata": {"source": "graph"}}
        ]
    )

    results = await facade.search("Bryan", limit=5)

    assert any("vector memory about Bryan" == item["content"] for item in results)
    assert any("graph memory about Bryan" == item["content"] for item in results)


@pytest.mark.asyncio
async def test_facade_search_includes_scoped_current_episodes(monkeypatch):
    from core.memory.episodic_memory import Episode

    facade = MemoryFacade()
    facade._vector = None
    facade._graph = None
    episodes = [Episode(
        episode_id=key, timestamp=time.time(), context="earlier proposal", action="conversation_reply",
        outcome="Use the narrow bridge", source_exchange_id=key,
        source_metadata={"principal_id": principal, "principal_surface": "paired_device"},
        source_authoritative=current,
    ) for key, principal, current in [
        ("own", "paired-device:a", True),
        ("foreign", "paired-device:b", True),
        ("superseded", "paired-device:a", False),
    ]]
    facade._episodic = SimpleNamespace(recall_similar_async=AsyncCallFixture(episodes))
    async def no_gateway(*_args, **_kwargs):
        return []
    monkeypatch.setattr(facade, "_search_gateway_records", no_gateway)
    results = await facade.search("earlier proposal", principal_id="paired-device:a", principal_surface="paired_device")
    assert [item["id"] for item in results] == ["own"]
    assert results[0]["metadata"]["exchange_id"] == "own"
    assert results[0]["content"] == "User: earlier proposal\nAura: Use the narrow bridge"


@pytest.mark.asyncio
async def test_memory_facade_scopes_personal_recall_but_keeps_general_knowledge():
    facade = MemoryFacade()
    facade._vector = SimpleNamespace(
        search_similar=lambda _query, limit=5: [
            {
                "id": "general",
                "content": "Octopuses have distributed neural control.",
                "metadata": {"source": "encyclopedia"},
            },
            {
                "id": "owner",
                "content": "owner private conversation",
                "metadata": {
                    "conversation_lane": True,
                    "principal_id": "bryan",
                    "principal_surface": "owner",
                },
            },
            {
                "id": "paired-a",
                "content": "paired A private conversation",
                "metadata": {
                    "conversation_lane": True,
                    "principal_id": "paired-device:a",
                    "principal_surface": "paired_device",
                },
            },
            {
                "id": "legacy",
                "content": "legacy unbound personal conversation",
                "metadata": {"conversation_lane": True},
            },
            {
                "id": "profile-b",
                "content": "paired B profile preference",
                "metadata": {
                    "user_id": "paired-device:b",
                    "principal_surface": "paired_device",
                    "source": "profile_learning",
                },
            },
        ]
    )

    paired = await facade.search(
        "conversation",
        limit=10,
        principal_id="paired-device:a",
        principal_surface="paired_device",
    )
    assert {item["id"] for item in paired} == {"general", "paired-a"}

    owner = await facade.search(
        "conversation",
        limit=10,
        principal_id="bryan",
        principal_surface="owner",
    )
    assert {item["id"] for item in owner} == {"general", "owner", "legacy"}
    shared = await facade.search("conversation", limit=10, shared_only=True)
    assert {item["id"] for item in shared} == {"general"}



@pytest.mark.asyncio
async def test_conversation_recall_requires_a_matching_transcript_before_ranking():
    facade = MemoryFacade()
    session = "127.0.0.1:00000001:00000003"
    older = "127.0.0.1:00000001:00000002"
    rows = [
        {"id": name, "content": f"recalled fact {name}",
         "metadata": {"conversation_lane": True, "principal_id": "bryan",
                      "principal_surface": "owner", "session_id": origin}}
        for name, origin in (("current", session), ("desktop", older), ("isolated", "another-chat"), ("legacy", ""))
    ]
    rows.append({"id": "shared", "content": "independent knowledge", "metadata": {"source": "encyclopedia"}})
    facade._vector = SimpleNamespace(search_similar=lambda _query, limit: rows[:limit])
    own = {"principal_id": "bryan", "principal_surface": "owner", "conversation_session_id": session}
    exact = await facade.search("recalled fact", limit=10, **own)
    assert {row["id"] for row in exact} == {"current", "shared"}
    continuing = await facade.search("recalled fact", limit=10, desktop_transcript_host="127.0.0.1", **own)
    assert {row["id"] for row in continuing} == {"current", "desktop", "shared"}


@pytest.mark.asyncio
async def test_scoped_memory_search_overfetches_past_foreign_ranked_results():
    observed_limits = []
    foreign = [
        {
            "id": f"foreign-{index}",
            "content": f"foreign private record {index}",
            "metadata": {
                "conversation_lane": True,
                "principal_id": "paired-device:b",
                "principal_surface": "paired_device",
            },
        }
        for index in range(8)
    ]
    own = {
        "id": "own-after-foreign",
        "content": "authorized record behind foreign ranks",
        "metadata": {
            "conversation_lane": True,
            "principal_id": "paired-device:a",
            "principal_surface": "paired_device",
        },
    }

    def _search(_query, limit=5):
        observed_limits.append(limit)
        return (foreign + [own])[:limit]

    facade = MemoryFacade()
    facade._vector = SimpleNamespace(search_similar=_search)
    results = await facade.search(
        "private record",
        limit=1,
        principal_id="paired-device:a",
        principal_surface="paired_device",
    )

    assert observed_limits == [32]
    assert [item["id"] for item in results] == ["own-after-foreign"]


@pytest.mark.asyncio
async def test_memory_facade_search_reads_strict_gateway_records(monkeypatch, tmp_path):
    record_path = tmp_path / "episodic" / "session-pin.json"
    atomic_write_json(
        record_path,
        {
            "content": "Bryan explicitly asked Aura to remember the blue lantern phrase.",
            "metadata": {
                "source": "chat_api",
                "session_memory_pin": True,
                "explicit_memory_request": True,
            },
            "cause": "memory_facade.add_memory",
            "written_at": 12345.0,
        },
        schema_version=1,
        schema_name="memory.episodic",
    )
    monkeypatch.setattr(
        "core.memory.memory_write_gateway.get_memory_write_gateway",
        lambda: SimpleNamespace(root=tmp_path),
    )

    # The gateway record index serves cold searches empty by design (freshness
    # never costs event-loop time). Bind the process-wide index to this root
    # and warm it before searching, mirroring live behavior after boot.
    import core.memory.gateway_record_index as _gri

    monkeypatch.setattr(_gri, "_INDEX", None)
    _index = _gri.get_gateway_record_index(tmp_path)
    _index.search("warmup", limit=1)
    _deadline = time.monotonic() + 5.0
    while not _index._built and time.monotonic() < _deadline:
        await asyncio.sleep(0.01)
    assert _index._built, "gateway record index failed to warm"

    results = await MemoryFacade().search("blue lantern phrase", limit=5)

    assert any("blue lantern phrase" in item["content"] for item in results)
    matched = next(item for item in results if "blue lantern phrase" in item["content"])
    assert matched["metadata"]["session_memory_pin"] is True
    assert matched["metadata"]["verification_state"] == "not_applicable"


@pytest.mark.asyncio
async def test_gateway_recall_ranks_only_records_admitted_to_the_conversation(monkeypatch, tmp_path):
    from core.memory import gateway_record_index as index_module

    scope = {"principal_id": "paired-device:a", "principal_surface": "paired_device"}
    own = {**scope, "session_id": "current", "conversation_lane": True}
    foreign = {**own, "principal_id": "paired-device:b"}
    other_session = {**own, "session_id": "unrelated"}
    probe = {**own, "ephemeral_probe_session": True}

    def seed():
        def record(name, content, metadata):
            atomic_write_json(tmp_path / "episodic" / f"{name}.json", {
                "content": content, "metadata": metadata,
            }, schema_version=1, schema_name="memory.episodic")

        record("own", "The bridge was narrow.", own)
        for i, metadata in enumerate((foreign, other_session, probe) * 12):
            record(f"rival-{i}", "The earlier bridge was on a different route.", metadata)

    await asyncio.to_thread(seed)
    monkeypatch.setattr("core.memory.memory_write_gateway.get_memory_write_gateway", lambda: SimpleNamespace(root=tmp_path))
    monkeypatch.setattr(index_module, "_INDEX", None)
    index = index_module.get_gateway_record_index(tmp_path)
    await asyncio.to_thread(index.resync)
    assert index.search("earlier bridge", limit=1)[0][1].memory_id.startswith("rival-")
    results = await MemoryFacade().search("earlier bridge", limit=1, conversation_session_id="current", **scope)
    assert [item["id"] for item in results] == ["own"]


@pytest.mark.asyncio
async def test_memory_facade_compat_search_accepts_top_k_and_sync(monkeypatch, tmp_path):
    record_path = tmp_path / "episodic" / "compat-pin.json"
    atomic_write_json(
        record_path,
        {
            "content": "Aura should recall the compatibility blue lantern memory.",
            "metadata": {
                "source": "chat_api",
                "session_memory_pin": True,
                "explicit_memory_request": True,
            },
            "cause": "memory_facade.add_memory",
            "written_at": 12346.0,
        },
        schema_version=1,
        schema_name="memory.episodic",
    )
    monkeypatch.setattr(
        "core.memory.memory_write_gateway.get_memory_write_gateway",
        lambda: SimpleNamespace(root=tmp_path),
    )

    # The gateway record index serves cold searches empty by design (freshness
    # never costs event-loop time). Bind the process-wide index to this root
    # and warm it before searching, mirroring live behavior after boot.
    import core.memory.gateway_record_index as _gri

    monkeypatch.setattr(_gri, "_INDEX", None)
    _index = _gri.get_gateway_record_index(tmp_path)
    _index.search("warmup", limit=1)
    _deadline = time.monotonic() + 5.0
    while not _index._built and time.monotonic() < _deadline:
        await asyncio.sleep(0.01)
    assert _index._built, "gateway record index failed to warm"

    facade = MemoryFacade()

    async_results = await facade.search_memories("compatibility blue lantern", top_k=1)
    unified_results = await facade.retrieve_unified_context(
        "compatibility blue lantern",
        top_k=1,
        future_arg_is_ignored=True,
    )
    sync_results = facade.search_sync("compatibility blue lantern", top_k=1)

    assert len(async_results) == 1
    assert len(unified_results) == 1
    assert len(sync_results) == 1
    assert async_results[0]["content"] == sync_results[0]["content"]


@pytest.mark.asyncio
async def test_memory_facade_commit_interaction_supports_sync_vector_and_ledger(monkeypatch):
    monkeypatch.setenv("AURA_STRICT_RUNTIME", "0")
    # These exercise the direct episodic and semantic writes, which is
    # the ungoverned path. It used to be reached by relaxing the global
    # strict flag; it has its own name now, so a test that wants it says
    # so where a reader can see it.
    monkeypatch.setenv("AURA_MEMORY_WRITES_UNGOVERNED", "1")
    facade = MemoryFacade()
    facade._episodic = SimpleNamespace(record_episode_async=AsyncCallFixture(return_value="episode-1"))
    vector_calls = []
    ledger_calls = []
    facade._vector = SimpleNamespace(add_memory=lambda **kwargs: vector_calls.append(kwargs) or True)
    facade._ledger = SimpleNamespace(log_interaction=lambda *args: ledger_calls.append(args))

    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))
        ),
    )

    result = await facade.commit_interaction(
        context="Bryan asked about the story",
        action="conversation_reply",
        outcome="Aura answered from grounded context",
        success=True,
        importance=0.9,
    )

    assert result == "episode-1"
    assert vector_calls
    assert ledger_calls == [("conversation_reply", "Aura answered from grounded context", True)]


@pytest.mark.asyncio
async def test_memory_facade_commit_interaction_writes_semantic_for_user_facing_turn(monkeypatch):
    monkeypatch.setenv("AURA_STRICT_RUNTIME", "0")
    # These exercise the direct episodic and semantic writes, which is
    # the ungoverned path. It used to be reached by relaxing the global
    # strict flag; it has its own name now, so a test that wants it says
    # so where a reader can see it.
    monkeypatch.setenv("AURA_MEMORY_WRITES_UNGOVERNED", "1")
    facade = MemoryFacade()
    facade._episodic = SimpleNamespace(record_episode_async=AsyncCallFixture(return_value="episode-7"))
    semantic_calls = []
    facade._semantic = SimpleNamespace(
        add_memory=lambda text, metadata=None: semantic_calls.append({"text": text, "metadata": metadata}) or True
    )

    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))
        ),
    )

    result = await facade.commit_interaction(
        context="Bryan said his favorite theorem is Noether's theorem.",
        action="conversation_reply",
        outcome="I acknowledged it and will remember it.",
        success=True,
        importance=0.65,
        metadata={"origin": "api", "objective": "Remember Bryan's favorite theorem."},
    )

    assert result == "episode-7"
    assert semantic_calls
    assert "Bryan" in semantic_calls[0]["text"]
    assert semantic_calls[0]["metadata"]["episode_id"] == "episode-7"


@pytest.mark.asyncio
async def test_memory_facade_commit_interaction_defaults_to_gateway(monkeypatch):
    gateway = install_memory_gateway_fixture(monkeypatch)
    facade = MemoryFacade()
    vector_calls = []
    facade._vector = SimpleNamespace(add_memory=lambda **kwargs: vector_calls.append(kwargs) or True)

    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))
        ),
    )

    result = await facade.commit_interaction(
        context="Bryan asked about canonical runtime memory",
        action="conversation_reply",
        outcome="Aura routed memory through the gateway",
        success=True,
        importance=0.9,
    )

    assert result == "record-1"
    assert len(gateway.requests) == 1
    assert gateway.requests[0].cause == "memory_facade.commit_interaction"
    assert "canonical runtime memory" in gateway.requests[0].content
    assert gateway.requests[0].metadata["conversation_turn"] is True
    assert facade.get_status()["last_commit"] is not None
    assert vector_calls == []


@pytest.mark.asyncio
async def test_interaction_needs_a_complete_publication_receipt(monkeypatch):
    gateway = install_memory_gateway_fixture(monkeypatch)
    gateway.write = AsyncCallFixture(return_value=SimpleNamespace(record_id="unconfirmed"))
    facade = MemoryFacade()
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))),
    )

    assert await facade.commit_interaction(
        context="Local work", action="tested", outcome="one observation", success=True,
    ) is None
    assert facade.get_status()["last_commit"] is None


@pytest.mark.asyncio
async def test_api_memory_semantic_reads_semantic_store(monkeypatch):
    class _FakeSemanticStore:
        def get(self, _ids=None, limit=None, include=None):
            return {
                "ids": ["mem-1"],
                "documents": ["Bryan likes Noether's theorem."],
                "metadatas": [{"source": "memory_ops"}],
            }

    monkeypatch.setattr(
        "interface.routes.memory.ServiceContainer.get",
        staticmethod(lambda name, default=None: _FakeSemanticStore() if name == "semantic_memory" else default),
    )

    response = await api_memory_semantic(limit=10, offset=0, _=None, __=None)
    payload = json.loads(response.body)

    assert payload["items"][0]["content"] == "Bryan likes Noether's theorem."
    assert payload["items"][0]["metadata"]["source"] == "memory_ops"


@pytest.mark.asyncio
async def test_api_memory_semantic_reports_degraded_backend_failure(monkeypatch):
    class _FailingSemanticStore:
        def __init__(self):
            self.called = False

        def get(self, _ids=None, limit=None, include=None):
            self.called = True
            raise RuntimeError("semantic store unavailable")

    store = _FailingSemanticStore()
    monkeypatch.setattr(
        "interface.routes.memory.ServiceContainer.get",
        staticmethod(lambda name, default=None: store if name == "semantic_memory" else default),
    )

    response = await api_memory_semantic(limit=10, offset=0, _=None, __=None)
    payload = json.loads(response.body)

    assert store.called is True
    assert payload["items"] == []
    assert payload["degraded"] is True
    assert "Semantic memory failed" in payload["degradation_reasons"]


@pytest.mark.asyncio
async def test_api_memory_episodic_reports_degraded_recall_failure(monkeypatch):
    class _FailingMemoryManager:
        def __init__(self):
            self.called = False

        async def recall(self, *_args, **_kwargs):
            self.called = True
            raise RuntimeError("episodic recall unavailable")

    manager = _FailingMemoryManager()

    def _get_service(name, default=None):
        if name == "memory_manager":
            return manager
        return default

    monkeypatch.setattr(
        "interface.routes.memory.ServiceContainer.get",
        staticmethod(_get_service),
    )

    response = await _build_episodic_memory_response(limit=10, offset=0)
    payload = json.loads(response.body)

    assert manager.called is True
    assert payload["items"] == []
    assert payload["degraded"] is True
    assert "Memory manager recall failed" in payload["degradation_reasons"]


@pytest.mark.asyncio
async def test_api_memory_goals_prefers_canonical_goal_engine(monkeypatch):
    fake_goal_engine = SimpleNamespace(
        build_snapshot=lambda limit, include_external=True: {
            "items": [
                {
                    "id": "goal-1",
                    "objective": "Keep the runtime stable.",
                    "status": "in_progress",
                    "horizon": "short_term",
                    "source": "goal_engine",
                },
                {
                    "id": "goal-2",
                    "objective": "Preserve long-term planner continuity.",
                    "status": "completed",
                    "horizon": "long_term",
                    "source": "strategic_planner",
                },
            ],
            "summary": {"active_count": 1, "completed_count": 1},
        }
    )

    monkeypatch.setattr(
        "interface.routes.memory.ServiceContainer.get",
        staticmethod(lambda name, default=None: fake_goal_engine if name == "goal_engine" else default),
    )

    response = await api_memory_goals(limit=10, _=None)
    payload = json.loads(response.body)

    assert payload["summary"]["active_count"] == 1
    assert payload["summary"]["completed_count"] == 1
    assert payload["items"][0]["source"] == "goal_engine"


@pytest.mark.asyncio
async def test_api_memory_goals_reports_degraded_planner_failure(monkeypatch):
    class _FailingPlannerStore:
        def __init__(self):
            self.called = False

        def get_active_projects(self):
            self.called = True
            raise RuntimeError("planner store unavailable")

    planner_store = _FailingPlannerStore()
    planner = SimpleNamespace(store=planner_store)

    monkeypatch.setattr(
        "interface.routes.memory.ServiceContainer.get",
        staticmethod(lambda name, default=None: planner if name == "strategic_planner" else default),
    )

    response = await api_memory_goals(limit=10, _=None)
    payload = json.loads(response.body)

    assert planner_store.called is True
    assert payload["degraded"] is True
    assert "Strategic planner goals failed" in payload["degradation_reasons"]
    assert payload["summary"]["active_count"] == 0


def test_black_hole_vault_get_prefers_most_recent_items_when_limited():
    vault = BlackHoleVault.__new__(BlackHoleVault)
    vault.memories = [
        {"created": 1, "text": "oldest", "metadata": {"rank": 1}},
        {"created": 2, "text": "older", "metadata": {"rank": 2}},
        {"created": 3, "text": "newer", "metadata": {"rank": 3}},
        {"created": 4, "text": "newest", "metadata": {"rank": 4}},
    ]

    payload = BlackHoleVault.get(vault, None, limit=2)

    assert payload["ids"] == ["3", "4"]
    assert payload["documents"] == ["newer", "newest"]


def test_black_hole_vault_delete_memories_supports_episode_metadata(monkeypatch):
    vault = BlackHoleVault.__new__(BlackHoleVault)
    vault.memories = [
        {"created": 1, "text": "keep", "metadata": {"episode_id": "keep"}},
        {"created": 2, "text": "drop-a", "metadata": {"episode_id": "drop-a"}},
        {"created": 3, "text": "drop-b", "metadata": {"episode_id": "drop-b"}},
    ]
    vault._dirty = False
    saves = []
    monkeypatch.setattr(vault, "_ensure_ready", lambda **_: True)
    monkeypatch.setattr(vault, "_save_vault", lambda: saves.append(True))

    deleted = BlackHoleVault.delete_memories(
        vault,
        filter_metadata={"episode_id": ["drop-a", "drop-b"]},
    )

    assert deleted == 2
    assert [memory["text"] for memory in vault.memories] == ["keep"]
    assert vault._dirty is True
    assert saves == [True]


def test_black_hole_strict_decode_raises_without_runtime_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.memory import black_hole

    degradations = []
    monkeypatch.setattr(black_hole, "record_degradation", lambda *args, **kwargs: degradations.append(args))

    assert decode_payload("not-valid-ciphertext", "active-test-key") == ""
    assert degradations == []

    with pytest.raises(BlackHoleDecodeError):
        decode_payload("not-valid-ciphertext", "active-test-key", strict=True)

    assert degradations == []


def test_black_hole_vault_recovers_an_encrypted_record_after_rejected_key_admission(tmp_path, monkeypatch) -> None:
    import base64

    from core.memory import black_hole_vault
    from core.memory.black_hole import encode_payload

    matching_key = b"m" * 32

    class Recovery:
        derived_key = None
        candidate = b"x" * 32

        async def initialize(self, *, allow_provision, admit_key):
            assert not allow_provision
            if await admit_key(self.candidate):
                self.derived_key = self.candidate
                return True
            return False

        def get_key_string(self):
            return base64.b64encode(self.derived_key).decode("ascii")

    keys = Recovery()
    monkeypatch.setattr(black_hole_vault, "HorcruxManager", lambda **_: keys)
    path = tmp_path / "event_horizon.json"
    ciphertext = encode_payload('[{"id":"retained","text":"Checked years ago."}]',
                                base64.b64encode(matching_key).decode("ascii"))["encoded"]
    path.write_text(ciphertext, encoding="utf-8")
    vault = BlackHoleVault(str(tmp_path))

    assert not vault.add_memory("new observation")
    with pytest.raises(RuntimeError, match="no admitted key"):
        vault.clear()
    assert vault.get_stats()["status"] == "unavailable"
    assert keys.derived_key is None and path.read_text(encoding="utf-8") == ciphertext

    keys.candidate = matching_key
    assert asyncio.run(vault.initialize())
    assert vault.get_stats()["status"] == "active"
    assert vault.get("retained")["text"] == "Checked years ago."
    assert path.read_text(encoding="utf-8") == ciphertext


@pytest.mark.asyncio
async def test_memory_ops_core_append_writes_to_block(tmp_path, monkeypatch):
    monkeypatch.setattr("core.config.config.paths", SimpleNamespace(base_dir=str(tmp_path), home_dir=tmp_path, data_dir=tmp_path))
    skill = MemoryOpsSkill()

    result = await skill.execute(
        MemoryOpsInput(action="core_append", block="user", content="verification_codename: glass orchard"),
        {},
    )

    assert result["ok"] is True
    assert "user" in result["summary"]
    block_text = (skill.mem_fs_dir / "user.txt").read_text()
    assert "verification_codename: glass orchard" in block_text
    assert result["effect_verified"] is True
    assert result["block"] == "user"
    assert result["sha256"] == hashlib.sha256(block_text.encode("utf-8")).hexdigest()
    assert result["criteria_results"]["core memory appended"] is True


@pytest.mark.asyncio
async def test_memory_ops_archival_search_uses_facade():
    skill = MemoryOpsSkill.__new__(MemoryOpsSkill)
    search_memories = AsyncCallFixture(return_value=[
        {"score": 0.95, "content": "glass orchard"},
    ])
    memory_facade = SimpleNamespace(
        search_memories=search_memories
    )

    result = await skill.execute(
        {"action": "archival_search", "query": "verification codename"},
        {"memory_facade": memory_facade},
    )

    assert result["ok"] is True
    assert any("glass orchard" in r for r in result["results"])
    assert search_memories.calls == [(("verification codename",), {"limit": 5})]


@pytest.mark.asyncio
async def test_memory_ops_remember_alias_uses_archival_insert(tmp_path, monkeypatch):
    monkeypatch.setattr("core.config.config.paths", SimpleNamespace(base_dir=str(tmp_path), home_dir=tmp_path, data_dir=tmp_path))
    gateway = install_memory_gateway_fixture(monkeypatch)
    skill = MemoryOpsSkill()
    facade = MemoryFacade()
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))
        ),
    )

    result = await skill.execute(
        {
            "action": "remember",
            "content": "Remember for future sessions that my verification codename is glass orchard.",
        },
        {"memory_facade": facade},
    )

    assert result["ok"] is True
    assert result["summary"] == "Committed to archival storage."
    assert result["effect_verified"] is True
    assert result["record_id"] == "record-1"
    assert result["memory_receipt_id"] == "receipt-1"
    assert result["bytes_written"] > 0
    assert result["criteria_results"]["archival memory stored"] is True
    assert len(gateway.requests) == 1
    assert gateway.requests[0].content == "Remember for future sessions that my verification codename is glass orchard."
    assert gateway.requests[0].metadata["source"] == "archival_insert"
    assert "provenance" in gateway.requests[0].metadata


@pytest.mark.asyncio
async def test_memory_ops_recall_alias_uses_facade_search(tmp_path, monkeypatch):
    monkeypatch.setattr("core.config.config.paths", SimpleNamespace(base_dir=str(tmp_path), home_dir=tmp_path, data_dir=tmp_path))
    skill = MemoryOpsSkill()
    search = AsyncCallFixture(return_value=[
        {"score": 0.95, "content": "glass orchard"},
    ])

    result = await skill.execute(
        {"action": "recall", "query": "verification codename"},
        {"memory_facade": SimpleNamespace(search=search)},
    )

    assert result["ok"] is True
    assert any("glass orchard" in item for item in result["results"])
    assert search.calls == [(("verification codename",), {"limit": 5})]


@pytest.mark.asyncio
async def test_memory_facade_add_memory_records_rejection_reason(monkeypatch):
    facade = MemoryFacade()

    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(False, "substrate_blocked:neurochemical_cortisol_crisis"))
        ),
    )

    ok = await facade.add_memory(
        "Remember that my verification codename is glass orchard.",
        metadata={"origin": "user", "explicit_memory_request": True},
    )

    assert ok is False
    assert facade._last_add_memory_status["reason"] == "substrate_blocked:neurochemical_cortisol_crisis"


@pytest.mark.asyncio
async def test_memory_facade_add_memory_treats_none_returning_vector_backend_as_success(monkeypatch):
    monkeypatch.setenv("AURA_STRICT_RUNTIME", "0")
    # These exercise the direct episodic and semantic writes, which is
    # the ungoverned path. It used to be reached by relaxing the global
    # strict flag; it has its own name now, so a test that wants it says
    # so where a reader can see it.
    monkeypatch.setenv("AURA_MEMORY_WRITES_UNGOVERNED", "1")
    facade = MemoryFacade()
    vector_calls = []
    facade._vector = SimpleNamespace(add_memory=lambda text, metadata=None: vector_calls.append((text, metadata)))

    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))
        ),
    )

    ok = await facade.add_memory(
        "Remember that my verification codename is glass orchard.",
        metadata={"origin": "user", "explicit_memory_request": True},
    )

    assert ok is True
    assert vector_calls
    assert facade._last_add_memory_status["reason"] == "stored_via_vector"


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "outcome"), [("remember", False), ("add_memory", False), ("remember", None)])
async def test_semantic_memory_acknowledges_the_backend_disposition(monkeypatch, method, outcome):
    monkeypatch.setenv("AURA_STRICT_RUNTIME", "0")
    monkeypatch.setenv("AURA_MEMORY_WRITES_UNGOVERNED", "1")
    facade = MemoryFacade()
    writer = AsyncCallFixture(return_value=outcome)
    facade._semantic = SimpleNamespace(**{method: writer})
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))),
    )

    ok = await facade.add_memory(
        "Keep the measured spool length in the workshop record.",
        metadata={"origin": "user", "explicit_memory_request": True},
    )

    assert len(writer.calls) == 1
    assert ok is (outcome is None)
    assert facade.last_add_memory_status()["reason"] == (
        f"stored_via_semantic.{method}" if outcome is None else "semantic_backend_returned_false"
    )


@pytest.mark.asyncio
async def test_memory_facade_add_memory_degrades_open_for_legacy_non_user_writes(monkeypatch):
    monkeypatch.setenv("AURA_STRICT_RUNTIME", "0")
    # These exercise the direct episodic and semantic writes, which is
    # the ungoverned path. It used to be reached by relaxing the global
    # strict flag; it has its own name now, so a test that wants it says
    # so where a reader can see it.
    monkeypatch.setenv("AURA_MEMORY_WRITES_UNGOVERNED", "1")
    facade = MemoryFacade()
    vector_calls = []
    facade._vector = SimpleNamespace(add_memory=lambda text, metadata=None: vector_calls.append((text, metadata)) or True)

    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(False, "self_model_required"))
        ),
    )

    ok = await facade.add_memory(
        "Journal line",
        metadata={"type": "narrative_journal", "timestamp": 10.0},
    )

    assert ok is True
    assert vector_calls
    assert facade._last_add_memory_status["reason"] == "stored_via_vector"


@pytest.mark.asyncio
async def test_memory_facade_add_memory_defaults_to_gateway(monkeypatch):
    gateway = install_memory_gateway_fixture(monkeypatch)
    facade = MemoryFacade()
    vector_calls = []
    facade._vector = SimpleNamespace(add_memory=lambda text, metadata=None: vector_calls.append((text, metadata)) or True)

    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))
        ),
    )

    ok = await facade.add_memory(
        "Remember that my verification codename is glass orchard.",
        metadata={"origin": "user", "explicit_memory_request": True},
    )

    assert ok is True
    assert facade._last_add_memory_status["reason"] == "stored_via_gateway"
    assert facade._last_add_memory_status["record_id"] == "record-1"
    assert facade._last_add_memory_status["receipt_id"] == "receipt-1"
    assert facade._last_add_memory_status["bytes_written"] > 0
    assert len(gateway.requests) == 1
    assert gateway.requests[0].cause == "memory_facade.add_memory"
    assert vector_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledgement", [
    None,
    SimpleNamespace(record_id="record", receipt_id="", bytes_written=4, schema_version=1),
    SimpleNamespace(record_id="record", receipt_id="receipt", bytes_written=True, schema_version=1),
])
async def test_archival_write_requires_the_complete_gateway_receipt(monkeypatch, acknowledgement):
    gateway = install_memory_gateway_fixture(monkeypatch)
    gateway.write = AsyncCallFixture(return_value=acknowledgement)
    facade = MemoryFacade()
    vector_calls = []
    facade._vector = SimpleNamespace(add_memory=lambda *args: vector_calls.append(args))
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(True, "ok")),
        ),
    )

    skill = MemoryOpsSkill.__new__(MemoryOpsSkill)
    result = await skill.execute(
        {"action": "archival_insert", "content": "A record with no publication confirmation."},
        {"memory_facade": facade, "origin": "user"},
    )

    assert result["ok"] is False
    assert "gateway_confirmation_missing" in result["error"]
    assert not vector_calls


def test_memory_facade_treats_session_memory_pin_as_user_facing_source():
    facade = MemoryFacade()

    assert (
        facade._resolve_memory_write_source(
            {"source": "session_memory_pin", "explicit_memory_request": True}
        )
        == "session_memory_pin"
    )


@pytest.mark.asyncio
async def test_memory_ops_archival_insert_calls_gateway(monkeypatch):
    gateway = install_memory_gateway_fixture(monkeypatch)
    skill = MemoryOpsSkill.__new__(MemoryOpsSkill)
    memory_facade = MemoryFacade()
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))
        ),
    )

    result = await skill.execute(
        {
            "action": "archival_insert",
            "content": "My verification codename is glass orchard.",
        },
        {"memory_facade": memory_facade},
    )

    assert result["ok"] is True
    assert result["summary"] == "Committed to archival storage."
    assert result["effect_verified"] is True
    assert result["record_id"] == "record-1"
    assert result["memory_receipt_id"] == "receipt-1"
    assert len(gateway.requests) == 1
    assert gateway.requests[0].content == "My verification codename is glass orchard."
    assert gateway.requests[0].metadata["source"] == "archival_insert"
    assert "provenance" in gateway.requests[0].metadata


@pytest.mark.asyncio
async def test_archival_insert_keeps_its_acknowledgement_when_another_write_finishes(monkeypatch):
    gateway = install_memory_gateway_fixture(monkeypatch)
    facade = MemoryFacade()
    own_write = facade.add_memory_result
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(approve_memory_write=AsyncCallFixture(return_value=(True, "ok"))),
    )

    async def writing(text, metadata=None):
        issued = await own_write(text, metadata)
        await own_write("A later independent memory.", metadata)
        return issued

    monkeypatch.setattr(facade, "add_memory_result", writing)
    skill = MemoryOpsSkill.__new__(MemoryOpsSkill)
    result = await skill.execute(
        {"action": "archival_insert", "content": "Original archival request."},
        {"memory_facade": facade, "origin": "user"},
    )
    assert len(gateway.requests) == 2
    assert facade.last_add_memory_status()["record_id"] == "record-2"
    assert result["effect_verified"] and result["record_id"] == "record-1" and result["memory_receipt_id"] == "receipt-1"
    assert result["bytes_written"] == len(gateway.requests[0].content.encode())


@pytest.mark.asyncio
async def test_memory_ops_archival_insert_rejects_backend_false_acknowledgement():
    skill = MemoryOpsSkill.__new__(MemoryOpsSkill)
    facade = SimpleNamespace(
        add_memory=AsyncCallFixture(return_value=False),
        last_add_memory_status=lambda: {
            "ok": False,
            "reason": "vector_backend_returned_false",
            "backend": "vector",
        },
    )

    result = await skill.execute(
        {"action": "archival_insert", "content": "Do not claim this was stored."},
        {"memory_facade": facade, "origin": "user"},
    )

    assert result["ok"] is False
    assert "vector_backend_returned_false" in result["error"]


def test_gateway_index_refresh_parses_in_bounded_passes(tmp_path, monkeypatch):
    """GIL discipline: a cold refresh parses at most MAX_PARSE_PER_PASS files
    per pass (top Jul 8 stall fingerprint was this refresher monopolizing the
    GIL); the cache carries across passes until the view is complete."""
    import json as _json

    from core.memory.gateway_record_index import GatewayRecordIndex

    root = tmp_path / "records"
    sub = root / "bucket"
    sub.mkdir(parents=True)
    total = 30
    for i in range(total):
        (sub / f"r{i:03d}.json").write_text(
            _json.dumps({"payload": {"content": f"record {i}", "metadata": {}}}),
            encoding="utf-8",
        )

    index = GatewayRecordIndex(root)
    monkeypatch.setattr(GatewayRecordIndex, "MAX_PARSE_PER_PASS", 10)
    monkeypatch.setattr(GatewayRecordIndex, "PARSE_YIELD_S", 0.0)

    index._refresh_running.acquire()
    index._do_refresh()
    first_pass = len(index._entries)
    assert first_pass == 10, "cold pass must stop at the parse budget"

    for _ in range(3):
        index._refresh_running.acquire()
        index._do_refresh()
    assert len(index._entries) == total, "later passes complete the view via the cache"


@pytest.mark.asyncio
async def test_episode_admission_precedes_the_archive_candidate_cut(tmp_path, monkeypatch):
    from core.memory import gateway_record_index
    from core.memory.episodic_memory import EpisodicMemory
    from core.memory.memory_write_gateway import ConcreteMemoryWriteGateway
    from core.runtime.gateways import MemoryWriteRequest

    if not gateway_record_index.GatewayRecordArchive.SUPPORTED:
        pytest.skip("SQLite lacks deletable contentless FTS")
    gateway = ConcreteMemoryWriteGateway(
        root=tmp_path / "records", governance_decide=lambda **_: {"approved": True, "receipt_id": "consent-test"},
    )
    monkeypatch.setattr(gateway_record_index, "_INDEX", None)
    monkeypatch.setattr(gateway_record_index.GatewayRecordIndex, "MAX_ENTRIES", 2)
    monkeypatch.setattr(gateway_record_index.GatewayRecordArchive, "READ_SECONDS", 1.5)
    monkeypatch.setattr("core.memory.memory_write_gateway.get_memory_write_gateway", lambda: gateway)
    memory = EpisodicMemory(db_path=str(tmp_path / "episodes.sqlite"))
    memory._use_gateway_records = True

    async def remember(identity, admitted):
        return await gateway.write(MemoryWriteRequest(
            content="glacier sediment", cause="memory_facade.commit_interaction",
            metadata={"record_id": identity, "work": "current" if admitted else "other",
                      "context": "glacier sediment", "action": "read", "outcome": "retained"},
        ))

    await remember("older-allowed", True)
    for ordinal in range(34):
        await remember(f"other-{ordinal}", False)

    index = gateway_record_index.get_gateway_record_index(gateway.root)
    await asyncio.to_thread(index.resync)
    assert not any(entry.memory_id == "older-allowed" for _, entry in index.search("glacier sediment"))

    def admitted(episode):
        return episode.source_metadata["work"] == "current"

    [match] = await memory.recall_similar_admitted_async("glacier sediment", 1, admitted)
    assert match.episode_id == "older-allowed"
    assert match.source_metadata["memory_write_receipt_id"].startswith("memwr-")


@pytest.mark.asyncio
async def test_recent_interactions_read_canonical_receipts_inside_the_admitted_transcript(tmp_path, monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.memory import gateway_record_index as index_module
    from core.memory.memory_write_gateway import ConcreteMemoryWriteGateway

    gateway = ConcreteMemoryWriteGateway(
        root=tmp_path, governance_decide=lambda **_: {"approved": True, "receipt_id": "consent-test"},
    )
    monkeypatch.setattr(index_module, "_INDEX", None)
    monkeypatch.setattr("core.memory.memory_write_gateway.get_memory_write_gateway", lambda: gateway)
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(approve_memory_write=AsyncCallFixture((True, "ok"))),
    )
    facade = MemoryFacade()
    monkeypatch.setattr(facade, "_extract_and_track_entity_mentions", lambda *_: None)
    monkeypatch.setattr(facade, "_detect_relational_significance", lambda *_: 1.0)

    import numpy as np

    from core.memory import context_at_encoding

    field = [0.5, -0.25, 0.125, 0.75]
    monkeypatch.setattr(context_at_encoding, "context_now", lambda: np.asarray(field))

    async def record(scope, context):
        with bind_shared_past_scope(scope):
            return await facade.commit_interaction(
                context=context, action="conversation_reply", outcome="I heard you.", success=True,
                metadata={"conversation_turn": True, "session_id": "adversely-rewritten", "context": "rewrite"},
            )

    old = SharedPastScope("127.0.0.1:aaaaaaaa:aaaaaaaa", "local-owner", "owner", desktop_continuity=True)
    new = SharedPastScope("127.0.0.1:bbbbbbbb:bbbbbbbb", "local-owner", "owner", desktop_continuity=True)
    other = SharedPastScope("independent-chat", "local-owner", "owner")
    foreign = SharedPastScope(new.session_id, "another-principal", "paired")
    kept = await record(old, "A measured observation about a surviving project.")
    await record(other, "Unrelated conversation.")
    await record(foreign, "A different person's conversation.")

    await asyncio.to_thread(index_module.get_gateway_record_index(tmp_path).resync)
    with bind_shared_past_scope(new):
        [episode] = (await facade.get_hot_memory(limit=1))["recent_episodes"]
        assert context_at_encoding.decode(episode.source_metadata[context_at_encoding.CONTEXT_KEY]).tolist() == field
        assert episode.context == "A measured observation about a surviving project."
        assert episode.episode_id == kept
        assert episode.source_session_id == old.session_id
        assert "User: A measured observation" in episode.to_retrieval_text()
        assert "Aura: I heard you." in episode.to_retrieval_text()
    with bind_shared_past_scope(other):
        [episode] = (await facade.get_hot_memory(limit=1))["recent_episodes"]
        assert episode.context == "Unrelated conversation."
    assert not (await facade.get_hot_memory(limit=10))["recent_episodes"]


@pytest.mark.asyncio
async def test_gateway_interactions_replay_into_episodic_recall_with_current_receipts(tmp_path, monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.memory import episodic_memory, gateway_record_index
    from core.memory.memory_write_gateway import ConcreteMemoryWriteGateway

    gateway = ConcreteMemoryWriteGateway(
        root=tmp_path / "records", governance_decide=lambda **_: {"approved": True, "receipt_id": "consent-test"},
    )
    monkeypatch.setattr(gateway_record_index, "_INDEX", None)
    monkeypatch.setattr(episodic_memory, "_instance", None)
    monkeypatch.setattr(episodic_memory, "config", SimpleNamespace(paths=SimpleNamespace(home_dir=tmp_path)))
    monkeypatch.setattr("core.memory.memory_write_gateway.get_memory_write_gateway", lambda: gateway)
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(approve_memory_write=AsyncCallFixture((True, "ok"))),
    )
    facade = MemoryFacade()
    monkeypatch.setattr(facade, "_extract_and_track_entity_mentions", lambda *_: None)
    monkeypatch.setattr(facade, "_detect_relational_significance", lambda *_: 1.0)
    mine = SharedPastScope("first-work", "local-owner", "owner")
    other = SharedPastScope("second-work", "local-owner", "owner")

    async def record(scope, observation):
        with bind_shared_past_scope(scope):
            return await facade.commit_interaction(
                context=observation, action="conversation_reply", outcome="The work record was checked.", success=True,
                metadata={"memory_write_receipt_id": "untrusted-metadata", "record_id": scope.session_id},
            )

    record_id = await record(mine, "Glacier history from the old edition")
    await record(other, "Glacier history from a different conversation")
    assert await facade.commit_interaction(
        context="A private calibration", action="take_observation", outcome="The value became stable", success=True,
        metadata={"session_id": "legacy-session"},
    )
    current = episodic_memory.get_episodic_memory()

    async def episode_in(memory, scope):
        with bind_shared_past_scope(scope):
            [recent] = await memory.recall_recent_async(limit=1)
            [matching] = await memory.recall_similar_async("glacier history", limit=1)
            facade._episodic = memory
            [completed] = await facade.pattern_complete(["history", "glacier"], limit=1)
            assert recent == matching == completed
            return recent

    first = await episode_in(current, mine)
    assert first.episode_id == record_id
    assert first.source_metadata["memory_write_receipt_id"].startswith("memwr-")
    assert first.full_description.startswith("User: Glacier history from the old edition")
    assert not await current.recall_similar_async("glacier history")
    assert not await current.recall_similar_async("private calibration")
    assert not await current.recall_recent_async()
    assert current._fetch_by_ids([record_id]) == []

    if gateway_record_index.GatewayRecordArchive.SUPPORTED:
        # A fresh process must be able to rehydrate the old receipt even when
        # another conversation and later private work have displaced it.
        with monkeypatch.context() as patch:
            patch.setattr(gateway_record_index.GatewayRecordIndex, "MAX_ENTRIES", 1)
            patch.setattr(gateway_record_index, "_INDEX", None)
            archived = gateway_record_index.get_gateway_record_index(gateway.root)
            await asyncio.to_thread(archived.resync)
            assert not archived.search("glacier", limit=1)
            with bind_shared_past_scope(mine):
                assert await current.recall_similar_async("glacier history", limit=1) == [first]
                facade._episodic = current
                assert await facade.pattern_complete(["history", "glacier"], limit=1) == [first]
                assert not await facade.pattern_complete(["glaci"], limit=1)
            with bind_shared_past_scope(other):
                [that_work] = await facade.pattern_complete(["history", "glacier"], limit=1)
                assert that_work.source_session_id == other.session_id

    # Rebuild both readers from the durable owner and replay the same episode.
    monkeypatch.setattr(gateway_record_index, "_INDEX", None)
    monkeypatch.setattr(episodic_memory, "_instance", None)
    index = gateway_record_index.get_gateway_record_index(gateway.root)
    await asyncio.to_thread(index.resync)
    restarted = episodic_memory.get_episodic_memory()
    assert await episode_in(restarted, mine) == first

    assert await record(mine, "Glacier history from the revised edition") == record_id
    second = await episode_in(restarted, mine)
    assert second.context.endswith("revised edition")
    assert second.source_metadata["memory_write_receipt_id"] != first.source_metadata["memory_write_receipt_id"]
    await gateway.quarantine(record_id, "withdrew custody")
    with bind_shared_past_scope(mine):
        assert not await restarted.recall_recent_async()
        assert not await restarted.recall_similar_async("glacier history")
        assert not await facade.pattern_complete("glacier history")
    assert (await episode_in(restarted, other)).context.endswith("different conversation")


@pytest.mark.asyncio
async def test_legacy_query_reads_committed_records_with_exact_metadata_and_custody(tmp_path, monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.memory import gateway_record_index as index_module
    from core.memory.memory_write_gateway import ConcreteMemoryWriteGateway

    gateway = ConcreteMemoryWriteGateway(
        root=tmp_path, governance_decide=lambda **_: {"approved": True, "receipt_id": "journal-consent"},
    )
    monkeypatch.setattr(index_module, "_INDEX", None)
    monkeypatch.setattr("core.memory.memory_write_gateway.get_memory_write_gateway", lambda: gateway)
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(approve_memory_write=AsyncCallFixture((True, "ok"))),
    )
    scope = SharedPastScope("garden-chat", "owner", "owner")
    own = {"type": "narrative_journal", "conversation_turn": True, "session_id": scope.session_id,
           "principal_id": scope.principal_id, "principal_surface": scope.principal_surface}
    facade = MemoryFacade()
    facade._vector = SimpleNamespace(_store=[
        {"id": "legacy", "text": "The fern grew a new leaf.", "metadata": {**own, "timestamp": 5.0}},
        {"id": "unrelated", "text": "Different chat.", "metadata": {**own, "session_id": "other", "timestamp": 40.0}},
    ])
    foreign = SharedPastScope(scope.session_id, "guest", "paired_device")
    with bind_shared_past_scope(foreign):
        # Durable custody follows the admitted turn even if payload claims the owner's scope.
        assert await facade.add_memory(
            "Foreign fern entry.", {**own, "record_id": "foreign", "timestamp": 30.0},
        )
        [record] = await facade.query_memory("type:narrative_journal", limit=5)
        assert record["id"] == "foreign"
        assert record["metadata"]["principal_id"] == foreign.principal_id
        assert record["metadata"]["principal_surface"] == foreign.principal_surface
    with bind_shared_past_scope(scope):
        assert await facade.add_memory(
            "Watered the fern.", {
                "type": "narrative_journal", "conversation_turn": True, "record_id": "kept", "timestamp": 10.0,
            },
        )
        assert await facade.add_memory(
            "Narrative journal is mentioned here.", {
                **own, "record_id": "wrong-type", "type": "narrative_journal_note", "timestamp": 20.0,
            },
        )
        assert [row["id"] for row in await facade.query_memory("type:narrative_journal", limit=1)] == ["kept"]
        assert [row["id"] for row in await facade.query_memory("type:narrative_journal", limit=5)] == ["kept", "legacy"]
        assert [row["id"] for row in await facade.query_memory("watered the fern", limit=5)] == ["kept"]
    assert await facade.query_memory("type:narrative_journal", limit=5) == []


@pytest.mark.asyncio
async def test_memory_query_fills_open_slots_from_admitted_legacy_stores(monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    scope = SharedPastScope("garden", "owner", "owner")

    def row(identity, at, *, principal="owner"):
        return {"id": identity, "content": f"Fern observation {identity}", "metadata": {
            "timestamp": at, "principal_id": principal, "principal_surface": "owner", "session_id": "garden",
        }}

    facade = MemoryFacade()
    monkeypatch.setattr(facade, "_search_gateway_records", AsyncCallFixture([row("committed", 40)]))
    facade._vector = SimpleNamespace(search_similar=lambda _query, *, limit: [row("vector", 30)])
    facade._semantic = SimpleNamespace(search_memories=lambda _query, limit: [
        row("semantic", 20), row("semantic", 80, principal="visitor"), row("committed", 120),
    ])
    facade._cold = SimpleNamespace(search=lambda _query, limit: [row("archive", 10)])
    with bind_shared_past_scope(scope):
        assert [entry["id"] for entry in await facade.query_memory("fern", limit=4)] == [
            "committed", "vector", "semantic", "archive",
        ]
        assert [entry["metadata"]["timestamp"] for entry in await facade.query_memory("fern", limit=4)] == [40, 30, 20, 10]


@pytest.mark.asyncio
async def test_facade_does_not_deliver_episode_text_from_its_stale_vector_copy(monkeypatch):
    facade = MemoryFacade()
    stale = {"id": "old-vector", "content": "Superseded answer",
             "metadata": {"type": "episode", "episode_id": "previous"}}
    facade._vector = SimpleNamespace(search_similar=lambda *args, **kwargs: [stale])
    facade._episodic = SimpleNamespace(recall_similar_async=AsyncCallFixture([
        SimpleNamespace(episode_id="current", full_description="Current authoritative answer"),
    ]))
    monkeypatch.setattr(facade, "_search_gateway_records", AsyncCallFixture([]))
    monkeypatch.setattr(facade, "_search_gateway_records_sync", lambda *args, **kwargs: [])

    assert [item["id"] for item in await facade.search("answer")] == ["current"]
    assert facade.search_sync("answer") == []



@pytest.mark.asyncio
async def test_a_failed_gateway_write_does_not_advance_facade_commit_evidence(monkeypatch):
    facade = MemoryFacade()
    started, resume = asyncio.Event(), asyncio.Event()

    async def refuse(_request):
        started.set()
        await resume.wait()
        raise PermissionError("unavailable")

    monkeypatch.setattr(
        "core.memory.memory_write_gateway.get_memory_write_gateway",
        lambda: SimpleNamespace(write=refuse),
    )
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_args, **_kwargs: SimpleNamespace(
            approve_memory_write=AsyncCallFixture(return_value=(True, "ok")),
        ),
    )
    attempt = asyncio.create_task(facade.commit_interaction(
        context="A test interaction", action="conversation_reply", outcome="An answer", success=True,
    ))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    assert facade.get_status()["last_commit"] is None
    resume.set()
    with pytest.raises(RuntimeError, match="memory write blocked"):
        await attempt
    assert facade.get_status()["last_commit"] is None


def test_old_conversation_reply_needs_its_transcript_even_without_a_marker():
    from core.conversation.transcript_scope import recall_matches_transcript

    assert not recall_matches_transcript({"action": "conversation_reply"}, "other-transcript")
    old = {"action": "conversation_reply", "session_id": "original"}
    assert recall_matches_transcript(old, "original")
    assert not recall_matches_transcript(old, "other-transcript")
    assert recall_matches_transcript({"action": "observe"}, "other-transcript")


async def test_episodic_recall_checks_custody_before_competition_and_rehearsal(monkeypatch, tmp_path):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.memory.episodic_memory import EpisodicMemory

    memory = EpisodicMemory(db_path=str(tmp_path / "scope-episodes.sqlite"))
    memory._RECORD_COOLDOWN = 0.0
    monkeypatch.setattr(memory, "_approve_memory_write", lambda *args, **kwargs: (True, None))
    facade = MemoryFacade()
    facade._episodic = memory
    facade._vector = facade._graph = None
    monkeypatch.setattr(facade, "_search_gateway_records", AsyncCallFixture([]))
    scope = SharedPastScope("own-session", "paired-device:a", "paired_device")

    def ingest(identity, principal, session, text):
        return memory.record_episode(
            context=text, action="conversation_reply", outcome=f"{identity} record", success=True,
            source="chat_turn_logger", idempotency_key=identity,
            metadata={"principal_id": principal, "principal_surface": "paired_device",
                      "session_id": session, "conversation_turn": True, "conversation_exchange_id": identity},
        )

    own = ingest("admitted-append", scope.principal_id, scope.session_id, "calibration spindle")
    assert own
    for index in range(20):
        principal = scope.principal_id if index % 2 else "paired-device:other"
        assert ingest(f"outside-{index}", principal, "other-session", "calibration spindle vane")

    competed, rehearsed = [], []

    def rank(episodes, query):
        competed.append([episode.episode_id for episode in episodes])
        return episodes, {}

    def rehearse(episodes, **_):
        rehearsed.append([episode.episode_id for episode in episodes])
        return episodes

    monkeypatch.setattr(memory, "_competitive_rank", rank)
    monkeypatch.setattr(memory, "_register_recall", rehearse)
    with bind_shared_past_scope(scope):
        # Every newer candidate matches; none is in the active conversation.
        result = await facade.search("calibration spindle", limit=1, principal_id=scope.principal_id,
                                     principal_surface=scope.principal_surface, conversation_session_id=scope.session_id)
        [completed] = await facade.pattern_complete(["calibration", "spindle", "vane"], limit=1)
    assert [row["id"] for row in result] == [own]
    assert completed.episode_id == own
    assert competed == [[own]]
    assert rehearsed == [[own], [own]]


@pytest.mark.asyncio
async def test_recall_checks_the_declared_owner_and_does_not_verify_the_remembered_claim(tmp_path):
    module = tmp_path / "module.py"
    module.write_text(
        "# Caller.missing appeared in an old patch.\n"
        "class Caller:\n"
        "    async def run(self): pass\n"
        "class Other:\n"
        "    def run(self): pass\n",
        encoding="utf-8",
    )
    facade = MemoryFacade()
    facade._repo_root = tmp_path

    async def recalled(symbol):
        row = {
            "content": "I fixed and shipped this method in an older turn.",
            "metadata": {"file_path": "module.py", "symbol": symbol, "verification_state": "verified_live"},
        }
        copy = await facade._verify_memory_result(row)
        assert row["metadata"]["verification_state"] == "verified_live"
        return copy["metadata"]

    exact = await recalled("module.Caller.run")
    assert exact["verification_state"] == "unverified"
    assert exact["source_reference"] == {
        "path": "module.py", "status": "declaration_observed", "requested_symbol": "module.Caller.run",
        "qualified_name": "Caller.run", "line": 3, "sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
    }
    stale = await recalled("Caller.missing")
    assert stale["verification_state"] == "stale"
    assert stale["source_reference"]["status"] == "declaration_missing"
    ambiguous = await recalled("run")
    assert ambiguous["source_reference"]["status"] == "ambiguous_declaration"


@pytest.mark.asyncio
async def test_recall_never_reads_a_source_reference_outside_its_repository(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("def outside(): pass", encoding="utf-8")
    (root / "linked.py").symlink_to(outside)
    facade = MemoryFacade()
    facade._repo_root = root

    def forbidden(*args, **kwargs):
        pytest.fail("opened a file outside the source scope")

    monkeypatch.setattr("core.memory.memory_about_code.observe_regular_file", forbidden)
    for path in ("../outside.py", "linked.py", str(outside)):
        row = await facade._verify_memory_result({"metadata": {"file_path": path, "symbol": "outside"}})
        assert row["metadata"]["source_reference"] == {"status": "outside_source_scope"}
        assert row["metadata"]["verification_state"] == "unverified"


@pytest.mark.asyncio
async def test_memory_panel_inspection_does_not_rehearse_episodes(monkeypatch, tmp_path):
    from core.memory.episodic_memory import Episode, EpisodicMemory

    memory = EpisodicMemory(str(tmp_path / "episodes.sqlite3"))
    identity = memory.record_episode("An example", "read a trace", "Retained the example", True)
    stored = memory._fetch_by_ids([identity])[0]
    gateway = Episode(
        episode_id="retained-interaction", timestamp=time.time(), context="A recorded observation",
        action="observed", outcome="Kept its receipt", success=True, importance=0.8,
    )
    monkeypatch.setattr(memory, "_project_gateway_episodes", lambda limit, **options: [gateway])
    monkeypatch.setattr(
        "interface.routes.memory.ServiceContainer.get",
        staticmethod(lambda name, default=None: memory if name == "episodic_memory" else default),
    )

    def must_not_rehearse(*args, **kwargs):
        pytest.fail("Opening the panel rehearsed a memory.")

    monkeypatch.setattr(memory, "_register_recall", must_not_rehearse)
    monkeypatch.setattr(memory, "_observe_ranked_recall", must_not_rehearse)
    for _ in range(2):
        response = await _build_episodic_memory_response(limit=10, offset=0)
        payload = json.loads(response.body)
        assert not payload["degraded"]
        assert {item["episode_id"] for item in payload["items"]} == {identity, gateway.episode_id}
    assert memory._fetch_by_ids([identity])[0].access_count == stored.access_count


def test_synchronous_recall_admits_only_the_current_transcript_before_ranking(monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    owner = {"principal_id": "reader", "principal_surface": "remote", "session_id": "here", "conversation_turn": True}
    foreign = {**owner, "principal_id": "other-reader"}
    previous = {**owner, "session_id": "there"}

    def rows(source):
        return [{"id": f"{source}-{index}", "content": f"{source} answer {index}", "metadata": metadata}
                for index, metadata in enumerate((foreign, previous, owner, {}))]

    facade = MemoryFacade.__new__(MemoryFacade)
    facade._vector = SimpleNamespace(search_similar=lambda query, *, limit: rows("vector")[:limit])

    def gateway(query, limit, *, admits, times):
        assert not times
        return [row for row in rows("gateway") if admits(row["content"], row["metadata"])][:limit]

    monkeypatch.setattr(facade, "_search_gateway_records_sync", gateway)
    with bind_shared_past_scope(SharedPastScope("here", "reader", "remote")):
        assert [item["id"] for item in facade.search_sync("answer", limit=1)] == ["vector-2"]
        assert [item["id"] for item in facade.search_sync("answer", limit=4)] == [
            "vector-2", "vector-3", "gateway-2", "gateway-3",
        ]
    assert [item["id"] for item in facade.search_sync("answer", limit=4)] == ["vector-3", "gateway-3"]


@pytest.mark.asyncio
async def test_ordinary_search_inherits_the_bound_transcript_without_keyword_arguments(monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    current = {"principal_id": "reader", "principal_surface": "remote", "session_id": "this-thread"}
    other = {**current, "session_id": "other-thread"}
    facade = MemoryFacade()
    facade._vector = SimpleNamespace(search_similar=lambda query, *, limit: [
        {"id": "other", "content": "Bridge inspection from another thread", "metadata": other},
        {"id": "current", "content": "Bridge inspection from this thread", "metadata": current},
    ][:limit])
    monkeypatch.setattr(facade, "_search_gateway_records", AsyncCallFixture([]))
    with bind_shared_past_scope(SharedPastScope("this-thread", "reader", "remote")):
        assert [row["id"] for row in await facade.search("bridge inspection", limit=1)] == ["current"]


@pytest.mark.asyncio
async def test_recall_layers_keep_withheld_and_undated_records_out_of_context(tmp_path, monkeypatch):
    from core.memory.gateway_record_index import get_gateway_record_index
    from core.runtime import state_ownership

    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    policy = tmp_path / "self" / "not_to_be_read.json"
    policy.parent.mkdir()
    policy.write_text('[{"from":150,"until":250}]')
    root = tmp_path / "memory"
    monkeypatch.setattr("core.memory.memory_write_gateway.get_memory_write_gateway",
                        lambda: SimpleNamespace(root=root))
    from core.memory import gateway_record_index
    monkeypatch.setattr(gateway_record_index, "_INDEX", None)

    directory = root / "episodic"
    directory.mkdir(parents=True)
    for name, at in (("old", 100), ("withheld", 200), ("recent", 300), ("undated", None)):
        (directory / f"{name}.json").write_text(json.dumps({"payload": {
            "content": f"telescope {name}", "written_at": at,
            "metadata": {"felt_stamp": {"valence": 0.1}},
        }}))
    get_gateway_record_index(root).resync()
    facade = MemoryFacade()
    rows = [
        {"id": "other-withheld", "content": "telescope legacy withheld", "metadata": {"timestamp": 201}},
        {"id": "other-undated", "content": "telescope legacy undated", "metadata": {}},
        {"id": "other-recent", "content": "telescope legacy recent", "metadata": {"timestamp": 301}},
    ]
    facade._vector = SimpleNamespace(search_similar=lambda _query, *, limit: rows[:limit])
    expected = {"old", "recent", "other-recent"}
    assert {entry["id"] for entry in await facade.search("telescope", limit=10)} == expected
    assert {entry["id"] for entry in await facade.query_memory("telescope", limit=10)} == expected
    assert {entry["id"] for entry in await asyncio.to_thread(facade.search_sync, "telescope", 10)} == expected
    assert {identity for _, _, identity in await asyncio.to_thread(facade._stamped_memories, "felt_stamp")} == {"old", "recent"}

    policy.write_text("{")
    assert not await facade.search("telescope")
    assert not await facade.query_memory("telescope")
    assert not await asyncio.to_thread(facade.search_sync, "telescope")
    assert not await asyncio.to_thread(facade._stamped_memories, "felt_stamp")
