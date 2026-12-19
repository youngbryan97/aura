"""Concurrent vault mutations retain durable ordering."""
import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from core.memory import black_hole_vault
from core.memory.black_hole import decode_payload
from core.runtime.lockdep import checked_lock, get_validator


def _vault(monkeypatch):
    vault = black_hole_vault.BlackHoleVault.__new__(black_hole_vault.BlackHoleVault)
    vault._mutation_lock = checked_lock("test.black_hole_vault.durable", reentrant=True)
    vault.key = "test-vault-key"
    vault.memories = [{"id": "a"}, {"id": "b"}]
    vault._dirty = True
    monkeypatch.setattr(vault, "_ensure_ready", lambda **_: True)
    return vault


def test_vault_insert_prepares_records_and_serializes_outside_the_mutation_lock(monkeypatch):
    vault = _vault(monkeypatch)
    encode_json = json.dumps
    saved = []

    def serialize(*args, **kwargs):
        assert "test.black_hole_vault.durable" not in get_validator().held_names()
        return encode_json(*args, **kwargs)

    def chunk(content):
        assert get_validator().held_names() == []
        return [content]

    monkeypatch.setattr(json, "dumps", serialize)
    monkeypatch.setattr(black_hole_vault.embedding_model, "chunk_for_embedding", chunk)
    monkeypatch.setattr(vault, "_persist_encoded_vault", saved.append)
    metadata = {"evidence": {"identities": ["original"]}}
    assert vault.add_memory(content="A durable observation.", metadata=metadata)
    metadata["evidence"]["identities"].append("outside the vault")
    [persisted] = saved
    *prior, stored = json.loads(decode_payload(persisted, vault.key, strict=True)["decoded"])
    assert [row["id"] for row in prior] == ["a", "b"]
    assert stored["text"] == "A durable observation."
    assert stored["metadata"]["evidence"]["identities"] == ["original"]
    assert vault.memories[-1]["metadata"]["evidence"]["identities"] == ["original"]


def test_vault_read_credit_cannot_change_an_in_flight_snapshot(monkeypatch):
    vault = _vault(monkeypatch)
    vault.memories = [{"id": "a", "text": "an observation", "created": 1, "metadata": {"evidence": ["original"]}}]
    monkeypatch.setattr(black_hole_vault, "retrieve_memories",
                        lambda _query, memories, **kwargs: [{**memories[0], "score": 1.0}])
    snapshot_taken = threading.Event()
    complete = threading.Event()
    saved = []

    def persist(records, key):
        snapshot_taken.set()
        assert complete.wait(timeout=5)
        saved.extend(records)

    monkeypatch.setattr(vault, "_persist_vault_snapshot", persist)
    with ThreadPoolExecutor(max_workers=1) as calls:
        writing = calls.submit(vault._save_vault)
        try:
            assert snapshot_taken.wait(timeout=5)
            vault.get("a")["metadata"]["evidence"].append("from get")
            [hit] = vault.search("an observation")
            hit["metadata"]["evidence"].append("from search")
            assert vault.get("a")["access_count"] == 1
        finally:
            complete.set()
        writing.result(timeout=5)

    assert saved[0]["metadata"]["evidence"] == ["original"]
    assert "access_count" not in saved[0]
    assert saved[0] is not vault.memories[0]
    assert vault._dirty is True


def test_vault_does_not_return_a_ranked_record_deleted_during_recall(monkeypatch):
    vault = _vault(monkeypatch)
    vault.memories = [{"id": "a", "text": "an observation", "created": 1}]
    monkeypatch.setattr(vault, "_save_vault", lambda: None)

    def rank(_query, memories, **kwargs):
        assert get_validator().held_names() == []
        vault.delete(["a"])
        return [{**memories[0], "score": 1.0}]

    monkeypatch.setattr(black_hole_vault, "retrieve_memories", rank)
    assert vault.search("an observation") == []
    assert vault.count() == 0


def test_vault_deletion_requires_every_constraint_and_a_unique_address(monkeypatch):
    vault = _vault(monkeypatch)
    saves = []
    monkeypatch.setattr(vault, "_save_vault", lambda: saves.append(True))
    vault.memories = [
        {"id": "request", "created": 15, "metadata": {"owner": "a", "episode_id": "1"}},
        {"id": "shared_time", "created": 15, "metadata": {"owner": "b", "episode_id": "1"}},
        {"id": "shared_owner", "created": 16, "metadata": {"owner": "a", "episode_id": 1}},
        {"id": "other_episode", "created": 17, "metadata": {"owner": "a"}},
    ]

    with pytest.raises(ValueError, match="more than one record"):
        vault.delete(["15"])
    assert vault.count() == 4 and saves == []
    assert vault.delete_memories(["shared_time"], filter_metadata={"owner": "a"}) == 0
    assert saves == []
    with pytest.raises(ValueError, match="unsupported"):
        vault.delete_memories(["request"], principal="b")
    assert vault.delete_memories(["15"], filter_metadata={"owner": "a", "episode_id": "1"}) == 1
    assert [row["id"] for row in vault.memories] == ["shared_time", "shared_owner", "other_episode"]
    vault.delete(["15"])
    assert [row["id"] for row in vault.memories] == ["shared_owner", "other_episode"]


def test_vault_mutation_does_not_wait_with_its_lock_held(monkeypatch):
    vault = _vault(monkeypatch)
    first_started = threading.Event()
    second_waiting = threading.Event()
    release_first = threading.Event()
    written = []

    def persist(payload):
        rows = json.loads(decode_payload(payload, vault.key, strict=True)["decoded"])
        if not written:
            first_started.set()
            if not release_first.wait(timeout=5):
                raise RuntimeError("test writer was not released")
        written.append([row["id"] for row in rows])

    class ObservedFuture(Future):
        def result(self, timeout=None):
            assert get_validator().held_names() == []
            if threading.current_thread().name == "test-vault-delete":
                second_waiting.set()
            return super().result(timeout)

    monkeypatch.setattr(vault, "_persist_encoded_vault", persist)
    with ThreadPoolExecutor(max_workers=2) as callers, ThreadPoolExecutor(max_workers=2) as workers:
        def submit(fn, *args, label):
            observed = ObservedFuture()

            def work():
                try:
                    observed.set_result(fn(*args))
                except BaseException as exc:  # noqa: BLE001 - handed to the future, which raises it for the waiter
                    observed.set_exception(exc)

            workers.submit(work)
            return observed

        def delete():
            threading.current_thread().name = "test-vault-delete"
            vault.delete(["a"])

        monkeypatch.setattr(black_hole_vault, "submit_blocking_io", submit)
        first = callers.submit(vault._save_vault)
        try:
            assert first_started.wait(timeout=5)
            second = callers.submit(delete)
            assert second_waiting.wait(timeout=5)
            assert vault.count() == 1
            assert written == []
        finally:
            release_first.set()
        first.result(timeout=5)
        second.result(timeout=5)

    assert written == [["a", "b"], ["b"]]
    assert vault._dirty is False


def test_timed_out_snapshot_remains_the_only_writer_and_failed_work_stays_dirty(monkeypatch):
    vault = _vault(monkeypatch)
    jobs = []

    class ControlledFuture(Future):
        def result(self, timeout=None):
            assert get_validator().held_names() == []
            return super().result(timeout=0)

    def submit(fn, *args, label):
        pending = ControlledFuture()
        jobs.append((pending, args))
        return pending

    monkeypatch.setattr(black_hole_vault, "submit_blocking_io", submit)

    with pytest.raises(TimeoutError):
        vault._save_vault()
    with pytest.raises(TimeoutError):
        vault.clear()
    assert vault.count() == 0
    assert len(jobs) == 1

    snapshot, arguments = jobs[0]
    assert [row["id"] for row in arguments[0]] == ["a", "b"]
    snapshot.set_exception(OSError("first snapshot failed"))
    assert vault._dirty is True

    with pytest.raises(TimeoutError):
        vault._save_vault()
    next_snapshot, arguments = jobs[1]
    assert arguments[0] == []
    next_snapshot.set_result(None)
    vault._save_vault()
    assert len(jobs) == 2 and vault._dirty is False


def test_episode_recall_filters_vault_candidates_before_budget_and_rehearsal(monkeypatch):
    vault = _vault(monkeypatch)
    vault.memories = [
        {"id": str(number), "text": "storm records", "metadata": {"type": kind}, "created": 1}
        for number, kind in enumerate(("knowledge", "knowledge", "episode", "episode", "episode"))
    ]

    def rank(_query, memories, *, top_k, threshold):
        assert top_k == 2
        assert [row["id"] for row in memories] == ["2", "3", "4"]
        return [{**row, "score": 1.0} for row in memories[:top_k]]

    monkeypatch.setattr(black_hole_vault, "retrieve_memories", rank)
    assert len(vault.search("storm records", k=2, filter_metadata={"type": "episode"})) == 2
    assert [row.get("access_count", 0) for row in vault.memories] == [0, 0, 1, 1, 0]


@pytest.mark.asyncio
async def test_facade_gives_vault_the_custody_boundary_before_scoring(monkeypatch):
    from core.memory.memory_facade import MemoryFacade

    vault = _vault(monkeypatch)
    own = {"principal_id": "device:a", "principal_surface": "paired_device", "session_id": "project"}
    rows = [
        {"id": "other-person", "text": "Private walk through the project",
         "metadata": {**own, "principal_id": "device:b"}, "created": 1},
        {"id": "other-session", "text": "Another project",
         "metadata": {**own, "session_id": "other"}, "created": 1},
        {"id": "mine", "text": "Requested project", "metadata": own, "created": 1},
    ]
    vault.memories = rows.copy()

    def rank(_query, memories, *, top_k, threshold):
        assert top_k == 1
        assert memories == rows[-1:]
        return [{**memories[0], "score": 1.0}]

    monkeypatch.setattr(black_hole_vault, "retrieve_memories", rank)

    async def no_gateway(*_args, **_kwargs):
        return []

    facade = MemoryFacade()
    facade._vector = vault
    monkeypatch.setattr(facade, "_search_gateway_records", no_gateway)
    results = await facade.search(
        "project", limit=1, principal_id="device:a", principal_surface="paired_device",
        conversation_session_id="project",
    )
    assert [result["content"] for result in results] == ["Requested project"]
    assert [row.get("access_count", 0) for row in vault.memories] == [0, 0, 1]


def test_encrypted_vault_recalls_retained_decades_old_evidence_on_reopen(monkeypatch, tmp_path):
    from core.memory import rag

    vault = black_hole_vault.BlackHoleVault(str(tmp_path / "vault"))
    monkeypatch.setattr(rag, "_semantic_scores", lambda *_args, **_kwargs: None)
    old = time.time() - 25 * 365 * 86400
    current_time = time.time
    monkeypatch.setattr(black_hole_vault.time, "time", lambda: old)
    assert vault.add_memory("The shared nacre design began as an attic sketch.")
    monkeypatch.setattr(black_hole_vault.time, "time", current_time)
    assert vault.add_memory("Ordered new gaskets for the kitchen tap.")
    reopened = black_hole_vault.BlackHoleVault(str(tmp_path / "vault"))
    [match] = reopened.search("attic sketch", limit=1)
    assert match["content"] == "The shared nacre design began as an attic sketch."
    assert match["metadata"]["timestamp"] == pytest.approx(old, abs=0.001)
    assert reopened.get(match["id"])["access_count"] == 1


def test_a_locked_vault_bounds_passive_recovery_and_allows_an_explicit_retry(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from core.memory import black_hole_vault
    from core.memory.black_hole import encode_payload

    key = "a-test-vault-key"
    directory = tmp_path / "vault"
    directory.mkdir()
    artifact = directory / "event_horizon.json"
    original = json.dumps(encode_payload("[]", key))
    artifact.write_text(original)
    attempts = []
    clock = [0.0]
    monkeypatch.setattr(black_hole_vault, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    async def open_vault(vault):
        attempts.append(clock[0])
        if len(attempts) < 3:
            return False
        vault.horcrux.derived_key = b"test"
        vault._initialized = True
        return True

    monkeypatch.setattr(black_hole_vault.BlackHoleVault, "_open_vault", open_vault)
    vault = black_hole_vault.BlackHoleVault(str(directory))
    assert attempts == [0.0]
    assert not vault.add_memory("Transient outage.")
    clock[0] += black_hole_vault._VAULT_REOPEN_INTERVAL_S
    assert not vault._ensure_ready()
    assert not vault.add_memory("Still unavailable.")
    assert attempts == [0.0, clock[0]]
    clock[0] += black_hole_vault._VAULT_REOPEN_INTERVAL_S
    assert not vault._ensure_ready()
    assert attempts == [0.0, black_hole_vault._VAULT_REOPEN_INTERVAL_S]
    assert artifact.read_text() == original
    assert vault._run_initialize_blocking(explicit=True)
    assert vault._ensure_ready()
    assert attempts == [0.0, black_hole_vault._VAULT_REOPEN_INTERVAL_S, clock[0]]
    assert vault._passive_reopen_interval == black_hole_vault._VAULT_REOPEN_INTERVAL_S


@pytest.mark.parametrize(("case", "failure"), (
    ("no_key", "key_unavailable"),
    ("wrong_key", "existing_payload_unverified"),
    ("skipped_check", "existing_payload_unverified"),
    ("wrong_shape", "record_collection_invalid"),
))
def test_existing_vault_reports_the_failed_stage_and_withholds_writes(monkeypatch, tmp_path, case, failure):
    import base64

    from core.memory.black_hole import encode_payload

    fixture_key = b"a" * 32
    directory = tmp_path / "vault"
    directory.mkdir()
    artifact = directory / "event_horizon.json"
    plaintext = '{"wrong":"shape"}' if case == "wrong_shape" else '[{"id":"kept","text":"retained"}]'
    original = encode_payload(plaintext, base64.b64encode(fixture_key).decode("ascii"))["encoded"]
    artifact.write_text(original)

    class KeyProvider:
        derived_key = None

        def __init__(self, *, base_dir):
            assert base_dir == str(tmp_path)

        async def initialize(self, *, allow_provision, admit_key):
            assert not allow_provision and admit_key is not None
            if case == "no_key":
                return False
            if case == "skipped_check":
                return True
            return await admit_key(b"b" * 32 if case == "wrong_key" else fixture_key)

    monkeypatch.setattr(black_hole_vault, "HorcruxManager", KeyProvider)
    vault = black_hole_vault.BlackHoleVault(str(directory))
    assert vault.recovery_status() == {"state": "unavailable", "failure": failure}
    assert vault.memories == []
    assert not vault.add_memory("The unopened collection cannot be replaced.")
    assert artifact.read_text() == original


@pytest.mark.parametrize("phase", ["before_authentication", "after_authentication"])
def test_vault_recovery_leaves_replaced_storage_intact(monkeypatch, tmp_path, phase):
    import base64

    from core.memory.black_hole import encode_payload

    fixture_key = b"d" * 32
    encoded_key = base64.b64encode(fixture_key).decode("ascii")
    directory = tmp_path / "vault"
    directory.mkdir()
    artifact = directory / "event_horizon.json"
    artifact.write_text(encode_payload('[{"id":"previous"}]', encoded_key)["encoded"])
    updated = encode_payload('[{"id":"replacement"}]', encoded_key)["encoded"]
    replacement = directory / "replacement"
    replacement.write_text(updated)

    class KeyProvider:
        derived_key = None

        def __init__(self, *, base_dir):
            assert base_dir == str(tmp_path)

        async def initialize(self, *, allow_provision, admit_key):
            assert not allow_provision and admit_key is not None
            if phase == "before_authentication" and replacement.exists():
                replacement.replace(artifact)
            assert await admit_key(fixture_key)
            if phase == "after_authentication" and replacement.exists():
                replacement.replace(artifact)
            self.derived_key = fixture_key
            return True

        def get_key_string(self):
            return encoded_key

    monkeypatch.setattr(black_hole_vault, "HorcruxManager", KeyProvider)
    vault = black_hole_vault.BlackHoleVault(str(directory))
    assert vault.recovery_status() == {"state": "unavailable", "failure": "storage_changed"}
    assert vault.memories == [] and artifact.read_text() == updated

    assert vault._run_initialize_blocking(explicit=True)
    assert vault.recovery_status() == {"state": "ready"}
    assert [row["id"] for row in vault.memories] == ["replacement"]
    assert artifact.read_text() == updated


@pytest.mark.asyncio
async def test_vault_snapshot_inspection_returns_only_authentication_status(monkeypatch, tmp_path):
    import base64

    from core.memory.black_hole import encode_payload

    directory = tmp_path / "vault"
    assert await black_hole_vault.BlackHoleVault.verify_snapshot(directory) == {
        "state": "unavailable", "failure": "snapshot_missing",
    }
    assert not directory.exists()
    directory.mkdir()
    artifact = directory / "event_horizon.json"
    key = b"a" * 32
    content = encode_payload('[{"id":"retained","text":"private"}]', base64.b64encode(key).decode())["encoded"]
    artifact.write_text(content)

    class KeyProvider:
        derived_key = None

        def __init__(self, *, base_dir, read_only):
            assert base_dir == str(tmp_path)
            assert read_only is True

        async def initialize(
            self, *, allow_provision, admit_key, verify_only, recovery_phrase="", hint_answer="",
        ):
            assert verify_only and not allow_provision
            if recovery_phrase or hint_answer:
                assert (recovery_phrase, hint_answer) == ("test-recovery-phrase", "test-hint-answer")
            return await admit_key(key)

    monkeypatch.setattr(black_hole_vault, "HorcruxManager", KeyProvider)
    assert await black_hole_vault.BlackHoleVault.verify_snapshot(directory) == {"state": "verified"}
    assert await black_hole_vault.BlackHoleVault.verify_snapshot(
        directory, recovery_phrase="test-recovery-phrase", hint_answer="test-hint-answer",
    ) == {"state": "verified"}
    assert artifact.read_text() == content


def test_recall_does_not_join_an_in_flight_vault_recovery(monkeypatch, tmp_path):
    directory = tmp_path / "vault"
    with monkeypatch.context() as cold:
        cold.setattr(black_hole_vault.BlackHoleVault, "_ensure_ready", lambda _self: False)
        vault = black_hole_vault.BlackHoleVault(str(directory))

    recovery_entered = threading.Event()
    finish_recovery = threading.Event()
    starts = []

    async def open_vault():
        starts.append(True)
        recovery_entered.set()
        assert finish_recovery.wait(timeout=5)
        vault.horcrux.derived_key = b"test-key"
        vault.memories = [{"id": "remembered", "text": "remembered trail", "metadata": {}, "created": 1}]
        vault._initialized = True
        return True

    def rank(_query, records, **_kwargs):
        return [{**row, "score": 1.0} for row in records]

    monkeypatch.setattr(vault, "_open_vault", open_vault)
    monkeypatch.setattr(black_hole_vault, "retrieve_memories", rank)
    with ThreadPoolExecutor(max_workers=3) as pool:
        opening = pool.submit(vault._run_initialize_blocking, explicit=True)
        try:
            assert recovery_entered.wait(timeout=5)
            second_initializer = pool.submit(vault._run_initialize_blocking, explicit=True)
            searching = pool.submit(vault.search, "remembered")
            assert searching.result(timeout=1) == []
            assert not opening.done() and not second_initializer.done()
        finally:
            finish_recovery.set()
        assert opening.result(timeout=5) and second_initializer.result(timeout=5)

    assert starts == [True]
    [result] = vault.search("remembered")
    assert result["content"] == "remembered trail"


def test_memory_readiness_distinguishes_a_locked_vault_from_an_empty_one(monkeypatch):
    from types import SimpleNamespace

    from core.memory.memory_facade import MemoryFacade
    from core.memory.memory_inventory import collect_memory_inventory

    vault = black_hole_vault.BlackHoleVault.__new__(black_hole_vault.BlackHoleVault)
    vault._initialized = False
    vault._initialization = None
    vault._init_error = "existing_payload_unverified"
    vault.memories = []
    vault.horcrux = SimpleNamespace(derived_key=None)
    monkeypatch.setattr(vault, "_ensure_ready", lambda **_: pytest.fail("a probe started vault recovery"))
    monkeypatch.setattr(vault, "count", lambda: pytest.fail("inventory used the compatibility count"))

    facade = MemoryFacade()
    facade._vector = vault
    monkeypatch.setattr(facade, "_refresh_subsystems", lambda: None)

    def vector_status():
        return next(store for store in collect_memory_inventory(facade).stores if store.name == "vector")

    assert not facade.is_ready()
    status = vector_status()
    assert status.present and not status.count_available and status.item_count is None

    vault.horcrux.derived_key = b"test-key"
    vault._initialized = True
    vault._init_error = None
    assert facade.is_ready()
    status = vector_status()
    assert status.count_available and status.item_count == 0

    vault.horcrux.derived_key = None
    assert not facade.is_ready()
    assert vault.recovery_status() == {"state": "unavailable", "failure": "key_unavailable"}
