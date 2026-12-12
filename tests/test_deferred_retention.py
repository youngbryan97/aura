"""A deferral must not destroy completed work — and must not become a bypass.

Live evidence (2026-07-25 idle window): a web search ran for 10.8s, produced
facts and citations, and the whole artifact was discarded because the Will
deferred the memory write on welfare grounds. The log called it
``all memory backends rejected the artifact``, which was not true — nobody
rejected it, the runtime just said "later" and nothing was holding it.

Both halves are pinned here. The queue must hold "later" writes until they
land, and it must NOT retry a decided refusal — persistence past a veto is a
bypass, and that is the failure this file exists to prevent.
"""
from __future__ import annotations

import asyncio
import json
import time

import pytest

from core.memory.deferred_retention import (
    MAX_ATTEMPTS,
    MAX_ENTRIES,
    DeferredRetentionQueue,
    is_deferral,
)

pytestmark = pytest.mark.unit


class FakeFacade:
    """A memory facade that reports its verdicts the way the real one does."""

    def __init__(self, verdicts):
        self._verdicts = list(verdicts)
        self._last_add_memory_status = {"ok": False, "reason": "pending"}
        self.accepted: list[str] = []

    def add_memory(self, text, metadata=None):
        verdict = self._verdicts.pop(0) if self._verdicts else True
        if verdict is True:
            self._last_add_memory_status = {"ok": True, "reason": ""}
            self.accepted.append(text)
            return True
        self._last_add_memory_status = {"ok": False, "reason": verdict}
        return False


@pytest.fixture()
def queue(tmp_path):
    return DeferredRetentionQueue(queue_path=tmp_path / "deferred.jsonl")


class TestDeferralClassification:
    @pytest.mark.parametrize(
        "reason",
        [
            "aura_now_defer: present-state policy requires stabilization first",
            "welfare_recovery_required_before_action",
            "constitutional_gate_unavailable",
            "resource_busy",
            "unity_memory_defer",
        ],
    )
    def test_not_now_is_a_deferral(self, reason):
        assert is_deferral(reason)

    @pytest.mark.parametrize(
        "reason",
        [
            "constitutional_violation: identity rewrite",
            "content_rejected",
            "provenance_missing",
            "write_rejected",
            "",
        ],
    )
    def test_a_decided_no_is_not_a_deferral(self, reason):
        assert not is_deferral(reason)

    def test_an_override_beats_a_deferral_word(self):
        """Fail-closed: a refusal that happens to mention deferral is a refusal."""
        assert not is_deferral("constitutional_violation: defer to owner")


class TestHoldingDeferredWork:
    def test_a_deferred_write_is_held(self, queue):
        assert queue.enqueue("web learning", {"q": "x"}, reason="aura_now_defer")
        assert len(queue.pending()) == 1

    def test_a_refused_write_is_never_held(self, queue):
        assert not queue.enqueue("bad", reason="constitutional_violation")
        assert queue.pending() == []

    def test_holding_is_idempotent_by_content(self, queue):
        for _ in range(5):
            queue.enqueue("same artifact", reason="aura_now_defer")
        assert len(queue.pending()) == 1

    def test_the_queue_is_bounded(self, queue):
        for i in range(MAX_ENTRIES + 40):
            queue.enqueue(f"artifact {i}", reason="aura_now_defer")
        assert len(queue.pending()) <= MAX_ENTRIES

    def test_empty_text_is_not_held(self, queue):
        assert not queue.enqueue("   ", reason="aura_now_defer")

    def test_a_torn_line_loses_one_write_not_the_queue(self, queue):
        queue.enqueue("good one", reason="aura_now_defer")
        with queue.path.open("a", encoding="utf-8") as handle:
            handle.write("{not json\n")
        assert len(queue.pending()) == 1

    def test_an_unreadable_queue_is_not_replaced_with_one_entry(self, queue, monkeypatch):
        from pathlib import Path

        assert queue.enqueue("original result", reason="aura_now_defer")
        previous = queue.path.read_bytes()
        read_text = Path.read_text

        def cannot_read_queue(path, *args, **kwargs):
            if path == queue.path:
                raise PermissionError("queue temporarily unreadable")
            return read_text(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", cannot_read_queue)
            assert not queue.enqueue("new result", reason="aura_now_defer")
        assert queue.path.read_bytes() == previous

    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_write", [False, True])
    async def test_directory_setup_can_outlive_its_grant(self, queue, monkeypatch, async_write):
        from core.governance_context import get_active_governance
        from core.runtime.file_write_gateway import get_file_write_gateway

        monkeypatch.setenv("AURA_GOVERNANCE_MODE", "enforce")
        gateway = get_file_write_gateway()
        expired = []

        def expire_directory_grant():
            token = get_active_governance()
            assert token is not None and token.domain == "state_mutation"
            token.mono_timestamp -= token.ttl + 1
            assert token.expired
            expired.append(token.lease_id)

        ensure = gateway.ensure_directory

        def ensure_then_expire(*args, **kwargs):
            result = ensure(*args, **kwargs)
            expire_directory_grant()
            return result

        monkeypatch.setattr(gateway, "ensure_directory", ensure_then_expire)
        if async_write:
            held = await queue.enqueue_async("held across a slow directory setup", reason="aura_now_defer")
        else:
            held = await asyncio.to_thread(queue.enqueue, "held across a slow directory setup", reason="aura_now_defer")

        assert held and len(expired) == 1
        pending = await asyncio.to_thread(queue.pending)
        assert [entry["text"] for entry in pending] == ["held across a slow directory setup"]


class TestReplay:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("field, value", [
        ("queued_at", "unreadable timestamp"),
        ("queued_at", float("nan")),
        ("attempts", "unknown"),
        ("attempts", -1),
    ])
    async def test_a_bad_counter_or_timestamp_does_not_block_valid_work(self, queue, field, value):
        assert await queue.enqueue_async("damaged entry", reason="aura_now_defer")
        assert await queue.enqueue_async("valid result", reason="aura_now_defer")
        entries = await asyncio.to_thread(queue.pending)
        entries[0][field] = value
        queue.path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
        facade = FakeFacade([True])

        report = await queue.replay(facade)

        assert facade.accepted == ["valid result"]
        assert report.committed == 1 and report.remaining == 1
        assert report.unmeasured == 1 and report.as_dict()["unmeasured"] == 1
        assert "invalid queue" in report.narrative()
        held = await asyncio.to_thread(queue.pending)
        assert [entry["text"] for entry in held] == ["damaged entry"]
        assert json.dumps(held[0], sort_keys=True) == json.dumps(entries[0], sort_keys=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["read", "write"])
    async def test_a_storage_failure_leaves_the_remaining_count_unknown(self, queue, monkeypatch, failure):
        from pathlib import Path

        assert await queue.enqueue_async("held result", reason="aura_now_defer")
        previous = queue.path.read_bytes()
        facade = FakeFacade([True])

        def broken_store(*args, **kwargs):
            raise OSError("fixture replacement failed")

        read_text = Path.read_text

        def broken_read(path, *args, **kwargs):
            if path == queue.path:
                raise PermissionError("fixture read failed")
            return read_text(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            if failure == "read":
                patch.setattr(Path, "read_text", broken_read)
            else:
                patch.setattr(queue, "_store", broken_store)
            report = await queue.replay(facade)

        assert report.remaining is None
        assert report.queue_error and failure in report.queue_error
        assert report.as_dict()["remaining"] is None
        assert report.as_dict()["queue_error"] == report.queue_error
        assert "remaining count unknown" in report.narrative()
        assert report.committed == (1 if failure == "write" else 0)
        assert queue.path.read_bytes() == previous

    @pytest.mark.asyncio
    async def test_durable_queue_updates_flush_without_a_lock_held(self, queue, monkeypatch):
        from core.runtime import atomic_writer
        from core.runtime.lockdep import assert_no_locks_held

        fsync = atomic_writer._fsync_file
        flushes = []

        def checked_flush(fd, **kwargs):
            assert_no_locks_held("deferred retention fsync", strict=True)
            flushes.append(fd)
            return fsync(fd, **kwargs)

        monkeypatch.setattr(atomic_writer, "_fsync_file", checked_flush)
        held = await asyncio.gather(
            queue.enqueue_async("first work", reason="aura_now_defer"),
            queue.enqueue_async("second work", reason="aura_now_defer"),
        )
        assert all(held)
        report = await queue.replay(FakeFacade([True, True]))
        assert report.committed == 2 and await asyncio.to_thread(queue.pending) == []
        assert len(flushes) >= 3

    @pytest.mark.asyncio
    async def test_a_write_that_arrives_during_replay_is_retained(self, queue):
        assert await queue.enqueue_async("first result", reason="aura_now_defer")
        retry_started = asyncio.Event()
        finish_retry = asyncio.Event()

        class Facade:
            async def add_memory(self, text, metadata=None):
                assert text == "first result"
                retry_started.set()
                await finish_retry.wait()
                return True

        replay = asyncio.create_task(queue.replay(Facade()))
        try:
            await asyncio.wait_for(retry_started.wait(), timeout=5)
            assert await queue.enqueue_async("new result", reason="aura_now_defer")
        finally:
            finish_retry.set()
            report = await asyncio.wait_for(replay, timeout=5)

        assert report.committed == 1 and report.remaining == 1
        pending = await asyncio.to_thread(queue.pending)
        assert [entry["text"] for entry in pending] == ["new result"]

    @pytest.mark.asyncio
    async def test_async_enqueue_and_replay_read_the_file_on_a_worker(self, queue, monkeypatch):
        from threading import get_ident

        loop_thread = get_ident()
        load = queue._load
        reads = []

        def read(*args, **kwargs):
            reads.append(get_ident())
            return load(*args, **kwargs)

        monkeypatch.setattr(queue, "_load", read)
        assert await queue.enqueue_async("held work", reason="aura_now_defer")
        report = await queue.replay(FakeFacade([True]))
        assert report.committed == 1
        assert reads and all(thread != loop_thread for thread in reads)

    @pytest.mark.asyncio
    async def test_work_deferred_once_lands_later(self, queue):
        queue.enqueue("hard-won research", {"source": "web_search"}, reason="aura_now_defer")
        facade = FakeFacade([True])

        report = await queue.replay(facade)

        assert report.committed == 1
        assert facade.accepted == ["hard-won research"]
        assert queue.pending() == [], "a landed write must not be replayed forever"

    @pytest.mark.asyncio
    async def test_still_deferred_work_keeps_waiting(self, queue):
        queue.enqueue("research", reason="aura_now_defer")

        report = await queue.replay(FakeFacade(["welfare_recovery_required_before_action"]))

        assert report.still_deferred == 1
        assert len(queue.pending()) == 1

    @pytest.mark.asyncio
    async def test_a_refusal_on_retry_drops_the_entry(self, queue):
        """The gate can change its mind toward NO; persistence must not fight it."""
        queue.enqueue("research", reason="aura_now_defer")

        report = await queue.replay(FakeFacade(["constitutional_violation"]))

        assert report.refused == 1
        assert queue.pending() == []

    @pytest.mark.asyncio
    async def test_an_exception_is_transient_not_a_verdict(self, queue):
        class Exploding:
            _last_add_memory_status: dict = {}

            def add_memory(self, text, metadata=None):
                raise RuntimeError("backend down")

        queue.enqueue("research", reason="aura_now_defer")

        report = await queue.replay(Exploding())

        assert report.still_deferred == 1
        assert len(queue.pending()) == 1

    @pytest.mark.asyncio
    async def test_forever_deferred_work_ages_out(self, queue):
        queue.enqueue("research", reason="aura_now_defer")
        entries = queue.pending()
        entries[0]["attempts"] = MAX_ATTEMPTS
        queue._store(entries)

        report = await queue.replay(FakeFacade(["aura_now_defer"]))

        assert report.expired == 1
        assert queue.pending() == []

    @pytest.mark.asyncio
    async def test_stale_work_ages_out_by_wall_clock(self, queue):
        queue.enqueue("research", reason="aura_now_defer")
        entries = queue.pending()
        entries[0]["queued_at"] = time.time() - (8 * 24 * 3600)
        queue._store(entries)

        report = await queue.replay(FakeFacade([True]))

        assert report.expired == 1

    @pytest.mark.asyncio
    async def test_no_facade_means_keep_holding(self, queue):
        queue.enqueue("research", reason="aura_now_defer")

        report = await queue.replay(object())

        assert report.still_deferred == 1
        assert len(queue.pending()) == 1

    @pytest.mark.asyncio
    async def test_empty_queue_replay_is_a_no_op(self, queue):
        report = await queue.replay(FakeFacade([]))
        assert report.as_dict() == {
            "committed": 0, "still_deferred": 0, "refused": 0,
            "expired": 0, "remaining": 0,
        }
        assert "no deferred memory writes" in report.narrative()

    @pytest.mark.asyncio
    async def test_a_mixed_batch_is_reported_honestly(self, queue):
        for i, _ in enumerate(range(3)):
            queue.enqueue(f"artifact {i}", reason="aura_now_defer")

        report = await queue.replay(
            FakeFacade([True, "aura_now_defer", "content_rejected"])
        )

        assert (report.committed, report.still_deferred, report.refused) == (1, 1, 1)
        assert report.remaining == 1
        assert "1 write(s) finally landed" in report.narrative()


class TestResearchPipelineIntegration:
    @pytest.mark.asyncio
    async def test_deferred_research_is_held_rather_than_discarded(
        self, tmp_path, monkeypatch
    ):
        """A facade deferral holds measured evidence without publishing it elsewhere."""
        from hashlib import sha256
        from types import SimpleNamespace

        from core.knowledge import local_corpus
        from core.memory import deferred_retention
        from core.search.research_pipeline import (
            ResearchSearchPipeline,
            SearchArtifact,
            SearchArtifactStore,
        )

        monkeypatch.setattr(
            deferred_retention, "_QUEUE",
            DeferredRetentionQueue(queue_path=tmp_path / "held.jsonl"),
        )
        held = deferred_retention.get_deferred_retention_queue()

        pipeline = ResearchSearchPipeline.__new__(ResearchSearchPipeline)
        pipeline.artifact_store = SearchArtifactStore(tmp_path / "search.jsonl")
        now = time.time()
        passage = "The new runtime coordinates independent tasks through a searchable event ledger."
        source = {"title": "Runtime notes", "url": "https://example.invalid"}
        semantic_writes = []
        corpus_writes = []
        monkeypatch.setattr(
            local_corpus, "get_local_corpus_store",
            lambda: SimpleNamespace(
                has_documents=lambda: True,
                add_retained_document=lambda *args, **kwargs: corpus_writes.append(args),
            ),
        )
        artifact = SearchArtifact(
            artifact_id="a1",
            query="what changed in the runtime",
            normalized_query="what changed in the runtime",
            answer="a real answer that cost 10 seconds of network work",
            summary="summary",
            facts=["fact one", "fact two"],
            citations=[source],
            evidence=[{
                **source, "text": passage, "evidence_kind": "article_body", "fetched": True,
                "fetched_at": now, "document_sha256": sha256(passage.encode()).hexdigest(),
            }],
            created_at=now,
            updated_at=now,
            freshness_seconds=3600,
            confidence=0.7,
            current=True,
            source="web_search",
        )

        facade = FakeFacade(["aura_now_defer: requires stabilization first"])
        await pipeline._retain_artifact(
            artifact, {
                "memory_facade": facade,
                "semantic_memory": SimpleNamespace(store=lambda **kwargs: semantic_writes.append(kwargs) or True),
            },
        )

        pending = held.pending()
        assert len(pending) == 1, "completed research must not be discarded"
        assert passage in pending[0]["text"]
        assert "a real answer" not in pending[0]["text"]
        assert not semantic_writes and not corpus_writes
        assert pending[0]["origin"] == "research_pipeline"
