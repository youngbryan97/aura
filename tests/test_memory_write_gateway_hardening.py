from __future__ import annotations

import pytest

from core.memory.memory_write_gateway import ConcreteMemoryWriteGateway
from core.runtime.gateways import MemoryWriteRequest


def test_default_gateway_uses_hermetic_runtime_root(monkeypatch, tmp_path):
    runtime_root = tmp_path / "aura-runtime"
    monkeypatch.setenv("AURA_TEST_RUNTIME_ROOT", str(runtime_root))

    gateway = ConcreteMemoryWriteGateway(governance_decide=lambda **_kwargs: False)

    assert gateway.root == runtime_root / "memory"


@pytest.mark.asyncio
async def test_memory_write_gateway_denies_async_governance_outage(tmp_path):
    attempted = {"governance": False}

    async def _governance_down(**_kwargs):
        attempted["governance"] = True
        raise RuntimeError("will unavailable")

    gateway = ConcreteMemoryWriteGateway(root=tmp_path, governance_decide=_governance_down)

    with pytest.raises(PermissionError):
        await gateway.write(
            MemoryWriteRequest(
                content={"note": "must not persist"},
                cause="unit-test",
                metadata={"family": "episodic", "record_id": "blocked"},
            )
        )

    assert not (tmp_path / "episodic" / "blocked.json").exists()
    assert attempted["governance"] is True


@pytest.mark.asyncio
async def test_memory_write_receipt_failure_leaves_previous_record_in_place(
    tmp_path,
    monkeypatch,
):
    import core.memory.memory_write_gateway as memory_module
    from core.runtime.atomic_writer import read_json_envelope

    def approve(**_kwargs):
        return {"approved": True, "receipt_id": "will-memory"}

    gateway = ConcreteMemoryWriteGateway(root=tmp_path, governance_decide=approve)
    await gateway.write(
        MemoryWriteRequest(
            content="before",
            cause="unit-test",
            metadata={"family": "episodic", "record_id": "stable"},
        )
    )

    class FailingReceiptStore:
        def emit(self, _receipt):
            raise OSError("receipt disk unavailable")

    monkeypatch.setattr(memory_module, "get_receipt_store", lambda: FailingReceiptStore())
    with pytest.raises(RuntimeError, match="memory_write_publication_failed"):
        await gateway.write(
            MemoryWriteRequest(
                content="after",
                cause="unit-test",
                metadata={"family": "episodic", "record_id": "stable"},
            )
        )

    envelope = read_json_envelope(tmp_path / "episodic" / "stable.json")
    assert envelope["payload"]["content"] == "before"


@pytest.mark.asyncio
async def test_new_memory_write_receipt_failure_never_publishes_the_record(
    tmp_path,
    monkeypatch,
):
    import core.memory.memory_write_gateway as memory_module

    def approve(**_kwargs):
        return {"approved": True, "receipt_id": "will-memory"}

    class FailingReceiptStore:
        def emit(self, _receipt):
            raise OSError("receipt disk unavailable")

    monkeypatch.setattr(memory_module, "get_receipt_store", lambda: FailingReceiptStore())
    gateway = ConcreteMemoryWriteGateway(root=tmp_path, governance_decide=approve)
    with pytest.raises(RuntimeError, match="memory_write_publication_failed"):
        await gateway.write(
            MemoryWriteRequest(
                content="unreceipted",
                cause="unit-test",
                metadata={"family": "episodic", "record_id": "new-record"},
            )
        )

    assert not (tmp_path / "episodic" / "new-record.json").exists()
    assert list((tmp_path / "episodic").iterdir()) == []


@pytest.mark.asyncio
async def test_restart_recall_requires_the_receipt_for_the_exact_record_bytes(tmp_path):
    import asyncio
    import json
    import uuid

    from core.memory.gateway_record_index import GatewayRecordIndex

    gateway = ConcreteMemoryWriteGateway(root=tmp_path, governance_decide=lambda **_: True)
    await gateway.write(MemoryWriteRequest(
        content="an authorized observation", cause="test",
        metadata={"record_id": "source", "family": "episodic"},
    ))
    family = tmp_path / "episodic"
    path = family / "source.json"
    original = path.read_bytes()
    (family / "copied.json").write_bytes(original)
    path.write_bytes(original.replace(b"authorized observation", b"unverified observation"))

    index = GatewayRecordIndex(tmp_path)
    await asyncio.to_thread(index.resync)
    assert index.recent(cause="test") == []
    for record_id in ("source", "copied"):
        assert await gateway.read_record(family="episodic", record_id=record_id) is None

    unacknowledged = json.loads(original)
    unacknowledged["payload"]["memory_write_receipt_id"] = f"memwr-{uuid.uuid4()}"
    path.write_text(json.dumps(unacknowledged))
    await asyncio.to_thread(index.resync)
    assert index.recent(cause="test") == []
    assert await gateway.read_record(family="episodic", record_id="source") is None

    path.write_bytes(original)
    await asyncio.to_thread(index.resync)
    assert [item.memory_id for item in index.recent(cause="test")] == ["source"]
    payload = await gateway.read_record(family="episodic", record_id="source")
    assert payload is not None and payload["content"] == "an authorized observation"


@pytest.mark.asyncio
async def test_memory_governance_context_redacts_secrets_and_hashes_content(tmp_path):
    captured = {}

    def approve(**kwargs):
        captured.update(kwargs)
        return {"approved": True, "receipt_id": "will-memory"}

    gateway = ConcreteMemoryWriteGateway(root=tmp_path, governance_decide=approve)
    await gateway.write(
        MemoryWriteRequest(
            content="private autobiographical content",
            cause="unit-test",
            metadata={
                "family": "episodic",
                "record_id": "private",
                "api_token": "metadata-secret",
                "source": "user",
            },
        )
    )

    context = captured["context"]
    assert context["content_length"] == len("private autobiographical content")
    assert len(context["content_sha256"]) == 64
    assert context["memory_metadata"]["api_token"] == "[REDACTED]"
    assert "private autobiographical content" not in str(captured)
    assert "metadata-secret" not in str(captured)


@pytest.mark.asyncio
async def test_memory_identifiers_reject_path_traversal(tmp_path):
    def approve(**_kwargs):
        return {"approved": True, "receipt_id": "will-memory"}

    gateway = ConcreteMemoryWriteGateway(root=tmp_path, governance_decide=approve)
    with pytest.raises(ValueError, match="memory family"):
        await gateway.write(
            MemoryWriteRequest(
                content="bad",
                cause="unit-test",
                metadata={"family": "../escape", "record_id": "record"},
            )
        )
    with pytest.raises(ValueError, match="memory record_id"):
        await gateway.quarantine("../escape", "bad")


@pytest.mark.asyncio
async def test_quarantine_receipt_failure_restores_source_record(
    tmp_path,
    monkeypatch,
):
    import core.memory.memory_write_gateway as memory_module

    def approve(**_kwargs):
        return {"approved": True, "receipt_id": "will-memory"}

    gateway = ConcreteMemoryWriteGateway(root=tmp_path, governance_decide=approve)
    await gateway.write(
        MemoryWriteRequest(
            content="contested",
            cause="unit-test",
            metadata={"family": "episodic", "record_id": "contested"},
        )
    )

    class FailingReceiptStore:
        def emit(self, _receipt):
            raise OSError("receipt disk unavailable")

    monkeypatch.setattr(memory_module, "get_receipt_store", lambda: FailingReceiptStore())
    with pytest.raises(RuntimeError, match="quarantine_receipt_failed_rolled_back"):
        await gateway.quarantine("contested", "conflicting evidence")

    assert (tmp_path / "episodic" / "contested.json").exists()
    assert not (tmp_path / "_quarantine" / "episodic_contested.json").exists()


@pytest.mark.asyncio
async def test_authorized_memory_uses_the_snapshot_seen_by_governance(tmp_path):
    metadata = {"family": "episodic", "record_id": "one", "nested": {"evidence": ["first"]}}
    request = MemoryWriteRequest("original body", metadata=metadata, cause="original cause")

    async def approve(**fields):
        assert fields["cause"] == "original cause"
        request.content = "later text"
        request.cause = "later cause"
        metadata["family"] = "semantic"
        metadata["nested"]["evidence"].append("later")
        return True

    gateway = ConcreteMemoryWriteGateway(root=tmp_path, governance_decide=approve)
    await gateway.write(request)
    stored = await gateway.read_record(family="episodic", record_id="one")
    assert stored["content"] == "original body"
    assert stored["cause"] == "original cause"
    assert stored["metadata"] == {
        "family": "episodic", "record_id": "one", "nested": {"evidence": ["first"]},
    }


@pytest.mark.asyncio
async def test_quarantine_keeps_a_revision_published_while_approval_waits(tmp_path):
    import asyncio

    awaiting_approval, approve_quarantine = asyncio.Event(), asyncio.Event()

    async def approve(**fields):
        if fields["cause"] == "memory_write_gateway.quarantine":
            awaiting_approval.set()
            await approve_quarantine.wait()
        return True

    gateway = ConcreteMemoryWriteGateway(root=tmp_path, governance_decide=approve)
    metadata = {"family": "episodic", "record_id": "one"}
    await gateway.write(MemoryWriteRequest("first revision", metadata=metadata))

    quarantine = asyncio.create_task(gateway.quarantine("one", "expired"))
    await asyncio.wait_for(awaiting_approval.wait(), timeout=2)
    try:
        await gateway.write(MemoryWriteRequest("new revision", metadata=metadata))
    finally:
        approve_quarantine.set()
    with pytest.raises(RuntimeError, match="memory_quarantine_source_changed"):
        await quarantine
    stored = await gateway.read_record(family="episodic", record_id="one")
    assert stored["content"] == "new revision"
