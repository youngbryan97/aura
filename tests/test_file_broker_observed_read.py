import hashlib

import pytest

from core.capabilities import file_broker


@pytest.mark.asyncio
async def test_broker_health_depends_on_a_complete_allowed_read(tmp_path, monkeypatch):
    broker = file_broker.SandboxedFileBroker()
    broker._expanded_roots = [tmp_path]
    document = tmp_path / "receipt.txt"
    data = b"Verified content"
    document.write_bytes(data)

    assert broker.observe_health().score is None
    assert await broker.read_file(str(document)) == {"success": True, "content": data.decode(), "size": len(data)}
    assert broker.observe_health().score == 1.0
    assert await broker.file_hash(str(document)) == hashlib.sha256(data).hexdigest()

    def unavailable(*args, **kwargs):
        raise OSError("transient read failure")

    monkeypatch.setattr(broker, "_observe_file", unavailable)
    assert await broker.file_hash(str(document)) == ""
    assert broker.observe_health().score is None


def test_broker_keeps_the_read_limit_when_a_file_grows(tmp_path, monkeypatch):
    monkeypatch.setattr(file_broker, "_MAX_READ_BYTES", 8)
    broker = file_broker.SandboxedFileBroker()
    document = tmp_path / "receipt.txt"
    document.write_bytes(b"four")
    consumed = []

    def consume(chunk):
        consumed.append(chunk)
        with document.open("ab") as writer:
            writer.write(b"more data")

    with pytest.raises(OSError, match="grew during the observation"):
        broker._observe_file(document, consume)
    assert consumed == [b"four"]
    assert broker.observe_health().score is None
