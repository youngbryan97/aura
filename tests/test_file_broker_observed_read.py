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


@pytest.mark.asyncio
async def test_distinct_brokers_publish_distinct_versions(tmp_path):
    import asyncio
    from pathlib import Path

    left, right = file_broker.SandboxedFileBroker(), file_broker.SandboxedFileBroker()
    left._expanded_roots = right._expanded_roots = [tmp_path]
    target = tmp_path / "record.txt"
    target.write_bytes(b"existing")

    one, two = await asyncio.gather(
        left.write_file(str(target), "first write"),
        right.write_bytes(str(target), b"second write"),
    )

    assert one["success"] and two["success"]
    assert one["path"] != two["path"]
    assert target.read_bytes() == b"existing"
    for result, payload in ((one, b"first write"), (two, b"second write")):
        assert Path(result["path"]).read_bytes() == payload
        assert result["hash"] == hashlib.sha256(payload).hexdigest()


@pytest.mark.asyncio
async def test_rollback_is_bound_to_its_published_file_version(tmp_path):
    broker = file_broker.SandboxedFileBroker()
    broker._expanded_roots = [tmp_path]
    target = tmp_path / "record.txt"

    assert (await broker.write_file(str(target), "first"))["success"]
    assert (await broker.write_file(str(target), "second", overwrite=True))["success"]
    assert (await broker.rollback_last())["success"]
    assert target.read_bytes() == b"first"

    replacement = target.with_name("replacement.txt")
    replacement.write_bytes(b"first")
    replacement.replace(target)

    assert not (await broker.rollback_last())["success"]
    assert broker.get_status()["operations"] == 1
    assert target.read_bytes() == b"first"


@pytest.mark.asyncio
async def test_rollback_of_a_new_file_requires_the_gateway_to_remove_it(tmp_path, monkeypatch):
    broker = file_broker.SandboxedFileBroker()
    broker._expanded_roots = [tmp_path]
    target = tmp_path / "new.txt"
    assert (await broker.write_file(str(target), "original"))["success"]

    gateway = file_broker.get_file_write_gateway()
    with monkeypatch.context() as override:
        override.setattr(gateway, "delete_file", lambda *_args, **_kwargs: False)
        assert not (await broker.rollback_last())["success"]
    assert target.read_bytes() == b"original"
    assert broker.get_status()["operations"] == 1

    assert (await broker.rollback_last())["success"]
    assert not target.exists()
    assert broker.get_status()["operations"] == 0


@pytest.mark.asyncio
async def test_overwrite_backups_are_bounded_and_released(tmp_path, monkeypatch):
    monkeypatch.setattr(file_broker, "_MAX_ROLLBACK_BYTES", 5)
    broker = file_broker.SandboxedFileBroker()
    broker._expanded_roots = [tmp_path]

    for name in ("a", "b"):
        target = tmp_path / name
        target.write_bytes(b"four")
        assert (await broker.write_file(str(target), "different", overwrite=True))["success"]

    assert broker.get_status()["operations"] == 1
    assert broker.get_status()["rollback_bytes"] == 4
    assert (await broker.rollback_last())["success"]
    assert broker.get_status()["rollback_bytes"] == 0
    assert (tmp_path / "b").read_bytes() == b"four"

    assert not (await broker.write_file(str(tmp_path / "a"), "new", overwrite=True))["success"]
    assert (tmp_path / "a").read_bytes() == b"different"
