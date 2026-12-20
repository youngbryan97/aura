import base64
import hashlib
import json
from pathlib import Path

import pytest

from core.memory.horcrux import HorcruxManager, reconstruct_secret, split_secret


def _manager(tmp_path: Path) -> HorcruxManager:
    store: dict[str, str] = {}

    def getter(key: str) -> str | None:
        return store.get(key)

    def setter(key: str, value: str) -> None:
        store[key] = value

    manager = HorcruxManager(base_dir=str(tmp_path), secret_getter=getter, secret_setter=setter)
    manager.hardware_base = b"aura-hardware-seed".ljust(32, b"0")
    return manager


def test_shamir_split_reconstructs_threshold_secret() -> None:
    secret = b"0123456789abcdef0123456789abcdef"
    shares = split_secret(secret, threshold=3, num_shares=5)

    recovered = reconstruct_secret({1: shares[1], 3: shares[3], 5: shares[5]})

    assert recovered == secret


def test_keychain_shard_uses_injected_secret_store(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    manager._save_keychain_sync(1, b"keychain-shard", service="AuraHorcrux")

    assert manager._load_keychain_sync(service="AuraHorcrux") == (1, b"keychain-shard")


@pytest.mark.asyncio
async def test_snapshot_check_authenticates_without_installing_or_healing_key_custody(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    manager = _manager(tmp_path)
    secret = b"a-test-key".ljust(32, b"0")
    shards = split_secret(secret, threshold=3, num_shares=5)
    for index, loader in enumerate(("_load_keychain", "_load_zshrc", "_load_file"), start=1):
        monkeypatch.setattr(manager, loader, AsyncMock(return_value=(index, shards[index])))
    heal = AsyncMock()
    write_cache = Mock()
    monkeypatch.setattr(manager, "heal", heal)
    monkeypatch.setattr(manager, "_save_shard_cache", write_cache)
    expected = hashlib.sha256(secret + manager.hardware_base).digest()
    admits = AsyncMock(side_effect=lambda candidate: candidate == expected)

    assert await manager.initialize(allow_provision=False, admit_key=admits, verify_only=True)
    admits.assert_awaited_once_with(expected)
    assert manager.derived_key is None
    heal.assert_not_awaited()
    write_cache.assert_not_called()


def test_snapshot_check_does_not_provision_a_missing_local_device_seed(tmp_path, monkeypatch):
    from core.memory import horcrux

    monkeypatch.setattr(horcrux, "state_root", lambda: tmp_path)
    with pytest.raises(FileNotFoundError, match="no readable device seed"):
        horcrux._load_or_create_local_hardware_seed(read_only=True)
    assert not (tmp_path / ".hardware_seed").exists()


@pytest.mark.asyncio
async def test_shard_status_leaves_unobserved_recovery_material_out(tmp_path: Path, monkeypatch) -> None:
    manager = _manager(tmp_path)
    monkeypatch.setattr(manager, "_load_legacy_env", lambda: (None, None))
    manager._save_keychain_sync(1, b"test-shard")

    assert await manager.check_shards() == {1: True, 2: False, 3: False, 4: False}


def test_shard_cache_is_encrypted_and_round_trips(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    shards = {1: b"one", 2: b"two", 3: b"three"}

    manager._save_shard_cache(shards)

    cache_text = (tmp_path / "shard_cache.enc").read_text(encoding="utf-8")
    envelope = json.loads(cache_text)
    assert envelope["version"] == 2
    assert base64.b64encode(b"three").decode() not in cache_text
    assert manager._load_shard_cache() == shards


def test_shard_cache_reads_legacy_xor_payload(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    raw = json.dumps({"1": base64.b64encode(b"one").decode()}).encode()
    mask = (manager.hardware_base * (len(raw) // 32 + 1))[: len(raw)]
    encoded = bytes(a ^ b for a, b in zip(raw, mask, strict=True))
    (tmp_path / "shard_cache.enc").write_bytes(encoded)

    assert manager._load_shard_cache() == {1: b"one"}


def test_file_and_hint_shards_round_trip(tmp_path: Path) -> None:
    manager = _manager(tmp_path)

    manager._save_file_sync(3, b"file-shard")
    manager._save_hint_sync(b"hint-shard", "answer")

    assert manager._load_file_sync() == (3, b"file-shard")
    assert manager._load_hint_sync("answer") == (4, b"hint-shard")
    assert manager._load_hint_sync("wrong") != (4, b"hint-shard")


@pytest.mark.asyncio
@pytest.mark.parametrize("recoverable_shards", [False, True])
async def test_protected_storage_prevents_provisioning_or_healing_without_key_admission(
    tmp_path: Path, monkeypatch, recoverable_shards,
) -> None:
    manager = _manager(tmp_path)
    shards = split_secret(b"m" * 32, threshold=3, num_shares=5) if recoverable_shards else {}

    def reader(index):
        async def read():
            return (index, shards[index]) if index in shards else (None, None)
        return read

    async def unexpected_write(*_args):
        pytest.fail("rejected storage recovery must leave key custody unchanged")

    asked = []

    async def reject(key):
        asked.append(key)
        return False

    monkeypatch.setattr(manager, "_load_keychain", reader(1))
    monkeypatch.setattr(manager, "_load_zshrc", reader(2))
    monkeypatch.setattr(manager, "_load_file", reader(3))
    monkeypatch.setattr(manager, "heal", unexpected_write)
    monkeypatch.setattr(manager, "shatter_new", unexpected_write)
    assert not await manager.initialize(allow_provision=False, admit_key=reject)
    assert asked[:1] == ([hashlib.sha256(b"m" * 32 + manager.hardware_base).digest()] if recoverable_shards else [])
    assert len(asked) == len(set(asked))
    assert manager.derived_key is None
    assert not (tmp_path / "shard_cache.enc").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("damaged", [False, True])
async def test_healing_restores_the_original_share_and_reopens_without_the_backup(tmp_path, monkeypatch, damaged):
    manager = _manager(tmp_path)
    secret = b"m" * 32
    original = split_secret(secret, threshold=3, num_shares=5)
    primary = {1: original[1], 2: original[2]}
    if damaged:
        primary[3] = bytes(value ^ 1 for value in original[3])
    cache = {3: original[3]}
    writes = []

    def reader(index):
        async def read():
            return (index, primary[index]) if index in primary else (None, None)
        return read

    async def save(index, shard):
        writes.append((index, shard))
        primary[index] = shard

    expected = hashlib.sha256(secret + manager.hardware_base).digest()

    async def admit(candidate):
        return candidate == expected

    monkeypatch.setattr(manager, "_load_keychain", reader(1))
    monkeypatch.setattr(manager, "_load_zshrc", reader(2))
    monkeypatch.setattr(manager, "_load_file", reader(3))
    monkeypatch.setattr(manager, "_save_keychain", save)
    monkeypatch.setattr(manager, "_save_zshrc", save)
    monkeypatch.setattr(manager, "_save_file", save)
    monkeypatch.setattr(manager, "_load_shard_cache", lambda: cache.copy())
    monkeypatch.setattr(manager, "_save_shard_cache", cache.update)
    assert await manager.initialize(allow_provision=False, admit_key=admit)
    assert writes == [(3, original[3])]
    assert reconstruct_secret(primary) == secret

    cache.clear()
    manager.derived_key = None
    assert await manager.initialize(allow_provision=False, admit_key=admit)
    assert manager.derived_key == expected and len(writes) == 1


def test_domain_separated_subkeys_are_stable_distinct_and_bound_to_root(
    tmp_path: Path,
) -> None:
    manager = _manager(tmp_path)
    with pytest.raises(RuntimeError, match="not initialized"):
        manager.derive_subkey("rlc.verified_replay_sft.partition.v1")

    manager.derived_key = b"r" * 32
    partition = manager.derive_subkey(
        "rlc.verified_replay_sft.partition.v1"
    )
    dedup = manager.derive_subkey("rlc.verified_replay_sft.dedup.v1")

    assert len(partition) == 32
    assert partition == manager.derive_subkey(
        "rlc.verified_replay_sft.partition.v1"
    )
    assert partition != dedup
    assert manager.derived_key not in (partition, dedup)
    first_identity = manager.key_identity_sha256
    assert len(first_identity) == 64
    assert manager.derived_key.hex() not in first_identity

    manager.derived_key = b"s" * 32
    assert manager.key_identity_sha256 != first_identity
    assert manager.derive_subkey(
        "rlc.verified_replay_sft.partition.v1"
    ) != partition


def test_subkey_api_rejects_malformed_active_root(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.derived_key = b"too-short"

    with pytest.raises(RuntimeError, match="not initialized"):
        _ = manager.key_identity_sha256
    with pytest.raises(RuntimeError, match="not initialized"):
        manager.derive_subkey("rlc.verified_replay_sft.partition.v1")


@pytest.mark.parametrize(
    "context",
    ("", "UPPERCASE", "contains spaces", "../escape", "x" * 129),
)
def test_subkey_context_rejects_ambiguous_or_unbounded_names(
    tmp_path: Path,
    context: str,
) -> None:
    manager = _manager(tmp_path)
    manager.derived_key = hashlib.sha256(b"test-root").digest()

    with pytest.raises(ValueError, match="context is invalid"):
        manager.derive_subkey(context)
