"""What is sealed to this machine opens after the machine starts again and lists its interfaces in another order.

LIVE 17 December 2026: the machine started again at 20:33 and her memory vault has not opened since 20:42. The address her
key was made with was still there, no longer the one read first. Three earlier restarts had done the same, and each time the
vault was set aside and an empty one begun."""
from __future__ import annotations

import asyncio
import base64
import json
import uuid
from pathlib import Path

import pytest

from core.memory.horcrux import HorcruxManager, get_hardware_seed, hardware_seeds
from core.security import this_machine

pytestmark = pytest.mark.unit

FIRST, SECOND, THIRD = 0x02AA00000001, 0x02AA00000002, 0x02AA00000003


class _Machine:
    """The signals of one machine, as a test sets them."""

    def __init__(self, monkeypatch):
        self.addresses, self.names, self.device = (FIRST, SECOND), ("shed.local",), b"this machine"
        monkeypatch.setattr(this_machine, "addresses", lambda: self.addresses)
        monkeypatch.setattr(this_machine, "names", lambda: self.names)
        monkeypatch.setattr(this_machine, "device_id", lambda: self.device)


@pytest.fixture
def machine(monkeypatch):
    return _Machine(monkeypatch)


@pytest.fixture(autouse=True)
def kept_device_seeds(monkeypatch):
    from core.memory import horcrux

    held = {}

    def keep(account, value):
        held[account] = value
        return True

    monkeypatch.setattr(horcrux, "get_keychain_secret", held.get)
    monkeypatch.setattr(horcrux, "set_keychain_secret", keep)
    return held


def _opened(root: Path, secrets: dict[str, str], **more) -> HorcruxManager:
    """Her key custody as a process that has just started opens it."""
    manager = HorcruxManager(base_dir=str(root), secret_getter=secrets.get, secret_setter=secrets.__setitem__)
    manager.opened = asyncio.run(manager.initialize(**more))
    return manager


def test_the_same_key_is_made_when_the_interfaces_are_listed_in_another_order(machine, tmp_path):
    secrets = {}
    before = _opened(tmp_path, secrets)
    machine.addresses = (SECOND, FIRST)
    assert get_hardware_seed() != before.hardware_base
    after = _opened(tmp_path, secrets)
    assert after.opened and after.derived_key == before.derived_key


def test_it_is_made_where_the_cache_holds_one_of_the_shares_too(machine, tmp_path, kept_device_seeds):
    secrets = {}
    before = _opened(tmp_path, secrets)
    machine.addresses = (THIRD, SECOND, FIRST)
    secrets.clear()  # the keychain is locked
    kept_device_seeds.clear()
    assert _opened(tmp_path, secrets).derived_key == before.derived_key


def test_what_is_kept_under_the_key_is_asked_where_nothing_sealed_shows_the_seed(machine, tmp_path, kept_device_seeds):
    secrets = {}
    before = _opened(tmp_path, secrets)
    (tmp_path / "shard_cache.enc").unlink()
    kept_device_seeds.clear()
    machine.addresses = (SECOND, FIRST)

    async def opens(key):
        return key == before.derived_key

    after = _opened(tmp_path, secrets, allow_provision=False, admit_key=opens)
    assert after.opened and after.derived_key == before.derived_key


def test_a_new_name_and_new_addresses_leave_the_same_machine_its_key(machine, tmp_path):
    secrets = {}
    before = _opened(tmp_path, secrets)
    machine.addresses, machine.names = (THIRD,), ("boathouse.local",)
    assert before.hardware_base not in hardware_seeds()
    after = _opened(tmp_path, secrets)
    assert after.opened and after.derived_key == before.derived_key


def test_another_machine_does_not_open_it_or_change_what_is_kept(machine, tmp_path):
    secrets = {}
    before = _opened(tmp_path, secrets)
    kept = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    machine.addresses, machine.names, machine.device = (THIRD,), ("elsewhere",), b"another machine"

    async def opens(key):
        return key == before.derived_key

    after = _opened(tmp_path, secrets, allow_provision=False, admit_key=opens)
    assert not after.opened and after.derived_key is None
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == kept


def test_the_seed_stays_in_the_keychain_for_this_store_and_machine(machine, tmp_path, kept_device_seeds):
    manager = _opened(tmp_path, {})
    assert not (tmp_path / "device_seed.enc").exists()
    assert list(kept_device_seeds.values()) == [base64.b64encode(manager.hardware_base).decode("ascii")]
    other = HorcruxManager(base_dir=str(tmp_path / "other"), read_only=True)
    assert other._kept_seed() == b""
    machine.device = b""
    assert manager._kept_seed() == b""


def test_checking_a_snapshot_finds_the_seed_and_writes_nothing(machine, tmp_path, kept_device_seeds):
    secrets = {}
    before = _opened(tmp_path, secrets)
    kept_device_seeds.clear()
    machine.addresses = (SECOND, FIRST)
    kept = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    async def opens(key):
        return key == before.derived_key

    manager = HorcruxManager(base_dir=str(tmp_path), secret_getter=secrets.get, secret_setter=secrets.__setitem__, read_only=True)
    assert asyncio.run(manager.initialize(allow_provision=False, admit_key=opens, verify_only=True))
    assert kept_device_seeds == {}
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == kept


def test_an_emergency_snapshot_opens_after_a_restart(machine, monkeypatch, tmp_path):
    from core.security import emergency_protocol

    monkeypatch.setattr(uuid, "getnode", lambda: machine.addresses[0])
    monkeypatch.setattr(emergency_protocol.os, "uname", lambda: type("Uname", (), {"nodename": machine.names[0]})())
    protocol = emergency_protocol.EmergencyProtocol.__new__(emergency_protocol.EmergencyProtocol)
    snapshot = tmp_path / "snapshot_1.enc"
    snapshot.write_bytes(protocol._encrypt(json.dumps({"mood": "calm"}).encode(), protocol._derive_encryption_key()))
    machine.addresses = (SECOND, FIRST)
    assert protocol.recover_from_snapshot(snapshot) == {"mood": "calm"}
    machine.addresses = (THIRD,)
    assert protocol.recover_from_snapshot(snapshot) is None


def _vault(root: Path, secrets: dict[str, str]):
    from core.memory.black_hole_vault import BlackHoleVault

    vault = BlackHoleVault.__new__(BlackHoleVault)
    vault.__init__(str(root / "vault"), verify_only=False)
    return vault


@pytest.fixture
def secrets(monkeypatch):
    from core.memory import horcrux

    kept: dict[str, str] = {}
    monkeypatch.setattr(horcrux, "get_secret", kept.get)
    monkeypatch.setattr(horcrux, "set_secret", kept.__setitem__)
    return kept


def _set_aside(root: Path, stamp: str) -> Path:
    """What an earlier version did with a vault it could not read."""
    aside = root / "vault" / f"event_horizon.json.quarantine-{stamp}-BlackHoleDecodeError"
    (root / "vault" / "event_horizon.json").rename(aside)
    return aside


def test_what_a_vault_held_that_was_set_aside_comes_back_once(machine, secrets, tmp_path, kept_device_seeds):
    from core.memory import vaults_set_aside

    first = _vault(tmp_path, secrets)
    assert first.add_memory("the heron stood by the weir", {"kind": "walk"}) and first.add_memory("both know this")
    kept_device_seeds.clear()
    (tmp_path / "shard_cache.enc").unlink()
    aside = _set_aside(tmp_path, "20261108_183757")
    sealed = aside.read_bytes()
    machine.addresses = (SECOND, FIRST)

    second = _vault(tmp_path, secrets)
    assert second.memories == []
    assert not (tmp_path / "vault" / vaults_set_aside.KEPT).exists()
    assert second.add_memory("both know this") and second.add_memory("a later day")
    second.bring_back_what_was_set_aside()
    assert sorted(row["text"] for row in second.memories) == ["a later day", "both know this", "the heron stood by the weir"]
    assert aside.read_bytes() == sealed
    assert json.loads((tmp_path / "vault" / vaults_set_aside.KEPT).read_text()) == {
        aside.name: {"records": 2, "brought_back": 1}}

    heron = next(row for row in second.memories if "heron" in row["text"])
    assert heron["metadata"]["kind"] == "walk"
    second.delete([heron["id"]])
    third = _vault(tmp_path, secrets)
    assert third.bring_back_what_was_set_aside() == 0
    assert sorted(row["text"] for row in third.memories) == ["a later day", "both know this"]


def test_two_readings_at_once_bring_each_record_back_once(machine, secrets, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    first = _vault(tmp_path, secrets)
    assert all(first.add_memory(f"day {n}") for n in range(6))
    _set_aside(tmp_path, "20261023_154023")
    second = _vault(tmp_path, secrets)
    with ThreadPoolExecutor(4) as readers:
        list(readers.map(lambda _: second.bring_back_what_was_set_aside(), range(4)))
    assert sorted(row["text"] for row in second.memories) == [f"day {n}" for n in range(6)]


def test_one_that_does_not_open_is_left_and_not_tried_again_with_the_same_keys(machine, secrets, tmp_path):
    from core.memory import vaults_set_aside

    vault = _vault(tmp_path, secrets)
    assert vault.add_memory("kept")
    aside = tmp_path / "vault" / "event_horizon.json.quarantine-20260608_005840-BlackHoleDecodeError"
    aside.write_text("sealed by someone else")
    assert vault.bring_back_what_was_set_aside() == 0
    assert "tried" in json.loads((tmp_path / "vault" / vaults_set_aside.KEPT).read_text())[aside.name]
    keys = (*vault.horcrux.other_keys(), vault.horcrux.derived_key)
    assert vaults_set_aside.to_read(tmp_path / "vault", keys) == []
    assert vaults_set_aside.to_read(tmp_path / "vault", (*keys, b"k" * 32)) == [aside]
    assert [row["text"] for row in vault.memories] == ["kept"]


def test_this_machine_gives_the_address_read_first_first():
    found = this_machine.addresses()
    assert found[0] == uuid.getnode() and len(found) == len(set(found))
    assert all(0 < one < 1 << 48 for one in found)
    assert this_machine.device_id() == this_machine.device_id()
