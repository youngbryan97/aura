"""Her saved state keeps every feeling she has, and every marker of one.

On 22 October her saved state held her eight highest emotions and her first
twelve affect markers. She boots from it, so a restart set the other thirty-six
feelings back to their defaults, and the appraisal's marker, the thirteenth,
never reached the record.
"""
from __future__ import annotations

import json
from datetime import datetime

import pytest

from core.state.aura_state import AuraState
from core.state.state_repository import StateRepository


def test_the_hot_snapshot_keeps_every_emotion_and_where_it_rests():
    state = AuraState()
    for index, name in enumerate(sorted(state.affect.emotions)):
        state.affect.emotions[name] = index / 100.0
    saved = json.loads(StateRepository(is_vault_owner=True)._serialize_transport_snapshot(state))["affect"]
    assert set(saved["emotions"]) == set(state.affect.emotions)
    assert set(saved["mood_baselines"]) == set(state.affect.emotions) & set(state.affect.mood_baselines)


def test_the_hot_snapshot_keeps_a_thirteenth_marker():
    state = AuraState()
    for index in range(16):
        state.affect.markers[f"reading_{index}"] = {"value": index}
    state.affect.markers["appraisal"] = {"felt": {"anger": 0.4}}
    saved = json.loads(StateRepository(is_vault_owner=True)._serialize_transport_snapshot(state))["affect"]
    assert saved["markers"]["appraisal"] == {"felt": {"anger": 0.4}}
    assert len(saved["markers"]) == 17


def test_a_restart_from_it_brings_back_a_low_feeling():
    repo = StateRepository(is_vault_owner=True)
    state = AuraState()
    state.affect.emotions["remorse"] = 0.37
    restored = repo._deserialize(repo._serialize_transport_snapshot(state))
    assert restored.affect.emotions["remorse"] == 0.37


@pytest.mark.asyncio
async def test_recovery_evidence_names_the_state_and_fields_actually_loaded(monkeypatch, tmp_path):
    from core.brain import present_moment
    from core.governance_context import local_internal_governed_scope
    from core.runtime import service_access

    path = str(tmp_path / "recovery.db")
    monkeypatch.setattr("core.state.state_repository.SharedMemoryTransport", lambda **_kwargs: None)
    monkeypatch.setattr(StateRepository, "_start_consumer_task", lambda _self: None)
    writer = StateRepository(db_path=path, is_vault_owner=True)
    await writer.initialize()
    try:
        state = writer._current.derive("verified change before restart")
        state.affect.arousal = 0.35
        payload = json.loads(writer._serialize(state))
        # This older schema kept only arousal. A later default must never be
        # reported as part of what was recovered.
        payload["affect"] = {"arousal": state.affect.arousal}
        with local_internal_governed_scope("test.state_checkpoint", domain="state_mutation"):
            await writer._commit_to_db(state, json.dumps(payload))
    finally:
        await writer.close()

    reopened = StateRepository(db_path=path, is_vault_owner=True)
    try:
        await reopened.initialize()
        monkeypatch.setattr(service_access, "resolve_state_repository", lambda: reopened)
        recovery = reopened.restored_state
        assert recovery is not None
        assert recovery.state_id == state.state_id and recovery.version == state.version
        assert recovery.recorded_at == state.updated_at
        assert reopened._current.affect.arousal == 0.35
        assert recovery.affect_fields == frozenset({"arousal"})
        text = present_moment._restored_state_line()
        assert datetime.fromtimestamp(state.updated_at).astimezone().isoformat(timespec="seconds") in text
        assert "included saved arousal" in text and "valence" not in text
    finally:
        await reopened.close()
