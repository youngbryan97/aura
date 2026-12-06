"""Her LoRA bridge's buffer is written inside the scope her own maintenance writes are governed by.

On the day run of 1 November her disk was full, her emergency protocol flushed the bridge, and the live runtime
refused the bare write: "file_write_gateway.write_text:crsm_lora_bridge.persist_buffer called outside governed
context", escalated as a critical fault of the emergency protocol.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_the_buffer_write_passes_strict_governance(tmp_path, monkeypatch):
    from core.consciousness import crsm_lora_bridge as bridge_module
    from core.runtime import file_write_gateway as gateway_module

    target = tmp_path / "crsm_buffer.jsonl"
    monkeypatch.setattr(bridge_module, "PERSIST_PATH", target)
    import core.governance_context as governance

    monkeypatch.setattr(gateway_module, "governance_runtime_active", lambda: True)
    monkeypatch.setattr(governance, "governance_runtime_active", lambda: True)
    recorded: list[object] = []
    monkeypatch.setattr(bridge_module, "record_degradation", lambda *a, **k: recorded.append(a))
    bridge = bridge_module.CRSMLoraBridge()
    bridge._persist_buffer()
    assert target.exists()
    assert not recorded


def test_a_bare_write_is_still_refused(tmp_path, monkeypatch):
    """The scope is what lets it through: the same write without it is refused."""
    from core.governance_context import GovernanceViolationError
    from core.runtime import file_write_gateway as gateway_module

    import core.governance_context as governance

    monkeypatch.setattr(gateway_module, "governance_runtime_active", lambda: True)
    monkeypatch.setattr(governance, "governance_runtime_active", lambda: True)
    with pytest.raises(GovernanceViolationError):
        gateway_module.write_text_behind(
            tmp_path / "x.jsonl", "", source="crsm_lora_bridge.persist_buffer"
        )


def _capture(bridge, turn_id: str, after: float) -> None:
    bridge.pre_inference_capture(
        turn_id=turn_id, surprise_magnitude=0.5, hedonic_score=0.25, crsm_hidden_norm=0.75,
    )
    bridge.post_inference_capture(turn_id=turn_id, hedonic_after=after)


def test_new_observations_can_arrive_during_a_snapshot(tmp_path, monkeypatch):
    import json
    import threading

    from core.consciousness import crsm_lora_bridge as bridge_module
    from core.runtime import file_write_gateway as gateway_module
    from core.runtime.lockdep import assert_no_locks_held

    target = tmp_path / "snapshot.jsonl"
    monkeypatch.setattr(bridge_module, "PERSIST_PATH", target)
    real_write = gateway_module.atomic_write_text
    began = threading.Event()
    released = threading.Event()
    writes = []

    def wait_write(path, value, **kwargs):
        assert_no_locks_held("fsync", strict=True)
        writes.append(value)
        if len(writes) == 1:
            began.set()
            assert released.wait(4.0)
        real_write(path, value, **kwargs)

    monkeypatch.setattr(gateway_module, "atomic_write_text", wait_write)
    bridge = bridge_module.CRSMLoraBridge()
    assert bridge.observe_health().score is None
    _capture(bridge, "first", 0.40)
    writer = threading.Thread(target=bridge.flush_all)
    writer.start()
    try:
        assert began.wait(4.0)
        _capture(bridge, "second", 0.80)
        bridge.flush_all()
        assert bridge.observe_health().score == 1.0
    finally:
        released.set()
        writer.join(4.0)
    assert not writer.is_alive()
    assert [json.loads(line)["hedonic_after"] for line in target.read_text().splitlines()] == [0.40, 0.80]
    assert bridge.get_status()["observation_snapshots_written"] == 2


def test_failed_snapshot_is_counted_only_on_recovery(tmp_path, monkeypatch):
    from core.consciousness import crsm_lora_bridge as bridge_module
    from core.runtime import file_write_gateway as gateway_module

    monkeypatch.setattr(bridge_module, "PERSIST_PATH", tmp_path / "capture.jsonl")
    real_write = gateway_module.atomic_write_text

    def unavailable(*_args, **_kwargs):
        raise OSError("disk not available")

    bridge = bridge_module.CRSMLoraBridge()
    _capture(bridge, "checked", 0.5)
    monkeypatch.setattr(gateway_module, "atomic_write_text", unavailable)
    bridge.flush_all()
    assert bridge.observe_health().score == 0.0
    assert bridge.get_status()["observation_snapshots_written"] == 0
    assert len(bridge.recent_observations()) == 1
    monkeypatch.setattr(gateway_module, "atomic_write_text", real_write)
    bridge.flush_all()
    assert bridge.observe_health().score == 1.0
    assert bridge.get_status()["observation_snapshots_written"] == 1
