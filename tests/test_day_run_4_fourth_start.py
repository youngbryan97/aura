"""What the fourth start of day run 4 (9 and 10 November 2026) found, each measured where it happens.

Her journal recorded no entry in 591 attempts across both log files: composed through the full cognitive cycle, it
was read as a task, wrapped in about 100,000 characters and judged by the gates for a reply to a person. Each failure
was a loss her resilience took, and from the minute of the first one her cortisol held above its crisis line, blocking
her initiative and expression for six hours.

The background brainstem was loaded and shed eight times in 71 minutes: admission asked for its footprint and half
again, and the inference gate sheds background workers when free memory falls below the cortex's load reserve plus
the fallback reserve, a higher line.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.brain import llm_background_deferral as deferral
from core.brain import narrative_memory


@pytest.mark.asyncio
async def test_her_journal_indexes_the_record_without_generation(monkeypatch):
    episode = SimpleNamespace(timestamp=1_700_000_000.0, episode_id="e1")
    deleted, written, asked = [], [], []

    class Episodic:
        async def recall_recent_async(self, limit=20):
            return [episode]

        async def delete_episodes_async(self, ids):
            deleted.extend(ids)

    class Memory:
        async def add_memory(self, text, metadata):
            written.append((text, metadata))
            return True

    class Brain:
        async def think(self, *args, **kwargs):
            raise AssertionError("a journal is not a turn of the full cognitive cycle")

        async def generate(self, prompt, **kwargs):
            asked.append(kwargs)
            return "I read a post and found five more. A plain afternoon."

    monkeypatch.setattr(narrative_memory, "get_episodic_memory", lambda: Episodic())
    monkeypatch.setattr(narrative_memory, "get_runtime_service", lambda name, default=None: Memory())
    engine = narrative_memory.NarrativeEngine(SimpleNamespace(cognitive_engine=Brain()))
    async def account_already_kept(*_):
        return None
    monkeypatch.setattr(engine, "_record_completed_day", account_already_kept)
    await engine.consolidate_episodes()

    assert not asked and not deleted
    assert written and written[0][1]["source_episode_ids"] == ["e1"]
    assert written[0][1]["type"] == "narrative_journal"
    assert written[0][1]["provenance_source"] == "consolidated"


@pytest.mark.asyncio
async def test_completed_day_counts_authoritative_episodes_and_survives_restart(tmp_path, monkeypatch):
    from datetime import datetime
    from unittest.mock import AsyncMock

    from core.memory.episodic_memory import EpisodicMemory
    from core.memory.memory_facade import MemoryFacade
    from core.memory.memory_write_gateway import ConcreteMemoryWriteGateway

    episodes = EpisodicMemory(db_path=str(tmp_path / "episodes.sqlite3"))
    start = datetime(2026, 11, 10).timestamp()
    stop = datetime(2026, 11, 11).timestamp()
    with episodes._get_conn() as conn:
        conn.executemany(
            "INSERT INTO episodes(episode_id, timestamp, action, context, outcome, success, "
            "source_authoritative, superseded_at) VALUES (?, ?, ?, '', '', ?, ?, ?)",
            [
                ("success", start, "read", 1, 1, 0),
                ("failure", stop - 1, "compute", 0, 1, 0),
                ("old", start + 5, "read", 0, 0, start + 10),
                ("superseded", start + 5, "read", 1, 1, start + 10),
                ("next-day", stop, "write", 1, 1, 0),
            ],
        )
    gateway = ConcreteMemoryWriteGateway(root=tmp_path / "memory", governance_decide=lambda **_: {"approved": True})
    monkeypatch.setattr("core.memory.memory_write_gateway.get_memory_write_gateway", lambda: gateway)
    monkeypatch.setattr("core.constitution.get_constitutional_core", lambda *_args, **_kwargs: SimpleNamespace(
        approve_memory_write=AsyncMock(return_value=(True, "ok")),
    ))
    monkeypatch.setattr(narrative_memory, "get_episodic_memory", lambda: episodes)
    memory = MemoryFacade()
    brain = SimpleNamespace(generate=AsyncMock(side_effect=AssertionError("episode counts require no model")))
    engine = narrative_memory.NarrativeEngine(SimpleNamespace(cognitive_engine=brain))
    await engine._record_completed_day(memory, stop + 4 * 3600)
    record_id = "narrative-episode-account-2026-11-10"
    account = await gateway.read_record(family="episodic", record_id=record_id)
    assert account["metadata"]["episode_window"] == {
        "start": start, "stop": stop, "recorded": 2, "succeeded": 1, "failed": 1, "distinct_actions": 2,
    }
    assert account["metadata"]["provenance_source"] == "consolidated"
    restarted = narrative_memory.NarrativeEngine(SimpleNamespace(cognitive_engine=brain))
    await restarted._record_completed_day(memory, stop + 5 * 3600)
    assert await gateway.read_record(family="episodic", record_id=record_id) == account
    brain.generate.assert_not_awaited()


def test_the_brainstem_is_not_loaded_where_the_shed_would_take_it(monkeypatch):
    import core.brain.llm.how_big_is_the_checkpoint as size
    import core.brain.llm.model_registry as registry
    import core.runtime.service_access as access

    monkeypatch.setattr(registry, "get_brainstem_path", lambda: "/models/brainstem")
    monkeypatch.setattr(size, "_projected_model_footprint_gb", lambda path: 7.0)
    monkeypatch.setattr(access, "resolve_inference_gate",
                        lambda: SimpleNamespace(_primary_load_required_gb=lambda: 20.0))
    monkeypatch.setenv("AURA_FALLBACK_RESIDENT_RESERVE_GB", "8.0")
    # Room for it above the line the shed keeps: 7 + (20 + 8), not 7 x 1.5.
    assert deferral._floor_for_the_model_on_this_lane() == pytest.approx(35.0)


def test_without_a_gate_the_footprint_floor_holds(monkeypatch):
    import core.brain.llm.how_big_is_the_checkpoint as size
    import core.brain.llm.model_registry as registry
    import core.runtime.service_access as access

    monkeypatch.setattr(registry, "get_brainstem_path", lambda: "/models/brainstem")
    monkeypatch.setattr(size, "_projected_model_footprint_gb", lambda path: 7.0)
    monkeypatch.setattr(access, "resolve_inference_gate", lambda: None)
    monkeypatch.setenv("AURA_FALLBACK_RESIDENT_RESERVE_GB", "8.0")
    assert deferral._floor_for_the_model_on_this_lane() == pytest.approx(15.0)
