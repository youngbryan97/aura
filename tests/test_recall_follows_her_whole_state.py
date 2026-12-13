"""What comes back to her follows where her whole inner state stands, and a cue's label no longer hides a stamp.

Two things, found together on 26 October while asking why her recall followed a
nudge to her mood at 0.28 where the structure ground asks 0.30:

- every memory now carries where her unified field stood when it was made,
  and recall is cued by how near the field stands now
  (core/memory/context_at_encoding.py);
- each cue rewrote a candidate's score label and the next cue looked its stamp
  up under the old label, so after a percept arrived her feelings never reached
  a memory the percept had touched.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from core.memory import context_at_encoding as context
from core.phases import memory_retrieval as recall

pytestmark = pytest.mark.unit


def test_a_context_stamp_round_trips_at_half_precision() -> None:
    state = np.linspace(-1.0, 1.0, 256)
    back = context.decode(context.encode(state))
    assert back is not None and back.shape == state.shape
    assert np.max(np.abs(back - state)) < 1e-3
    assert context.decode("not base64 at all!") is None
    assert context.decode(None) is None


def test_a_stamp_already_made_is_kept() -> None:
    first = context.stamp({}, np.ones(4))
    kept = context.stamp(dict(first), np.full(4, -1.0))
    assert kept[context.CONTEXT_KEY] == first[context.CONTEXT_KEY]
    assert context.CONTEXT_KEY not in context.stamp({}, None) or context.context_now() is not None


def test_nearness_is_measured_from_what_the_pool_shares() -> None:
    shared = np.array([5.0, 5.0, 0.0, 0.0])
    stamps = {
        "a": context.encode(shared + np.array([0.0, 0.0, 1.0, 0.0])),
        "b": context.encode(shared + np.array([0.0, 0.0, 0.0, 1.0])),
    }
    contexts, centre = context.distinctive(stamps)
    assert centre is not None
    now = shared + np.array([0.0, 0.0, 1.0, 0.0])
    assert context.near(now, contexts["a"], centre) > context.near(now, contexts["b"], centre)
    # Without the centre both look alike, because what they share dominates.
    assert abs(context.near(now, contexts["a"] + centre, None) - context.near(now, contexts["b"] + centre, None)) < 0.1


def test_only_stamps_of_the_active_field_shape_can_set_its_baseline() -> None:
    active = context.encode(np.array([1.0, 0.0]))
    stale = context.encode(np.ones(3))
    readings, centre = context.distinctive({"active": active, "old": stale, "older": stale}, dimensions=2)
    assert set(readings) == {"active"}
    assert centre is None
    assert context.recorded_context({"context": active, "action": "read", "outcome": "kept"}) is None


def test_a_feeling_still_reaches_a_memory_whose_label_a_cue_rewrote() -> None:
    affect = SimpleNamespace(emotions={"joy": 0.6, "fear": 0.0}, mood_baselines={"joy": 0.1, "fear": 0.1})
    filed = {
        "[memory score=0.400] a day at the sea": "joy:0.500",
        "[memory score=0.400] a night of dread": "fear:0.500",
    }
    # What the percept's cue left: the same memories under new labels.
    candidates = [(0.45, "[memory score=0.450] a day at the sea"), (0.45, "[memory score=0.450] a night of dread")]
    reread = dict((text.split("] ", 1)[1], score) for score, text in recall._cued_by_what_she_feels(candidates, filed, affect, 1.0))
    assert reread["a day at the sea"] > reread["a night of dread"]


def test_where_her_field_stands_raises_what_was_made_there(monkeypatch: pytest.MonkeyPatch) -> None:
    there = np.array([1.0, 0.0, 0.0, 0.0])
    elsewhere = np.array([0.0, 0.0, 0.0, 1.0])
    filed = {
        "[memory score=0.400] made here": context.encode(there),
        "[memory score=0.400] made elsewhere": context.encode(elsewhere),
    }
    monkeypatch.setattr(context, "context_now", lambda: there)
    candidates = [(0.4, "[memory score=0.410] made here"), (0.4, "[memory score=0.410] made elsewhere")]
    reread = dict((text.split("] ", 1)[1], score) for score, text in recall._cued_by_where_she_stands(candidates, filed, 1.0))
    assert reread["made here"] > reread["made elsewhere"]


def test_no_field_leaves_recall_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context, "context_now", lambda: None)
    candidates = [(0.4, "[memory score=0.400] anything")]
    assert recall._cued_by_where_she_stands(candidates, {"[memory score=0.400] anything": context.encode(np.ones(4))}, 1.0) == candidates


def test_the_facade_searches_by_context() -> None:
    from core.memory.memory_facade import MemoryFacade

    here, elsewhere = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    rows = {
        "documents": ["made here", "made elsewhere", "made at rest"],
        "metadatas": [{"context": context.encode(here)}, {"context": context.encode(elsewhere)}, {}],
        "ids": ["1", "2", "3"],
    }
    facade = MemoryFacade.__new__(MemoryFacade)
    facade._vector = SimpleNamespace(_collection=SimpleNamespace(get=lambda include=None: rows))
    found = facade.search_by_context(here, limit=2)
    assert [item.get("content") or item.get("text") for item in found][:1] == ["made here"]


def test_the_searches_read_what_she_wrote_through_the_gateway(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In a subject run the vault was empty and everything she had was in the gateway's records."""
    import core.memory.gateway_record_index as index_module
    import core.memory.memory_write_gateway as gateway_module
    from core.memory.felt_at_encoding import encode as encode_felt
    from core.memory.memory_facade import MemoryFacade

    here, elsewhere = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    entries = [
        SimpleNamespace(content="made here", memory_id="a", metadata={"context": context.encode(here), "felt": encode_felt({"joy": 0.5})}),
        SimpleNamespace(content="made elsewhere", memory_id="b", metadata={"context": context.encode(elsewhere), "felt": encode_felt({"fear": 0.5})}),
    ]
    monkeypatch.setattr(gateway_module, "get_memory_write_gateway", lambda: SimpleNamespace(root=str(tmp_path)))
    monkeypatch.setattr(index_module, "get_gateway_record_index",
                        lambda root: SimpleNamespace(stamped=lambda keys, **_: [
                            entry for entry in entries
                            if any(entry.metadata.get(key) for key in ((keys,) if isinstance(keys, str) else keys))
                        ]))
    facade = MemoryFacade.__new__(MemoryFacade)
    facade._vector = None
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *a, **k: None)
    by_context = facade.search_by_context(here, limit=1)
    by_feeling = facade.search_by_feeling({"joy": 0.4}, limit=1)
    assert [item.get("content") or item.get("text") for item in by_context] == ["made here"]
    assert [item.get("content") or item.get("text") for item in by_feeling] == ["made here"]


def test_recall_is_cued_by_what_the_arriving_percept_makes_her_feel() -> None:
    """Recall runs before the affect phase; it now feels the percept first, on a copy."""
    from core.phases.affect_update import PERCEPT_GAIN, feel_percept
    from core.state.percepts import PERCEPT_EMOTIONS

    kind = next(k for k, names in PERCEPT_EMOTIONS.items() if names)
    named = list(PERCEPT_EMOTIONS[kind])
    emotions = {name: 0.1 for name in named}
    baselines = {name: 0.1 for name in named}
    state = SimpleNamespace(
        affect=SimpleNamespace(emotions=emotions, mood_baselines=baselines, valence=0.0, markers={}),
        world=SimpleNamespace(recent_percepts=[{"type": kind, "intensity": 1.0}]),
    )
    met = recall.as_she_meets_it(state)
    assert all(met.emotions[name] > emotions[name] for name in named)
    assert emotions == {name: 0.1 for name in named}, "her real feelings are left for the affect phase"
    # The same rule the affect phase applies.
    real = dict(emotions)
    feel_percept(real, baselines, {"type": kind, "intensity": 1.0})
    assert real == met.emotions
    assert PERCEPT_GAIN > 0.0


def test_a_percept_the_affect_phase_has_taken_is_not_felt_again() -> None:
    from core.state.percepts import CONSUMED_KEY, PERCEPT_EMOTIONS

    kind = next(k for k, names in PERCEPT_EMOTIONS.items() if names)
    emotions = {name: 0.1 for name in PERCEPT_EMOTIONS[kind]}
    affect = SimpleNamespace(emotions=emotions, mood_baselines={}, valence=0.0, markers={})
    state = SimpleNamespace(affect=affect, world=SimpleNamespace(recent_percepts=[{"type": kind, "intensity": 1.0, CONSUMED_KEY: ["affect"]}]))
    assert recall.as_she_meets_it(state) is affect


def test_the_control_stamps_memories_with_a_state_they_were_not_made_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """The structure ground's control: scrambled stamps keep their spread and lose their truth."""
    import importlib.util
    from pathlib import Path

    from core.memory import felt_at_encoding

    monkeypatch.setattr(felt_at_encoding, "stamp", felt_at_encoding.stamp)
    monkeypatch.setattr(context, "stamp", context.stamp)
    path = Path(__file__).resolve().parents[1] / "tools" / "run_subject_core_content.py"
    spec = importlib.util.spec_from_file_location("content_tool_under_test", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    tool._scramble_stamps(7)

    affect = SimpleNamespace(emotions={"joy": 0.6, "fear": 0.1}, mood_baselines={"joy": 0.1, "fear": 0.1})
    first = felt_at_encoding.stamp({}, affect)[felt_at_encoding.FELT_KEY]
    again = felt_at_encoding.stamp({}, affect)[felt_at_encoding.FELT_KEY]
    assert first == again, "deterministic, so two arms scramble alike"
    scrambled = felt_at_encoding.decode(first)
    assert sorted(scrambled.values()) == [0.5] and "joy" not in scrambled

    state = np.arange(1.0, 9.0)
    stamped = context.decode(context.stamp({}, state)[context.CONTEXT_KEY])
    assert sorted(stamped.tolist()) == sorted(state.tolist())
    assert not np.array_equal(stamped, state)


def test_stamped_recall_filters_transcripts_before_scoring_and_content_deduplication(tmp_path, monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.memory import gateway_record_index, memory_write_gateway
    from core.memory.felt_at_encoding import encode as encode_felt
    from core.memory.memory_facade import MemoryFacade

    here, there = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    scope = SharedPastScope("this-session", "principal", "remote")

    def stamps(vector, emotion):
        return {"context": context.encode(vector), "felt": encode_felt(emotion)}

    own = stamps(here, {"joy": 0.5}) | {"principal_id": "principal", "principal_surface": "remote",
                                         "session_id": "this-session", "conversation_turn": True}
    public = stamps(there, {"fear": 0.5})
    foreign = {**own, "principal_id": "someone-else"}
    other_session = {**own, "session_id": "other-session"}
    records = [SimpleNamespace(content="shared term", metadata=own, memory_id="own"),
               SimpleNamespace(content="ordinary observation", metadata=public, memory_id="public")]
    monkeypatch.setattr(memory_write_gateway, "get_memory_write_gateway", lambda: SimpleNamespace(root=tmp_path))
    monkeypatch.setattr(gateway_record_index, "get_gateway_record_index",
                        lambda root: SimpleNamespace(stamped=lambda keys, **_: [
                            row for row in records
                            if any(row.metadata.get(key) for key in ((keys,) if isinstance(keys, str) else keys))
                        ]))
    vector_rows = {"documents": [], "metadatas": [], "ids": []}
    facade = MemoryFacade.__new__(MemoryFacade)
    facade._vector = SimpleNamespace(_collection=SimpleNamespace(get=lambda **kwargs: vector_rows))

    with bind_shared_past_scope(scope):
        before = (facade.search_by_context(here), facade.search_by_feeling({"joy": 0.5}))
        assert all([hit["id"] for hit in channel] == ["own"] for channel in before)
        vector_rows.update(documents=["shared term", "foreign vector"], metadatas=[foreign, other_session],
                           ids=["foreign-duplicate", "other-vector"])
        records.extend([SimpleNamespace(content="foreign gateway", metadata=foreign, memory_id="foreign-gateway"),
                        SimpleNamespace(content="same person elsewhere", metadata=other_session, memory_id="other-gateway")])
        after = (facade.search_by_context(here), facade.search_by_feeling({"joy": 0.5}))
        assert after == before

    assert [row[2] for row in facade._stamped_memories("felt")] == ["public"]
