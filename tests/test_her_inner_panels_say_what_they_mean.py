"""Five of her inner panels are drawn from the records behind them, not from text written for her model.

6 December 2026 the panels showed strings like ``[Phenomenal focus: I am moderately aware of an inner cognitive event]``,
``[8s ago | → | sig=0.6] Phenomenal surge: qualia intensity ||q||=0.62`` five times over, and ``Earlier: Mode=reactive |
Objective=none``. Two panels showed nothing: the page read ``d.consolidator`` where the server sent
``d.substrate.consolidator``, and the learning panel counted only this session.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.consciousness.temporal_binding import TemporalBindingEngine, TemporalEvent
from core.state.aura_state import AuraState, exchanges_in_summary
from core.state.readings_of_her import (
    affect_reading,
    body_reading,
    drive_reading,
    is_a_reading_of_her,
    read_reading,
    surge_reading,
    surprise_reading,
)
from interface import what_the_panels_show as show

ROOT = Path(__file__).resolve().parent.parent


def test_the_conversation_she_condensed_reads_back_as_who_said_what() -> None:
    state = AuraState()
    said = state._summarize_messages(
        [
            {"role": "user", "content": "Why does bread need kneading?"},
            {"role": "assistant", "content": "Kneading develops gluten. " + "It traps gas as the dough rises. " * 8},
            {"role": "thought", "content": "that went well"},
            {"role": "system", "content": "not said by anyone"},
        ]
    )
    restored = "Mode=reactive | Objective=none | Commitments=none | Coherence=0.76"
    summary = f"Earlier: {restored} Recent: {said}"
    read = exchanges_in_summary(summary)
    assert [item["speaker"] for item in read] == ["user", "assistant", "thought"]
    assert read[0] == {"speaker": "user", "text": "Why does bread need kneading?", "cut": False}
    assert read[1]["cut"] is True and len(read[1]["text"]) == 160
    assert all("Mode=" not in item["text"] for item in read)
    assert exchanges_in_summary("") == [] and exchanges_in_summary(restored) == []


def test_the_last_line_before_each_cut_of_the_summary_is_marked_cut() -> None:
    earlier = "Earlier: " + " | ".join(f"User focused on: question {i:03d} " + "x" * 20 for i in range(30))[:600]
    recent = " | ".join(f"Aura responded with: answer {i:03d} " + "y" * 20 for i in range(40))[:800]
    read = exchanges_in_summary(f"{earlier} Recent: {recent}")
    users = [item for item in read if item["speaker"] == "user"]
    assert users[-1]["cut"] and not any(item["cut"] for item in users[:-1])
    assert read[-1]["cut"] and not any(item["cut"] for item in read[len(users):-1])
    short = exchanges_in_summary("Earlier: User focused on: a? Recent: Aura responded with: b.")
    assert not any(item["cut"] for item in short)


def test_a_condensed_line_that_runs_on_into_something_else_stops_where_a_snippet_could() -> None:
    summary = "Aura responded with: The overtones. | Mode=reactive | Objective=" + "x" * 200
    assert exchanges_in_summary(summary) == [{"speaker": "assistant", "text": "The overtones.", "cut": False}]


@pytest.mark.parametrize(
    ("written", "kind", "parts"),
    [
        (drive_reading("social", 0.95), "drive", {"drive": "social", "urgency": "95%"}),
        (affect_reading("dread", 0.91), "affect", {"emotion": "dread", "arousal": "0.91"}),
        (body_reading(88.5, 61.2), "body", {"integrity": "88.5", "heat": "61.2"}),
        (surprise_reading("the reply", 0.4), "surprise", {"what": "the reply", "surprise": "0.40"}),
        (surge_reading(0.62), "surge", {"norm": "0.62"}),
        ("Phenomenal Surge: High qualia intensity (||q||=0.40)", "surge", {"norm": "0.40"}),
    ],
)
def test_each_reading_of_her_reads_back_into_its_parts(written: str, kind: str, parts: dict) -> None:
    assert read_reading(written) == (kind, parts)
    assert is_a_reading_of_her(written)


def test_words_that_are_not_a_reading_are_not_read_as_one() -> None:
    assert read_reading("She opened the settings") is None
    assert read_reading("") is None


def test_a_reading_repeated_every_two_seconds_is_one_thing_going_on() -> None:
    surges = [
        {"content": surge_reading(0.5 + i / 100), "source": "qualia", "valence": 0.0, "significance": 0.6, "seconds_ago": 10 - 2 * i}
        for i in range(5)
    ]
    other = {"content": "She answered a question", "source": "language", "valence": 0.4, "significance": 0.8, "seconds_ago": 30}
    read = show.present_moment(
        {
            "awake_seconds": 700,
            "window_seconds": 300,
            "tone": "neutral",
            "present": [*surges, other],
            "earlier": [
                {"content": "older", "source": "s", "seconds_ago": 900},
                {"content": "newer", "source": "s", "seconds_ago": 400},
            ],
        }
    )
    assert read["event_count"] == 6 and read["tone"] == "neutral"
    first, second = read["happening"]
    assert first["kind"] == "surge" and first["count"] == 5 and first["parts"] == {"norm": "0.54"}
    assert first["seconds_ago"] == 2
    assert second["kind"] == "event" and second["content"] == "She answered a question" and second["count"] == 1
    assert [e["content"] for e in read["earlier"]] == ["newer", "older"]


def test_her_timeline_gives_its_events_and_the_earlier_ones_it_keeps() -> None:
    engine = TemporalBindingEngine()
    now = time.time()
    engine._events.extend(
        [
            TemporalEvent(content="long ago", source="s", significance=0.9, timestamp=now - 1_000),
            TemporalEvent(content=surge_reading(0.6), source="qualia", valence=0.5, timestamp=now - 3),
        ]
    )
    import asyncio

    asyncio.run(engine._rebuild_narrative())
    present = engine.get_present()
    assert [e["content"] for e in present["present"]] == [surge_reading(0.6)]
    assert present["tone"] == "positive" and present["window_seconds"] == 300
    assert [e["content"] for e in present["earlier"]] == ["long ago"]
    assert len(engine._earlier) == len(engine._anchors)


def test_the_learning_panel_counts_her_whole_record_not_only_this_session() -> None:
    read = show.learning(
        {
            "capture_count": 0,
            "buffer_size": 0,
            "loop": {
                "state": "pending",
                "dataset_lines": 1000,
                "eligible_captures": 352,
                "accepted_lines": 600,
                "last_training_at": 1792789329.5,
                "active_model": "/models/Aura-27B-persona-crsm-7f6a",
                "integration_manifest": {
                    "source_lines": 1000,
                    "accepted": 600,
                    "deduplicated": 313,
                    "rejected_by_reason": {"internal_control_capture": 49, "too_short": 10},
                },
            },
        }
    )
    assert read["state"] == "pending" and read["captured"] == 1000 and read["kept"] == 352
    assert (read["looked_at"], read["in_training_set"], read["repeats"]) == (1000, 600, 313)
    assert read["turned_away"] == {"internal control capture": 49, "too short": 10}
    assert read["model"] == "Aura-27B-persona-crsm-7f6a" and read["last_trained_at"] == 1792789329.5


def test_who_she_is_comes_from_her_self_model_and_leaves_what_is_missing_empty() -> None:
    me = SimpleNamespace(
        identity=SimpleNamespace(name="Aura"),
        beliefs=[
            SimpleNamespace(content="My code is my body.", confidence=0.95, domain="self"),
            SimpleNamespace(content="The user is a collaborator.", confidence=0.9, domain="user"),
            SimpleNamespace(content="I exist.", confidence=1.0, domain="self"),
        ],
        values={"Curiosity": 0.9, "Self_Preservation": 0.47},
        strengths=["stable identity"],
        limitations=[],
    )
    consolidated = SimpleNamespace(
        version=100, last_consolidated=time.time() - 3600, mean_prediction_error=0.12, mean_hedonic_change=-0.01,
        measurement_counts={"crsm_moment": 30, "felt_moment": 4},
    )
    read = show.who_she_is(me, consolidated)
    assert read["name"] == "Aura"
    assert [b["belief"] for b in read["beliefs"]] == ["I exist.", "My code is my body."]
    assert read["values"] == [{"value": "Curiosity", "weight": 0.9}, {"value": "Self Preservation", "weight": 0.47}]
    assert read["gathered_times"] == 100 and 3500 < read["gathered_seconds_ago"] < 3700
    assert read["moments_gathered"] == 34
    empty = show.who_she_is(None, None)
    assert empty["beliefs"] == [] and empty["gathered_seconds_ago"] is None and empty["surprise"] is None


class _OpenVault:
    def has_artifact(self, name: str) -> bool:
        return False

    def seal(self, name: str, data: dict) -> None:
        return None


def _engine_kept_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from core.security import governance_vault
    from core.self import canonical_self

    monkeypatch.setattr(canonical_self, "_PERSIST_DIR", tmp_path)
    monkeypatch.setattr(canonical_self, "_PERSIST_PATH", tmp_path / "canonical_self.json")
    monkeypatch.setattr(governance_vault, "get_governance_vault", lambda: _OpenVault())
    return canonical_self


def test_after_a_restart_she_holds_the_self_she_last_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    canonical_self = _engine_kept_in(tmp_path, monkeypatch)
    before = canonical_self.CanonicalSelfEngine()
    me = before._current
    me.beliefs = [
        canonical_self.RankedBelief("I exist.", 1.0, "self"),
        canonical_self.RankedBelief("The user is a collaborator.", 0.9, "user"),
    ]
    me.goals = [canonical_self.ActiveGoal("finish the game", 0.8, "user")]
    me.strengths = ["stable identity", "accurate self-prediction"]
    me.limitations = ["low energy"]
    me.current_intention = "look back over the last game"
    me.timestamp = time.time() - 1800
    before._persist_sync()

    after = canonical_self.CanonicalSelfEngine()._current
    assert [(b.content, b.confidence, b.domain) for b in after.beliefs] == [
        ("I exist.", 1.0, "self"),
        ("The user is a collaborator.", 0.9, "user"),
    ]
    assert [(g.name, g.priority, g.origin) for g in after.goals] == [("finish the game", 0.8, "user")]
    assert after.strengths == ["stable identity", "accurate self-prediction"]
    assert after.limitations == ["low energy"]
    assert after.current_intention == "look back over the last game"
    read = show.who_she_is(after, None)
    assert [b["belief"] for b in read["beliefs"]] == ["I exist."]
    assert 1790 < read["seen_seconds_ago"] < 1900


def test_a_damaged_saved_self_starts_her_fresh_rather_than_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canonical_self = _engine_kept_in(tmp_path, monkeypatch)
    (tmp_path / "canonical_self.json").write_text('{"version": 7, "beliefs": [{"content": "I exist.", "confidence": "sure"}]}')
    engine = canonical_self.CanonicalSelfEngine()
    assert engine._current.version == 7
    assert engine._current.beliefs == []


def test_the_moment_from_the_inside_is_read_from_the_experiencer_status() -> None:
    read = show.inner_moment(
        {
            "running": True,
            "current_schema": {"focal_object": "an inner cognitive event", "attention_intensity": 0.55, "domain": "cognitive"},
            "current_qualia": [{"domain": "cognitive", "quality": "understanding settling", "intensity": 0.4}],
            "dominant_emotion": "neutral",
            "psm": {"witness_observation": "I keep returning to the same two states."},
            "episode": {"episode_duration_s": 95.0, "attention_stability": 0.8},
        }
    )
    assert read["attending_to"] == "an inner cognitive event" and read["attention"] == 0.55
    assert read["feels"] == [{"kind": "cognitive", "like": "understanding settling", "strength": 0.4}]
    assert (read["mood"], read["for_seconds"], read["steadiness"]) == ("neutral", 95.0, 0.8)


def test_what_she_carries_forward_names_her_aim_promises_and_condensed_talk() -> None:
    read = show.carrying_forward(
        {
            "current_objective": "Finish the tracker",
            "policy_mode": "deliberate",
            "coherence_score": 0.83,
            "contradiction_count": 0,
            "rolling_summary": "Recent: User focused on: plants? | Aura responded with: Yes.",
        },
        {"active_count": 1, "active": [{"description": "Build a watering tracker"}]},
    )
    assert read["aim"] == "Finish the tracker" and read["way"] == "deliberate"
    assert read["promises"] == ["Build a watering tracker"] and read["promises_open"] == 1
    assert [c["speaker"] for c in read["conversation"]] == ["user", "assistant"]


def test_what_was_said_to_her_stays_off_the_health_route_for_anyone_but_the_owner() -> None:
    from interface.routes.system import _runtime_revision_response_projection

    payload = {"panels": {"carrying_forward": {"aim": "a", "conversation": [{"text": "b"}], "promises": ["c"], "way": "d"}}}
    public = _runtime_revision_response_projection(payload, include_diagnostics=False)
    assert public["panels"]["carrying_forward"] == {"way": "d"}
    assert _runtime_revision_response_projection(payload, include_diagnostics=True) is payload


def test_the_page_no_longer_prints_text_written_for_her_model() -> None:
    js = (ROOT / "interface" / "static" / "aura.js").read_text(encoding="utf-8")
    code = re.sub(r"^\s*//.*$", "", js, flags=re.M)
    for raw in ("s.rolling_summary", "s.phenomenal_state", "data.narrative", "normalized.narrative", "co.signature", "lb.capture_count"):
        assert raw not in code, f"the page still prints {raw}"
    renderer = code[code.index("function drawReading("): code.index("function renderPlainPanels(")]
    assert "innerHTML" not in renderer, "a reading carries her words, so it goes in only as text"
    assert "if (d.panels) renderPlainPanels(d.panels);" in code
    html = (ROOT / "interface" / "static" / "index.html").read_text(encoding="utf-8")
    for panel in ("rolling-summary", "phenomenal-summary", "identity-narrative", "narrative", "learning-reading"):
        assert re.search(rf'<div class="reading[^"]*" id="{panel}">', html), panel


@pytest.mark.asyncio
async def test_the_health_read_fills_every_panel_from_what_exists_and_builds_nothing(monkeypatch) -> None:
    from core.agency import commitment_engine
    from core.consciousness import experience_consolidator
    from interface.routes import system

    engine = TemporalBindingEngine()
    engine._events.append(TemporalEvent(content=surge_reading(0.6), source="qualia"))
    services = {
        "constitutional_core": SimpleNamespace(snapshot=lambda state: {"current_objective": state.aim, "policy_mode": "reactive"}),
        "phenomenological_experiencer": SimpleNamespace(get_status=lambda: {"current_schema": {"focal_object": "the question"}}),
        "temporal_binding": engine,
        "canonical_self_engine": SimpleNamespace(get_self=lambda: SimpleNamespace(identity=SimpleNamespace(name="Aura"))),
    }

    def forbidden_get(*_args, **_kwargs):
        raise AssertionError("a health read must not build a service")

    monkeypatch.setattr(system.ServiceContainer, "get", forbidden_get)
    monkeypatch.setattr(system.ServiceContainer, "peek", staticmethod(lambda name, default=None: services.get(name, default)))
    monkeypatch.setattr(commitment_engine, "_engine", None)
    monkeypatch.setattr(experience_consolidator, "_consolidator", None)
    orch = SimpleNamespace(state_repo=SimpleNamespace(_current=SimpleNamespace(aim="Finish the tracker")))
    bridge = {"capture_count": 2, "loop": {"state": "idle", "dataset_lines": 0}}

    panels = await system._collect_plain_panels(orch, {"lora_bridge": bridge}, False)
    assert panels["carrying_forward"]["aim"] == "Finish the tracker"
    assert panels["inner_moment"]["attending_to"] == "the question"
    assert panels["present"]["happening"][0]["kind"] == "surge"
    assert panels["who_she_is"]["name"] == "Aura"
    assert panels["learning"]["this_session"] == 2
    assert commitment_engine._engine is None and experience_consolidator._consolidator is None
