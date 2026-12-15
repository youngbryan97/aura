"""A broadcast that no process consumes has been logged, not broadcast.

The workspace ran a real competition and handed the winner to a processor list
nothing ever registered anything on. These tests pin the wiring: that the
consumers exist, that each one does something a specialised process would do
with the content, and that a failing consumer cannot take the tick down with
it.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from core.consciousness.broadcast_consumers import register_broadcast_consumers
from core.consciousness.global_workspace import ContentType


class _Workspace:
    def __init__(self) -> None:
        self.processors = []
        self.ignition_level = 0.8

    def register_processor(self, fn):
        self.processors.append(fn)

    async def broadcast(self, winner):
        event = SimpleNamespace(winners=[winner], timestamp=0.0)
        for processor in self.processors:
            await processor(event)


class _Substrate:
    def __init__(self) -> None:
        self.injected: list[tuple[int, float]] = []

    def encode_text_to_stimulus(self, text: str) -> np.ndarray:
        return np.ones(8) * (len(text) / 100.0)

    async def inject_stimulus(self, vector, weight: float = 1.0) -> bool:
        self.injected.append((len(vector), float(weight)))
        return True


def _winner(source: str = "memory", priority: float = 0.7):
    return SimpleNamespace(source=source, content="something worth attending to", effective_priority=priority,
                           content_type=ContentType.MEMORIAL)


def test_every_consumer_is_registered():
    workspace = _Workspace()
    registered = register_broadcast_consumers(workspace, substrate=_Substrate())
    assert set(registered) == {
        "recurrent_cognition",
        "self_model",
        "affect",
        "deliberation",
        "perception",
    }


def test_the_winner_reaches_the_substrate_with_its_own_priority_as_the_weight():
    workspace = _Workspace()
    substrate = _Substrate()
    register_broadcast_consumers(workspace, substrate=substrate)
    asyncio.run(workspace.broadcast(_winner(priority=0.42)))
    assert substrate.injected == [(8, pytest.approx(0.42))]


@pytest.mark.asyncio
async def test_recurrent_receipt_requires_an_admitted_change(monkeypatch, tmp_path):
    from core.consciousness.broadcast_consumers import consumer_activity, reset_consumer_activity
    from core.consciousness.liquid_substrate import LiquidSubstrate, SubstrateConfig
    from core.consciousness.substrate_authority import AuthorizationDecision
    from core.container import ServiceContainer

    decision = AuthorizationDecision.BLOCK
    authority = SimpleNamespace(authorize=lambda **_: SimpleNamespace(decision=decision))
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: (
        authority if name == "substrate_authority" else default
    ))
    workspace = _Workspace()
    substrate = LiquidSubstrate(SubstrateConfig(neuron_count=128, state_file=tmp_path / "state.npz"))
    register_broadcast_consumers(workspace, substrate=substrate)
    initial = substrate.x.copy()
    reset_consumer_activity()
    try:
        await workspace.broadcast(_winner(priority=0.5))
        decision = AuthorizationDecision.ALLOW
        await workspace.broadcast(_winner(priority=0.0))
        assert np.array_equal(initial, substrate.x)
        assert consumer_activity()["wrote"].get("recurrent_cognition", 0) == 0

        await workspace.broadcast(_winner(priority=0.5))
        assert not np.array_equal(initial, substrate.x)
        assert consumer_activity()["wrote"]["recurrent_cognition"] == 1
        assert consumer_activity()["ran_without_writing"]["recurrent_cognition"] == 2
    finally:
        reset_consumer_activity()


@pytest.mark.asyncio
async def test_rejected_specialist_payload_cannot_stimulate_recurrence_as_prose():
    from core.consciousness.broadcast_consumers import FILE_OBSERVATION_SOURCE, INQUIRY_OBSERVATION_SOURCE

    workspace = _Workspace()
    substrate = _Substrate()
    register_broadcast_consumers(workspace, substrate=substrate)
    for source in (FILE_OBSERVATION_SOURCE, INQUIRY_OBSERVATION_SOURCE):
        winner = _winner(source)
        winner.metadata = {"payload": {"schema": "incomplete"}}
        await workspace.broadcast(winner)
    for payload in (
        {"verified": False, "outcome": "proved", "receipt_sha256": "a" * 64},
        {"verified": True, "outcome": "unresolved", "receipt_sha256": "a" * 64},
        {"verified": True, "outcome": "proved"},
        {"verified": True, "outcome": "proved", "receipt_sha256": "z" * 64},
    ):
        winner = _winner("invoking_herself")
        winner.metadata = {"payload": {"schema": "aura.invoked_herself.v1", **payload}}
        await workspace.broadcast(winner)
    assert substrate.injected == []


@pytest.mark.asyncio
@pytest.mark.parametrize("broadcast", [False, True])
@pytest.mark.parametrize("nominal_due", [False, True])
async def test_attention_to_a_device_error_advances_the_next_acquisition(monkeypatch, broadcast, nominal_due):
    from core.consciousness import heartbeat as heart
    from core.perception import perceptual_pump as perception
    from core.world_model.unified_world_model import UnifiedWorldModel

    model = UnifiedWorldModel()
    pump = perception.PerceptualPump(collect_ambient=False)
    workspace = _Workspace()
    services = {"unified_world_model": model, "perceptual_pump": pump}
    monkeypatch.setattr(perception.ServiceContainer, "get", lambda name, default=None: services.get(name, default))
    monkeypatch.setattr(perception.ServiceContainer, "peek", lambda name, default=None: services.get(name, default))
    beat = heart.CognitiveHeartbeat(None, None, workspace, None, None, None)

    readings = iter([20, 80, 20, 80, 20, 80, 20, 20, 21, 22])
    acquisitions = []

    def sample():
        value = next(readings)
        acquired = perception.SystemState(cpu_percent=value, memory_percent=50, source="sensor",
                                          available=True, confidence=1, missing_reason=None)
        acquisitions.append(acquired)
        return acquired

    bids = []

    async def submit(candidate):
        bids.append(candidate)
        return True

    monkeypatch.setattr(perception, "_collect_system_state", sample)
    workspace.submit = submit
    register_broadcast_consumers(workspace)
    pump.running = True
    # Use the actual scheduled sampling path, then examine the intervening tick.
    for count in (0, 9, 19, 29, 39, 49, 59, 69):
        pump._frame_count = count
        await pump._tick()
    await beat._offer_device_prediction_error()
    assert len(bids) == 1
    departed_sample = acquisitions[-1].monotonic_ns
    if broadcast:
        await workspace.broadcast(bids[0])
    if nominal_due:
        pump._frame_count = 79
        await pump._tick()
        nominal = pump.get_status()["device_confirmation"]
        assert nominal["count"] == 0
        assert nominal["pending_sample_ns"] == (departed_sample if broadcast else None)
    await pump._tick()

    nominal_samples = 8 + int(nominal_due)
    assert len(acquisitions) == nominal_samples + int(broadcast)
    assert model.device_dynamics.status()["samples"] == nominal_samples
    result = pump.get_status()["device_confirmation"]
    assert result["count"] == int(broadcast)
    if broadcast:
        assert result["last_observation"]["readings"]["cpu_percent"] == 21 + int(nominal_due)
        assert result["last_observation"]["rechecked_sample_ns"] == departed_sample
        assert result["last_observation"]["observed_sample_ns"] == acquisitions[-1].monotonic_ns


@pytest.mark.asyncio
@pytest.mark.parametrize("broadcast", [False, True])
async def test_checked_specialist_output_changes_recurrent_state_only_through_the_workspace(monkeypatch, tmp_path, broadcast):
    from core.cognition import a_decision_asked_of_her_mind as decisions
    from core.cognition import invoking_herself as invoking
    from core.consciousness.liquid_substrate import LiquidSubstrate, SubstrateConfig

    bids = []

    def publish(source, payload, reason):
        bids.append((source, payload, reason))

    monkeypatch.setattr(decisions, "_publish", publish)
    monkeypatch.setattr(invoking, "_note_took", lambda *args, **kwargs: None)
    monkeypatch.setattr(invoking, "came_of", lambda *args, **kwargs: None)
    problem = invoking.Concern("private input", "integer decision proof", "conversation", private=True)
    states = []
    for outcome in ("proved", "refuted", "checked"):
        substrate = LiquidSubstrate(SubstrateConfig(neuron_count=128, state_file=tmp_path / f"{outcome}.npz"))
        initial = substrate.x.copy()
        workspace = _Workspace()
        register_broadcast_consumers(workspace, substrate=substrate)
        await invoking.record_closed_invocation(problem, "integer Floor", {
            "status": outcome, "receipt_sha256": "a" * 64,
        }, 0.2, verified=True)
        source, payload, reason = bids[-1]
        assert payload["verified"] is True and payload["outcome"] == outcome
        assert "private input" not in str(payload)
        if broadcast:
            await workspace.broadcast(SimpleNamespace(
                source=source, content=reason, effective_priority=0.5, metadata={"payload": payload},
            ))
        assert (not np.array_equal(initial, substrate.x)) == broadcast
        states.append(substrate.x.copy())
    assert len(bids) == 3 and len({bid[2] for bid in bids}) == 1
    assert len({state.tobytes() for state in states}) == (3 if broadcast else 1)


@pytest.mark.asyncio
async def test_checked_specialist_result_does_not_wait_for_history_writes(monkeypatch):
    import asyncio
    from contextlib import nullcontext
    from threading import Event, Lock

    from core.cognition import invoking_herself as invoking
    from core.runtime import what_she_learned as retained

    started, may_finish, saved = Event(), Event(), Event()
    writes = set()
    guard = Lock()
    published = []

    def persist(world, _changed):
        started.set()
        if may_finish.wait(timeout=5):
            with guard:
                writes.add(world)
                if len(writes) == 2:
                    saved.set()
        return True

    monkeypatch.setattr(retained, "remember", persist)
    monkeypatch.setattr(retained, "recall", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(retained, "_mutating_records", nullcontext)
    monkeypatch.setattr(invoking, "publish_closed_invocation", lambda *args, **kwargs: published.append(kwargs))
    concern = invoking.Concern("read this proof", "exact proof", "conversation", private=True)
    try:
        await asyncio.wait_for(
            invoking.record_closed_invocation(concern, "test proof", {"status": "proved"}, 0.2, verified=True),
            timeout=1,
        )
        assert published == [{"verified": True}]
        assert await asyncio.to_thread(started.wait, 1)
        assert not saved.is_set()
    finally:
        may_finish.set()
    assert await asyncio.to_thread(saved.wait, 3)
    assert writes == {invoking.KEPT, invoking.CAME_TO}


@pytest.mark.asyncio
@pytest.mark.parametrize("broadcast", [False, True])
async def test_inquiry_coverage_changes_recurrent_state_only_through_the_workspace(tmp_path, broadcast):
    from core.consciousness.broadcast_consumers import INQUIRY_OBSERVATION_SOURCE, InquiryObservation
    from core.consciousness.global_workspace import GlobalWorkspace
    from core.consciousness.liquid_substrate import LiquidSubstrate, SubstrateConfig

    bids = []

    async def submit(candidate):
        bids.append(candidate)
        return True

    publisher = GlobalWorkspace()
    publisher.submit = submit
    states = []
    for observed in (1, 2, 3):
        substrate = LiquidSubstrate(SubstrateConfig(neuron_count=128, state_file=tmp_path / f"{observed}.npz"))
        initial = substrate.x.copy()
        workspace = _Workspace()
        register_broadcast_consumers(workspace, substrate=substrate)
        await publisher.publish(
            source=INQUIRY_OBSERVATION_SOURCE, priority=0.5,
            payload=InquiryObservation(3, observed).workspace_payload(),
            reason="Observed entries from the requested source",
        )
        winner = bids[-1]
        if broadcast:
            await workspace.broadcast(SimpleNamespace(
                source=winner.source, content=winner.content, metadata=winner.metadata, effective_priority=0.5,
            ))
        assert (not np.array_equal(initial, substrate.x)) == broadcast
        states.append(substrate.x.tobytes())
    assert len(set(states)) == (3 if broadcast else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("broadcast", [False, True])
async def test_confirmed_presence_and_absence_change_recurrence_only_through_broadcast(tmp_path, broadcast):
    from core.consciousness.broadcast_consumers import FILE_OBSERVATION_SOURCE, FileDisposition
    from core.consciousness.liquid_substrate import LiquidSubstrate, SubstrateConfig

    states = []
    for disposition in (FileDisposition.PRESENT, FileDisposition.ABSENT):
        substrate = LiquidSubstrate(SubstrateConfig(neuron_count=128, state_file=tmp_path / f"{disposition}.npz"))
        initial = substrate.x.copy()
        workspace = _Workspace()
        register_broadcast_consumers(workspace, substrate=substrate)
        if broadcast:
            await workspace.broadcast(SimpleNamespace(
                source=FILE_OBSERVATION_SOURCE, content="Observed the requested file operation",
                effective_priority=0.5, metadata={"payload": disposition.workspace_payload()},
            ))
        assert (not np.array_equal(initial, substrate.x)) == broadcast
        states.append(substrate.x.copy())
    assert (not np.array_equal(*states)) == broadcast


@pytest.mark.asyncio
@pytest.mark.parametrize("broadcast", [False, True])
async def test_measured_check_progress_changes_recurrence_through_broadcast(tmp_path, broadcast):
    from core.consciousness.liquid_substrate import LiquidSubstrate, SubstrateConfig
    from core.runtime.matched_progress import CHECK_PROGRESS_SOURCE, CheckRun, MatchedProgress

    before = CheckRun("same page", "before", (("renders", False), ("responds", False)))
    outcomes = ((("renders", True), ("responds", False)), (("renders", True), ("responds", True)))
    states = []
    for index, checks in enumerate(outcomes):
        substrate = LiquidSubstrate(SubstrateConfig(neuron_count=128, state_file=tmp_path / f"{index}.npz"))
        initial = substrate.x.copy()
        workspace = _Workspace()
        register_broadcast_consumers(workspace, substrate=substrate)
        after = CheckRun(before.environment, f"after-{index}", checks)
        payload = MatchedProgress(before, after).workspace_payload()
        if broadcast:
            malformed = {**payload, "gained": True}
            await workspace.broadcast(SimpleNamespace(source=CHECK_PROGRESS_SOURCE, content="raw input",
                                                      effective_priority=0.5, metadata={"payload": malformed}))
            assert np.array_equal(initial, substrate.x)
            await workspace.broadcast(SimpleNamespace(source=CHECK_PROGRESS_SOURCE, content="same neutral label",
                                                      effective_priority=0.5, metadata={"payload": payload}))
        assert (not np.array_equal(initial, substrate.x)) == broadcast
        states.append(substrate.x.copy())
    assert (not np.array_equal(*states)) == broadcast


def test_the_winner_lands_where_memory_actually_looks():
    """Not in a trace on the workspace, which nothing read.

    `_remember_broadcast` in `workspace_feed` writes the ignited winner into
    `cognition.long_term_memory`, where recall and the memory domain both look.
    A consumer that appended to an attribute on the workspace instead was a
    writer with no reader.
    """
    from pathlib import Path

    feed = (
        Path(__file__).resolve().parents[1] / "core" / "consciousness" / "workspace_feed.py"
    ).read_text()
    assert "cognition.long_term_memory = context" in feed


def test_a_consumer_that_cannot_do_its_job_does_not_take_the_others_down():
    workspace = _Workspace()

    class _Broken(_Substrate):
        def encode_text_to_stimulus(self, text: str):
            raise RuntimeError("no encoder here")

    register_broadcast_consumers(workspace, substrate=_Broken())
    asyncio.run(workspace.broadcast(_winner(source="exchange", priority=0.5)))
    # The substrate consumer failed; the others still ran.
    assert workspace.last_drive_attention == {
        "drive": "social",
        "priority": pytest.approx(0.5),
    }


def test_no_workspace_means_no_consumers_rather_than_an_error():
    assert register_broadcast_consumers(None) == []
    assert register_broadcast_consumers(object()) == []


def test_the_live_consciousness_system_registers_them():
    """The wiring that matters: the real system, not a stand-in."""
    from core.consciousness.system import ConsciousnessSystem

    system = ConsciousnessSystem(SimpleNamespace(affect_engine=None, substrate=None, state=None))
    assert getattr(system, "broadcast_consumers", []) != []
    assert system.global_workspace._processors


def test_the_broadcast_arousal_is_left_where_affect_reads_it():
    """The first version wrote the blend onto the affect engine, which nothing
    reads back into `AuraState.affect` — a channel of exactly the kind this
    file was written to fix."""
    workspace = _Workspace()
    register_broadcast_consumers(workspace, substrate=_Substrate())
    asyncio.run(workspace.broadcast(_winner(source="memory", priority=0.9)))

    reading = workspace.last_broadcast_arousal
    assert reading["ignition"] == pytest.approx(0.8)
    assert reading["priority"] == pytest.approx(0.9)

    import asyncio as _asyncio

    from core.phases.affect_update import AffectUpdatePhase
    from core.runtime.service_registry import register_runtime_service
    from core.state.aura_state import AuraState

    register_runtime_service("global_workspace", workspace, required=False)

    def after_a_turn(momentum: float) -> AuraState:
        state = AuraState.default()
        state.cognition.working_memory.append({"role": "user", "content": "hello"})
        state.affect.arousal = 0.0
        state.affect.momentum = momentum
        _asyncio.run(AffectUpdatePhase(None).execute(state))
        return state

    # Where the broadcast calls arousal to, with nothing carried over.
    called = after_a_turn(0.0)
    assert called.affect.arousal > 0.5
    assert called.response_modifiers.get("broadcast_ignition") == pytest.approx(0.8)
    assert workspace.last_broadcast_arousal is None
    quiet = after_a_turn(0.0)
    assert quiet.affect.arousal < called.affect.arousal
    assert "broadcast_ignition" not in quiet.response_modifiers
    # And at her momentum arousal moves that way from where it stood, by the
    # share the momentum leaves (`AffectUpdatePhase._carry_arousal`).
    _asyncio.run(workspace.broadcast(_winner(source="memory", priority=0.9)))
    carried = after_a_turn(0.85)
    assert 0.0 < carried.affect.arousal < called.affect.arousal


@pytest.mark.asyncio
async def test_affect_applies_every_pending_ignition_in_broadcast_order(monkeypatch):
    from core.phases.affect_update import AffectUpdatePhase
    from core.runtime import service_registry
    from core.state.aura_state import AuraState

    workspace = _Workspace()
    register_broadcast_consumers(workspace)
    monkeypatch.setattr(service_registry, "get_runtime_service", lambda _name, default=None: workspace)
    state = AuraState.default()
    phase = AffectUpdatePhase(None)
    state.affect.arousal = expected = 0.4
    windows = [(0.5, 0.9), (0.3, 0.2), (0.8, 0.6)]
    for ignition, priority in windows:
        workspace.ignition_level = ignition
        await workspace.broadcast(_winner(priority=priority))
        expected = (1.0 - ignition) * expected + ignition * priority
        affect_winner = _winner(priority=0.99)
        affect_winner.content_type = ContentType.AFFECTIVE
        await workspace.broadcast(affect_winner)

    phase._blend_broadcast_into_affect(state, state.affect)
    assert state.affect.arousal == pytest.approx(expected)
    assert state.response_modifiers["broadcast_ignition"] == pytest.approx(0.93)
    phase._blend_broadcast_into_affect(state, state.affect)
    assert state.affect.arousal == pytest.approx(expected)
    assert "broadcast_ignition" not in state.response_modifiers


def test_the_winning_drive_is_credited_where_the_motivation_phase_reads_it():
    """The first version called `note_pressure` on the goal engine, which has
    no such method — a guarded no-op, in the file written to fix exactly that."""
    import asyncio as _asyncio

    from core.phases.motivation_update import MotivationUpdatePhase
    from core.runtime.service_registry import register_runtime_service
    from core.state.aura_state import AuraState

    workspace = _Workspace()
    register_broadcast_consumers(workspace, substrate=_Substrate())
    _asyncio.run(workspace.broadcast(_winner(source="affect_curiosity", priority=0.8)))
    assert workspace.last_drive_attention == {"drive": "curiosity", "priority": pytest.approx(0.8)}

    register_runtime_service("global_workspace", workspace, required=False)
    state = AuraState.default()
    state.motivation.budgets["curiosity"]["level"] = 10.0
    state.motivation.last_tick = state.motivation.last_tick - 120.0
    phase = MotivationUpdatePhase(SimpleNamespace(organs={}))
    _asyncio.run(phase.execute(state))
    assert state.motivation.budgets["curiosity"]["level"] > 10.0


def test_the_budget_reading_does_not_restore_the_budget_it_measures():
    from core.state.readings_of_her import DriveReserve

    workspace = _Workspace()
    register_broadcast_consumers(workspace, substrate=_Substrate())
    alert = _winner(source="drive_curiosity", priority=1.0)
    alert.drive_reserve = DriveReserve("curiosity", 0.0, 100.0)
    asyncio.run(workspace.broadcast(alert))
    assert getattr(workspace, "last_drive_attention", None) is None


def test_every_kind_of_winner_credits_the_need_it_serves():
    """This fired only for a `drive_` winner, and those almost never enter.

    Drive candidates reach the competition through an alert gated at seventy
    percent urgency and five minutes since the last one, so for an ordinary
    hour of thinking attention had no motivational consequence at all.
    """
    from core.consciousness.broadcast_consumers import SOURCE_DRIVES

    for source, drive in SOURCE_DRIVES.items():
        workspace = _Workspace()
        register_broadcast_consumers(workspace, substrate=_Substrate())
        asyncio.run(workspace.broadcast(_winner(source=source, priority=0.9)))
        assert workspace.last_drive_attention == {
            "drive": drive,
            "priority": pytest.approx(0.9),
        }, source


def test_a_winner_from_nowhere_credits_nothing():
    workspace = _Workspace()
    register_broadcast_consumers(workspace, substrate=_Substrate())
    asyncio.run(workspace.broadcast(_winner(source="something_unnamed", priority=0.9)))
    assert getattr(workspace, "last_drive_attention", None) is None


def test_every_named_drive_is_a_budget_that_exists():
    """A credit to a budget nobody has is a credit to nothing."""
    from core.consciousness.broadcast_consumers import SOURCE_DRIVES

    from core.state.aura_state import AuraState as _State

    budgets = set(_State.default().motivation.budgets)
    assert set(SOURCE_DRIVES.values()) <= budgets, set(SOURCE_DRIVES.values()) - budgets


def test_every_registered_consumer_changes_something_its_domain_reads():
    """A processor that writes where its destination cannot look does not count.

    One of them did. `to_memory` appended a bounded trace to an attribute on
    the workspace, and nothing anywhere read it — a writer with no reader,
    inside the file written to remove writers with no readers. What carries a
    broadcast into memory is `_remember_broadcast`, which writes where recall
    and the memory domain both look.
    """
    from core.consciousness.broadcast_consumers import register_broadcast_consumers

    workspace = _Workspace()
    registered = register_broadcast_consumers(workspace, substrate=_Substrate())

    #: consumer -> a place the domain it serves actually reads from.
    lands_in = {
        "recurrent_cognition": "the substrate's own stimulus input",
        "self_model": "self_model.beliefs, which the self-state domain reads",
        "affect": "workspace.last_broadcast_arousal, which AffectUpdatePhase reads",
        "deliberation": "workspace.last_drive_attention, which MotivationUpdatePhase reads",
        "perception": (
            "workspace.last_broadcast_attention, which core.state.percepts.emit_percept "
            "reads as an arriving percept is stamped"
        ),
    }
    assert set(registered) == set(lands_in), (
        f"a consumer was registered or removed without saying where it lands: {registered}"
    )


def test_the_workspace_no_longer_grows_a_trace_nobody_reads():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    hits = [
        str(path.relative_to(root))
        for path in root.joinpath("core").rglob("*.py")
        if "broadcast_trace" in path.read_text(errors="ignore")
    ]
    assert not hits, f"broadcast_trace is back, written in {hits}"


def test_no_prefix_stripping_defines_psychology():
    """`affect_joy` is not a drive called joy, and no budget has ever been one.

    The consumer stripped `affect_` from a winner and treated the remainder as
    a budget name. Five budgets exist and thirty emotions do not name any of
    them, so almost every attended feeling credited a drive that is not there.
    The mapping is written out by what the feeling is about.
    """
    from core.consciousness.broadcast_consumers import AFFECT_DRIVES
    from core.state.aura_state import AuraState

    state = AuraState.default()
    budgets = set(state.motivation.budgets)
    assert set(AFFECT_DRIVES.values()) <= budgets

    emotions = set(state.affect.emotions)
    missing = emotions - set(AFFECT_DRIVES)
    assert not missing, f"feelings that credit nothing: {sorted(missing)}"


def test_an_attended_feeling_credits_the_need_it_is_about():
    workspace = _Workspace()
    register_broadcast_consumers(workspace, substrate=_Substrate())
    asyncio.run(workspace.broadcast(_winner(source="affect_fear", priority=0.7)))
    assert workspace.last_drive_attention["drive"] == "integrity"

    workspace = _Workspace()
    register_broadcast_consumers(workspace, substrate=_Substrate())
    asyncio.run(workspace.broadcast(_winner(source="affect_frustration", priority=0.7)))
    assert workspace.last_drive_attention["drive"] == "growth"


def test_what_won_attention_biases_what_arrives_next():
    """Biased competition: the coupling the theory is most explicit about.

    The broadcast reached recurrent cognition, the self model, affect and
    deliberation, and perception was not among its consumers — so nothing she
    was attending to could change what she noticed next, and the only route
    into perception at all was the readback of a file she had just written.
    """
    from core.runtime.service_registry import register_runtime_service
    from core.state.percepts import emit_percept

    class _World:
        def __init__(self) -> None:
            self.recent_percepts: list[dict] = []

    class _Attended:
        last_broadcast_attention = {
            "source": "memory",
            "content": "the migration deadline moved to Friday",
            "priority": 0.8,
        }

    register_runtime_service("global_workspace", _Attended(), required=False)
    try:
        world = _World()
        matched = emit_percept(
            world, "chat", content="Friday deadline again", intensity=0.2
        )
        unmatched = emit_percept(
            world, "chat", content="unrelated weather chatter", intensity=0.2
        )
        assert matched is not None and unmatched is not None
        assert matched["salience"] > 0.2, "what she is attending to did not bias arrival"
        assert unmatched["salience"] == pytest.approx(0.2), (
            "a percept sharing nothing with the broadcast was biased anyway"
        )
        assert matched["attended"] > 0.0
        assert "attended" not in unmatched
    finally:
        register_runtime_service("global_workspace", None, required=False)


def test_attention_cannot_push_salience_past_one():
    from core.runtime.service_registry import register_runtime_service
    from core.state.percepts import emit_percept

    class _World:
        def __init__(self) -> None:
            self.recent_percepts: list[dict] = []

    class _Attended:
        last_broadcast_attention = {"source": "s", "content": "alarm alarm", "priority": 1.0}

    register_runtime_service("global_workspace", _Attended(), required=False)
    try:
        record = emit_percept(_World(), "chat", content="alarm", intensity=0.9)
        assert record is not None
        assert record["salience"] <= 1.0
    finally:
        register_runtime_service("global_workspace", None, required=False)


def test_a_consumer_that_never_does_anything_is_named() -> None:
    """A registered processor with no effect looks exactly like a working one.

    The list of what is wired is the same either way, so a run where a consumer
    returns early every time is a run where global access is narrower than the
    report says and nothing in the report says so.
    """
    import asyncio
    from types import SimpleNamespace

    from core.consciousness.broadcast_consumers import (
        _counted,
        consumer_activity,
        reset_consumer_activity,
    )

    reset_consumer_activity()

    async def does_nothing(event) -> None:
        return

    async def go() -> None:
        wrapped = _counted("nowhere", does_nothing)
        for _ in range(3):
            await wrapped(SimpleNamespace(winners=[]))

    asyncio.run(go())
    activity = consumer_activity()
    assert activity["called"]["nowhere"] == 3
    assert "nowhere" in activity["never_wrote"]
    reset_consumer_activity()


def test_a_consumer_that_reports_nothing_is_not_counted_as_having_written() -> None:
    """A winner to act on is not evidence that anything was acted on.

    This used to assert the opposite, on the ground that calling a working
    consumer dead is worse than crediting a silent one. The hole in that was
    that nothing ever set the marker, so every write this monitor reported was
    the fallback inventing one — and a consumer that silently did nothing was
    indistinguishable from one that worked, which is the state of affairs the
    file exists to detect.
    """
    import asyncio
    from types import SimpleNamespace

    from core.consciousness.broadcast_consumers import (
        _counted,
        _wrote,
        consumer_activity,
        reset_consumer_activity,
    )

    reset_consumer_activity()

    async def does_nothing(event) -> None:
        return

    async def does_something(event) -> None:
        _wrote()

    winner = SimpleNamespace(source="perception", content="x", effective_priority=0.7)

    async def go() -> None:
        await _counted("silent", does_nothing)(SimpleNamespace(winners=[winner]))
        await _counted("reports", does_something)(SimpleNamespace(winners=[winner]))

    asyncio.run(go())
    activity = consumer_activity()

    assert activity["ran_without_writing"]["silent"] == 1
    assert "silent" in activity["never_wrote"]
    assert activity["wrote"].get("silent", 0) == 0

    assert activity["wrote"]["reports"] == 1
    assert "reports" not in activity["never_wrote"]
    assert "reports" not in activity["ran_without_writing"]
    reset_consumer_activity()


def test_every_registered_consumer_reports_its_own_write() -> None:
    """Otherwise the honest accounting reports five dead consumers.

    Removing the fallback only helps if the writes it was standing in for are
    real. Each consumer writes somewhere its destination reads; each one says
    so at the point the write lands.
    """
    import inspect

    from core.consciousness import broadcast_consumers

    source = inspect.getsource(broadcast_consumers.register_broadcast_consumers)
    for consumer in (
        "to_recurrent_cognition",
        "to_self_model",
        "to_affect",
        "to_deliberation",
        "to_perception",
    ):
        body = source[source.index(f"async def {consumer}(") :]
        end = body.find(chr(10) + "    async def ", 10)
        body = body[:end] if end > 0 else body
        assert "_wrote()" in body, f"{consumer} never reports a write"
