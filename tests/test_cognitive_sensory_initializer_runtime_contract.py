import sqlite3
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

LEARNED_SERVICE_MODULES = {
    "anomaly_detector": ("core.cognitive.anomaly_detector", "AnomalyDetector"),
    "strange_loop": ("core.cognitive.strange_loop", "get_strange_loop"),
    "homeostatic_rl": ("core.cognitive.homeostatic_rl", "get_homeostatic_rl"),
    "topology_evolution": ("core.cognitive.topology_evolution", "TopologyEvolution"),
    "autopoiesis": ("core.cognitive.autopoiesis", "get_autopoiesis_engine"),
    "adaptive_immune_system": ("core.adaptation.adaptive_immunity", "get_adaptive_immune_system"),
    "autonomous_resilience_mesh": (
        "core.adaptation.autonomous_resilience",
        "get_autonomous_resilience_mesh",
    ),
    "criticality_regulator": (
        "core.consciousness.criticality_regulator",
        "get_criticality_regulator",
    ),
    "alife_dynamics": ("core.consciousness.alife_dynamics", "ALifeDynamics"),
    "alife_extensions": ("core.consciousness.alife_extensions", "ALifeExtensions"),
    "endogenous_fitness": ("core.consciousness.endogenous_fitness", "get_endogenous_fitness"),
}


class Service:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.session_id = "test.cognitive-sensory"
        self.started = False
        self.initialized = False

    async def start(self):
        self.started = True

    async def initialize(self):
        self.initialized = True

    def refresh(self):
        self.refreshed = True
        return {}

    def reconcile_service(self, service):
        self.reconciled_service = service
        return ()

    def bind_reality_reach(self, service, coordinator=None):
        self.reality_reach = service
        self.reality_actuation = coordinator

    def bind_observation_router(self, router):
        self.observation_router = router

    def bind_sensory_fabric(self, router, broker):
        self.observation_router = router
        self.attachment_broker = broker

    def register_configured_devices(self):
        self.configured_devices_registered = True
        return ()

    def setup_hooks(self, orchestrator):
        self.hooked = orchestrator

    def close(self):
        self.closed = True


class SelfModelService(Service):
    @classmethod
    async def load(cls):
        return cls()


class DriveControllerService(Service):
    def __init__(self, orchestrator, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.orchestrator = orchestrator

    def is_alive(self):
        return self.orchestrator is not None

    def get_status(self):
        return {"energy": 100, "curiosity": 50, "focus": 50}


class RealityActuationService(Service):
    def status(self):
        return {"restart_recovery": {"generation": 7}}

    def is_alive(self):
        return True

    def notify_adapter_available(self, adapter_id):
        self.notified_adapter_id = adapter_id

    async def start_recovery_supervisor(self, *, max_transactions=64):
        self.recovery_max_transactions = max_transactions
        self.supervisor_task = object()
        return self.supervisor_task

    async def wait_for_recovery_attempt(self, *, after_generation=0, timeout_s=30.0):
        self.recovery_after_generation = after_generation
        self.recovery_timeout_s = timeout_s
        return {
            "schema": "aura.reality-reach-restart-recovery-report.v1",
            "complete": True,
            "failures": [],
            "unresolved": [],
            "legacy_unrecoverable_transaction_sha256": [],
            "capsule_without_transaction_sha256": [],
            "deferred": 0,
        }


def test_cognitive_sensory_initializer_degradation_audit_is_clean():
    from tools.audit_degradation import analyze_file

    assert analyze_file(Path("core/orchestrator/initializers/cognitive_sensory.py")) == []


def _install_module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    for attr_name, value in attrs.items():
        setattr(module, attr_name, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _install_success_modules(monkeypatch, *, will_engine_cls=Service):
    _install_module(monkeypatch, "core.self_model", SelfModel=SelfModelService)
    _install_module(monkeypatch, "core.brain.identity", IdentityService=Service)
    _install_module(monkeypatch, "core.soul", Soul=Service)
    _install_module(
        monkeypatch,
        "core.fictional_ai_synthesis",
        register_all_fictional_engines=lambda orchestrator: {"registered": True},
    )
    _install_module(monkeypatch, "core.brain.personality_engine", PersonalityEngine=Service)
    _install_module(
        monkeypatch, "core.managers.drive_controller", DriveController=DriveControllerService
    )
    _install_module(monkeypatch, "core.senses.voice_engine", get_voice_engine=lambda: Service())
    _install_module(
        monkeypatch,
        "core.reality_reach.live",
        get_reality_reach_service=lambda: Service(),
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.transactions",
        get_reality_actuation_coordinator=lambda _service: RealityActuationService(),
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.middleware",
        RealityMiddlewareRuntime=Service,
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.metrology",
        RealityMetrologyService=Service,
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.acceptance_mandate",
        AcceptanceMandateStore=type(
            "AcceptanceMandateStore",
            (),
            {"provision_system": staticmethod(lambda path: Service(path))},
        ),
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.acceptance_service",
        RealityAcceptanceService=Service,
        capture_runtime_source_identity=lambda: {
            "identity_bound": True,
            "source_commit": "a" * 40,
            "source_dirty": False,
            "workspace_state_sha256": "b" * 64,
        },
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.event_flow",
        RealityEventFlowRuntime=Service,
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.historian",
        RealityHistorian=Service,
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.digital_twin",
        RealityDigitalTwinGraph=Service,
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.observation_router",
        RealityObservationRouter=Service,
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.attachments",
        DeviceAttachmentBroker=Service,
    )
    _install_module(
        monkeypatch,
        "core.reality_reach.trust_custody",
        KeychainAttachmentTrustStore=type(
            "KeychainAttachmentTrustStore",
            (),
            {"provision_system": staticmethod(lambda path: {"path": path})},
        ),
    )
    _install_module(
        monkeypatch,
        "core.embodiment.hardware_manager",
        get_hardware_manager=lambda: Service(),
    )
    _install_module(
        monkeypatch,
        "core.embodiment.iot_bridge",
        get_iot_bridge=lambda: Service(),
    )
    _install_module(
        monkeypatch, "core.brain.multimodal_orchestrator", MultimodalOrchestrator=Service
    )
    _install_module(monkeypatch, "core.brain.composer_node", ComposerNode=Service)
    _install_module(monkeypatch, "core.guardians.memory_guard", MemoryGuard=Service)
    _install_module(monkeypatch, "core.soma.resilience_engine", ResilienceEngine=Service)
    _install_module(monkeypatch, "core.identity.drift_monitor", IdentityDriftMonitor=Service)
    _install_module(monkeypatch, "core.identity.spine", SpiritualSpine=Service)
    _install_module(monkeypatch, "core.self_modification.growth_ladder", GrowthLadder=Service)
    _install_module(monkeypatch, "core.memory.sovereign_pruner", SovereignPruner=Service)
    _install_module(monkeypatch, "core.guardians.governor", SystemGovernor=Service)
    _install_module(monkeypatch, "core.self.will_engine", WillEngine=will_engine_cls)
    _install_module(monkeypatch, "core.state.cellular_substrate", CellularSubstrate=Service)

    for _service_name, (module_path, factory_name) in LEARNED_SERVICE_MODULES.items():
        if factory_name[:1].isupper():
            _install_module(monkeypatch, module_path, **{factory_name: Service})
        else:
            _install_module(monkeypatch, module_path, **{factory_name: lambda: Service()})


def _patch_container(monkeypatch):
    import core.orchestrator.initializers.cognitive_sensory as cognitive_sensory

    registered = {}

    def _register_instance(name, instance, *args, **kwargs):
        registered[name] = instance

    def _get(name, default=None):
        return default

    monkeypatch.setattr(
        cognitive_sensory.ServiceContainer, "register_instance", staticmethod(_register_instance)
    )
    monkeypatch.setattr(cognitive_sensory.ServiceContainer, "get", staticmethod(_get))
    return registered


@pytest.mark.asyncio
async def test_cognitive_sensory_initializer_returns_complete_boot_report(monkeypatch):
    from core.orchestrator.initializers.cognitive_sensory import init_cognitive_sensory_layer

    _install_success_modules(monkeypatch)
    registered = _patch_container(monkeypatch)
    orchestrator = SimpleNamespace(affect=SimpleNamespace(drive_controller=None))

    report = await init_cognitive_sensory_layer(orchestrator)
    await orchestrator.reality_actuation_recovery_task

    assert report["degraded"] == {}
    assert report["learned_services"] == {
        "registered": len(LEARNED_SERVICE_MODULES),
        "expected": len(LEARNED_SERVICE_MODULES),
    }
    assert "identity_personality" in report["completed"]
    assert "reality_reach" in report["completed"]
    assert "cellular_substrate" in report["completed"]
    assert registered["self_model"] is orchestrator.self_model
    assert registered["drive_engine"] is orchestrator.affect.drive_controller
    assert registered["drive_engine"] is orchestrator.drive_controller
    assert registered["drive_engine"].is_alive() is True
    assert registered["reality_reach"] is orchestrator.reality_reach
    assert registered["reality_reach"].refreshed is True
    assert registered["reality_actuation"] is orchestrator.reality_actuation
    assert registered["reality_actuation"].is_alive() is True
    assert registered["reality_actuation"].recovery_max_transactions == 64
    assert registered["reality_actuation"].recovery_after_generation == 7
    assert registered["reality_actuation"].recovery_timeout_s == 30.0
    assert (
        orchestrator.reality_actuation_recovery_supervisor_task
        is registered["reality_actuation"].supervisor_task
    )
    assert orchestrator.reality_actuation_recovery["complete"] is True
    assert registered["reality_middleware"] is orchestrator.reality_middleware
    assert registered["reality_metrology"] is orchestrator.reality_metrology
    assert registered["reality_metrology"].args[0] is orchestrator.reality_reach
    assert registered["reality_metrology"].kwargs["state_path"].name == ("reality_metrology.json")
    assert registered["reality_metrology"].started is True
    assert registered["reality_acceptance"] is orchestrator.reality_acceptance
    assert registered["reality_acceptance"].args == (
        orchestrator.reality_reach,
        orchestrator.reality_metrology,
    )
    assert registered["reality_acceptance"].kwargs["pinned_source_identity"] == {
        "identity_bound": True,
        "source_commit": "a" * 40,
        "source_dirty": False,
        "workspace_state_sha256": "b" * 64,
    }
    mandate_store = registered["reality_acceptance"].kwargs["mandate_store"]
    assert mandate_store.args[0].name == "reality_acceptance_mandates.encrypted.json"
    assert registered["reality_middleware"].args[0] is orchestrator.reality_reach
    assert registered["reality_middleware"].kwargs["state_path"].name == ("reality_middleware.json")
    assert registered["reality_middleware"].started is True
    assert registered["reality_event_flow"] is orchestrator.reality_event_flow
    assert registered["reality_event_flow"].kwargs["middleware"] is (
        orchestrator.reality_middleware
    )
    assert registered["reality_event_flow"].kwargs["state_path"].name == (
        "reality_event_flows.json"
    )
    assert registered["reality_event_flow"].kwargs["worker_enabled"] is True
    assert registered["reality_event_flow"].started is True
    assert registered["reality_historian"] is orchestrator.reality_historian
    assert registered["reality_historian"].args[0].name == "reality_historian.sqlite3"
    assert registered["reality_digital_twin"] is orchestrator.reality_digital_twin
    assert registered["reality_digital_twin"].args[0].name == ("reality_digital_twin.sqlite3")
    assert registered["reality_digital_twin"].kwargs["session_id"] == ("test.cognitive-sensory")
    assert registered["reality_digital_twin"].reconciled_service is (orchestrator.reality_reach)
    assert registered["reality_observation_router"] is orchestrator.reality_observation_router
    assert (
        registered["reality_observation_router"].kwargs["historian"]
        is orchestrator.reality_historian
    )
    assert registered["reality_observation_router"].kwargs["digital_twin"] is (
        orchestrator.reality_digital_twin
    )
    assert registered["reality_observation_router"].started is True
    assert registered["reality_attachment_broker"] is orchestrator.reality_attachment_broker
    assert registered["reality_attachment_broker"].started is True
    assert registered["reality_attachment_broker"].kwargs["digital_twin"] is (
        orchestrator.reality_digital_twin
    )
    assert registered["reality_attachment_broker"].kwargs["trust_store"]["path"].name == (
        "reality_attachment_trust.json"
    )
    assert registered["reality_attachment_broker"].kwargs["trust_store_error"] == ""
    assert (
        registered["reality_attachment_broker"].kwargs["attachment_observer"]
        == orchestrator.reality_actuation.notify_adapter_available
    )
    assert registered["hardware_manager"] is orchestrator.hardware_manager
    assert registered["hardware_manager"].started is True
    assert registered["hardware_manager"].configured_devices_registered is True
    assert (
        registered["hardware_manager"].observation_router is orchestrator.reality_observation_router
    )
    assert registered["iot_bridge"] is orchestrator.iot_bridge
    assert registered["iot_bridge"].started is True
    assert registered["iot_bridge"].reality_reach is orchestrator.reality_reach
    assert registered["iot_bridge"].reality_actuation is orchestrator.reality_actuation
    assert registered["iot_bridge"].observation_router is orchestrator.reality_observation_router
    assert registered["iot_bridge"].attachment_broker is orchestrator.reality_attachment_broker
    assert registered["cellular_substrate"] is orchestrator.cellular_substrate


@pytest.mark.asyncio
async def test_cognitive_sensory_initializer_replaces_nonlive_drive_placeholder(monkeypatch):
    from core.orchestrator.initializers.cognitive_sensory import init_cognitive_sensory_layer

    _install_success_modules(monkeypatch)
    registered = _patch_container(monkeypatch)
    stale_controller = SimpleNamespace(get_status=lambda: {"energy": 100})
    orchestrator = SimpleNamespace(
        affect=SimpleNamespace(
            _drive_controller=stale_controller, drive_controller=stale_controller
        )
    )

    report = await init_cognitive_sensory_layer(orchestrator)

    assert report["degraded"] == {}
    assert registered["drive_engine"] is not stale_controller
    assert registered["drive_engine"].orchestrator is orchestrator
    assert registered["drive_engine"].is_alive() is True


@pytest.mark.asyncio
async def test_cognitive_sensory_initializer_continues_after_will_engine_failure(monkeypatch):
    from core.orchestrator.initializers.cognitive_sensory import init_cognitive_sensory_layer

    class BrokenWillEngine(Service):
        async def initialize(self):
            reason = "will engine unavailable"
            raise RuntimeError(reason)

    _install_success_modules(monkeypatch, will_engine_cls=BrokenWillEngine)
    registered = _patch_container(monkeypatch)
    orchestrator = SimpleNamespace(affect=SimpleNamespace(drive_controller=None))

    report = await init_cognitive_sensory_layer(orchestrator)

    assert "will_engine" in report["degraded"]
    assert report["degraded"]["will_engine"]["severity"] == "critical"
    assert "cellular_substrate" in report["completed"]
    assert "cellular_substrate" in registered
    assert "will_engine" not in registered


@pytest.mark.asyncio
async def test_keychain_failure_keeps_physical_discovery_but_closes_durable_trust(
    monkeypatch,
):
    from core.orchestrator.initializers.cognitive_sensory import init_cognitive_sensory_layer

    class BrokenTrustStore:
        @staticmethod
        def provision_system(_path):
            raise RuntimeError("Keychain locked")

    _install_success_modules(monkeypatch)
    _install_module(
        monkeypatch,
        "core.reality_reach.trust_custody",
        KeychainAttachmentTrustStore=BrokenTrustStore,
    )
    registered = _patch_container(monkeypatch)
    orchestrator = SimpleNamespace(affect=SimpleNamespace(drive_controller=None))

    report = await init_cognitive_sensory_layer(orchestrator)

    assert "reality_attachment_trust_custody" in report["degraded"]
    assert "reality_sensory_fabric" in report["completed"]
    broker = registered["reality_attachment_broker"]
    assert broker.started is True
    assert broker.kwargs["trust_store"] is None
    assert "Keychain locked" in broker.kwargs["trust_store_error"]


@pytest.mark.asyncio
async def test_historian_failure_keeps_live_sensing_and_actuation_registered(
    monkeypatch,
):
    from core.orchestrator.initializers.cognitive_sensory import (
        init_cognitive_sensory_layer,
    )

    class BrokenHistorian:
        def __init__(self, _path):
            raise RuntimeError("synthetic historian corruption")

    _install_success_modules(monkeypatch)
    _install_module(
        monkeypatch,
        "core.reality_reach.historian",
        RealityHistorian=BrokenHistorian,
    )
    registered = _patch_container(monkeypatch)
    orchestrator = SimpleNamespace(affect=SimpleNamespace(drive_controller=None))

    report = await init_cognitive_sensory_layer(orchestrator)

    assert "reality_historian" in report["degraded"]
    assert "reality_reach" in report["completed"]
    assert "reality_sensory_fabric" in report["completed"]
    assert registered["reality_reach"] is orchestrator.reality_reach
    assert registered["reality_actuation"] is orchestrator.reality_actuation
    assert "reality_historian" not in registered
    assert orchestrator.reality_historian is None
    assert registered["reality_observation_router"].kwargs["historian"] is None
    assert registered["reality_observation_router"].started is True


@pytest.mark.asyncio
async def test_middleware_failure_closes_managed_actions_without_erasing_raw_senses(
    monkeypatch,
) -> None:
    from core.orchestrator.initializers.cognitive_sensory import (
        init_cognitive_sensory_layer,
    )

    class BrokenMiddleware:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("synthetic middleware state corruption")

    _install_success_modules(monkeypatch)
    _install_module(
        monkeypatch,
        "core.reality_reach.middleware",
        RealityMiddlewareRuntime=BrokenMiddleware,
    )
    registered = _patch_container(monkeypatch)
    orchestrator = SimpleNamespace(affect=SimpleNamespace(drive_controller=None))

    report = await init_cognitive_sensory_layer(orchestrator)

    assert report["degraded"]["reality_middleware"]["severity"] == "critical"
    assert "reality_reach" in report["completed"]
    assert registered["reality_reach"] is orchestrator.reality_reach
    assert registered["reality_actuation"] is orchestrator.reality_actuation
    assert orchestrator.reality_middleware is None
    assert "reality_middleware" not in registered


@pytest.mark.asyncio
async def test_metrology_failure_closes_measurement_claims_without_erasing_raw_senses(
    monkeypatch,
) -> None:
    from core.orchestrator.initializers.cognitive_sensory import (
        init_cognitive_sensory_layer,
    )

    class BrokenMetrology:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("synthetic metrology state corruption")

    _install_success_modules(monkeypatch)
    _install_module(
        monkeypatch,
        "core.reality_reach.metrology",
        RealityMetrologyService=BrokenMetrology,
    )
    registered = _patch_container(monkeypatch)
    orchestrator = SimpleNamespace(affect=SimpleNamespace(drive_controller=None))

    report = await init_cognitive_sensory_layer(orchestrator)

    assert report["degraded"]["reality_metrology"]["severity"] == "critical"
    assert "reality_reach" in report["completed"]
    assert registered["reality_reach"] is orchestrator.reality_reach
    assert orchestrator.reality_metrology is None
    assert "reality_metrology" not in registered


@pytest.mark.asyncio
async def test_acceptance_source_pin_failure_does_not_erase_physical_runtime(
    monkeypatch,
) -> None:
    from core.orchestrator.initializers.cognitive_sensory import (
        init_cognitive_sensory_layer,
    )

    _install_success_modules(monkeypatch)

    def _broken_source_identity():
        raise RuntimeError("synthetic source identity failure")

    _install_module(
        monkeypatch,
        "core.reality_reach.acceptance_service",
        RealityAcceptanceService=Service,
        capture_runtime_source_identity=_broken_source_identity,
    )
    registered = _patch_container(monkeypatch)
    orchestrator = SimpleNamespace(affect=SimpleNamespace(drive_controller=None))

    report = await init_cognitive_sensory_layer(orchestrator)

    assert report["degraded"]["reality_acceptance"]["severity"] == "critical"
    assert registered["reality_reach"] is orchestrator.reality_reach
    assert registered["reality_actuation"] is orchestrator.reality_actuation
    assert registered["reality_metrology"] is orchestrator.reality_metrology
    assert orchestrator.reality_acceptance is None
    assert "reality_acceptance" not in registered


@pytest.mark.asyncio
async def test_missing_digital_twin_fails_canonical_sensory_fabric_closed(
    monkeypatch,
) -> None:
    from core.orchestrator.initializers.cognitive_sensory import (
        init_cognitive_sensory_layer,
    )

    class BrokenDigitalTwin:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("synthetic digital twin corruption")

    _install_success_modules(monkeypatch)
    _install_module(
        monkeypatch,
        "core.reality_reach.digital_twin",
        RealityDigitalTwinGraph=BrokenDigitalTwin,
    )
    registered = _patch_container(monkeypatch)
    orchestrator = SimpleNamespace(affect=SimpleNamespace(drive_controller=None))

    report = await init_cognitive_sensory_layer(orchestrator)

    assert report["degraded"]["reality_digital_twin"]["severity"] == "critical"
    assert report["degraded"]["reality_sensory_fabric"]["severity"] == "critical"
    assert "reality_sensory_fabric" not in report["completed"]
    assert orchestrator.reality_digital_twin is None
    assert "reality_digital_twin" not in registered
    assert "reality_observation_router" not in registered


@pytest.mark.asyncio
async def test_native_sqlite_historian_failure_degrades_only_durable_history(
    monkeypatch,
):
    from core.orchestrator.initializers.cognitive_sensory import (
        init_cognitive_sensory_layer,
    )

    class BrokenHistorian:
        def __init__(self, _path):
            raise sqlite3.OperationalError("synthetic locked database")

    _install_success_modules(monkeypatch)
    _install_module(
        monkeypatch,
        "core.reality_reach.historian",
        RealityHistorian=BrokenHistorian,
    )
    registered = _patch_container(monkeypatch)
    orchestrator = SimpleNamespace(affect=SimpleNamespace(drive_controller=None))

    report = await init_cognitive_sensory_layer(orchestrator)

    assert "reality_historian" in report["degraded"]
    assert "reality_reach" in report["completed"]
    assert "reality_sensory_fabric" in report["completed"]
    assert registered["reality_reach"] is orchestrator.reality_reach
    assert registered["reality_actuation"] is orchestrator.reality_actuation
    assert orchestrator.reality_historian is None
    assert registered["reality_observation_router"].kwargs["historian"] is None
