import json

import pytest

from core.brain.llm.code_generator import LLMCodeGenerator, extract_python_code
from core.container import ServiceContainer
from core.runtime.self_healing import SelfHealing
from core.service_names import ServiceNames
from core.self_modification.code_repair import AutonomousCodeRepair


def test_extract_python_code_prefers_fenced_source():
    text = "Here is the module:\n```python\n\ndef answer():\n    return 42\n```\nDone."
    assert extract_python_code(text) == "def answer():\n    return 42"


@pytest.mark.asyncio
async def test_llm_code_generator_uses_router_and_validates_python():
    class Router:
        def __init__(self):
            self.kwargs = {}

        async def think(self, prompt, **kwargs):
            self.kwargs = kwargs
            # The request goes as its caller wrote it, with no orders added (F06).
            assert prompt == "# Module Reimplementation Task"
            return "```python\ndef run():\n    return 'ok'\n```"

    router = Router()
    generator = LLMCodeGenerator(router=router)

    code = await generator.generate_async(
        "# Module Reimplementation Task",
        {"module_path": "core/example.py", "attempt": 2, "stub_code": "def run(): ..."},
    )

    assert "def run" in code
    assert router.kwargs["origin"] == "code_generator"
    assert router.kwargs["is_background"] is True
    # A caller that wrote no system text sends none.
    assert router.kwargs["system_prompt"] == ""


@pytest.mark.asyncio
async def test_llm_code_generator_honors_request_generation_budget():
    class Router:
        def __init__(self):
            self.kwargs = {}

        async def think(self, prompt, **kwargs):
            self.kwargs = kwargs
            return "```python\ndef run():\n    return 'ok'\n```"

    router = Router()
    generator = LLMCodeGenerator(router=router, max_tokens=8192, temperature=0.8)

    await generator.generate_async(
        "# Module Reimplementation Task",
        {
            "module_path": "core/example.py",
            "max_tokens": 256,
            "temperature": 0.05,
            "prefer_tier": "coder",
        },
    )

    assert router.kwargs["max_tokens"] == 256
    assert router.kwargs["temperature"] == 0.05
    assert router.kwargs["prefer_tier"] == "coder"


@pytest.fixture
def asked(monkeypatch):
    """Her repair loop stood in for by what it was asked and what it is to give back."""
    monkeypatch.setenv("AURA_ENABLE_DEEP_REPAIR", "1")
    ServiceContainer.clear()
    seen = {"files": [], "gives": None}

    async def mend(file):
        seen["files"].append(file)
        return seen["gives"]

    ServiceContainer.register_instance(ServiceNames.FAULT_MENDING, mend, required=False)
    yield seen
    ServiceContainer.clear()


def _asked_of(healer, **how):
    return healer.request_deep_repair("core/example.py", reason="watchdog_restart_exhausted", **how)


@pytest.mark.asyncio
async def test_a_service_that_cannot_be_restarted_is_taken_up_by_her_repair_loop(asked):
    asked["gives"] = {"slug": "mend-example", "status": "merged", "commit": "c" * 40, "why": ""}
    record = await _asked_of(SelfHealing(), metadata={"stage": "restart_exhausted"})
    assert asked["files"] == ["core/example.py"]
    assert record["result"] == "deep_repair_succeeded"
    assert record["mend"] == {"slug": "mend-example", "status": "merged", "commit": "c" * 40}


@pytest.mark.asyncio
async def test_a_mend_that_did_not_land_is_not_called_a_repair_and_teaches_nothing(asked, monkeypatch):
    from core.runtime import self_healing

    taught = []
    monkeypatch.setattr(self_healing, "_diagnose_this_failure", lambda *_of: None)
    monkeypatch.setattr(self_healing, "_learn_this_failure_class", lambda *of: taught.append(of))
    for status in ("stalled", "offered", "done", "working", ""):
        asked["gives"] = {"slug": "mend-example", "status": status, "why": "its test did not raise what she raised"}
        record = await _asked_of(SelfHealing())
        assert record["result"] == "deep_repair_rejected", status
    assert not taught


@pytest.mark.asyncio
async def test_a_module_no_fault_was_heard_in_is_left_as_it_is_and_said_so(asked):
    record = await _asked_of(SelfHealing())
    assert record["result"] == "deep_repair_no_fault_heard_there" and "mend" not in record


@pytest.mark.asyncio
async def test_a_repair_loop_that_is_not_up_is_said_and_nothing_is_called_in_its_place(monkeypatch):
    monkeypatch.setenv("AURA_ENABLE_DEEP_REPAIR", "1")
    ServiceContainer.clear()
    record = await _asked_of(SelfHealing())
    assert record["result"] == "deep_repair_failed_no_repair_loop"


@pytest.mark.asyncio
async def test_code_repair_fallback_calls_self_healing_deep_repair(asked):
    asked["gives"] = {"slug": "mend-example", "status": "merged"}
    record = await object.__new__(AutonomousCodeRepair)._deep_repair_after_patch_failure(
        "core/example.py", 10, {"summary": "patch failed"}, stage="fix_generation")
    assert record["result"] == "deep_repair_succeeded" and asked["files"] == ["core/example.py"]
    assert record["metadata"]["stage"] == "fix_generation" and record["reason"] == "patch_repair_failed"


@pytest.mark.asyncio
async def test_self_healing_deep_repair_honors_explicit_disable(asked, monkeypatch):
    monkeypatch.setenv("AURA_ENABLE_DEEP_REPAIR", "0")
    record = await _asked_of(SelfHealing())
    assert record["result"] == "deep_repair_disabled" and not asked["files"]


def test_her_engine_offers_her_loop_under_the_name_the_healer_asks_for():
    from core.agency.mending_a_fault_of_hers import mend_what_was_heard_in
    from core.runtime.service_registry import get_runtime_service
    from core.self_modification.self_modification_engine import _offer_her_loop_to_the_healer

    ServiceContainer.clear()
    _offer_her_loop_to_the_healer()
    assert get_runtime_service(ServiceNames.FAULT_MENDING, default=None) is mend_what_was_heard_in
    ServiceContainer.clear()


def test_self_healing_schedule_deep_repair_respects_foreground_only_runtime(monkeypatch):
    monkeypatch.setenv("AURA_ENABLE_DEEP_REPAIR", "1")
    monkeypatch.setenv("AURA_FOREGROUND_ONLY", "1")
    healer = SelfHealing()

    record = healer.schedule_deep_repair(
        "core/example.py",
        reason="watchdog_restart_exhausted",
    )

    assert record["result"] == "foreground_only_runtime"


@pytest.mark.asyncio
async def test_self_healing_performs_real_stop_start_lifecycle_restart(monkeypatch):
    class Restartable:
        def __init__(self):
            self.stops = 0
            self.starts = 0

        async def stop(self):
            self.stops += 1

        async def start(self):
            self.starts += 1

    ServiceContainer.clear()
    service = Restartable()
    ServiceContainer.register_instance("restartable", service, required=False)
    healer = SelfHealing()
    healer.watch("restartable", expected_interval_s=1.0, container_key="restartable")
    records = []

    async def append(record):
        records.append(record)

    monkeypatch.setattr(healer, "_append_record_async", append)
    await healer._heal(healer._watches["restartable"], 10.0)

    assert service.stops == 1
    assert service.starts == 1
    assert records[-1]["result"] == "restarted"
    ServiceContainer.clear()


@pytest.mark.asyncio
async def test_self_healing_never_claims_restart_without_restart_interface(monkeypatch):
    monkeypatch.setenv("AURA_ENABLE_DEEP_REPAIR", "0")
    ServiceContainer.clear()
    ServiceContainer.register_instance("static_service", object(), required=False)
    healer = SelfHealing()
    healer.watch("static", expected_interval_s=1.0, container_key="static_service")
    records = []

    async def append(record):
        records.append(record)

    monkeypatch.setattr(healer, "_append_record_async", append)
    await healer._heal(healer._watches["static"], 10.0)

    assert records[-1]["result"] == "deep_repair_disabled"
    ServiceContainer.clear()


def test_self_healing_ledger_append_uses_internal_governance(monkeypatch, tmp_path):
    from core.runtime import self_healing as self_healing_module

    monkeypatch.setenv("AURA_GOVERNANCE_MODE", "strict")
    monkeypatch.setattr(self_healing_module, "_LEDGER", tmp_path / "events.jsonl")

    SelfHealing()._append_record({"name": "strict_heal", "result": "ok"})

    payload = json.loads((tmp_path / "events.jsonl").read_text(encoding="utf-8"))
    assert payload["name"] == "strict_heal"
    assert payload["result"] == "ok"
