"""A boot certificate writes what was measured in the boot it ran (tools/certify_boot.py).

Until 1 December 2026 its trace was made up (each service "woken" at the start plus 0.2 seconds), its governance
coverage was 100% wherever two services were registered, and a gateway counted as online when another service was.
The boot itself is not run here: it is a whole runtime, and one is usually running beside the tests.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def _tool():
    spec = importlib.util.spec_from_file_location(
        "certify_boot_under_test", Path(__file__).resolve().parents[1] / "tools" / "certify_boot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_importing_it_changes_nothing_about_the_mode_of_the_process():
    before = {key: os.environ.get(key) for key in _tool().HEADLESS}
    assert {key: os.environ.get(key) for key in _tool().HEADLESS} == before


def test_a_gateway_is_online_only_where_its_own_service_is():
    tool = _tool()
    online = tool.gateways_online({"unified_will", "orchestrator", "cognitive_engine", "memory_facade"})
    assert online["UnifiedWill"] and not online["AuthorityGateway"]          # the will is not the authority gateway
    assert not online["ToolExecutionGateway"] and not online["InferenceBackend"] and not online["MemoryGateway"]


def test_governance_coverage_is_the_share_of_kinds_whose_gateway_is_there_and_says_what_it_does_not_measure():
    tool = _tool()
    none = tool.governance_coverage(set())
    everything = tool.governance_coverage({"authority_gateway", "capability_engine", "memory_write_gateway",
                                           "state_repository"})
    assert none["coverage_percentage"] < everything["coverage_percentage"] < 100.0
    assert "self_modification" in everything["no_gateway_named"]
    assert everything["does_not_measure"]
    half = tool.governance_coverage({"authority_gateway"})                  # one of the two tool execution needs
    assert not half["kinds"]["tool_execution"]["there"]


def test_the_trace_is_what_was_recorded_inside_the_boot_and_what_was_read_when_it_was():
    tool = _tool()
    recorded = [{"ph": "X", "ts": 50.0, "name": "before"}, {"ph": "X", "ts": 150.0, "name": "boot work"},
                {"ph": "M", "ts": 0, "name": "thread_name"}, {"ph": "X", "ts": 400.0, "name": "after"}]
    readings = [{"ts": 100.0, "event": "boot_started"}, {"ts": 300.0, "event": "boot_returned"}]
    lines = tool.trace_of_the_boot(recorded, 100.0, 300.0, readings)
    assert [line.get("name") or line["event"] for line in lines] == ["boot work", "boot_started", "boot_returned"]
    assert [line["source"] for line in lines] == ["her tracer", "this certification", "this certification"]
