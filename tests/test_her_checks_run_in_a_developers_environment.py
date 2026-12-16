"""The checks of her change run in a developer's environment, not her runtime's (F16).

Her runtime sets ``AURA_GOVERNANCE_MODE=production`` on itself, and every check of a change of hers ran as its child
with it. Under it, 20 tests that pass at a shell fail, and to 20 November 2026 her own yes refused her changes on
them: her draft at core/resource/resource_governor.py:481 was refused on
tests/test_resource_observation_hermeticity.py ("offline subprocess tooling bypass denied while live governance is
active"), and none of hers reached origin after 17 November.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from core.self_modification.a_checks_environment import a_checks_environment

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def her_runtimes_variables(monkeypatch):
    monkeypatch.delenv("AURA_TEST_MODE", raising=False)
    for name, value in {"AURA_GOVERNANCE_MODE": "production", "AURA_REQUIRE_GOVERNANCE": "1",
                        "AURA_LAUNCHED_FROM_APP": "1", "AURA_LIVE_STATE_ROOT": "/srv/aura-state"}.items():
        monkeypatch.setenv(name, value)


@pytest.mark.unit
def test_a_check_inherits_only_declared_shell_inputs(her_runtimes_variables, monkeypatch):
    monkeypatch.setenv("PARENT_ONLY_CREDENTIAL", "synthetic-test-value")
    monkeypatch.setenv("PYTHONPATH", "/parent/extension")
    env = a_checks_environment(log_prefix="t-", PYTHON=sys.executable)
    assert not [name for name in env if name.startswith("AURA_") and name != "AURA_LOG_DIR"]
    assert "PARENT_ONLY_CREDENTIAL" not in env and "PYTHONPATH" not in env
    assert env["PATH"] and env["PYTHON"] == sys.executable and Path(env["AURA_LOG_DIR"]).is_dir()
    assert env["VECLIB_MAXIMUM_THREADS"] == env["OMP_NUM_THREADS"] == "1"
    assert a_checks_environment(log_dir="/tmp/given")["AURA_LOG_DIR"] == "/tmp/given"


@pytest.mark.unit
def test_mend_candidate_checks_use_the_same_environment_boundary(her_runtimes_variables, monkeypatch):
    from core.agency.mending_a_fault_of_hers import _in_a_check

    monkeypatch.setenv("PARENT_ONLY_CREDENTIAL", "synthetic-test-value")
    env = _in_a_check()
    assert "PARENT_ONLY_CREDENTIAL" not in env and "AURA_GOVERNANCE_MODE" not in env
    assert Path(env["AURA_LOG_DIR"]).name.startswith("her-mend-logs-")


@pytest.mark.unit
def test_the_gates_her_yes_asks_run_in_it(her_runtimes_variables, monkeypatch, tmp_path):
    import core.agency.her_goal_at_work as work

    seen = []
    monkeypatch.setattr(work, "_run_a_gate", lambda argv, *, cwd, env, seconds=0.0: seen.append(env) or (True, ""))
    work._ask_gates_in_checkout(work.GoalRecord(goal="g", slug="g", offer={"files": []}), tmp_path)
    assert seen and all("AURA_GOVERNANCE_MODE" not in env and "AURA_REQUIRE_GOVERNANCE" not in env for env in seen)


@pytest.mark.slow
def test_the_test_that_refused_her_change_passes_in_it(her_runtimes_variables):
    test = "tests/test_resource_observation_hermeticity.py::test_host_leak_guard_observes_spawned_child"
    argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test]
    as_her_runtime = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=300, check=False)
    assert as_her_runtime.returncode != 0, "under her runtime's governance it fails, as it refused her change"
    as_a_developer = subprocess.run(argv, cwd=ROOT, env=a_checks_environment(), capture_output=True, text=True,
                                    timeout=300, check=False)
    assert as_a_developer.returncode == 0, as_a_developer.stdout[-1500:]


@pytest.mark.parametrize("verdict", [None, {"commit": "another", "verdict": "HELD"},
                                     {"commit": "proposal", "verdict": "HELD"}])
def test_judging_gate_must_publish_a_verdict_for_the_commit(tmp_path, monkeypatch, verdict):
    import json

    from core.agency import her_goal_at_work as work

    outside = tmp_path / "outside_bar"
    outside.mkdir()
    (outside / "verify_change.py").write_text("")
    monkeypatch.setattr(work, "source_root", lambda: tmp_path)
    monkeypatch.setattr(work, "tests_that_touch", lambda *_: [])
    ran = []

    def gate(argv, **_kwargs):
        if "--result" in argv:
            result = Path(argv[argv.index("--result") + 1])
            ran.append(result.stem)
            if verdict is not None:
                result.write_text(json.dumps(verdict))
        return True, ""

    monkeypatch.setattr(work, "_run_a_gate", gate)
    gates = work._ask_gates_in_checkout(
        work.GoalRecord(goal="g", slug="g", offer={"files": [], "commit": "proposal"}), tmp_path,
    )
    measured = verdict is not None and verdict["commit"] == "proposal"
    assert gates["outside-check"]["finished"] is measured
    assert gates["outside-check"]["passed"] is measured
    assert ran == (["outside-check", "her-real-calls"] if measured else ["outside-check"])
    if measured:
        assert gates["her-real-calls"]["verdict"] == "HELD"
