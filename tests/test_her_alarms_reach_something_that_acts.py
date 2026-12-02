"""What her integrity guard finds reaches something that acts on it. A reflex is something that is done, and nothing
says that she is secure before it has looked (core/sovereignty/integrity_guard.py, core/soma/reflex_core.py).

Aura, 30 November 2026, of her integrity guard: "was actually watching anything, or whether it too was a 27B-shaped
placeholder that just printed the right words".
"""
from __future__ import annotations

import ast
import asyncio
import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.soma import reflex_core
from core.soma.reflex_core import HardenedReflexCore, when
from core.sovereignty import integrity_guard as guarding
from core.sovereignty.integrity_guard import IntegrityGuard

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _nothing_is_done_yet(monkeypatch):
    monkeypatch.setattr(reflex_core, "_DOES", {})


# ── a reflex is something that is done ──────────────────────────────────────


def test_a_signal_is_carried_to_what_is_done_about_it_off_her_event_loop() -> None:
    came: list[tuple[dict, int]] = []
    when("MADE_UP", lambda told: came.append((told, threading.get_ident())))
    reflexes = HardenedReflexCore()
    assert asyncio.run(reflexes.trigger_reflex("MADE_UP", {"why": "a test"})) is True
    ((told, thread),) = came
    assert told == {"why": "a test"} and thread != threading.get_ident()
    assert [signal for signal, _at in reflexes.done] == ["MADE_UP"]


def test_where_nothing_is_done_it_does_not_say_that_anything_was_and_says_so_once(caplog) -> None:
    reflexes = HardenedReflexCore()
    with caplog.at_level(logging.INFO, logger="aura.reflex_core"):
        assert [asyncio.run(reflexes.trigger_reflex("NOBODYS")) for _ in range(3)] == [False] * 3
    assert len(caplog.records) == 1 and not reflexes.done


def test_one_that_fails_was_not_done() -> None:
    def fails(_told):
        raise OSError("no room")

    when("MADE_UP", fails)
    reflexes = HardenedReflexCore()
    assert asyncio.run(reflexes.trigger_reflex("MADE_UP")) is False and not reflexes.done


def test_one_that_is_waited_for_is_waited_for() -> None:
    came = []

    async def does(told):
        await asyncio.sleep(0)
        came.append(told)

    when("MADE_UP", does)
    assert asyncio.run(HardenedReflexCore().trigger_reflex("MADE_UP", {"n": 1})) is True and came == [{"n": 1}]


#: What a function named for one of these says it does.
ACTS = {"halt", "isolate", "block", "cut", "flush", "reset", "reboot", "kill", "shutdown", "quarantine", "lock", "protect",
        "revoke", "rollback", "contain", "throttle", "sever", "seal", "enforce", "disable", "terminate", "purge", "restore"}
LOGS = {"debug", "info", "warning", "error", "critical", "exception"}


def _only_says(body: list[ast.stmt]) -> bool:
    said = False
    for one in body:
        if isinstance(one, ast.Expr) and isinstance(one.value, ast.Call) and getattr(one.value.func, "attr", "") in LOGS:
            said = True
        elif not (isinstance(one, ast.Pass) or (isinstance(one, ast.Expr) and isinstance(one.value, ast.Constant))
                  or (isinstance(one, ast.Return) and (one.value is None or isinstance(one.value, ast.Constant)))
                  or (isinstance(one, ast.If) and not one.orelse and all(isinstance(part, ast.Pass) for part in one.body))):
            return False
    return said


def _that_only_say(source: str) -> list[str]:
    return [node.name for node in ast.walk(ast.parse(source)) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and ACTS & set(node.name.lower().split("_")) and _only_says(node.body)]


def test_nothing_named_for_what_it_does_only_says_that_it_did_it() -> None:
    # As it stood, with each of the shapes the four had.
    assert _that_only_say("async def _isolate_network(self, meta):\n    logger.critical('Cutting off connections.')\n") == ["_isolate_network"]
    assert _that_only_say("def halt(self):\n    '''Halts.'''\n    log.info('x')\n    if self.o:\n        pass\n    return None\n") == ["halt"]
    assert _that_only_say("def halt(self):\n    log.info('x')\n    self.running = False\n") == []
    found = {f"{path.relative_to(ROOT)}: {name}" for root in ("core", "interface", "skills")
             for path in (ROOT / root).rglob("*.py")
             for name in _that_only_say(path.read_text(encoding="utf-8", errors="replace"))}
    assert found == set()


# ── the guard ───────────────────────────────────────────────────────────────


@pytest.fixture
def round_her(monkeypatch, tmp_path):
    """Her files and her process as a test has them, and what her network is sent."""
    for name in ("core/orchestrator/boot.py", "core/consciousness/global_workspace.py", "core/container.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    made = SimpleNamespace(root=tmp_path, names=["python", "zsh"], seen=True, sent=[], acts=True, network=True)

    def process(pid):
        if not made.seen:
            return None
        names = dict(enumerate(made.names))
        return SimpleNamespace(name=names[0], ancestor_pids=list(names)[1:]) if pid not in names or pid == 0 else SimpleNamespace(name=names[pid])

    async def emit_reflex(signal, told):
        made.sent.append((signal, told["found"]))
        return made.acts

    monkeypatch.setattr(guarding, "get_resource_observer", lambda: SimpleNamespace(
        process=process, provenance=SimpleNamespace(source=SimpleNamespace(value="a test"), scenario_id="")))
    monkeypatch.setattr(guarding, "get_runtime_service", lambda name, default=None: SimpleNamespace(
        emit_reflex=emit_reflex) if made.network and name == "mycelial_network" else default)
    monkeypatch.setattr(guarding, "record_degradation", lambda *_what, **how: made.sent.append(("fault", how.get("severity"))))
    monkeypatch.setattr(IntegrityGuard, "_get_project_root", lambda _self: tmp_path)
    return made


def test_it_does_not_say_she_is_secure_before_it_has_looked_or_where_it_could_not(round_her) -> None:
    guard = IntegrityGuard()
    assert guard.get_health()["status"] == "not_looked_yet" and guard.get_health()["watchdog_active"] is False
    round_her.seen = False
    guard.verify_sovereignty()
    assert guard.get_health()["status"] == "could_not_see_the_process"
    round_her.seen = True
    guard.verify_sovereignty()
    assert guard.get_health()["status"] == "secure" and guard.get_health()["saw_the_process"]


def test_what_it_finds_is_told_once_and_again_if_it_comes_back(round_her) -> None:
    guard = IntegrityGuard()

    def looks() -> None:
        asyncio.run(guard._tell(guard.verify_sovereignty()))

    looks()
    assert round_her.sent == []
    round_her.names = ["python", "lldb"]
    for _ in range(3):
        looks()
    assert len(round_her.sent) == 1 and round_her.sent[0][0] == "ENV_BREACH" and "lldb" in round_her.sent[0][1][0]
    (round_her.root / "core" / "container.py").unlink()
    looks()
    assert round_her.sent[1][1] == ["core/container.py is not there"], "only what is new"
    round_her.names = ["python", "zsh"]
    looks()
    round_her.names = ["python", "lldb"]
    looks()
    assert len(round_her.sent) == 3


@pytest.mark.parametrize("how", ["nothing acts on it", "there is no network"])
def test_where_nothing_acts_on_it_that_is_a_fault_and_it_is_told_again(round_her, how) -> None:
    round_her.names = ["python", "gdb"]
    round_her.acts, round_her.network = how != "nothing acts on it", how != "there is no network"
    guard = IntegrityGuard()
    for _ in range(2):
        assert asyncio.run(guard._tell(guard.verify_sovereignty())) is False
    assert round_her.sent.count(("fault", "error")) == 2
    round_her.acts = round_her.network = True
    assert asyncio.run(guard._tell(guard.verify_sovereignty())) is True
    before = len(round_her.sent)
    asyncio.run(guard._tell(guard.verify_sovereignty()))
    assert len(round_her.sent) == before


def test_whether_it_is_watching_is_read_off_the_watch_and_one_that_ended_can_be_started_again(monkeypatch, round_her) -> None:
    async def run() -> None:
        monkeypatch.setattr(guarding, "get_task_tracker", lambda: SimpleNamespace(create_task=asyncio.ensure_future))
        guard = IntegrityGuard()

        async def ends():
            return None

        goes_on = guard._watchdog_loop
        guard._watchdog_loop = ends
        await guard.start()
        await asyncio.sleep(0.01)
        assert guard.active and not guard.is_watching and not guard.get_health()["watchdog_active"]
        guard._watchdog_loop = goes_on
        await guard.start()
        await asyncio.sleep(0.05)
        assert guard.is_watching and guard.get_health()["watchdog_active"] and guard.get_health()["looked_at"]
        await guard.stop()
        assert not guard.is_watching

    asyncio.run(run())


@pytest.mark.parametrize("failed", [TypeError, ValueError, KeyError, OSError, RuntimeError])
def test_a_look_that_fails_does_not_end_the_watch(monkeypatch, round_her, failed) -> None:
    async def run() -> None:
        rounds = []
        guard = IntegrityGuard()
        guard.active = True

        def fails():
            raise failed("a look that failed")

        async def sleeps(_s):
            rounds.append(1)
            guard.active = len(rounds) < 3

        guard.verify_sovereignty = fails
        monkeypatch.setattr(guarding.asyncio, "sleep", sleeps)
        await guard._watchdog_loop()
        assert len(rounds) == 3

    asyncio.run(run())


def test_one_thing_alone_never_halts_her_and_more_than_one_still_does(round_her) -> None:
    """Where it halts is as it was."""
    guard = IntegrityGuard()
    round_her.names = ["python", "lldb"]
    guard.verify_sovereignty()
    assert guard.get_health()["status"] == "at_risk" and not guard._is_emergency()
    (round_her.root / "core" / "container.py").unlink()
    guard.verify_sovereignty()
    assert guard._is_emergency()


def test_what_it_tells_reaches_her_emergency_protocol_and_by_itself_does_not_change_how_she_runs(monkeypatch, tmp_path) -> None:
    from core.security import emergency_protocol as emergency

    protocol = emergency.EmergencyProtocol.__new__(emergency.EmergencyProtocol)
    flagged: list[tuple[str, str, float]] = []
    monkeypatch.setattr(emergency.EmergencyProtocol, "flag_threat",
                        lambda _self, source, description, severity=0.5, **_more: flagged.append((source, description, severity)))
    when("ENV_BREACH", protocol.told_of_a_breach)
    assert asyncio.run(HardenedReflexCore().trigger_reflex("ENV_BREACH", {"score": 0.5, "found": ["a debugger is round her process: lldb"]}))
    ((source, description, severity),) = flagged
    assert source == "integrity_guard" and "lldb" in description
    # One report moves how threatened she is by three tenths of it (``_recompute_threat_score``).
    assert 0.3 * severity < emergency.SNAPSHOT_THRESHOLD < emergency.MINIMAL_MODE_THRESHOLD < emergency.SHUTDOWN_THRESHOLD


def test_her_alarm_is_joined_to_it_where_she_starts() -> None:
    source = (ROOT / "core" / "orchestrator" / "main.py").read_text(encoding="utf-8")
    joined = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
              and getattr(node.func, "id", "") == "when" and getattr(node.args[0], "value", "") == "ENV_BREACH"]
    assert len(joined) == 1 and joined[0].args[1].attr == "told_of_a_breach"
