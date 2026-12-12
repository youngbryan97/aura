from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.capabilities.host_automation import (
    AppleScriptRunner,
    AutomationReceipt,
    HostAutomationProvider,
    ScriptASTGuard,
)
from core.capabilities.permission_model import PermissionRiskModel, RiskLevel
from core.capabilities.post_action_verifier import PostActionVerifier


@pytest.mark.asyncio
async def test_frontmost_context_falls_through_to_resident_native_bridge(monkeypatch):
    """The signed app can see the desktop when its Python child cannot."""

    async def _applescript_failed(*_args, **_kwargs):
        return AutomationReceipt(
            action="execute_applescript",
            target="",
            adapter="applescript",
            success=False,
            error="System Events invalid index",
        )

    def _native(command, **kwargs):
        assert command == "frontmost_window_context"
        assert kwargs["read_only"] is True
        assert kwargs["allow_one_shot"] is False
        return {
            "ok": True,
            "bridge_transport": "resident_ipc",
            "app": "Google Chrome",
            "title": "Aura test",
            "owner_pid": 1456,
        }

    monkeypatch.setattr(AppleScriptRunner, "run", _applescript_failed)
    monkeypatch.setattr(
        "core.security.native_desktop_bridge.invoke_native_desktop_bridge",
        _native,
    )

    receipt = await HostAutomationProvider().get_frontmost_window_context()

    assert receipt.success is True
    assert receipt.adapter == "resident_native_bridge"
    assert receipt.result == "Google Chrome|Aura test"
    assert receipt.evidence["owner_pid"] == 1456


@pytest.mark.asyncio
async def test_private_native_foreground_returns_no_metadata(monkeypatch):
    """A privacy refusal is an observed absence, not a leaked window title."""

    async def _applescript_failed(*_args, **_kwargs):
        return AutomationReceipt(
            action="execute_applescript",
            target="",
            adapter="applescript",
            success=False,
            error="System Events invalid index",
        )

    monkeypatch.setattr(AppleScriptRunner, "run", _applescript_failed)
    monkeypatch.setattr(
        "core.security.native_desktop_bridge.invoke_native_desktop_bridge",
        lambda *_args, **_kwargs: {
            "ok": False,
            "error": "screen_capture_refused",
            "bridge_transport": "resident_ipc",
            "capture_admission": {
                "allowed": False,
                "reason": "private_foreground",
                "authority": "resident_bridge",
            },
        },
    )

    receipt = await HostAutomationProvider().get_frontmost_window_context()

    assert receipt.success is True
    assert receipt.adapter == "resident_native_bridge"
    assert receipt.result == ""
    assert "private" not in str(receipt.result).lower()


class _FakeProcess:
    def __init__(self, *, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode

    async def communicate(self, input: bytes | None = None):  # noqa: A002 - subprocess API.
        return self._stdout, self._stderr


class _FakeSubprocessGateway:
    def __init__(self, process: subprocess.CompletedProcess[str] | _FakeProcess) -> None:
        self.process = process
        self.run_calls: list[dict[str, object]] = []
        self.spawn_calls: list[dict[str, object]] = []
        self.shell_calls: list[dict[str, object]] = []

    async def run_async(self, argv, **kwargs):
        self.run_calls.append({"argv": list(argv), **kwargs})
        return self.process

    async def spawn_async(self, argv, **kwargs):
        self.spawn_calls.append({"argv": list(argv), **kwargs})
        return self.process

    async def spawn_shell_async(self, command, **kwargs):
        self.shell_calls.append({"command": command, **kwargs})
        return self.process


def test_script_ast_guard_blocks_destructive_applescript() -> None:
    ok, reason = ScriptASTGuard.validate_applescript(
        'do shell script "sudo rm -rf /"'
    )

    assert ok is False
    assert "Blocked pattern" in reason


@pytest.mark.asyncio
async def test_applescript_runner_uses_subprocess_gateway(monkeypatch) -> None:
    from core.capabilities import host_automation

    gateway = _FakeSubprocessGateway(
        subprocess.CompletedProcess(["osascript"], 0, "Notes\n", "")
    )
    monkeypatch.setattr(host_automation, "get_subprocess_gateway", lambda: gateway)

    receipt = await AppleScriptRunner.run(
        'tell application "System Events" to get name of first application process whose frontmost is true',
        read_only=True,
        source="unit.host_automation.frontmost",
    )

    assert receipt.success is True
    assert receipt.result == "Notes"
    assert gateway.run_calls[0]["argv"][:2] == ["osascript", "-e"]
    assert gateway.run_calls[0]["read_only"] is True
    assert gateway.run_calls[0]["source"] == "unit.host_automation.frontmost"
    assert gateway.run_calls[0]["timeout"] == 10.0


@pytest.mark.asyncio
async def test_host_applescript_inspection_is_read_only_and_not_action_logged(monkeypatch) -> None:
    from core.capabilities import host_automation

    gateway = _FakeSubprocessGateway(
        subprocess.CompletedProcess(["osascript"], 0, "Finder\n", "")
    )
    monkeypatch.setattr(host_automation, "get_subprocess_gateway", lambda: gateway)
    provider = HostAutomationProvider()

    receipt = await provider.inspect_applescript(
        'tell application "System Events" to get name of first application process whose frontmost is true',
        timeout_s=2.0,
        source="unit.host_automation.inspection",
    )

    assert receipt.success is True
    assert receipt.action == "inspect_applescript"
    assert gateway.run_calls[0]["read_only"] is True
    assert gateway.run_calls[0]["source"] == "unit.host_automation.inspection"
    assert provider.get_recent_receipts() == []


@pytest.mark.asyncio
async def test_frontmost_window_context_is_one_atomic_read_only_receipt(monkeypatch) -> None:
    from core.capabilities import host_automation

    call: dict[str, object] = {}

    async def _run(script: str, **kwargs):
        call.update(script=script, **kwargs)
        return AutomationReceipt(
            action="applescript",
            target="",
            adapter="applescript",
            success=True,
            result="Google Chrome|Aura - GitHub",
            duration_ms=4.25,
        )

    monkeypatch.setattr(host_automation.AppleScriptRunner, "run", _run)
    provider = HostAutomationProvider()

    from core.security.content_provenance import turn_scope

    with turn_scope():  # A turn that read nothing: AppleScript is asked first.
        receipt = await provider.get_frontmost_window_context()

    assert receipt.success is True
    assert receipt.result == "Google Chrome|Aura - GitHub"
    assert receipt.action == "get_frontmost_window_context"
    assert receipt.target == "frontmost_window"
    assert call["read_only"] is True
    assert call["source"] == "host_automation.frontmost_window_context"
    script = str(call["script"])
    assert "frontApp" in script and "winTitle" in script
    assert "try" in script, "an app with no ordinary window must still identify itself"
    assert script.count("tell application \"System Events\"") == 1


@pytest.mark.asyncio
async def test_ephemeral_ocr_capture_is_deleted_after_verification(
    monkeypatch,
    tmp_path,
) -> None:
    from core.capabilities import host_automation

    provider = HostAutomationProvider()
    capture_path = tmp_path / "aura-ephemeral-verification.png"
    screenshot = SimpleNamespace(
        success=True,
        result=str(capture_path),
        error="",
    )

    async def take_screenshot(*_args, **_kwargs):
        return screenshot

    deleted: list[tuple[str, str]] = []

    async def execute_action(*, params, source, **_kwargs):
        deleted.append((str(params["path"]), source))
        return {
            "ok": True,
            "effect_verified": True,
            "receipt_persisted": True,
            "post_action_receipt_id": "receipt-cleanup",
        }

    monkeypatch.setattr(provider, "take_screenshot", take_screenshot)
    monkeypatch.setattr(host_automation.ActionExecutor, "execute", execute_action)
    monkeypatch.setattr(
        provider,
        "_ocr_image_reading",
        lambda _path: ("Visible verification text", [{"text": "Visible verification text"}]),
    )

    receipt = await provider.get_screen_text(retain_screenshot=False)

    assert receipt.success is True
    assert receipt.result == "Visible verification text"
    assert receipt.layout == [{"text": receipt.result}]
    assert receipt.target == "ephemeral_verification_capture"
    assert deleted == [
        (
            str(capture_path),
            "host_automation.ephemeral_ocr_cleanup",
        )
    ]


@pytest.mark.asyncio
async def test_cancelled_ephemeral_ocr_waits_for_its_governed_cleanup(monkeypatch, tmp_path):
    import asyncio
    import threading

    provider = HostAutomationProvider()
    capture_path = tmp_path / "scratch.png"
    capture_path.write_bytes(b"opaque test capture")
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    async def take_screenshot(*_args, **_kwargs):
        return AutomationReceipt("take_screenshot", str(capture_path), "test", True, str(capture_path))

    def ocr(path):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        assert Path(path).is_file()
        return "Test screen text", []

    async def cleanup(*, params, source, **_kwargs):
        assert source == "host_automation.ephemeral_ocr_cleanup"
        assert Path(params["path"]) == capture_path
        capture_path.unlink()
        return {"ok": True, "effect_verified": True, "receipt_persisted": True, "post_action_receipt_id": "cleaned"}

    monkeypatch.setattr(provider, "take_screenshot", take_screenshot)
    monkeypatch.setattr(provider, "_ocr_image_reading", ocr)
    monkeypatch.setattr("core.capabilities.host_automation.ActionExecutor.execute", cleanup)

    reading = asyncio.create_task(provider.get_screen_text(retain_screenshot=False))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        reading.cancel()
        await asyncio.sleep(0)
        assert not reading.done()
        assert capture_path.is_file()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await reading
    assert not capture_path.exists()


@pytest.mark.asyncio
async def test_screenshot_retention_bounds_capture_count(monkeypatch, tmp_path) -> None:
    from core.capabilities import host_automation

    monkeypatch.setenv("AURA_SCREENSHOT_RETENTION_MAX_FILES", "10")
    monkeypatch.setenv("AURA_SCREENSHOT_RETENTION_MAX_DAYS", "365")
    monkeypatch.setenv("AURA_SCREENSHOT_RETENTION_MAX_BYTES", str(32 * 1024 * 1024))
    paths = []
    for index in range(12):
        path = tmp_path / f"capture-{index:02d}.png"
        path.write_bytes(b"png")
        os.utime(path, (2_000_000_000 + index, 2_000_000_000 + index))
        paths.append(path)
    unrelated = tmp_path / "keep.txt"
    unrelated.write_text("not a capture")

    async def execute_action(*, params, **_kwargs):
        path = tmp_path / str(params["path"]).split("/")[-1]
        path.unlink(missing_ok=True)
        return {
            "ok": True,
            "effect_verified": True,
            "receipt_persisted": True,
            "post_action_receipt_id": f"delete-{path.name}",
        }

    monkeypatch.setattr(host_automation.ActionExecutor, "execute", execute_action)
    result = await HostAutomationProvider._enforce_screenshot_retention(
        tmp_path,
        keep_path=paths[-1],
    )

    assert result["kept"] == 10
    assert result["deleted"] == 2
    assert sum(path.exists() for path in paths) == 10
    assert unrelated.exists()


@pytest.mark.asyncio
async def test_ephemeral_screenshot_retention_expires_failure_residue(
    monkeypatch, tmp_path
) -> None:
    from core.capabilities import host_automation

    directory = tmp_path / "ephemeral"
    directory.mkdir()
    stale_paths = []
    for index in range(3):
        path = directory / f"stale-{index}.png"
        path.write_bytes(b"stale")
        os.utime(path, (time.time() - 3600, time.time() - 3600))
        stale_paths.append(path)
    active_path = directory / "active.png"
    active_path.write_bytes(b"active")

    async def execute_action(*, params, **_kwargs):
        path = Path(str(params["path"]))
        path.unlink(missing_ok=True)
        return {
            "ok": True,
            "effect_verified": True,
            "receipt_persisted": True,
            "post_action_receipt_id": f"delete-{path.name}",
        }

    monkeypatch.setenv("AURA_EPHEMERAL_SCREENSHOT_RETENTION_MAX_SECONDS", "300")
    monkeypatch.setenv("AURA_SCREENSHOT_RETENTION_MAX_FILES", "10")
    monkeypatch.setenv("AURA_SCREENSHOT_RETENTION_MAX_BYTES", str(32 * 1024 * 1024))
    monkeypatch.setattr(host_automation.ActionExecutor, "execute", execute_action)

    result = await HostAutomationProvider._enforce_screenshot_retention(
        directory,
        keep_path=active_path,
    )

    assert result == {"kept": 1, "deleted": 3, "bytes_deleted": 15}
    assert active_path.exists()
    assert not any(path.exists() for path in stale_paths)


@pytest.mark.asyncio
async def test_post_action_verifier_clipboard_uses_read_only_gateway(monkeypatch) -> None:
    from core.capabilities import post_action_verifier

    gateway = _FakeSubprocessGateway(_FakeProcess(stdout=b"hello Aura"))
    monkeypatch.setattr(post_action_verifier, "get_subprocess_gateway", lambda: gateway)

    result = await PostActionVerifier().verify(
        "clipboard_contains",
        {"text": "Aura"},
    )

    assert result.success is True
    assert "contains target: True" in result.evidence
    assert gateway.spawn_calls[0]["argv"] == ["pbpaste"]
    assert gateway.spawn_calls[0]["read_only"] is True
    assert gateway.spawn_calls[0]["source"] == "post_action_verifier.clipboard_contains"


@pytest.mark.asyncio
async def test_post_action_verifier_command_uses_governed_shell_gateway(monkeypatch) -> None:
    from core.capabilities import post_action_verifier
    from core.security.execution_authority import ExecutionVerdict

    gateway = _FakeSubprocessGateway(_FakeProcess(stdout=b"ok", returncode=0))
    monkeypatch.setattr(post_action_verifier, "get_subprocess_gateway", lambda: gateway)

    async def _authorized(*_args, **_kwargs):
        return ExecutionVerdict(
            approved=True,
            reason="unit fixture",
            kind="shell",
            descriptor="printf ok",
            outcome="approved",
        )

    monkeypatch.setattr(post_action_verifier, "authorize_execution", _authorized)

    result = await PostActionVerifier().verify(
        "command_succeeded",
        {"command": "printf ok"},
    )

    assert result.success is True
    assert gateway.shell_calls[0]["command"] == "printf ok"
    assert gateway.shell_calls[0]["source"] == "post_action_verifier.command_succeeded"


def test_permission_model_blocks_destructive_action() -> None:
    model = PermissionRiskModel()

    decision = model.check_permission("run command", "sudo rm -rf /")

    assert decision.risk_level == RiskLevel.BLOCKED
    assert decision.approved is False
    assert "BLOCKED" in decision.reason


def test_permission_model_modality_detection_uses_word_boundaries() -> None:
    model = PermissionRiskModel()

    assert model._detect_modality("response", "ZeroDivisionError in average(nums)") == "app_control"
    assert model._detect_modality("response", "Provisioning dependency graph") == "app_control"
    assert model._detect_modality("response", "shared reference mechanism") == "app_control"
    assert model._detect_modality("response", "camera capture request") == "camera"
    assert model._detect_modality("response", "upload this file") == "network_write"


@pytest.mark.asyncio
@pytest.mark.parametrize("read_only", [False, True])
async def test_runner_uses_the_shared_desktop_provenance_gate(monkeypatch, read_only):
    from core.capabilities import host_automation
    from core.runtime import desktop_action_gateway

    checks = []

    def refuse(operation, source):
        checks.append((operation, source))
        return {"refused": "untrusted_context", "stderr": "Desktop provenance was refused."}

    def unavailable():
        raise AssertionError("a refused script must not reach a process launcher")

    monkeypatch.setattr(desktop_action_gateway, "_refuse_if_untrusted_context", refuse)
    monkeypatch.setattr(host_automation, "get_subprocess_gateway", unavailable)
    receipt = await AppleScriptRunner.run('return "state"', read_only=read_only, source="unit.desktop_guard")
    assert checks == [("run_applescript", "unit.desktop_guard")]
    assert not receipt.success and receipt.evidence["refused"] == "untrusted_context"
