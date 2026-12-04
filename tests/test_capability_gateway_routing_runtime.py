from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from core.capabilities.browser_controller import BrowserController
from core.capabilities.capability_discovery import CapabilityDiscovery, CapabilityReport
from core.capabilities.clipboard_manager import ClipboardManager
from core.capabilities.document_service import DocumentService
from core.capabilities.file_broker import SandboxedFileBroker
from core.capabilities.os_settings import OSSettingsAdapter
from core.capabilities.web_asset_handler import WebAssetHandler
from core.container import ServiceContainer
from core.perception.screen_perception import ScreenPerception
from core.self.mind_state_export import MindStateExporter
from core.voice.voice_session import VoiceSessionManager


class FakeNetworkGateway:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    async def request_async(self, method: str, url: str, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        return {
            "ok": True,
            "status_code": 200,
            "headers": {"Content-Type": "image/png"},
            "content": self.content,
        }


class FakeFileWriteGateway:
    def __init__(self) -> None:
        self.text_writes: list[dict[str, object]] = []
        self.byte_writes: list[dict[str, object]] = []
        self.directory_writes: list[dict[str, object]] = []

    async def ensure_directory_async(self, path, *, source="unknown") -> str:
        target = Path(path)
        await asyncio.to_thread(target.mkdir, parents=True, exist_ok=True)
        self.directory_writes.append({"path": target, "source": source})
        return str(target)

    def write_text(self, path, text, *, encoding="utf-8", source="unknown", durable=True) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding=encoding)
        self.text_writes.append(
            {"path": target, "text": text, "encoding": encoding, "source": source, "durable": durable}
        )

    def write_bytes(self, path, payload, *, source="unknown") -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bytes(payload))
        self.byte_writes.append(
            {"path": target, "payload": bytes(payload), "source": source}
        )

    def write_bytes_if_absent(self, path, payload, *, source="unknown") -> bool:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with target.open("xb") as output:
                output.write(payload)
        except FileExistsError:
            return False
        self.byte_writes.append({"path": target, "payload": bytes(payload), "source": source})
        return True

    async def write_bytes_if_absent_async(self, *args, **kwargs):
        return self.write_bytes_if_absent(*args, **kwargs)

    # Async lane delegators: production code now calls *_async; fakes
    # must mirror the gateway surface or every governed write breaks.
    async def write_text_async(self, *args, **kwargs):
        return self.write_text(*args, **kwargs)
    async def write_bytes_async(self, *args, **kwargs):
        return self.write_bytes(*args, **kwargs)


class FakeProcess:
    def __init__(self, stdout: bytes = b"", returncode: int = 0) -> None:
        self._stdout = stdout
        self.returncode = returncode

    async def communicate(self, input=None):
        return self._stdout, b""

    async def wait(self):
        return self.returncode


class FakeSubprocessGateway:
    def __init__(self, stdout: bytes = b"", returncode: int = 0) -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.calls: list[dict[str, object]] = []

    async def run_async(self, argv, **kwargs):
        self.calls.append({"argv": list(argv), **kwargs})
        process = CompletedProcess(argv, self.returncode, self.stdout.decode("utf-8"), "")
        if kwargs.get("check"):
            process.check_returncode()
        return process

    async def spawn_async(self, argv, **kwargs):
        self.calls.append({"argv": list(argv), **kwargs})
        return FakeProcess(stdout=self.stdout, returncode=self.returncode)


@pytest.mark.asyncio
async def test_browser_search_fetch_uses_network_gateway(monkeypatch) -> None:
    from core.capabilities import browser_controller as module

    html = b'<a href="https://example.com/a" class="result-link">Example</a>'
    gateway = FakeNetworkGateway(html)
    async def request_public_http(method, url, **kwargs):
        return await gateway.request_async(method, url, **kwargs)

    monkeypatch.setattr(module, "request_public_http", request_public_http)

    results = await BrowserController()._fetch_search_results("climate news", count=1)

    assert results == [{"url": "https://example.com/a", "title": "Example"}]
    assert gateway.calls[0]["source"] == "browser_controller.search.duckduckgo"
    assert gateway.calls[0]["max_response_bytes"] == 2 * 1024 * 1024


@pytest.mark.asyncio
async def test_web_asset_download_uses_network_and_file_gateways(monkeypatch, tmp_path) -> None:
    from core.capabilities import web_asset_handler as module

    # A genuine 1x1 PNG, not a magic-byte stub. The old fixture was
    # b"\x89PNG\r\n\x1a\n" + 256 zero bytes, which is not a decodable image
    # — it only passed while download_image validated nothing but the
    # prefix. This test is about gateway ROUTING, so it needs a payload
    # that survives admission for the reason a real download would.
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAP0lEQVR4"
        "nO2WOQoAQAgDRxC2kPz/uz5isRtIL0iOKeCROzUTOFR7AF8UXYRBi1WB"
        "bToODk4mUkUEL0TH/LhgAbhlNp+Pd29NAAAAAElFTkSuQmCC"
    )
    network = FakeNetworkGateway(png)
    writer = FakeFileWriteGateway()
    monkeypatch.setattr(module, "get_network_gateway", lambda: network)
    monkeypatch.setattr(module, "get_file_write_gateway", lambda: writer)

    path = await WebAssetHandler().download_image(
        "https://example.com/image.png",
        save_dir=str(tmp_path),
    )

    assert path.endswith(".png")
    assert network.calls[0]["read_only"] is True
    assert network.calls[0]["source"] == "web_asset_handler.download_image"
    assert writer.directory_writes == [
        {"path": tmp_path, "source": "web_asset_handler.download_image"}
    ]
    assert writer.byte_writes[0]["source"] == "web_asset_handler.download_image"
    assert writer.byte_writes[0]["payload"] == png


@pytest.mark.asyncio
async def test_file_broker_write_uses_file_gateway(monkeypatch, tmp_path) -> None:
    from core.capabilities import file_broker as module

    writer = FakeFileWriteGateway()
    monkeypatch.setattr(module, "get_file_write_gateway", lambda: writer)
    broker = SandboxedFileBroker()
    broker._expanded_roots = [tmp_path]
    target = tmp_path / "note.txt"

    result = await broker.write_file(str(target), "hello")

    assert result["success"] is True
    assert writer.byte_writes == [{
        "path": target.resolve(), "source": "file_broker.write_file", "payload": b"hello",
    }]


@pytest.mark.asyncio
async def test_document_service_create_text_uses_file_gateway(monkeypatch, tmp_path) -> None:
    from core.capabilities import document_service as module

    writer = FakeFileWriteGateway()
    monkeypatch.setattr(module, "get_file_write_gateway", lambda: writer)

    ok = await DocumentService().create_text(str(tmp_path / "doc.txt"), "body")

    assert ok is True
    assert writer.byte_writes[0]["source"] == "document_service.create_text"
    assert writer.byte_writes[0]["payload"] == b"body"


@pytest.mark.asyncio
async def test_os_settings_read_probe_uses_subprocess_gateway(monkeypatch) -> None:
    from core.capabilities import os_settings as module

    gateway = FakeSubprocessGateway(stdout=b"42\n")
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: gateway)

    volume = await OSSettingsAdapter().get_volume()

    assert volume == 42
    assert gateway.calls[0]["read_only"] is True
    assert gateway.calls[0]["source"] == "os_settings.get_volume"


@pytest.mark.asyncio
async def test_os_settings_missing_reads_are_unknown_and_zero_is_observed(monkeypatch) -> None:
    from core.capabilities import os_settings as module

    gateway = FakeSubprocessGateway(stdout=b"50", returncode=1)
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: gateway)
    adapter = OSSettingsAdapter()

    assert await adapter.get_volume() is None
    assert await adapter.get_appearance_mode() == "unknown"
    assert adapter.observe_health().score is None

    gateway.stdout = b"0"
    gateway.returncode = 0
    assert await adapter.get_volume() == 0
    assert adapter.observe_health().score == 1.0
    assert adapter.observe_health().measurement_source == "os_settings.get_volume"

    gateway.stdout = b"missing value"
    assert await adapter.get_volume() is None
    assert adapter.observe_health().score is None


@pytest.mark.asyncio
async def test_os_settings_scalar_success_and_undo_require_native_evidence(monkeypatch) -> None:
    from core.capabilities import host_automation, os_settings

    class VolumeHost(FakeSubprocessGateway):
        level = 22
        accept_writes = False
        writes = 0

        async def run_async(self, argv, **kwargs):
            if kwargs["read_only"]:
                return CompletedProcess(argv, 0, str(self.level), "")
            predicate, mutation = argv[-1].splitlines()
            expected = int(predicate.partition(" is not ")[2].split()[0])
            if expected != self.level:
                return CompletedProcess(argv, 1, "", "Volume changed")
            self.writes += 1
            if self.accept_writes:
                self.level = int(mutation.rsplit(" ", 1)[1])
            return CompletedProcess(argv, 0, "", "")

    gateway = VolumeHost()
    monkeypatch.setattr(os_settings, "get_subprocess_gateway", lambda: gateway)
    monkeypatch.setattr(host_automation, "get_subprocess_gateway", lambda: gateway)
    adapter = OSSettingsAdapter()

    assert not await adapter.set_volume(0)
    assert adapter.get_status()["changes"] == 0
    gateway.accept_writes = True
    assert await adapter.set_volume(0)
    assert adapter.get_status()["changes"] == 1

    gateway.level = 30
    assert not (await adapter.rollback_last())["success"]
    assert gateway.level == 30
    assert adapter.get_status()["changes"] == 1

    gateway.level = 0
    assert (await adapter.rollback_last())["restored_to"] == "22"
    assert gateway.level == 22
    assert adapter.get_status()["changes"] == 0
    assert gateway.writes == 3


@pytest.mark.asyncio
async def test_os_settings_wallpaper_undo_preserves_each_desktop(monkeypatch, tmp_path) -> None:
    from core.capabilities import host_automation, os_settings

    first, second = str(tmp_path / "first.jpg"), str(tmp_path / "second.jpg")
    wallpaper = tmp_path / 'quot"ed wallpaper.jpg'
    wallpaper.touch()

    class DesktopHost(FakeSubprocessGateway):
        observed = {11: first, 22: second}
        fail_on: int | None = None

        async def run_async(self, argv, **kwargs):
            if kwargs["read_only"]:
                assert argv[1:3] == ["-l", "JavaScript"]
                return CompletedProcess(argv, 0, json.dumps(list(self.observed.items())), "")
            assert str(wallpaper) not in argv[2]
            data = argv[4:]
            pairs = tuple(zip(data[::3], data[1::3], data[2::3], strict=True))
            expectation = {int(screen): old for screen, old, _ in pairs}
            if self.observed != expectation:
                return CompletedProcess(argv, 0, "0", "")
            for screen, _old, wanted in pairs:
                if int(screen) == self.fail_on:
                    return CompletedProcess(argv, 0, "-1", "")
                self.observed[int(screen)] = wanted
            return CompletedProcess(argv, 0, "1", "")

    gateway = DesktopHost()
    monkeypatch.setattr(os_settings, "get_subprocess_gateway", lambda: gateway)
    monkeypatch.setattr(host_automation, "get_subprocess_gateway", lambda: gateway)
    adapter = OSSettingsAdapter()

    receipt = await adapter.set_wallpaper(str(wallpaper))
    assert receipt.success
    assert gateway.observed == {11: str(wallpaper), 22: str(wallpaper)}
    gateway.observed[22] = second
    assert not (await adapter.rollback_last())["success"]
    assert gateway.observed[11] == str(wallpaper)
    gateway.observed[22] = str(wallpaper)

    gateway.fail_on = 22
    assert not (await adapter.rollback_last())["success"]
    assert gateway.observed == {11: first, 22: str(wallpaper)}
    gateway.fail_on = None
    assert (await adapter.rollback_last())["success"]
    assert gateway.observed == {11: first, 22: second}
    assert adapter.get_status()["changes"] == 0


@pytest.mark.asyncio
async def test_screen_perception_active_window_uses_subprocess_gateway(monkeypatch) -> None:
    from core.perception import screen_perception as module

    gateway = FakeSubprocessGateway(stdout=b"Google Chrome|News\n")
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: gateway)

    result = await ScreenPerception().get_active_window()

    assert result == {"app": "Google Chrome", "title": "News", "bounds": ""}
    assert gateway.calls[0]["read_only"] is True
    assert gateway.calls[0]["source"] == "screen_perception.active_window"


@pytest.mark.asyncio
async def test_screen_perception_registers_unreaped_timeout_child(monkeypatch) -> None:
    from core import reaper
    from core.perception import screen_perception as module

    class StuckProcess:
        pid = 4242
        returncode = None

        async def communicate(self):
            await asyncio.sleep(60.0)

        def kill(self):
            return None

        async def wait(self):
            await asyncio.sleep(60.0)

    class Gateway:
        async def spawn_async(self, *_args, **_kwargs):
            return StuckProcess()

    registered = []
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: Gateway())
    monkeypatch.setattr(reaper, "register_reaper_pid", registered.append)

    result = await ScreenPerception()._run_osascript(
        "return 1",
        source="screen_perception.timeout_test",
        timeout_s=0.01,
    )

    assert result == ""
    assert registered == [4242]


@pytest.mark.asyncio
@pytest.mark.parametrize("returncode", [0, 17])
async def test_voice_session_say_fallback_uses_subprocess_gateway(monkeypatch, returncode) -> None:
    from core.voice import voice_session as module

    gateway = FakeSubprocessGateway(returncode=returncode)
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: gateway)
    monkeypatch.setattr(module, "get_runtime_service", lambda *_args, **_kwargs: None)
    manager = VoiceSessionManager()
    assert manager.observe_health().score is None

    await manager.narrate("working")

    assert gateway.calls[0]["argv"] == ["say", "-v", "Samantha", "working"]
    assert gateway.calls[0]["source"] == "voice_session.say_fallback"
    assert gateway.calls[0]["timeout"] == 10.0
    observed = manager.observe_health()
    assert observed.score == float(returncode == 0)
    assert observed.sampled_at is not None
    assert observed.measurement_source == "voice_session.say_fallback"
    assert manager.observe_health() is observed


@pytest.mark.asyncio
async def test_voice_session_timeout_keeps_spoken_text_out_of_degradation(monkeypatch) -> None:
    from subprocess import TimeoutExpired

    from core.voice import voice_session as module

    class Gateway:
        async def run_async(self, argv, *, timeout, **kwargs):
            raise TimeoutExpired(argv, timeout)

    recorded = []
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: Gateway())
    monkeypatch.setattr(module, "get_runtime_service", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(module, "record_degradation", lambda source, exc: recorded.append((source, str(exc))))
    manager = VoiceSessionManager()
    await manager.narrate("private narration")
    assert recorded == [("voice_session.say_fallback", "the system speech command timed out")]
    assert manager.observe_health().score is None


@pytest.mark.asyncio
async def test_capability_discovery_network_probe_uses_subprocess_gateway(monkeypatch) -> None:
    from core.capabilities import capability_discovery as module

    gateway = FakeSubprocessGateway(returncode=0)
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: gateway)
    report = CapabilityReport()

    await CapabilityDiscovery()._discover_network(report)

    assert report.has_network is True
    assert gateway.calls[0]["argv"] == ["ping", "-c", "1", "-W", "2", "8.8.8.8"]
    assert gateway.calls[0]["read_only"] is True
    assert gateway.calls[0]["source"] == "capability_discovery.network_probe"


@pytest.mark.asyncio
async def test_capability_discovery_writable_probe_uses_file_gateway(monkeypatch, tmp_path) -> None:
    from core.capabilities import capability_discovery as module

    writer = FakeFileWriteGateway()
    monkeypatch.setattr(module, "get_file_write_gateway", lambda: writer)
    monkeypatch.setattr(module.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    monkeypatch.setattr(module.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    report = CapabilityReport()

    await CapabilityDiscovery()._discover_writable_dirs(report)

    assert report.writable_directories
    assert writer.text_writes
    assert {write["source"] for write in writer.text_writes} == {
        "capability_discovery.writable_dir_probe"
    }
    # Probe files are worthless after a crash; a durable fsync here wedged
    # the live event loop for 20 minutes under disk thrash.
    assert {write["durable"] for write in writer.text_writes} == {False}


@pytest.mark.asyncio
async def test_capability_discovery_start_does_not_block_on_full_scan() -> None:
    from core.container import ServiceContainer

    class SlowDiscovery(CapabilityDiscovery):
        def __init__(self) -> None:
            super().__init__()
            self.release = asyncio.Event()

        async def discover(self) -> CapabilityReport:
            await self.release.wait()
            return CapabilityReport(has_network=True)

    ServiceContainer.clear()
    discovery = SlowDiscovery()
    try:
        await asyncio.wait_for(discovery.start(), timeout=0.2)
        assert discovery._started is True
        assert discovery._scan_task is not None
        assert discovery.get_report().has_network is False

        discovery.release.set()
        await asyncio.wait_for(discovery._scan_task, timeout=0.5)
        assert discovery.get_report().has_network is True
    finally:
        ServiceContainer.clear()


@pytest.mark.asyncio
async def test_clipboard_get_uses_subprocess_gateway(monkeypatch) -> None:
    from core.capabilities import clipboard_manager as module

    gateway = FakeSubprocessGateway(stdout=b"clipboard text")
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: gateway)

    text = await ClipboardManager().get()

    assert text == "clipboard text"
    assert gateway.calls[0]["argv"] == ["pbpaste"]
    assert gateway.calls[0]["read_only"] is True
    assert gateway.calls[0]["source"] == "clipboard_manager.get"


@pytest.mark.asyncio
async def test_clipboard_set_uses_subprocess_gateway(monkeypatch) -> None:
    from core.capabilities import clipboard_manager as module

    gateway = FakeSubprocessGateway()
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: gateway)

    ok = await ClipboardManager().set("new text")

    assert ok is True
    assert gateway.calls[0]["argv"] == ["pbpaste"]
    assert gateway.calls[0]["read_only"] is True
    assert gateway.calls[1]["argv"] == ["pbcopy"]
    assert gateway.calls[1]["source"] == "clipboard_manager.set"


@pytest.mark.asyncio
async def test_clipboard_distinguishes_empty_from_read_failure_and_can_undo(monkeypatch):
    from subprocess import CalledProcessError, CompletedProcess

    from core.capabilities import clipboard_manager as module

    manager = ClipboardManager()
    assert manager.observe_health().score is None
    current = ""
    read_fails = True
    write_fails = False

    class Gateway:
        async def run_async(self, argv, **kwargs):
            nonlocal current
            assert kwargs["check"] is True
            if argv == ["pbpaste"]:
                if read_fails:
                    raise CalledProcessError(1, argv, output="private clipboard bytes")
                return CompletedProcess(argv, 0, current, "")
            if write_fails:
                raise CalledProcessError(1, argv)
            current = kwargs["input"]
            return CompletedProcess(argv, 0, "", "")

    gateway = Gateway()
    monkeypatch.setattr(module, "get_subprocess_gateway", lambda: gateway)
    errors = []
    monkeypatch.setattr(module, "record_degradation", lambda _operation, error: errors.append(str(error)))
    assert await manager.get() is None
    assert manager.observe_health().score == 0
    assert errors == ["CalledProcessError"]

    read_fails = False
    assert await manager.get() == ""
    assert manager.observe_health().score == 1
    assert await manager.set("own text")
    assert manager.get_status()["history_size"] == 1
    current = "someone else's text"
    assert not await manager.restore_previous()
    assert current == "someone else's text"

    current = "own text"
    write_fails = True
    assert not await manager.restore_previous()
    assert manager.get_status()["history_size"] == 1
    write_fails = False
    assert await manager.restore_previous()
    assert current == ""
    assert manager.get_status()["history_size"] == 0


@pytest.mark.asyncio
async def test_mind_state_export_uses_file_gateway(monkeypatch, tmp_path) -> None:
    from core.self import mind_state_export as module

    writer = FakeFileWriteGateway()
    monkeypatch.setattr(module, "get_file_write_gateway", lambda: writer)
    target = tmp_path / "aura.aura-mind"

    result = await MindStateExporter().export_mind(str(target))

    assert result["success"] is True
    assert target.exists()
    assert writer.byte_writes[0]["source"] == "mind_state_export.export_mind"
    assert writer.byte_writes[0]["path"] == target
