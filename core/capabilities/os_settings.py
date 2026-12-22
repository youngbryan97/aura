"""Read and apply reversible macOS settings through their native interfaces."""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

from core.container import ServiceContainer
from core.runtime.component_health import ComponentHealth
from core.runtime.errors import record_degradation
from core.runtime.lockdep import LockRank, checked_async_lock
from core.runtime.subprocess_gateway import get_subprocess_gateway
from core.runtime.task_ownership import drain_owned_awaitable

if TYPE_CHECKING:
    from core.capabilities.host_automation import AutomationReceipt

logger = logging.getLogger("Aura.OSSettings")


type DesktopPictures = tuple[tuple[int, str], ...]
type SettingValue = str | int | DesktopPictures

_READ_WALLPAPERS = """
JSON.stringify(Application("System Events").desktops().map(d => [d.id(), d.picture()]))
"""

_WRITE_WALLPAPERS = """
on run argv
    tell application "System Events"
        set activeDesktops to every desktop
        if (count of activeDesktops) * 3 is not (count of argv) then return 0
        set changedDesktops to {}
        repeat with argIndex from 1 to (count of argv) by 3
            set screenId to (item argIndex of argv) as integer
            set matches to every desktop whose id is screenId
            if (count of matches) is not 1 then return 0
            set targetDesktop to item 1 of matches
            set currentPicture to picture of targetDesktop
            set expectedPicture to item (argIndex + 1) of argv
            considering case, diacriticals, hyphens, punctuation and white space
                if currentPicture is not expectedPicture then return 0
            end considering
            set end of changedDesktops to targetDesktop
        end repeat
        try
            set argIndex to 3
            repeat with targetDesktop in changedDesktops
                set picture of (contents of targetDesktop) to POSIX file (item argIndex of argv)
                set argIndex to argIndex + 3
            end repeat
        on error
            return -1
        end try
        return 1
    end tell
end run
"""


def _desktop_pictures(output: str) -> DesktopPictures:
    data = json.loads(output)
    if not isinstance(data, list) or not data:
        raise ValueError("macOS reported no desktops")
    desktops: dict[int, str] = {}
    for item in data:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("macOS reported an invalid desktop")
        screen, picture = item
        if type(screen) is not int or screen in desktops:
            raise ValueError("macOS reported an invalid desktop identifier")
        if not isinstance(picture, str) or not Path(picture).is_absolute():
            raise ValueError("macOS reported no desktop picture path")
        desktops[screen] = picture
    return tuple(desktops.items())


def _observed_wallpaper_transition(
    before: DesktopPictures, wanted: DesktopPictures, observed: DesktopPictures | None,
) -> bool:
    if observed is None:
        return False
    initial, target, updated = dict(before), dict(wanted), dict(observed)
    return initial != updated and initial.keys() == updated.keys() and all(
        path in (initial[screen], target[screen]) for screen, path in updated.items()
    )


@dataclass(frozen=True, slots=True)
class SettingChange:
    """The observed before and after values of a macOS setting change."""

    setting: str
    previous_value: SettingValue
    new_value: SettingValue
    timestamp: float = field(default_factory=lambda: time.time())


class OSSettingsAdapter:
    """General system settings manipulation.

    Every change saves the previous state so it can be rolled back.
    """

    def __init__(self) -> None:
        self._changes: list[SettingChange] = []
        self._max_changes = 100
        self._started = False
        self._setting_lane = checked_async_lock("os_settings", rank=LockRank.LANE)
        self._health = ComponentHealth(None, "no macOS setting read has been verified")

    async def start(self) -> None:
        if self._started:
            return
        ServiceContainer.register_instance("os_settings", self, required=False)
        self._started = True
        logger.info("OSSettingsAdapter ONLINE")

    async def _get_desktop_pictures(self) -> DesktopPictures | None:
        return await self._read_setting(
            "os_settings.get_wallpaper", _READ_WALLPAPERS, _desktop_pictures, language="JavaScript",
        )

    async def get_wallpaper(self) -> str:
        """Return the first desktop's observed picture path."""
        observed = await self._get_desktop_pictures()
        return observed[0][1] if observed else ""

    async def set_wallpaper(self, image_path: str) -> "AutomationReceipt":
        """Apply the image to each reported desktop and retain its own prior picture."""
        from core.capabilities.host_automation import AutomationReceipt

        target = str(Path(image_path).expanduser().resolve())
        start = time.monotonic()
        async with self._setting_lane:
            previous = await self._get_desktop_pictures() if Path(target).is_file() else None
            if previous is None:
                return AutomationReceipt(
                    action="set_wallpaper", target=target, adapter="osascript", success=False,
                    error="The image or the current desktop pictures could not be read",
                    duration_ms=(time.monotonic() - start) * 1000,
                )
            wanted = tuple((screen, target) for screen, _ in previous)
            if wanted == previous:
                return AutomationReceipt(action="set_wallpaper", target=target, adapter="osascript", success=True)
            receipt = await self._settle(self._change_wallpapers(previous, wanted), "wallpaper")
            receipt.action = "set_wallpaper"
            receipt.target = target
            if receipt.success:
                receipt.result = f"Wallpaper set to {Path(target).name}"
            return receipt

    async def _change_wallpapers(
        self, previous: DesktopPictures, wanted: DesktopPictures,
    ) -> "AutomationReceipt":
        receipt, observed = await self._apply_wallpapers(previous, wanted)
        if observed is not None and _observed_wallpaper_transition(previous, wanted, observed):
            self._record_change("wallpaper", previous, observed)

        try:
            from core.runtime.life_trace import get_life_trace
            get_life_trace().record(
                event_type="action_executed",
                origin="os_settings",
                action_taken={"action": "set_wallpaper", "path": wanted[0][1][:200]},
                result={"success": receipt.success, "previous": previous[0][1][:200]},
            )
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("os_settings.life_trace", exc)
        return receipt

    async def _apply_wallpapers(
        self, expected: DesktopPictures, wanted: DesktopPictures,
    ) -> tuple["AutomationReceipt", DesktopPictures | None]:
        from core.capabilities.host_automation import AppleScriptRunner

        desired = dict(wanted)
        args = tuple(
            item for screen, before in expected for item in (str(screen), before, desired[screen])
        )
        receipt = await AppleScriptRunner.run(
            _WRITE_WALLPAPERS, arguments=args, timeout=5.0, source="os_settings.apply_wallpapers",
        )
        if not receipt.success:
            return receipt, None
        if receipt.result not in {"1", "-1"}:
            receipt.success = False
            receipt.error = "The desktop set or its recorded pictures changed before the write"
            return receipt, None
        if receipt.result == "-1":
            receipt.success = False
            receipt.error = "macOS stopped while applying the desktop pictures"
            return receipt, await self._get_desktop_pictures()
        observed = None
        try:
            async with asyncio.timeout(4.0):
                while True:
                    observation = await self._get_desktop_pictures()
                    if observation is not None:
                        observed = observation
                        if dict(observed) == desired:
                            return receipt, observed
                    await asyncio.sleep(0.25)
        except TimeoutError:
            receipt.success = False
            receipt.error = "The requested picture could not be verified on every desktop"
        return receipt, observed

    async def restore_wallpaper(self) -> bool:
        """Restore every affected desktop if its recorded picture still holds."""
        async with self._setting_lane:
            change = next((item for item in reversed(self._changes) if item.setting == "wallpaper"), None)
            if change is None:
                return False
            return (await self._restore_change(change))["success"]

    async def _read_setting[T](
        self, source: str, query: str, parse: Callable[[str], T], *, language: str = "AppleScript",
    ) -> T | None:
        try:
            result = await get_subprocess_gateway().run_async(
                ["osascript", "-l", language, "-e", query], capture_output=True, timeout=3.0,
                read_only=True, source=source, accelerator_capability="none",
            )
            if result.returncode != 0:
                raise OSError("macOS did not report the requested setting")
            stdout = result.stdout
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8")
            value = parse(stdout.strip() if isinstance(stdout, str) else "")
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            self._health = ComponentHealth(None, f"{source} could not be verified").at_sample()
            record_degradation(source, exc)
            return None
        self._health = ComponentHealth(1.0, "macOS returned a valid setting observation", measurement_source=source).at_sample()
        return value

    async def get_appearance_mode(self) -> str:
        """Read the OS's effective appearance."""
        def appearance(output: str) -> str:
            if output == "true":
                return "dark"
            if output == "false":
                return "light"
            raise ValueError("appearance is absent from the OS response")

        mode = await self._read_setting(
            "os_settings.get_appearance_mode",
            'tell application "System Events" to get dark mode of appearance preferences',
            appearance,
        )
        return mode or "unknown"

    async def _current_appearance(self) -> str | None:
        mode = await self.get_appearance_mode()
        return mode if mode in {"light", "dark"} else None

    async def set_appearance_mode(self, mode: str) -> bool:
        wanted = mode.casefold()
        if wanted not in {"light", "dark"}:
            return False

        return await self._change_scalar(
            "appearance_mode", wanted, self._current_appearance, self._appearance_script,
        )

    @staticmethod
    def _appearance_script(expected: str, mode: str) -> str:
        previous = "true" if expected == "dark" else "false"
        active = "true" if mode == "dark" else "false"
        return (
            'tell application "System Events"\n'
            f'if dark mode of appearance preferences is not {previous} then error "Appearance changed"\n'
            f"set dark mode of appearance preferences to {active}\n"
            "end tell"
        )

    async def get_volume(self) -> int | None:
        """Return the observed volume, including zero, or None if the reading failed."""
        def volume(output: str) -> int:
            if not output.isascii() or not output.isdecimal():
                raise ValueError("volume is absent from the OS response")
            value = int(output)
            if not 0 <= value <= 100:
                raise ValueError("volume outside its native range")
            return value

        return await self._read_setting(
            "os_settings.get_volume", "output volume of (get volume settings)", volume,
        )

    @staticmethod
    def _volume_script(expected: int, level: int) -> str:
        return (
            f'if output volume of (get volume settings) is not {expected} then error "Volume changed"\n'
            f"set volume output volume {level}"
        )

    async def set_volume(self, level: int) -> bool:
        if type(level) is not int:
            return False
        return await self._change_scalar(
            "volume", max(0, min(100, level)), self.get_volume, self._volume_script,
        )

    async def _change_scalar[T: (str, int)](
        self, name: str, value: T, read: Callable[[], Awaitable[T | None]], script: Callable[[T, T], str],
    ) -> bool:
        async with self._setting_lane:
            previous = await read()
            if previous is None:
                return False
            if previous == value:
                return True

            async def commit() -> bool:
                if not await self._apply_and_verify(previous, value, read, script):
                    return False
                self._record_change(name, previous, value)
                return True

            return await self._settle(commit(), name)

    def _record_change(self, name: str, previous: SettingValue, observed: SettingValue) -> None:
        self._changes.append(SettingChange(name, previous, observed))
        if len(self._changes) > self._max_changes:
            del self._changes[:-self._max_changes]

    async def _settle[T](self, change: Awaitable[T], operation: str) -> T:
        finished = await drain_owned_awaitable(change, name=f"os_settings.{operation}", owner="os_settings")
        result = finished.task.result()
        if finished.cancellation is not None:
            raise finished.cancellation
        return result

    async def _apply_and_verify[T: (str, int)](
        self, expected: T, value: T, read: Callable[[], Awaitable[T | None]], script: Callable[[T, T], str],
    ) -> bool:
        from core.capabilities.host_automation import AppleScriptRunner

        receipt = await AppleScriptRunner.run(script(expected, value), timeout=5.0, source="os_settings.apply_scalar")
        if not receipt.success:
            return False
        current = await read()
        return current == value

    async def rollback_last(self) -> Dict[str, Any]:
        """Undo the exact latest verified change when its written value still holds."""
        async with self._setting_lane:
            if not self._changes:
                return {"success": False, "error": "No changes to rollback"}
            return await self._restore_change(self._changes[-1])

    async def _restore_change(self, change: SettingChange) -> Dict[str, Any]:
        async def restore() -> bool:
            previous, written = change.previous_value, change.new_value
            if change.setting == "appearance_mode" and isinstance(previous, str) and isinstance(written, str):
                return await self._apply_and_verify(
                    written, previous, self._current_appearance, self._appearance_script,
                )
            if change.setting == "volume" and type(previous) is int and type(written) is int:
                return await self._apply_and_verify(written, previous, self.get_volume, self._volume_script)
            if isinstance(previous, tuple) and isinstance(written, tuple):
                receipt, observed = await self._apply_wallpapers(written, previous)
                if (
                    not receipt.success and observed is not None
                    and _observed_wallpaper_transition(written, previous, observed)
                ):
                    index = self._changes.index(change)
                    self._changes[index] = SettingChange(change.setting, previous, observed, change.timestamp)
                return receipt.success
            return False

        async def commit() -> dict[str, Any]:
            if not await restore():
                return {"success": False, "setting": change.setting,
                        "error": "The recorded setting could not be safely restored"}
            self._changes.remove(change)
            restored = change.previous_value
            return {
                "success": True, "setting": change.setting,
                "restored_to": restored[0][1] if isinstance(restored, tuple) else str(restored),
            }

        return await self._settle(commit(), "restore")

    def observe_health(self) -> ComponentHealth:
        return self._health

    def get_status(self) -> Dict[str, Any]:
        return {
            "changes": len(self._changes),
            "recent": [
                {"setting": c.setting, "value": str(c.new_value)[:50]}
                for c in self._changes[-5:]
            ],
        }


_instance: Optional[OSSettingsAdapter] = None


def get_os_settings() -> OSSettingsAdapter:
    global _instance
    if _instance is None:
        _instance = OSSettingsAdapter()
    return _instance


__all__ = ["OSSettingsAdapter", "get_os_settings"]
