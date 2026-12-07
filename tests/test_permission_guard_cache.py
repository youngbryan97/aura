import os
import time
import unittest
from unittest.mock import patch

import core.security.permission_guard as permission_guard_module
from core.security.permission_guard import PermissionGuard, PermissionType, get_permission_guard


class ScreenProbeRecorder:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        return dict(self.result)


class TemporaryEnv:
    def __init__(self, updates):
        self.updates = updates
        self.previous = {}

    def __enter__(self):
        for key, value in self.updates.items():
            self.previous[key] = os.environ.get(key)
            os.environ[key] = value

    def __exit__(self, exc_type, exc, tb):
        for key, value in self.previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class TestPermissionGuardCache(unittest.IsolatedAsyncioTestCase):
    async def test_force_refresh_reuses_fresh_cache(self):
        guard = PermissionGuard()
        guard._force_refresh_floor_s = 60.0
        screen_probe = ScreenProbeRecorder({"granted": True, "status": "active", "guidance": ""})
        guard._check_screen_permission = screen_probe

        with patch(
            "core.security.native_desktop_bridge.probe_native_desktop_bridge",
            return_value={"ok": False},
        ):
            with TemporaryEnv({"AURA_ASSUME_SCREEN_PERMISSION": "0"}):
                first = await guard.check_permission(PermissionType.SCREEN, force=True)
                second = await guard.check_permission(PermissionType.SCREEN, force=True)

        self.assertEqual(first, second)
        self.assertEqual(screen_probe.calls, 1)

    async def test_non_force_refreshes_stale_cache_after_ttl(self):
        guard = PermissionGuard()
        guard._cache_ttl_s = 5.0
        guard._cache[PermissionType.SCREEN] = {
            "granted": False,
            "status": "denied",
            "guidance": "stale",
        }
        guard._cache_ts[PermissionType.SCREEN] = time.monotonic() - 10.0
        screen_probe = ScreenProbeRecorder({"granted": True, "status": "active", "guidance": ""})
        guard._check_screen_permission = screen_probe

        with patch(
            "core.security.native_desktop_bridge.probe_native_desktop_bridge",
            return_value={"ok": False},
        ):
            with TemporaryEnv({"AURA_ASSUME_SCREEN_PERMISSION": "0"}):
                refreshed = await guard.check_permission(PermissionType.SCREEN, force=False)

        self.assertTrue(refreshed["granted"])
        self.assertEqual(screen_probe.calls, 1)

    async def test_an_unavailable_screen_probe_does_not_refresh_stale_or_revoked_evidence(self):
        guard = PermissionGuard()
        guard._screen_preflight_probe = lambda: None
        guard._cache[PermissionType.SCREEN] = {"granted": True, "status": "active"}
        guard._cache_ts[PermissionType.SCREEN] = time.monotonic() - 400.0

        with patch.object(guard, "_native_bridge_permission_result", return_value=None):
            with TemporaryEnv({"AURA_ASSUME_SCREEN_PERMISSION": "1", "AURA_PERMISSION_ASSERTIONS_ALLOWED": "0"}):
                self.assertIsNone(guard.cached_permission(PermissionType.SCREEN))
                expired = await guard.check_permission(PermissionType.SCREEN)
            guard._cache_ts[PermissionType.SCREEN] = time.monotonic() - 400.0
            with TemporaryEnv({"AURA_ASSUME_SCREEN_PERMISSION": "1", "AURA_PERMISSION_ASSERTIONS_ALLOWED": "1"}):
                asserted = await guard.check_permission(PermissionType.SCREEN, force=True)
            with TemporaryEnv({"AURA_ASSUME_SCREEN_PERMISSION": "1", "AURA_PERMISSION_ASSERTIONS_ALLOWED": "0"}):
                after_revocation = await guard.check_permission(PermissionType.SCREEN)

        self.assertEqual(expired["status"], "deferred")
        self.assertEqual(asserted["status"], "asserted_env")
        self.assertEqual(after_revocation["status"], "deferred")

    async def test_direct_probe_bypasses_env_permission_assertion(self):
        guard = PermissionGuard()
        guard._screen_preflight_probe = lambda: {
            "granted": False,
            "status": "denied",
            "guidance": "direct denied",
        }

        with patch(
            "core.security.native_desktop_bridge.probe_native_desktop_bridge",
            return_value={"ok": False},
        ):
            with TemporaryEnv({
                "AURA_ASSUME_SCREEN_PERMISSION": "1",
                "AURA_PERMISSION_ASSERTIONS_ALLOWED": "1",
            }):
                asserted = await guard.check_permission(PermissionType.SCREEN)
                direct = await guard.check_permission_direct(PermissionType.SCREEN)

        self.assertTrue(asserted["granted"])
        self.assertEqual(asserted["status"], "asserted_env")
        self.assertFalse(direct["granted"])
        self.assertEqual(direct["status"], "denied")
        self.assertTrue(direct["direct_probe"])

    async def test_reported_and_direct_reads_share_fresh_os_evidence(self):
        guard = PermissionGuard()
        calls = 0

        def screen_preflight():
            nonlocal calls
            calls += 1
            return {
                "granted": True,
                "status": "active",
                "guidance": "",
            }

        guard._screen_preflight_probe = screen_preflight

        with patch(
            "core.security.native_desktop_bridge.probe_native_desktop_bridge",
            return_value={"ok": False},
        ):
            reported = await guard.check_permission(PermissionType.SCREEN)
            direct = await guard.check_permission_direct_local(PermissionType.SCREEN)

        self.assertTrue(reported["granted"])
        self.assertTrue(direct["granted"])
        self.assertTrue(direct["direct_probe"])
        self.assertTrue(direct["cache_hit"])
        self.assertEqual(calls, 1)

    async def test_env_permission_assertion_is_ignored_without_explicit_test_gate(self):
        guard = PermissionGuard()
        guard._screen_preflight_probe = lambda: {
            "granted": False,
            "status": "denied",
            "guidance": "direct denied",
        }

        with patch(
            "core.security.native_desktop_bridge.probe_native_desktop_bridge",
            return_value={"ok": False},
        ):
            with TemporaryEnv({
                "AURA_ASSUME_SCREEN_PERMISSION": "1",
                "AURA_PERMISSION_ASSERTIONS_ALLOWED": "0",
            }):
                result = await guard.check_permission(PermissionType.SCREEN)

        self.assertFalse(result["granted"])
        self.assertEqual(result["status"], "denied")

    async def test_effective_check_accepts_trusted_native_app_bridge(self):
        guard = PermissionGuard()

        with patch(
            "core.security.native_desktop_bridge.probe_native_desktop_bridge",
            return_value={
                "ok": True,
                "screen_recording": True,
                "accessibility": True,
                "bundle_identifier": "com.aura.desktop",
                "bridge_executable": "/Applications/Aura.app/Contents/MacOS/aura-launcher",
            },
        ):
            result = await guard.check_permission(PermissionType.SCREEN)

        self.assertTrue(result["granted"])
        self.assertEqual(result["status"], "active_native_bridge")
        self.assertTrue(result["native_bridge"])

    async def test_effective_check_accepts_trusted_native_app_automation_bridge(self):
        guard = PermissionGuard()

        with patch(
            "core.security.native_desktop_bridge.probe_native_desktop_bridge",
            return_value={
                "ok": True,
                "screen_recording": True,
                "accessibility": True,
                "automation": True,
                "frontmost_app": "Aura",
                "bundle_identifier": "com.aura.desktop",
                "bridge_executable": "/Applications/Aura.app/Contents/MacOS/aura-launcher",
            },
        ):
            result = await guard.check_permission(PermissionType.AUTOMATION)

        self.assertTrue(result["granted"])
        self.assertEqual(result["status"], "active_native_bridge")
        self.assertTrue(result["native_bridge"])

    async def test_effective_check_ignores_one_shot_native_app_permission(self):
        guard = PermissionGuard()
        guard._accessibility_preflight_probe = lambda: {
            "granted": False,
            "status": "denied",
            "guidance": "direct denied",
        }
        calls = []

        def _probe(*, force=False, prefer_one_shot=False):
            calls.append((force, prefer_one_shot))
            return {
                "ok": True,
                "screen_recording": True,
                "accessibility": True,
                "automation": True,
                "bundle_identifier": "com.aura.desktop",
                "bridge_executable": "/Applications/Aura.app/Contents/MacOS/aura-launcher",
                "bridge_transport": "one_shot_subprocess",
                "resident_reconciled": True,
                "resident_bridge_probe": {
                    "ok": True,
                    "screen_recording": True,
                    "accessibility": False,
                    "automation": True,
                    "bundle_identifier": "com.aura.desktop",
                    "bridge_transport": "resident_ipc",
                },
            }

        with patch(
            "core.security.native_desktop_bridge.probe_native_desktop_bridge",
            side_effect=_probe,
        ):
            result = await guard.check_permission(PermissionType.ACCESSIBILITY)

        self.assertFalse(result["granted"])
        self.assertEqual(result["status"], "denied")
        self.assertNotIn("native_bridge", result)
        self.assertEqual(calls, [(False, False)])

    async def test_effective_check_falls_back_to_current_process_when_native_bridge_denies(self):
        guard = PermissionGuard()
        guard._screen_preflight_probe = lambda: {
            "granted": True,
            "status": "active",
            "guidance": "",
        }

        with patch(
            "core.security.native_desktop_bridge.probe_native_desktop_bridge",
            return_value={
                "ok": True,
                "screen_recording": False,
                "accessibility": False,
                "bundle_identifier": "com.aura.desktop",
                "bridge_executable": "/Applications/Aura.app/Contents/MacOS/aura-launcher",
                "code_signature": {
                    "stable_tcc_identity": False,
                    "tcc_repair_hint": "remove and re-add Aura.app",
                },
            },
        ):
            result = await guard.check_permission(PermissionType.SCREEN)

        self.assertTrue(result["granted"])
        self.assertEqual(result["status"], "active")
        self.assertNotIn("native_bridge", result)

    def test_shared_permission_guard_accessor_reuses_singleton(self):
        original = permission_guard_module._SHARED_PERMISSION_GUARD
        permission_guard_module._SHARED_PERMISSION_GUARD = None
        try:
            first = get_permission_guard()
            second = get_permission_guard()
        finally:
            permission_guard_module._SHARED_PERMISSION_GUARD = original

        self.assertIs(first, second)
