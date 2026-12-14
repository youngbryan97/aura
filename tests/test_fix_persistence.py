import json
import os
import unittest
from pathlib import Path

from core.config import config
from core.self_modification.code_repair import CodeFix
from core.self_modification.self_modification_engine import AutonomousSelfModificationEngine


class FixedThought:
    content = "FIXED"


class CognitiveEngineDouble:
    async def think(self, prompt, priority=0.0):
        return FixedThought()


class TestFixPersistence(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._old_supervised_selfmod = os.environ.get("AURA_ALLOW_SUPERVISED_SELF_MODIFICATION")
        os.environ["AURA_ALLOW_SUPERVISED_SELF_MODIFICATION"] = "1"
        self.engine = AutonomousSelfModificationEngine(CognitiveEngineDouble())
        # This path is load-bearing and cannot move. The safe-modification
        # harness derives the validating test from the target's name, so a fix
        # to core/temp_fix_test.py is validated by tests/test_temp_fix_test.py —
        # move the fixture and the harness looks for a test that is not there.
        #
        # Registered with addCleanup rather than deleted in tearDown, which is
        # the actual defect here: a run that died between setUp and tearDown
        # left the fixture behind in its pre-fix state, and the validating test
        # then failed against that debris on every subsequent suite run.
        # addCleanup fires even when setUp itself raises after the write.
        self.test_file = Path("core/temp_fix_test.py")
        self.addCleanup(self._remove_fixture)
        self.test_file.write_text("def old_function():\n    return 'old'")
        self.sepsis_registry = config.paths.data_dir / "sepsis_registry.json"
        if self.sepsis_registry.exists():
            try:
                data = json.loads(self.sepsis_registry.read_text())
                banned = [p for p in data.get("banned_files", []) if p != str(self.test_file)]
                data["banned_files"] = banned
                self.sepsis_registry.write_text(json.dumps(data))
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                self.fail(f"failed to prepare sepsis registry fixture: {exc}")

    def _remove_fixture(self):
        try:
            self.test_file.unlink()
        except FileNotFoundError:
            pass

    def tearDown(self):
        if self._old_supervised_selfmod is None:
            os.environ.pop("AURA_ALLOW_SUPERVISED_SELF_MODIFICATION", None)
        else:
            os.environ["AURA_ALLOW_SUPERVISED_SELF_MODIFICATION"] = self._old_supervised_selfmod

    async def test_permanent_fix_application(self):
        # Create a concrete fix proposal and force it through the supervised path.
        fix = CodeFix(
            target_file=str(self.test_file),
            target_line=1,
            original_code="def old_function():\n    return 'old'",
            fixed_code="def new_function():\n    return 'new'",
            explanation="Test permanent fix",
            hypothesis="Testing persistence",
            confidence="high"
        )
        
        proposal = {
            "bug": {"pattern": {"events": [{"error_type": "test_persistence"}]}},
            "fix": fix,
            "test_results": {
                "success": True,
                "validation": "safe_modification_harness",
                "tests_run": ["test_permanent_fix_application"],
            }
        }

        # Apply fix
        success = await self.engine.apply_fix(proposal, force=True)
        
        self.assertTrue(success)
        
        # Verify file was actually modified
        content = self.test_file.read_text()
        self.assertIn("def new_function()", content)
        self.assertNotIn("def old_function()", content)

    async def test_source_promotion_leaves_runtime_health_unresolved(self):
        from core.resilience.incident_manager import (
            IncidentSeverity,
            IncidentStatus,
            get_incident_manager,
        )
        from core.runtime.errors import get_subsystem_registry
        from core.self_modification.error_intelligence import ErrorEvent, ErrorPattern
        
        # Setup subsystem status to degraded
        subsystem_reg = get_subsystem_registry()
        health = subsystem_reg.register("test_sme_subsystem")
        health.mark_degraded("simulated failure")
        
        # Setup active incident
        incident_mgr = get_incident_manager()
        category = "degradation:test_sme_subsystem"
        incident = incident_mgr.report(
            category=category,
            description="simulated failure",
            severity=IncidentSeverity.DEGRADED
        )
        
        # Bind the proposed change to the degraded subsystem's recorded fault.
        event = ErrorEvent(
            timestamp=123.45,
            error_type="ValueError",
            error_message="Oops",
            stack_trace="Traceback",
            context={"subsystem": "test_sme_subsystem"}
        )
        pattern = ErrorPattern(
            fingerprint="test_fingerprint",
            occurrences=1,
            first_seen=123.45,
            last_seen=123.45,
            events=[event],
            severity="high"
        )
        
        fix = CodeFix(
            target_file=str(self.test_file),
            target_line=1,
            original_code="def old_function():\n    return 'old'",
            fixed_code="def new_function():\n    return 'new'",
            explanation="Test repair",
            hypothesis="Testing resolution",
            confidence="high"
        )
        
        proposal = {
            "bug": {"pattern": pattern},
            "fix": fix,
            "test_results": {
                "success": True,
                "validation": "safe_modification_harness",
                "tests_run": ["test_source_promotion_leaves_runtime_health_unresolved"],
            }
        }
        
        success = await self.engine.apply_fix(proposal, force=True)
        self.assertTrue(success)
        
        self.assertEqual(health.status, "degraded")
        self.assertNotEqual(incident.status, IncidentStatus.RECOVERED)


if __name__ == "__main__":
    # Run test
    async def run():
        suite = unittest.TestLoader().loadTestsFromTestCase(TestFixPersistence)
        runner = unittest.TextTestRunner()
        runner.run(suite)
    # asyncio.run(run())
