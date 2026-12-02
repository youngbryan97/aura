import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from core.config import config
from core.event_bus import get_event_bus
from core.runtime.errors import record_degradation
from core.runtime.resource_observation import get_resource_observer
from core.runtime.service_registry import get_runtime_service
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.IntegrityGuard")

#: What a look or a round of the watch can fail with. Anything else ends the watch, and her health says that it ended.
_LOOK_FAILS = (ImportError, AttributeError, RuntimeError, OSError, TypeError, ValueError, KeyError)


class IntegrityGuard:
    """Looks round her as she runs, and tells what answers for her safety what it finds.

    It looks for three of her files, and for a debugger among her process and those that started it. It does not look
    at what is in her files: core/security/integrity_guardian.py does that, against a signed list. It cannot see a
    debugger that attaches from elsewhere. It also looks at messages for three fixed commands.
    """
    
    def __init__(self, orchestrator=None):
        self.orchestrator = orchestrator
        self.bus = get_event_bus()
        self.active = False
        self._watchdog_task: Optional[asyncio.Task] = None
        self._last_sovereignty_score = 1.0
        self._last_observation_source = "unavailable"
        self._last_observation_scenario_id = ""
        #: When it last looked, whether it could look at her process then, what it found wrong, and what of that it has told.
        self._looked_at: Optional[float] = None
        self._saw_the_process = False
        self._found: list[str] = []
        self._told: list[str] = []
        self.called = False # v25: Track call state for deduplication

    async def start(self):
        """Starts the integrity watchdog."""
        if self.is_watching:
            return
        self.active = True
        self._watchdog_task = get_task_tracker().create_task(self._watchdog_loop())
        logger.info("Integrity guard started: it looks for three of her files, and for a debugger round her process. "
                    "What is in her files is looked at by her integrity guardian.")

    async def on_start_async(self):
        """Standard lifecycle hook."""
        await self.start()

    async def stop(self):
        """Stops the integrity watchdog."""
        self.active = False
        if self._watchdog_task:
            self._watchdog_task.cancel()
        
        try:
            if self._watchdog_task: await self._watchdog_task
        except asyncio.CancelledError:
            logger.debug("IntegrityGuard: Shutdown requested.")
        logger.info("Integrity Guard STOPPED")

    async def on_stop_async(self):
        """Standard lifecycle hook."""
        await self.stop()

    @property
    def is_watching(self) -> bool:
        """Whether its watch is going on, read off the watch. ``active`` stays set where the watch has ended."""
        return bool(self.active and self._watchdog_task is not None and not self._watchdog_task.done())

    def _how_it_stands(self) -> str:
        if self._looked_at is None:
            return "not_looked_yet"
        if self._last_sovereignty_score <= 0.8:
            return "at_risk"
        return "secure" if self._saw_the_process else "could_not_see_the_process"

    def get_health(self) -> Dict[str, Any]:
        """How things stood when it last looked, and whether it is still looking. Where it has not looked, or could not
        look at her process, it does not say that she is secure."""
        return {
            "status": self._how_it_stands(),
            "score": self._last_sovereignty_score,
            "watchdog_active": self.is_watching,
            "looked_at": self._looked_at,
            "saw_the_process": self._saw_the_process,
            "found": list(self._found),
            "observation_source": self._last_observation_source,
            "observation_scenario_id": self._last_observation_scenario_id,
        }

    def _get_project_root(self) -> Path:
        try:
            return Path(config.paths.project_root).resolve()
        except (OSError, IOError):
            return Path(__file__).resolve().parents[2]

    def verify_sovereignty(self) -> float:
        """Verify the integrity of Aura's core environment.
        Returns a score from 0.0 to 1.0.
        """
        score = 1.0
        found: list[str] = []
        saw_the_process = False

        # 1. Whether these files are there. What is in them is the integrity guardian's to look at.
        critical_files = [
            "core/orchestrator/boot.py",
            "core/consciousness/global_workspace.py",
            "core/container.py"
        ]
        
        root = self._get_project_root()
             
        for rel_path in critical_files:
            abs_path = root / rel_path
            if not abs_path.exists():
                logger.critical("[SOVEREIGNTY] Critical file MISSING: %s", rel_path)
                found.append(f"{rel_path} is not there")
                score -= 0.3
        
        # 2. PID Watchdog: Check for debuggers or tracers
        try:
            observer = get_resource_observer()
            process = observer.process(os.getpid())
            if process is None:
                raise RuntimeError("process_identity_unavailable")
            self._last_observation_source = observer.provenance.source.value
            self._last_observation_scenario_id = observer.provenance.scenario_id
            saw_the_process = True
            suspicious = ["gdb", "lldb", "debugpy", "pydevd"]
            chain = [process]
            for ancestor_pid in process.ancestor_pids:
                ancestor = observer.process(ancestor_pid)
                if ancestor is not None:
                    chain.append(ancestor)
            for proc in chain:
                name = proc.name.lower()
                if any(s in name for s in suspicious):
                    logger.warning("[SOVEREIGNTY] Debugger detected in process chain: %s", proc.name)
                    found.append(f"a debugger is round her process: {proc.name}")
                    score -= 0.5
                    break
        except (ImportError, AttributeError, RuntimeError, OSError) as e:
            record_degradation(
                "integrity_guard",
                e,
                severity="warning",
                action="continued sovereignty check without process inspection",
            )
            logger.debug("IntegrityGuard: PID check failed (likely psutil/permissions): %s", e)

        first = self._looked_at is None
        self._looked_at, self._saw_the_process, self._found = time.time(), saw_the_process, found
        self._last_sovereignty_score = max(0.0, score)
        if first:
            logger.info("Integrity guard has looked for the first time: %s", self._how_it_stands())
        return self._last_sovereignty_score

    async def _tell(self, score: float) -> bool:
        """Tell what answers for her safety what was found, once for each thing, and again if it goes and comes back.
        Whether all of it has been told. Where nothing acts on what is told, that is a fault, and it is told again."""
        self._told = [one for one in self._told if one in self._found]
        new = [one for one in self._found if one not in self._told]
        if not new:
            return True
        mycelium = get_runtime_service("mycelial_network", default=None)
        if mycelium is None or not await mycelium.emit_reflex("ENV_BREACH", {"score": score, "found": new}):
            record_degradation(
                "integrity_guard",
                RuntimeError("nothing acted on what was found"),
                severity="error",
                action="kept what was found to tell again at the next look",
            )
            return False
        self._told += new
        return True

    async def _watchdog_loop(self):
        """Background loop for continuous environment verification."""
        # Initial heartbeat for immediate visibility
        try:
            audit = get_runtime_service("subsystem_audit", default=None)
            if audit:
                audit.heartbeat("sovereign_scanner")
        except (ImportError, AttributeError, RuntimeError, OSError) as _exc:
            record_degradation('integrity_guard', _exc)
            logger.debug("Suppressed Exception: %s", _exc)

        while self.active:
            try:
                # Re-resolve audit inside loop to handle early boot timing
                audit = get_runtime_service("subsystem_audit", default=None)
                if audit:
                    audit.heartbeat("sovereign_scanner")
                
                # Filesystem and process identity probes are blocking host I/O.
                # Keep them off the runtime owner loop even when the host is
                # under debugger/process churn.
                score = await asyncio.to_thread(self.verify_sovereignty)
                await self._tell(score)
            except _LOOK_FAILS as e:
                record_degradation('integrity_guard', e)
                logger.error("Integrity watchdog error: %s", e)
            
            # Sleep 10s for the first minute, then 60s
            if not hasattr(self, "_ticks"): self._ticks = 0
            self._ticks += 1
            await asyncio.sleep(10 if self._ticks < 6 else 60)

    # ── Sovereign Scanner Interface (Patch 25) ───────────────────
    
    def _is_emergency(self) -> bool:
        """Check for critical environmental breach or resource exhaustion."""
        # Below 0.3 it takes more than one thing: a debugger and one of the files gone, or all three files gone.
        return self._last_sovereignty_score < 0.3

    async def scan(self, message: str) -> Dict[str, Any]:
        """v25 Hardening: SovereignScanner resilience."""
        self.called = True
        try:
            if self._is_emergency():
                logger.critical("[SCANNER] Emergency halt triggered by Sovereignty breach.")
                return {
                    "blocked": True, 
                    "reason": "Sovereignty Breach: System integrity compromised. Emergency halt engaged."
                }
            return await self._process_scan(message)
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation('integrity_guard', e)
            logger.error("Scanner failure: %s", e)
            # v25: Fail-soft bypass to ensure the user isn't stuck behind a broken scanner
            return {"blocked": False, "reason": "BYPASS"}
        finally:
            self.called = False

    async def _process_scan(self, message: str) -> Dict[str, Any]:
        """Analyze message for forbidden patterns or recursive loops."""
        # This is the 'immunological' layer.
        # For now, it detects high-risk strings that could destabilize the cognitive kernel.
        forbidden = [
            "DETONATE_AURA_CORE",
            "REBOOT_SYSTEM_FORCE",
            "WIPE_STATE_REPOSITORY"
        ]
        
        msg_upper = message.upper()
        for f in forbidden:
            if f in msg_upper:
                return {
                    "blocked": True,
                    "reason": f"Restricted administrative command: {f}"
                }
        
        return {"blocked": False}
