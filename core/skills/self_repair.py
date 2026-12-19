"""Save repair drafts and route applied repairs through the fault verifier."""
import asyncio
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from core.config import config
from core.container import ServiceContainer
from core.governance.action_domain import ActionDomain
from core.runtime.action_executor import ActionExecutor
from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service
from core.service_names import ServiceNames
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

logger = logging.getLogger("Skills.SelfRepair")


class SelfRepairInput(BaseModel):
    component: Optional[str] = Field(None, description="Name of the broken component or skill.")
    error: Optional[str] = Field(None, description="Error message or failure pattern observed.")
    auto_apply: bool = Field(False, description="Use the governed repair loop for a retained fault in this component.")


class SelfRepairSkill(BaseSkill):
    """Autonomous self-healing of Aura's own tools and modules."""
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT


    name = "self_repair"
    description = "Diagnose and repair broken skills or system components. Analyzes errors, reads source, proposes fixes."
    input_model = SelfRepairInput
    timeout_seconds = 60.0
    metabolic_cost = 2

    async def execute(self, params: Any, context: Dict[str, Any] = None) -> Dict[str, Any]:
        if isinstance(params, dict):
            component = params.get("component")
            error = params.get("error")
            auto_apply = params.get("auto_apply", False)
        elif isinstance(params, SelfRepairInput):
            component = params.component
            error = params.error
            auto_apply = params.auto_apply
        else:
            component = str(params) if params else None
            error = None
            auto_apply = False

        if not component:
            return {
                "ok": True,
                "summary": "Self-Repair system is online. Specify a component to repair.",
                "available_actions": ["repair_component", "scan_system"],
            }

        logger.info("Self-Repair: diagnosing '%s' (error: %s)", component, error)

        # 1. Locate the component file
        target_path = self._locate_component(component)
        if not target_path:
            return {"ok": False, "error": f"Could not locate component: {component}"}
        if auto_apply is True:
            return await self._mend_observed_fault(target_path)

        # 2. Read the source
        try:
            def excerpt() -> str:
                with Path(target_path).open(encoding="utf-8", errors="replace") as file:
                    return file.read(4000)

            source_code = await asyncio.to_thread(excerpt)
        except (OSError, IOError) as e:
            record_degradation('self_repair', e)
            return {"ok": False, "error": f"Could not read {target_path}: {e}"}

        # 3. Get the LLM to diagnose and propose a fix
        brain = ServiceContainer.get("cognitive_engine", default=None)
        if not brain or not hasattr(brain, "think"):
            return {
                "ok": False,
                "error": "Self-Repair requires cognitive engine (not available).",
                "file": target_path,
            }

        try:
            from core.brain.types import ThinkingMode
            prompt = (
                f"FILE: {target_path}\n"
                f"CONTENT:\n{source_code}\n\n"
                f"ERROR: {error or 'Unknown — please diagnose'}\n\n"
                "TASK: Identify the bug and provide a minimal, precise Python fix.\n"
                "Rules:\n"
                "- Show the exact code to change (old → new).\n"
                "- If it's a missing import, show the import line.\n"
                "- If it's a missing dependency, say which package.\n"
                "- Be surgical — minimal changes only.\n"
                "- Do NOT rewrite the entire file."
            )
            result = await brain.think(prompt, mode=ThinkingMode.CRITICAL)
            fix_content = result if isinstance(result, str) else getattr(result, "content", "")
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('self_repair', e)
            return {"ok": False, "error": f"Diagnosis failed: {e}"}

        if not isinstance(fix_content, str) or not fix_content.strip():
            return {"ok": False, "status": "proposal_unavailable", "error": "No repair draft was produced."}

        patch_path = config.paths.data_dir / "repairs" / f"repair_{Path(target_path).stem}_{uuid4().hex}.patch"
        written = await ActionExecutor.execute(
            domain=ActionDomain.FILE_WRITE,
            action_name="save_repair_patch",
            params={
                "path": str(patch_path),
                "text": fix_content,
            },
            source="self_repair",
        )

        receipt = written.get("post_action_receipt_id")
        if not (written.get("ok") is True and written.get("effect_verified") is True and isinstance(receipt, str) and receipt):
            return {"ok": False, "status": "proposal_write_unconfirmed", "repair_verified": False,
                    "error": "The repair draft was produced, but its save could not be confirmed.",
                    "proposal": fix_content[:500], "file": target_path}

        # 7. Record in WorldState
        try:
            from core.world_state import get_world_state
            get_world_state().record_event(
                f"Self-repair proposal for {component}",
                source="self_repair",
                salience=0.5,
                ttl=3600,
            )
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); the proposal is missing from the world state",
                "get_world_state",
                type(exc).__name__,
                exc,
            )

        return {
            "ok": True,
            "status": "proposal_saved",
            "repair_verified": False,
            "summary": f"Saved a repair draft for {component}. It awaits testing.",
            "proposal": fix_content[:500],
            "file": target_path,
            "patch_path": str(patch_path),
            "proposal_write_receipt_id": receipt,
        }

    async def _mend_observed_fault(self, target_path: str) -> dict[str, Any]:
        mend = get_runtime_service(ServiceNames.FAULT_MENDING, default=None)
        if not callable(mend):
            return {"ok": False, "status": "repair_unavailable", "error": "Verified fault repair is unavailable."}
        try:
            async with asyncio.timeout(self.timeout_seconds - 5.0):
                result = await mend(target_path, seconds=self.timeout_seconds - 10.0)
        except TimeoutError:
            return {"ok": False, "status": "repair_pending_verification", "error": "The repair did not finish in this turn."}
        if result is None:
            return {"ok": False, "status": "repair_fault_missing", "error": "This component has no eligible recorded fault."}
        commit = result.get("commit")
        merged = result.get("status") == "merged" and isinstance(commit, str) and bool(commit)
        loaded = result.get("loaded") or {}
        return {
            "ok": merged, "status": "repair_source_merged" if merged else "repair_unresolved",
            "summary": "The checked repair was merged into source." if merged else "The fault has no merged repair from this attempt.",
            "file": target_path, "repair_verified": merged,
            "runtime_loaded": merged and loaded.get("commit") == commit and bool(loaded.get("functions")),
            "mend": {field: result[field] for field in ("slug", "status", "why", "commit") if result.get(field)},
        }

    @staticmethod
    def _locate_component(name: str) -> Optional[str]:
        """Search common directories for the component file."""
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}", name):
            return None
        name = name.removesuffix(".py").replace("-", "_")
        base = config.paths.base_dir.resolve()
        search_dirs = ["core/skills", "core", "skills", "infrastructure", "core/brain",
                       "core/consciousness", "core/agency", "core/phases"]
        if "." in name:
            if not all(part.isidentifier() for part in name.split(".")) or name.split(".")[0] not in {"core", "skills", "infrastructure"}:
                return None
            candidates = [base.joinpath(*name.split(".")).with_suffix(".py")]
        else:
            candidates = [base / directory / f"{name}.py" for directory in search_dirs]
        matches = {path.resolve() for path in candidates if path.is_file() and path.resolve().is_relative_to(base)}
        return str(next(iter(matches))) if len(matches) == 1 else None
