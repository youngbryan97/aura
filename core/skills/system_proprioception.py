import asyncio
import logging
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from core.container import ServiceContainer
from core.runtime.errors import record_degradation
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT


class ProprioceptionInput(BaseModel):
    service_name: Optional[str] = Field(None, description="Specific service to detail.")
    include_docstrings: bool = Field(True, description="Whether to extract and include module/class documentation.")
    include_source_body: bool = Field(
        True,
        description=(
            "Include the source-body report: what changed in Aura's own code "
            "between awakenings, and any uncommitted edits in flight."
        ),
    )

class SystemProprioceptionSkill(BaseSkill):
    """Provides Aura with a structural map of her own architecture and modules.
    
    Allows the AI to inspect registered services, their purpose, and their current status.
    """
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT


    name = "system_proprioception"
    description = "Inspect Aura's internal architecture, registered services, and core modules."
    input_model = ProprioceptionInput
    output = "A structured map of the system's core services and modules."

    def __init__(self):
        self.logger = logging.getLogger(f"Skills.{self.name}")

    async def execute(self, params: ProprioceptionInput, context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute proprioception check."""
        if isinstance(params, dict):
            try:
                params = ProprioceptionInput(**params)
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('system_proprioception', e)
                return {"ok": False, "error": f"Invalid input: {e}"}

        try:
            return await asyncio.to_thread(self._describe, params)
        except (OSError, RuntimeError, TypeError, ValueError) as e:
            record_degradation('system_proprioception', e)
            self.logger.error("Proprioception failed: %s", e)
            return {"ok": False, "error": str(e)}

    def _describe(self, params: ProprioceptionInput) -> Dict[str, Any]:
        target = params.service_name or None
        system_map = ServiceContainer.describe_registrations(target, include_docs=params.include_docstrings)
        initialized = sum(service["status"] == "online" for service in system_map)
        summary = (
            f"Read {len(system_map)} service registrations. {initialized} are initialized. "
            "Functional health was not measured by this read."
        )
        result: Dict[str, Any] = {
            "ok": target is None or bool(system_map),
            "summary": summary,
            "message": summary,
            "system_map": system_map,
            "status_basis": "container_initialization",
        }
        if target is not None and not system_map:
            result.update(error="The requested service is absent from the registry.", requested_service=target)
        if params.include_source_body:
            source_body = self._source_body_report()
            result["source_body_status"] = "observed" if source_body is not None else "unavailable"
            if source_body is not None:
                result["source_body"] = source_body
                if narrative := source_body.get("current_narrative"):
                    result["summary"] += f" Source body: {narrative}"
        return result

    def _source_body_report(self) -> Optional[Dict[str, Any]]:
        """Grounded account of changes to Aura's own source, from the
        source-body organ's ledger — never from model recall."""
        try:
            from core.runtime.service_access import resolve_source_body

            source_body = resolve_source_body()
            if source_body is None:
                return None
            delta = source_body.last_boot_delta()
            return {
                "history": source_body.describe_body_history(),
                "current_narrative": delta.narrative() if delta is not None else None,
                "status": source_body.get_status(),
            }
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as e:
            record_degradation(
                "system_proprioception",
                e,
                severity="warning",
                action="self-diagnostic reported without the source-body section",
            )
            return None
