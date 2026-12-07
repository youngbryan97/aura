"""Resolve a foreground capability from the request and the local catalogue.

The grammatical reading checks that the request asks Aura to act. The
capability index compares the request with declared functions and verified
uses. When evidence does not settle a new capability, the original runtime
contract stays in force.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
from typing import Any

logger = logging.getLogger("Aura.InferenceGate")

__all__ = ["foreground_instruction", "her_reading", "her_reading_chose"]

_CHOSE: contextvars.ContextVar[tuple[str, str]] = contextvars.ContextVar("aura_her_reading_chose", default=("", ""))


def foreground_instruction(text: str) -> str:
    """Read the instruction with quoted and fenced material removed."""
    from core.conversation.request_coverage import markdown_fences
    from core.language.typography import quotation_spans
    from core.runtime.structured_input import extract_supplied_material

    instruction = text
    for fence in reversed(markdown_fences(text)):
        instruction = instruction[:fence.start] + "\n" + instruction[fence.end:]
    supplied = extract_supplied_material(instruction)
    if supplied.has_material:
        instruction = supplied.instruction_text
    for start, end in reversed(quotation_spans(instruction)):
        instruction = instruction[:start] + " " + instruction[end:]
    return instruction


async def her_reading(text: str, required: list[str], ceiling: str, scopes: Any) -> tuple[list[str], str, Any]:
    """Resolve a capability within the caller's effect contract."""
    from core.brain.requests_by_meaning import meant_capability
    from core.container import ServiceContainer
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her
    from core.skills.catalog_policy import effect_scope_of

    _CHOSE.set(("", ""))
    instruction = foreground_instruction(text)
    if not await asyncio.to_thread(the_acts_asked_of_her, instruction):
        return required, ceiling, scopes

    engine = ServiceContainer.get("capability_engine", default=None)
    skills = {
        name: meta for name, meta in (getattr(engine, "skills", None) or {}).items()
        if getattr(meta, "enabled", True)
        and not getattr(getattr(meta, "skill_class", None), "answers_in_words", False)
    }
    meant = await asyncio.to_thread(meant_capability, instruction, skills)
    if meant not in skills:
        return required, ceiling, scopes
    if effect_scope_of(meant, skills[meant]) not in scopes:
        logger.info("Tool handoff: %s fits the request but is outside its effect contract.", meant)
        return required, ceiling, scopes

    runners = await _the_runner_work_on_code_keeps(text, meant, required)
    _CHOSE.set((text, meant))
    return [meant, *runners], ceiling, scopes


async def _the_runner_work_on_code_keeps(text: str, chosen: str, required: list[str]) -> list[str]:
    """The capabilities that run code which the words found, kept beside what meaning chose, when the request is work on
    code by her reading of it (core/intent/asks_for_code_work.py) and what meaning chose runs none.

    LIVE 20 November 2026, typed into her window: "Write a Python function that groups a list of file paths by
    extension, then run it on a few example paths and show me the output." The words found code_repl, her meaning
    chose file_operation by "file paths", and the loop was offered file_operation alone, which it could not call on the
    request, so nothing ran. The mirror of the veto on a question about the world that names a language."""
    import asyncio

    from core.intent.asks_for_code_work import asks_for_code_work
    from core.skills.catalog_policy import SKILL_EFFECT_SCOPES

    runners = [name for name in required if name != chosen and SKILL_EFFECT_SCOPES.get(name) == "sandboxed_compute"]
    if not runners or SKILL_EFFECT_SCOPES.get(chosen) == "sandboxed_compute":
        return []
    if await asyncio.to_thread(asks_for_code_work, text) is not True:
        return []
    logger.info("Tool handoff: work on code keeps %s beside %s.", ", ".join(runners), chosen)
    return runners


def her_reading_chose(text: str, offered: Any) -> str | None:
    """The one capability her reading chose for these words, when it is the one offered."""
    said, name = _CHOSE.get()
    return name if said == text and list(offered or ()) == [name] else None
