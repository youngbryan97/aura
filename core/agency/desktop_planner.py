"""Desktop planner — turn a desktop goal into VERIFIED computer-use steps.

The goal planner could reason about open-ended goals and reach allowlisted services, but
a goal that needs live UI control ("open Notes", "make a folder on the desktop", "open
the doc in Chrome") had nowhere to go. This planner closes that: it parses common desktop
intents and produces :class:`~core.skills.fluid_executor.Step` objects that pair a real
computer-use action with the ``PostActionVerifier`` predicate that proves it worked — so
desktop actions run through the same governed, verified, self-recovering loop as
everything else, never "fire and hope".

The actions go through an injected :class:`DesktopAdapter` (the default dispatches to the
``computer_use`` skill; tests inject a recorder), so the intent→action→verifier mapping is
the deterministically-tested core and the live wiring is a thin, swappable edge.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.capabilities.post_action_verifier import VerificationResult
from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service
from core.runtime.tool_result_contracts import (
    tool_effect_can_be_retried,
    tool_execution_outcome,
    tool_receipt_is_unconfirmed,
    undispatched_tool_deferral,
)
from core.skills.fluid_executor import Step, StepActionResult

logger = logging.getLogger("Aura.DesktopPlanner")

_DESKTOP = Path(os.path.expanduser("~/Desktop"))


class DesktopAdapter:
    """Admit a typed desktop action and carry the outcome back to the plan."""

    async def open_app(self, name: str) -> StepActionResult:
        return await self._dispatch("open_app", name)

    async def open_url(self, url: str, *, browser: str = "") -> StepActionResult:
        target = json.dumps({"url": url, "browser": browser}) if browser else url
        return await self._dispatch("open_url", target)

    async def type_text(self, text: str) -> StepActionResult:
        return await self._dispatch("type", text)

    async def make_folder(self, path: str) -> StepActionResult:
        return await self._dispatch("create_folder", json.dumps({"path": path}))

    async def set_wallpaper(self, target: str) -> StepActionResult:
        return await self._dispatch("system_control", json.dumps({"domain": "wallpaper", "value": target}))

    async def _dispatch(self, action: str, target: str) -> StepActionResult:
        try:
            engine = get_runtime_service("capability_engine", default=None)
            execute = getattr(engine, "execute", None)
            if not callable(execute):
                return StepActionResult(False, "The desktop capability is unavailable.", deferred=True)
            result = await execute("computer_use", {"action": action, "target": target}, {"origin": "desktop_planner"})
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, OSError) as exc:
            record_degradation("desktop_planner", exc)
            return StepActionResult(False, "The desktop action did not return a receipt.",
                                    manual_reconciliation_required=True)
        if not isinstance(result, Mapping):
            return StepActionResult(False, "The desktop action returned an invalid receipt.",
                                    manual_reconciliation_required=True)

        detail = str(result.get("error") or result.get("verification") or result.get("status") or "")
        if undispatched_tool_deferral(result):
            return StepActionResult(False, detail, deferred=True)
        outcome = tool_execution_outcome(result)
        if outcome.startswith("denied:"):
            return StepActionResult(False, detail, blocked=True)
        if tool_receipt_is_unconfirmed(result):
            return StepActionResult(False, detail, manual_reconciliation_required=True)
        if outcome != "ok":
            return StepActionResult(
                False, detail, manual_reconciliation_required=not tool_effect_can_be_retried(result),
                retryable=result.get("retryable") is not False,
            )
        assessment = VerificationResult(action, {}, True, detail) if result.get("effect_verified") is True else None
        return StepActionResult(True, detail, assessment=assessment)


_OPEN_APP = re.compile(r"open(?:\s+(?:the\s+)?app(?:lication)?)?\s+([\w .'-]+|[\"“][^\"”]+[\"”])", re.IGNORECASE)
_OPEN_URL = re.compile(r"(?:open|go to)\s+(\S+?)(?:\s+(?:in|using)\s+([\w ]+))?", re.IGNORECASE)
_MAKE_FOLDER = re.compile(
    r"(?:create|make)\s+(?:a\s+)?folder\s+(?:(?:called|named|titled)\s+)?"
    r"([\w '\"-]+?)(?:\s+(?:on|in)\s+(?:the\s+)?desktop)?", re.IGNORECASE,
)
_WALLPAPER = re.compile(r"(?:set|change)\s+(?:the\s+)?(?:desktop\s+)?wallpaper\s+to\s+(.+)", re.IGNORECASE)
_TYPE = re.compile(r"""(?:type|write|enter)\s+(?:"([^"]+)"|'([^']+)'|“([^”]+)”)""", re.IGNORECASE)
_BROWSER_NAMES = {"chrome": "Google Chrome", "edge": "Microsoft Edge", "brave": "Brave Browser"}


def _one_desktop_instruction(goal: str) -> tuple[str, str, str] | None:
    """Bind one complete, directed desktop instruction before it can become a step."""
    from core.cognition.what_each_input_is import (
        _back,
        _in_plain_words,
        _read_as_asked,
        _written_in,
    )
    from core.conversation.request_mood import assess_request_mood
    from core.language.english_grammar import LARGE, PARSER
    from core.language.what_she_is_asked_to_do import denied_predicates, directed_predicates

    said = str(goal or "").strip()
    if not said or not assess_request_mood(said).asks_for_action:
        return None
    literals = _written_in(said)
    addresses = tuple(value for kind, value, _, _ in literals if kind == "web address")
    plain, _ = _in_plain_words(said, literals)
    for grammar in (PARSER, LARGE):
        doc, ahead = _read_as_asked(plain, grammar=grammar)
        if doc is None or len(sentences := tuple(doc.sents)) != 1:
            continue
        predicates = directed_predicates(doc)
        if denied_predicates(doc) or len(predicates) > 1:
            return None
        if predicates != {sentences[0].root.i}:
            continue
        root = sentences[0].root
        if any(word.dep_ in {"neg", "cc", "advcl", "parataxis"} for word in root.subtree):
            return None
        if any(word.dep_ == "ccomp" for word in root.children):
            continue
        instruction = said[_back(literals, root.idx - ahead):].strip()
        if (opened := _OPEN_URL.fullmatch(instruction)) is not None:
            url, browser = opened.groups()
            if addresses == (url,):
                browser = (browser or "").strip().rstrip(".?!")
                return "open_url", url, _BROWSER_NAMES.get(browser.lower(), browser)
        instruction = instruction.rstrip("?!").strip()
        if opened := _OPEN_APP.fullmatch(instruction.rstrip(".")):
            return "open_app", opened[1].strip(" \"“”"), ""
        if folder := _MAKE_FOLDER.fullmatch(instruction.rstrip(".")):
            return "make_folder", str(_DESKTOP / folder[1].strip(" '\"")), ""
        if wallpaper := _WALLPAPER.fullmatch(instruction):
            return "set_wallpaper", wallpaper[1].strip(), ""
        if literal := _TYPE.fullmatch(instruction):
            return "type_text", next(value for value in literal.groups() if value is not None), ""
        return None
    return None


def is_desktop_goal(goal: str) -> bool:
    return _one_desktop_instruction(goal) is not None


class DesktopPlanner:
    def __init__(self, *, adapter: DesktopAdapter | None = None, on_result: Any | None = None) -> None:
        self._adapter = adapter or DesktopAdapter()
        self._on_result = on_result

    def _emit(self, goal: str, intent: str) -> None:
        if self._on_result is not None:
            try:
                self._on_result(goal, "desktop", intent)
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("desktop_planner", exc)

    async def plan(self, goal: str) -> list[Step]:
        instruction = await asyncio.to_thread(_one_desktop_instruction, goal)
        if instruction is None:
            return []
        action, target, browser = instruction
        adapter = self._adapter
        self._emit(goal, action)
        if action == "open_url":
            async def open_url() -> StepActionResult:
                return await adapter.open_url(target, browser=browser) if browser else await adapter.open_url(target)
            return [Step(action, open_url)]
        if action == "open_app":
            return [Step(action, lambda: adapter.open_app(target),
                         verify="app_is_frontmost", verify_args={"name": target})]
        if action == "make_folder":
            return [Step(action, lambda: adapter.make_folder(target),
                         verify="folder_exists", verify_args={"path": target})]
        perform = adapter.type_text if action == "type_text" else adapter.set_wallpaper
        return [Step("type" if action == "type_text" else action, lambda: perform(target))]


_instance: DesktopPlanner | None = None


def get_desktop_planner() -> DesktopPlanner:
    global _instance
    if _instance is None:
        _instance = DesktopPlanner()
    return _instance
