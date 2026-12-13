"""Bounded desktop effects for a typed request or a separately authorized caller."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field

from core.runtime.argument_types import ArgumentType, LocatedAction
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

__all__ = ["DESK_TOOLS", "PointAtOnScreenSkill", "RevealFileSkill", "ShowPageSkill", "tool_definitions"]


class PointAtOnScreenInput(BaseModel):
    words: Annotated[str, ArgumentType.QUOTED_TEXT,
                     LocatedAction("highlight", "on", "screen", "highlight", ArgumentType.QUOTED_TEXT)] = Field(
        ..., description="Words on the person's screen to point at, as they appear there.",
    )


class PointAtOnScreenSkill(BaseSkill):
    result_schema = THE_SHARED_RESULT
    name = "point_at_on_screen"
    description = ("Point at something on the person's screen: a ring drawn around the words for a few seconds. "
                   "Nothing is clicked or typed.")
    input_model = PointAtOnScreenInput
    # It draws on the person's screen, over whatever app is in front.
    effect_scope = "foreground_desktop_control"

    async def execute(self, params: Any, context: dict[str, Any] | None = None) -> dict[str, Any]:
        from core.perception.screen_highlight import highlight

        asked = params if isinstance(params, PointAtOnScreenInput) else PointAtOnScreenInput.model_validate(
            params if isinstance(params, dict) else dict(params or {}))
        words = asked.words.strip()
        if not words:
            return {"ok": False, "error": "nothing named to point at"}
        requested = bool(context and context.get("foreground_request") and context.get("user_requested_action"))
        shown = await highlight(words, **({"requested": True} if requested else {"invited": True}))
        if shown.shown:
            detail = f"Highlighted {shown.matched_text[:120]!r} on the screen."
            return {"ok": True, "effect_verified": True, **shown.to_dict(), "message": detail, "summary": detail}
        return {"ok": False, "error": shown.reason, **shown.to_dict()}


class ShowPageInput(BaseModel):
    url: Annotated[str, ArgumentType.WEB_ADDRESS,
                   LocatedAction("open", "in", "browser", "open", ArgumentType.WEB_ADDRESS)] = Field(
        ..., description="The http or https address of the page to show.",
    )


class ShowPageSkill(BaseSkill):
    result_schema = THE_SHARED_RESULT
    name = "show_page"
    description = "Show the person a web page: it opens in a new tab of their browser."
    input_model = ShowPageInput
    # It opens a tab in the person's browser, which may come to the front.
    effect_scope = "foreground_desktop_control"

    async def execute(self, params: Any, context: dict[str, Any] | None = None) -> dict[str, Any]:
        from core.capabilities.browser_controller import BrowserNavigationRefused, canonical_navigable_url
        from core.runtime.service_registry import get_runtime_service

        asked = params if isinstance(params, ShowPageInput) else ShowPageInput.model_validate(
            params if isinstance(params, dict) else dict(params or {}))
        try:
            url = canonical_navigable_url(asked.url)
        except BrowserNavigationRefused as why:
            return {"ok": False, "error": f"not a page that can be shown: {why}"}
        browser = get_runtime_service("browser_controller", default=None)
        if browser is None or not hasattr(browser, "open_url"):
            return {"ok": False, "error": "no browser control in this runtime"}
        receipt = await browser.open_url(url, new_tab=True)
        evidence = getattr(receipt, "evidence", None) or {}
        if receipt.success is True or evidence.get("input_dispatched") is True:
            observed = False
            try:
                read = getattr(browser, "current_page", None)
                page = await read() if callable(read) else {}
                observed = canonical_navigable_url(page.get("url", "")) == url
            except (BrowserNavigationRefused, AttributeError, RuntimeError, OSError, TypeError, ValueError):
                pass  # Navigation was sent. The active target is unverified.
            detail = ("The browser is showing the requested page." if observed
                      else "The navigation was sent, but the requested page could not be confirmed.")
            return {"ok": True, "input_dispatched": True, "effect_verified": observed, "message": detail, "url": url,
                    "manual_reconciliation_required": not observed}
        return {"ok": False, "error": str(getattr(receipt, "error", "") or "the page did not open"), "url": url}


class RevealFileInput(BaseModel):
    path: Annotated[str, ArgumentType.FILESYSTEM_PATH,
                    LocatedAction("reveal", "in", "finder", "reveal", ArgumentType.FILESYSTEM_PATH)] = Field(
        ..., description="The file or folder to show, as a path on the person's Mac.",
    )


class RevealFileSkill(BaseSkill):
    result_schema = THE_SHARED_RESULT
    name = "reveal_file"
    description = "Show the person a file or folder: Finder opens with it selected. Nothing is opened or run."
    input_model = RevealFileInput
    # It brings a Finder window forward on the person's screen.
    effect_scope = "foreground_desktop_control"

    async def execute(self, params: Any, context: dict[str, Any] | None = None) -> dict[str, Any]:
        from core.capabilities.file_broker import get_file_broker

        asked = params if isinstance(params, RevealFileInput) else RevealFileInput.model_validate(
            params if isinstance(params, dict) else dict(params or {}))
        where = asked.path.strip()
        if not where:
            return {"ok": False, "error": "nothing named to show"}
        # The broker reveals only inside the places it allows, and only by selecting it: open -R runs nothing.
        if await get_file_broker().reveal_in_finder(where):
            return {"ok": True, "input_dispatched": True, "effect_verified": False,
                    "message": "The file selection was sent to Finder.", "path": where,
                    "manual_reconciliation_required": True}
        return {"ok": False, "error": "it is not somewhere she may show, or Finder did not show it", "path": where}


#: Her tools at the desk.
DESK_TOOLS = (PointAtOnScreenSkill, ShowPageSkill, RevealFileSkill)


def tool_definitions() -> dict[str, dict[str, Any]]:
    """Her desk tools as her model is offered them: each one's name, what it does, and what it takes."""

    def plain(schema: dict[str, Any]) -> dict[str, Any]:
        properties = {name: {key: value for key, value in spec.items() if key != "title"}
                      for name, spec in schema.get("properties", {}).items()}
        return {"type": "object", "properties": properties, "required": list(schema.get("required", []))}

    return {skill.name: {"description": skill.description, "parameters": plain(skill.input_model.model_json_schema())}
            for skill in DESK_TOOLS}
