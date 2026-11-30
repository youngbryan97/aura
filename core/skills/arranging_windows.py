"""Her putting windows where she wants them on the screen: her own, and those of what she shows somebody.

Bryan, 29 November 2026: "'Let me show you something' ... adjust her own window and the window of the thing to fit". Any
number of windows go anywhere, each as a share of the usable screen, so her window beside what she is showing is one
arrangement among all of them. What she says of it is what is so: each window is looked for again after it is put, and
where each one was is told, so that she can put them back.
"""
from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field, model_validator

from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

__all__ = ["ArrangeWindowsSkill"]


class _Put(BaseModel):
    window: str = Field("", description="The application it belongs to, or words of its title. Empty for Aura's own window.")
    left: float = Field(0.0, ge=0.0, le=1.0, description="Where its left edge goes, as a share of the screen's width.")
    top: float = Field(0.0, ge=0.0, le=1.0, description="Where its top edge goes, as a share of the screen's height.")
    width: float = Field(1.0, gt=0.0, le=1.0, description="How wide it is, as a share of the screen's width.")
    height: float = Field(1.0, gt=0.0, le=1.0, description="How tall it is, as a share of the screen's height.")

    @model_validator(mode="after")
    def _on_the_screen(self) -> _Put:
        # A share of a half and a half come to a little over one in floating point.
        if self.left + self.width > 1.0 + 1e-6 or self.top + self.height > 1.0 + 1e-6:
            raise ValueError("it would go off the screen")
        return self


class ArrangeWindowsInput(BaseModel):
    windows: list[_Put] = Field(..., min_length=1, description="Each window to put somewhere, the one to be in front last.")


def _arranged(puts: list[_Put]) -> dict[str, Any]:
    from core.capabilities.placing_windows import place, the_window, usable_area_holding, went_there, where_it_is

    found = [(put, the_window(put.window)) for put in puts]
    missing = [put.window or "Aura" for put, window in found if window is None]
    if missing:
        # None is moved where one is not there: half an arrangement is a mess of somebody's screen.
        return {"ok": False, "error": f"no window is open on screen for: {', '.join(missing)}"}
    held = [(put, window) for put, window in found if window is not None]
    numbers = [window.number for _put, window in held]
    if len(set(numbers)) < len(numbers):
        return {"ok": False, "error": "the same window was named twice"}
    first = held[0][1]
    left, top, width, height = usable_area_holding(first.left, first.top, first.width, first.height)
    went = []
    for put, window in held:
        area = (left + put.left * width, top + put.top * height, put.width * width, put.height * height)
        was = (window.left, window.top, window.width, window.height)
        # What the window server says is what is so, whatever the application answered.
        place(window, area)
        at = where_it_is(window, area)
        went.append({"window": window.owner, "there": at is not None and went_there(at, area),
                     "is_at": [round(value) for value in at] if at else None, "was_at": [round(value) for value in was]})
    off = [one["window"] for one in went if not one["there"]]
    if off:
        return {"ok": False, "error": f"not where it was put: {', '.join(off)}", "windows": went}
    return {"ok": True, "summary": f"put {', '.join(one['window'] for one in went)} where it was wanted", "windows": went}


class ArrangeWindowsSkill(BaseSkill):
    result_schema = THE_SHARED_RESULT
    name = "arrange_windows"
    description = ("Move and resize windows on the person's screen, Aura's own among them, so that what is being shown and "
                   "her window fit side by side or any other way. Says where each was, so they can be put back.")
    input_model = ArrangeWindowsInput
    # It moves windows on the person's screen and brings them forward.
    effect_scope = "foreground_desktop_control"

    async def execute(self, params: Any, context: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            asked = params if isinstance(params, ArrangeWindowsInput) else ArrangeWindowsInput.model_validate(
                params if isinstance(params, dict) else dict(params or {}))
        except ValueError as why:
            return {"ok": False, "error": f"not an arrangement that can be made: {why}"[:300]}
        try:
            return await asyncio.to_thread(_arranged, asked.windows)
        except (ImportError, AttributeError, OSError, RuntimeError) as why:
            return {"ok": False, "error": f"windows cannot be moved here: {type(why).__name__}"}
