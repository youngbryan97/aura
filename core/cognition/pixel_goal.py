"""Independently readable goals over actual viewport pixels."""

from __future__ import annotations

import io
import re
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


class PixelColorGoal(BaseModel):
    """A connected region of an explicitly supplied RGB color."""
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["pixel_color_region"]
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    minimum_pixels: int = Field(ge=16, le=2_100_000)
    tolerance: int = Field(default=0, ge=0, le=24)

    @field_validator("color")
    @classmethod
    def canonical_rgb(cls, value: str) -> str:
        return value.lower()


_COLOR_WORDS = re.compile(
    r"(?:the\s+)?(?:screen|page|viewport)\s+(?:should|must)\s+(?:show|contain)\s+"
    r"(?:a\s+)?(?:connected\s+)?region\s+of\s+(?:colou?r\s+)?"
    r"(?P<color>#[0-9a-f]{6})\s+(?:covering|of|with)\s+at\s+least\s+"
    r"(?P<area>[0-9]{1,7})\s+pixels(?:\s+with(?:in)?\s+(?P<tolerance>[0-9]{1,2})\s+"
    r"(?:levels|units)(?:\s+of\s+colou?r\s+tolerance)?)?\s*\.?",
    re.I,
)


def read_pixel_goal(words: str) -> PixelColorGoal:
    """Read an explicit visual predicate without trusting the page's claims."""
    match = _COLOR_WORDS.fullmatch(words.strip())
    if not match:
        raise ValueError("The pixel goal needs a colour and minimum connected area.")
    return PixelColorGoal(kind="pixel_color_region", color=match["color"].lower(),
                          minimum_pixels=int(match["area"]), tolerance=int(match["tolerance"] or 0))


def pixel_goal_matches(png: bytes, viewport: tuple[int, int], goal: PixelColorGoal) -> bool:
    """Test a connected pixel region independently of any clickable targets."""
    from PIL import Image
    from scipy import ndimage

    wide, tall = viewport
    if min(wide, tall) < 1 or wide * tall > 2_100_000 or len(png) > 10_000_000:
        raise ValueError("unbounded screenshot")
    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        if image.size != viewport:
            raise ValueError("unexpected screenshot dimensions")
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    color = np.array([int(goal.color[index:index + 2], 16) for index in (1,3,5)], dtype=np.int16)
    matches = np.max(np.abs(rgb - color), axis=2) <= goal.tolerance
    if matches.sum() < goal.minimum_pixels:
        return False
    regions, count = ndimage.label(matches)
    if count > 8192:
        raise ValueError("too many color regions")
    areas = np.bincount(regions.ravel())
    return bool(areas.size > 1 and areas[1:].max() >= goal.minimum_pixels)
