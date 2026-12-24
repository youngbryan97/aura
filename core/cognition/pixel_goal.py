"""Independently readable goals over actual viewport pixels."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Literal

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


@dataclass(frozen=True, slots=True)
class PixelGoalMeasurement:
    size: tuple[int, int]
    largest_connected_pixels: int


def measure_pixel_goal(
    picture: bytes, goal: PixelColorGoal, *, media_type: str = "image/png",
    expected_size: tuple[int, int] | None = None, maximum_pixels: int = 2_100_000,
    maximum_bytes: int = 10_000_000,
) -> PixelGoalMeasurement:
    """Measure connected color from a bounded frame in its declared format."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    formats = {"image/png": "PNG", "image/jpeg": "JPEG"}
    if len(picture) > maximum_bytes or media_type not in formats:
        raise ValueError("unsupported or unbounded frame")
    with Image.open(io.BytesIO(picture), formats=[formats[media_type]]) as image:
        wide, tall = image.size
        if min(wide, tall) < 1 or wide * tall > maximum_pixels:
            raise ValueError("unbounded frame dimensions")
        if expected_size is not None and image.size != expected_size:
            raise ValueError("unexpected screenshot dimensions")
        if image.has_transparency_data and image.convert("RGBA").getextrema()[3][0] < 255:
            raise ValueError("transparent pixels have no measured display background")
        rgb = np.asarray(image.convert("RGB"))
    color = [int(goal.color[index:index + 2], 16) for index in (1, 3, 5)]
    matches = np.ones((tall, wide), dtype=bool)
    for channel, value in enumerate(color):
        plane = rgb[:, :, channel]
        matches &= (plane >= max(0, value - goal.tolerance)) & (plane <= min(255, value + goal.tolerance))
    regions, count = ndimage.label(matches)
    if count > 8192:
        raise ValueError("too many color regions")
    largest = int(np.bincount(regions.ravel())[1:].max()) if count else 0
    return PixelGoalMeasurement((wide, tall), largest)


def pixel_goal_matches(png: bytes, viewport: tuple[int, int], goal: PixelColorGoal) -> bool:
    """Test a connected pixel region independently of any clickable targets."""
    evidence = measure_pixel_goal(png, goal, expected_size=viewport)
    return evidence.largest_connected_pixels >= goal.minimum_pixels
