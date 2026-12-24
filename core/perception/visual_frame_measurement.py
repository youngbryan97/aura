"""Read a visual condition from the owner's request and measure an admitted frame."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from core.cognition.pixel_goal import PixelColorGoal, measure_pixel_goal, read_pixel_goal
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.senses.captured_visual_frame import CapturedVisualFrame, VisualSource


@dataclass(frozen=True, slots=True)
class FrameGoal:
    source: VisualSource
    condition: PixelColorGoal


_SOURCE = re.compile(r"(?:the\s+)?(?P<source>screen|camera frame)\s+(?P<condition>.+)", re.I)


def read_frame_goal(words: str) -> FrameGoal:
    match = _SOURCE.fullmatch(words.strip())
    if match is None:
        raise ValueError("Name the screen or the camera frame in the measurement.")
    source: VisualSource = "screen" if match["source"].casefold() == "screen" else "camera"
    return FrameGoal(source, read_pixel_goal("The viewport " + match["condition"]))


def measure_captured_frame(frame: CapturedVisualFrame, goal: FrameGoal, goal_words: str) -> dict:
    if frame.source != goal.source or read_frame_goal(goal_words) != goal:
        raise ValueError("The offered frame and requested source do not match.")
    reading = measure_pixel_goal(frame.data, goal.condition, media_type=frame.media_type,
                                 maximum_pixels=10_000_000, maximum_bytes=32 * 1024 * 1024)
    body = {
        "schema": "aura.measured_visual_frame.v1",
        "source": frame.source,
        "surface": frame.surface,
        "captured_monotonic": frame.captured_at,
        "frame_sha256": hashlib.sha256(frame.data).hexdigest(),
        "size": list(reading.size),
        "connectivity": "shared_edge",
        "goal": goal.condition.model_dump(mode="json"),
        "goal_words_sha256": hashlib.sha256(goal_words.encode()).hexdigest(),
        "largest_connected_pixels": reading.largest_connected_pixels,
        "condition_met": reading.largest_connected_pixels >= goal.condition.minimum_pixels,
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}
