"""Read scoped transition measurements from acknowledged pixel-control trials."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from core.agency.pixels_inside_control_trials import FrozenPixelFrame, PixelPress
from core.cognition.grounded_finite_trace import (
    CapturedMeasurement,
    GroundedFiniteTrace,
    MeasuredTrial,
    StateAnchor,
    ground_finite_trace,
)
from core.runtime.chat_delivery_journal import canonical_request_hash

type PixelRegion = tuple[int, int, int, int, int]


def ground_pixel_transitions(
    start: FrozenPixelFrame,
    trials: Sequence[PixelPress],
    *,
    regions: Mapping[str, PixelRegion],
    anchors: Mapping[str, StateAnchor] | None = None,
) -> dict[str, Any]:
    """Compile observed framebuffer intervals without treating raw pixels as directives."""
    if not 1 <= len(regions) <= 16 or len(trials) > 512 or not start.valid():
        raise ValueError("the owned capture and its measurement layout must be bounded")
    for top, left, bottom, right, channel in regions.values():
        if not (0 <= top < bottom <= start.height and 0 <= left < right <= start.width and 0 <= channel < 3):
            raise ValueError("each measurement region must lie inside the capture")
    scope = start.surface, start.epoch, start.width, start.height, start.source
    layout_hash = canonical_request_hash({"layout": dict(regions), "capture": scope})
    # Match trusted bytes under one layout. Each occurrence still has its own capture identity.
    measured_pixels: dict[str, dict[str, list[int]]] = {}

    def measure(frame: FrozenPixelFrame) -> CapturedMeasurement:
        if (frame.surface, frame.epoch, frame.width, frame.height, frame.source) != scope:
            raise ValueError("a pixel reading changed capture scope")
        measurements = measured_pixels.get(frame.digest)
        if measurements is None:
            image = frame.rgb()
            measurements = {}
            for name, (top, left, bottom, right, channel) in regions.items():
                patch = image[top:bottom, left:right, channel]
                measurements[name] = [int(patch.min()), int(patch.max())]
            measured_pixels[frame.digest] = measurements
        return CapturedMeasurement(
            surface=canonical_request_hash(start.surface), epoch=layout_hash, sequence=frame.sequence,
            capture_sha256=canonical_request_hash({"scope": scope, "lower": float(frame.lower),
                                                   "upper": float(frame.upper), "pixels": frame.digest}),
            measurements=measurements,
        )

    measured = []
    ordinals: set[int] = set()
    last_release = -1.0
    for press in trials:
        if (reason := press.refusal()) is not None:
            raise ValueError(f"the pixel control trial is unresolved: {reason}")
    for press in sorted(trials, key=lambda trial: trial.before.sequence):
        if press.schedule.ordinal in ordinals or press.before.lower < last_release:
            raise ValueError("the pixel control trials do not have independent acknowledged inputs")
        ordinals.add(press.schedule.ordinal)
        last_release = press.up_ack
        measured.append(MeasuredTrial(before=measure(press.before), after=measure(press.after), action=press.schedule.key))
    return ground_finite_trace(GroundedFiniteTrace(
        anchors=dict(anchors) if anchors is not None else None,
        starting_read=measure(start),
        trials=measured,
    ))
