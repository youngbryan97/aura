"""Read scoped transition measurements from acknowledged pixel-control trials."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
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
    regions: Mapping[str, PixelRegion] | None = None,
    anchors: Mapping[str, StateAnchor] | None = None,
) -> dict[str, Any]:
    """Compile observed framebuffer intervals without treating raw pixels as directives."""
    if len(trials) > 512 or not start.valid() or (regions is not None and not 1 <= len(regions) <= 16):
        raise ValueError("the owned capture and its measurement layout must be bounded")
    if regions is None and anchors is not None:
        raise ValueError("supplied pixel anchors require a measurement layout")
    for top, left, bottom, right, channel in (regions or {}).values():
        if not (0 <= top < bottom <= start.height and 0 <= left < right <= start.width and 0 <= channel < 3):
            raise ValueError("each measurement region must lie inside the capture")
    scope = start.surface, start.epoch, start.width, start.height, start.source
    layout = dict(regions) if regions is not None else "exact_frame_signature"
    layout_hash = canonical_request_hash({"layout": layout, "capture": scope})
    # Match trusted bytes under one layout. Each occurrence still has its own capture identity.
    measured_pixels: dict[str, dict[str, list[int]]] = {}

    def measure(frame: FrozenPixelFrame) -> CapturedMeasurement:
        if (frame.surface, frame.epoch, frame.width, frame.height, frame.source) != scope:
            raise ValueError("a pixel reading changed capture scope")
        measurements = measured_pixels.get(frame.digest)
        if measurements is None:
            measurements = {}
            if regions is None:
                # Preserve the complete frame identity in the finite reader's integer observations.
                for offset in range(0, 64, 16):
                    word = int(frame.digest[offset:offset + 16], 16) - (1 << 63)
                    measurements[f"frame_word_{offset // 16}"] = [word, word]
            else:
                image = frame.rgb()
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
    deliveries = []
    ordinals: set[int] = set()
    last_release = -1.0
    last_sequence = start.sequence - 1
    for press in trials:
        if (reason := press.refusal()) is not None:
            raise ValueError(f"the pixel control trial is unresolved: {reason}")
    for press in sorted(trials, key=lambda trial: trial.before.sequence):
        before, after = press.before, press.after
        if (type(press.schedule.ordinal) is not int or press.schedule.ordinal < 0
                or press.schedule.ordinal in ordinals or press.neutral_began < last_release
                or before.sequence <= last_sequence or before.sequence < start.sequence
                or (before != start and (before.sequence == start.sequence or before.lower < start.upper))):
            raise ValueError("the pixel control trials do not have independent acknowledged inputs")
        ordinals.add(press.schedule.ordinal)
        last_release = press.up_ack
        last_sequence = after.sequence
        trial = MeasuredTrial(before=measure(before), after=measure(after), action=press.schedule.key)
        measured.append(trial)
        deliveries.append({
            "schedule": asdict(press.schedule),
            "before_sha256": trial.before.capture_sha256,
            "after_sha256": trial.after.capture_sha256,
            "neutral_began": press.neutral_began,
            "down_dispatch": press.down_dispatch,
            "down_ack": press.down_ack,
            "up_dispatch": press.up_dispatch,
            "up_ack": press.up_ack,
        })
    grounded = ground_finite_trace(GroundedFiniteTrace(
        anchors=dict(anchors) if anchors is not None else None,
        starting_read=measure(start),
        trials=measured,
    ))
    prior = grounded.pop("receipt_sha256")
    body = {
        **grounded,
        "pixel_delivery": {
            "schema": "aura.pixel_transition_delivery.v1",
            "grounding_receipt_sha256": prior,
            "trials": len(deliveries),
            "deliveries_sha256": canonical_request_hash(deliveries),
        },
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}
