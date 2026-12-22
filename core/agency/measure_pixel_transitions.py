"""Read scoped transition measurements from acknowledged pixel-control trials."""
from __future__ import annotations

from collections import Counter, defaultdict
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
    mean_bucket: int | None = None,
) -> dict[str, Any]:
    """Compile observed framebuffer intervals without treating raw pixels as directives."""
    if len(trials) > 512 or not start.valid() or (regions is not None and not 1 <= len(regions) <= 16):
        raise ValueError("the owned capture and its measurement layout must be bounded")
    if regions is None and anchors is not None:
        raise ValueError("supplied pixel anchors require a measurement layout")
    if mean_bucket is not None and (regions is None or type(mean_bucket) is not int or not 2 <= mean_bucket <= 256):
        raise ValueError("mean buckets need a declared region layout and a bounded integer width")
    for top, left, bottom, right, channel in (regions or {}).values():
        if not (0 <= top < bottom <= start.height and 0 <= left < right <= start.width and 0 <= channel < 3):
            raise ValueError("each measurement region must lie inside the capture")
    scope = start.surface, start.epoch, start.width, start.height, start.source
    layout = dict(regions) if regions is not None else "exact_frame_signature"
    if mean_bucket is not None:
        layout = {"regions": layout, "mean_bucket": mean_bucket}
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
                    if mean_bucket is None:
                        measurements[name] = [int(patch.min()), int(patch.max())]
                    else:
                        value = int(patch.sum()) // (patch.size * mean_bucket)
                        measurements[name] = [value, value]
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


def discover_pixel_transition_abstraction(
    start: FrozenPixelFrame, trials: Sequence[PixelPress],
) -> dict[str, Any]:
    """Freeze a regional reading on discovery trials and test it on fresh captures.

    This establishes only the behavior of the observed transitions. It grants
    neither state completeness nor a complete action inventory.
    """
    exact = ground_pixel_transitions(start, trials)
    discovery = [press for press in trials if press.schedule.cohort == "discovery"]
    confirmation = [press for press in trials if press.schedule.cohort == "confirmation"]
    actions = {press.schedule.key for press in discovery}
    body: dict[str, Any] = {
        "schema": "aura.pixel_transition_abstraction.v1", "status": "unresolved",
        "exact_trace_sha256": exact["receipt_sha256"], "discovery_trials": len(discovery),
        "confirmation_trials": len(confirmation), "exact_observed_states": len(exact["observed_state_signatures"]),
        "exact_status": exact["status"],
        "exact_observed_state_actions": exact["model"]["observed_state_actions"] if exact["model"] else 0,
        "exact_next_observation": exact["next_observation"]["kind"] if exact["next_observation"] else None,
    }

    def finish(**fields: Any) -> dict[str, Any]:
        result = {**body, **fields}
        return {**result, "receipt_sha256": canonical_request_hash(result)}

    discovery_counts = Counter(p.schedule.key for p in discovery)
    confirmation_counts = Counter(p.schedule.key for p in confirmation)
    if (len(discovery) + len(confirmation) != len(trials) or not 2 <= len(actions) <= 16
            or actions != confirmation_counts.keys()
            or any(counts[key] < 2 for counts in (discovery_counts, confirmation_counts) for key in actions)
            or min(p.before.sequence for p in confirmation) <= max(p.after.sequence for p in discovery)):
        return finish(reason="independent_cohorts_required")

    # A fixed, bounded grid and intensity quantization describe candidates
    # without access to any application-specific object or state labels.
    regions: dict[str, PixelRegion] = {
        f"tile_{y}_{x}_{channel}": (
            start.height * y // 4, start.width * x // 4,
            start.height * (y + 1) // 4, start.width * (x + 1) // 4, channel,
        )
        for y in range(4) for x in range(4) for channel in range(3)
    }
    bucket = 16
    readings: dict[str, dict[str, int]] = {}

    def features(frame: FrozenPixelFrame) -> dict[str, int]:
        if frame.digest not in readings:
            image = frame.rgb()
            result = {}
            for name, (top, left, bottom, right, channel) in regions.items():
                patch = image[top:bottom, left:right, channel]
                result[name] = int(patch.sum()) // (patch.size * bucket)
            readings[frame.digest] = result
        return readings[frame.digest]

    for press in discovery:
        features(press.before)
        features(press.after)

    best: dict[str, tuple[int, str]] = {}
    for name in regions:
        outcomes: dict[tuple[int, str], list[int]] = defaultdict(list)
        for press in discovery:
            before, after = readings[press.before.digest][name], readings[press.after.digest][name]
            outcomes[before, press.schedule.key].append(after)
        if any(len(set(values)) > 1 for values in outcomes.values()):
            continue
        scores = Counter[str]()
        for (before, action), values in outcomes.items():
            if len(values) >= 2 and before != values[0]:
                scores[action] += len(values)
        for action, score in scores.items():
            if action not in best or score > best[action][0]:
                best[action] = score, name
    selected = tuple(sorted({name for _, name in best.values()}))
    if not selected:
        return finish(reason="no_repeatable_measured_change")
    body.update(regions={name: regions[name] for name in selected}, mean_bucket=bucket)

    def reading(frame: FrozenPixelFrame) -> tuple[int, ...]:
        measured = features(frame)
        return tuple(measured[name] for name in selected)

    support: dict[tuple[tuple[int, ...], str], list[tuple[int, ...]]] = defaultdict(list)
    for press in discovery:
        support[reading(press.before), press.schedule.key].append(reading(press.after))
    if any(len(set(values)) > 1 for values in support.values()):
        return finish(reason="discovery_projection_conflict")
    predictions = {key: values[0] for key, values in support.items() if len(values) >= 2}
    body["repeated_discovery_transitions"] = len(predictions)
    body["discovery_predictions"] = [
        {"before": before, "action": action, "after": after, "observations": len(support[before, action])}
        for (before, action), after in sorted(predictions.items())
    ]
    checked = 0
    open_count = 0
    mismatch = None
    confirmation_reads = []
    for press in confirmation:
        before, actual = reading(press.before), reading(press.after)
        prediction = predictions.get((before, press.schedule.key))
        confirmation_reads.append({
            "trial_ordinal": press.schedule.ordinal, "action": press.schedule.key,
            "before": before, "predicted": prediction, "observed": actual,
            "before_pixels": press.before.digest, "after_pixels": press.after.digest,
        })
        if prediction is None:
            open_count += 1
        elif prediction != actual:
            if mismatch is None:
                mismatch = {"trial_ordinal": press.schedule.ordinal, "before": before, "action": press.schedule.key,
                            "predicted": prediction, "observed": actual}
        else:
            checked += 1
    body.update(confirmed_trials=checked, unsupported_trials=open_count, confirmation_readings=confirmation_reads)
    if mismatch is not None:
        return finish(status="refuted", counterexample=mismatch)
    if open_count or checked != len(confirmation):
        return finish(reason="confirmation_needs_new_observations")

    grounded = ground_pixel_transitions(start, trials, regions=body["regions"], mean_bucket=bucket)
    return finish(status="supported", grounded=grounded)
