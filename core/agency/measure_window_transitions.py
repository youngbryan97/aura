"""Measure accessibility state without granting an action against a window."""
from __future__ import annotations

import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.dataclasses import dataclass as validated_dataclass

from core.cognition.grounded_finite_trace import (
    CapturedMeasurement,
    MeasurementIntervals,
    distinguish_anchors,
    match_measured_anchors,
)
from core.perception.element_inventory import ElementInventory, read_foreground_inventory
from core.runtime.chat_delivery_journal import canonical_request_hash

_DECIMAL = re.compile(r"[+-]?[0-9]{1,19}(?:\.[0-9]{1,16})?")
_Label = Annotated[str, Field(min_length=1, max_length=128)]


@validated_dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid", strict=True))
class WindowMeasurement:
    role: _Label
    name: _Label
    property: Literal["value", "visible"] = "value"
    under: Annotated[tuple[_Label, ...], Field(max_length=8)] = ()
    scale: Annotated[int, Field(ge=1, le=10**9)] | None = None

    def __post_init__(self) -> None:
        if self.scale is not None and self.property != "value":
            raise ValueError("Only numeric values can use a measurement scale.")


class WindowGroundingRequest(BaseModel):
    """A read of specified controls and the state predicates it should check."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    version: Literal["aura.window_grounding.v1"] = Field(alias="schema")
    application: _Label
    features: dict[_Label, WindowMeasurement] = Field(min_length=1, max_length=16)
    anchors: dict[_Label, MeasurementIntervals] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _validate_axes(self) -> WindowGroundingRequest:
        for bounds in self.anchors.values():
            if bounds.keys() - self.features.keys() or any(lo > hi for lo, hi in bounds.values()):
                raise ValueError("Each state needs declared measurement axes and ordered bounds.")
        return self


@dataclass(frozen=True, slots=True)
class WindowGrounding:
    status: str
    reason: str = ""
    measurement: CapturedMeasurement | None = None
    anchor: str | None = None
    candidates: tuple[str, ...] = ()
    next_axis: str | None = None


def measure_window(
    inventory: ElementInventory,
    features: Mapping[str, WindowMeasurement],
    *,
    window_scope: str,
    sequence: int,
) -> CapturedMeasurement | None:
    """Measure uniquely named controls from a fresh, caller-owned window read."""
    if not inventory.is_fresh() or not 0 < inventory.captured_at <= time.time() or not window_scope or not 1 <= len(features) <= 16:
        return None
    readings = {}
    witnesses = {}
    for axis, feature in features.items():
        matches = [element for element in inventory.elements
                   if element.source == "accessibility" and element.role == feature.role and element.name == feature.name
                   and (not feature.under or element.before[-len(feature.under):] == feature.under)]
        if len(matches) != 1:
            continue
        element, = matches
        if feature.property == "visible":
            if type(element.in_view) is not bool:
                continue
            lo = hi = int(element.in_view)
        elif feature.property == "value":
            raw = element.value.strip()
            if element.kind not in {"slide", "toggle"} or not _DECIMAL.fullmatch(raw):
                continue
            value = Fraction(raw)
            if feature.scale is None and value.denominator != 1:
                continue
            value *= feature.scale or 1
            lo, remainder = divmod(value.numerator, value.denominator)
            hi = lo + bool(remainder)
            if not -(1 << 63) <= lo <= hi < 1 << 63:
                continue
        else:
            raise ValueError("the window measurement asks for an unsupported property")
        readings[axis] = [lo, hi]
        witnesses[axis] = element.element_id
    if not readings:
        return None
    return CapturedMeasurement(
        surface=canonical_request_hash({"scope": window_scope, "app": inventory.app, "window": inventory.window}),
        epoch=canonical_request_hash({axis: {"role": f.role, "name": f.name, "under": f.under, "property": f.property,
                                             **({"scale": f.scale} if f.scale is not None else {})}
                                      for axis, f in features.items()}),
        sequence=sequence,
        capture_sha256=canonical_request_hash({"at": inventory.captured_at, "elements": witnesses, "observed": readings}),
        measurements=readings,
    )


def read_window_grounding(request: WindowGroundingRequest) -> WindowGrounding:
    """Use the accessibility tree of the named foreground window under screen policy."""
    reading = read_foreground_inventory(request.application, within_s=0.75)
    if reading.inventory is None or reading.window_identity is None:
        return WindowGrounding(reading.status, reading.reason)
    measurement = measure_window(reading.inventory, request.features, sequence=time.monotonic_ns(),
                                 window_scope=canonical_request_hash(reading.window_identity))
    if measurement is None:
        return WindowGrounding("no_measurement", "I could not uniquely measure the requested controls.")
    anchor, candidates = match_measured_anchors(request.anchors, measurement.measurements)
    if anchor is not None:
        return WindowGrounding("grounded", measurement=measurement, anchor=anchor, candidates=(anchor,))
    axes, next_measurement = distinguish_anchors(request.anchors, measurement.measurements, candidates)
    return WindowGrounding("anchor_unresolved", measurement=measurement, candidates=tuple(candidates),
                           next_axis=next_measurement["axis"] if next_measurement else next(iter(axes), None))
