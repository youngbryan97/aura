"""Measure accessibility state without granting an action against a window."""
from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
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
from core.perception.element_inventory import (
    ElementInventory,
    ScreenElement,
    read_foreground_inventory,
)
from core.runtime.chat_delivery_journal import canonical_request_hash

_DECIMAL = re.compile(r"[+-]?[0-9]{1,19}(?:\.[0-9]{1,16})?")
_Label = Annotated[str, Field(min_length=1, max_length=128)]
_Position = Literal["x", "y", "center_x", "center_y", "right", "bottom"]
_POSITION_OFFSETS = {
    "x": ("x", "width", 0),
    "y": ("y", "height", 0),
    "center_x": ("x", "width", Fraction(1, 2)),
    "center_y": ("y", "height", Fraction(1, 2)),
    "right": ("x", "width", 1),
    "bottom": ("y", "height", 1),
}


@validated_dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid", strict=True))
class WindowControlSelector:
    role: _Label
    name: _Label
    under: Annotated[tuple[_Label, ...], Field(max_length=8)] = ()
    property: _Position | None = None


@validated_dataclass(frozen=True, slots=True, config=ConfigDict(extra="forbid", strict=True))
class WindowMeasurement:
    role: _Label
    name: _Label
    property: Literal["value", "visible", "width", "height", _Position] = "value"
    under: Annotated[tuple[_Label, ...], Field(max_length=8)] = ()
    scale: Annotated[int, Field(ge=1, le=10**9)] | None = None
    relative_to: WindowControlSelector | None = None
    normalize_by_reference: bool = False

    def __post_init__(self) -> None:
        if self.scale is not None and self.property == "visible":
            raise ValueError("Visibility cannot use a measurement scale.")
        if self.normalize_by_reference and self.relative_to is None:
            raise ValueError("A normalized position needs a reference control.")
        if self.relative_to is not None:
            if self.property not in _POSITION_OFFSETS:
                raise ValueError("Only position coordinates can use another control as their origin.")
            origin = self.relative_to.property or self.property
            if _POSITION_OFFSETS[origin][0] != _POSITION_OFFSETS[self.property][0]:
                raise ValueError("The position and its reference must use the same axis.")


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


def _unique_control(
    elements: tuple[ScreenElement, ...], selector: WindowControlSelector | WindowMeasurement,
) -> ScreenElement | None:
    matches = (element for element in elements if element.source == "accessibility"
               and element.role == selector.role and element.name == selector.name
               and (not selector.under or element.before[-len(selector.under):] == selector.under))
    found = next(matches, None)
    return found if next(matches, None) is None else None


def _screen_coordinate(element: ScreenElement, name: str) -> Fraction | None:
    if element.in_view is not True or not all(
        math.isfinite(part) for part in (element.x, element.y, element.width, element.height)
    ) or element.width <= 0 or element.height <= 0:
        return None
    if name in _POSITION_OFFSETS:
        origin, extent, fraction = _POSITION_OFFSETS[name]
        return Fraction(str(getattr(element, origin))) + Fraction(str(getattr(element, extent))) * fraction
    return Fraction(str(getattr(element, name)))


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
        element = _unique_control(inventory.elements, feature)
        if element is None:
            continue
        witness = element.element_id
        if feature.property == "visible":
            if type(element.in_view) is not bool:
                continue
            value = Fraction(int(element.in_view))
        elif feature.property == "value":
            raw = element.value.strip()
            if element.kind not in {"slide", "toggle"} or not _DECIMAL.fullmatch(raw):
                continue
            value = Fraction(raw)
            if feature.scale is None and value.denominator != 1:
                continue
        else:
            value = _screen_coordinate(element, feature.property)
            if value is None:
                continue
            if feature.relative_to is not None:
                reference = _unique_control(inventory.elements, feature.relative_to)
                if reference is None:
                    continue
                origin = _screen_coordinate(reference, feature.relative_to.property or feature.property)
                if origin is None:
                    continue
                value -= origin
                if feature.normalize_by_reference:
                    _, extent, _ = _POSITION_OFFSETS[feature.property]
                    value /= Fraction(str(getattr(reference, extent)))
                witness = (witness, reference.element_id)
        value *= feature.scale or 1
        lo, remainder = divmod(value.numerator, value.denominator)
        hi = lo + bool(remainder)
        if not -(1 << 63) <= lo <= hi < 1 << 63:
            continue
        readings[axis] = [lo, hi]
        witnesses[axis] = witness
    if not readings:
        return None
    return CapturedMeasurement(
        surface=canonical_request_hash({"scope": window_scope, "app": inventory.app, "window": inventory.window}),
        epoch=canonical_request_hash({axis: {"role": f.role, "name": f.name, "under": f.under, "property": f.property,
                                             **({"scale": f.scale} if f.scale is not None else {}),
                                             **({"normalize_by_reference": True} if f.normalize_by_reference else {}),
                                             **({"relative_to": {key: value for key, value in asdict(f.relative_to).items()
                                                                 if value is not None}} if f.relative_to is not None else {})}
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
