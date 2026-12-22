"""Measure accessibility state without granting an action against a window."""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.dataclasses import dataclass as validated_dataclass

from core.cognition.grounded_finite_trace import (
    CapturedMeasurement,
    MeasurementIntervals,
    RegionStatus,
    classify_measured_region,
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
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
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
    scale: Annotated[int, Field(ge=1, le=10**16)] | None = None
    relative_to: WindowControlSelector | None = None
    normalize_by_reference: bool = False
    visible_control_context: _Digest | None = None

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
    """Read a named window, optionally checking supplied state predicates."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    version: Literal["aura.window_grounding.v1"] = Field(alias="schema")
    application: _Label
    features: dict[_Label, WindowMeasurement] | None = Field(default=None, min_length=1, max_length=16)
    anchors: dict[_Label, MeasurementIntervals] | None = Field(default=None, min_length=1, max_length=128)
    outcome_region: MeasurementIntervals | None = None
    discover_values: bool = False
    discover_positions: bool = False
    value_scale: Annotated[int, Field(ge=1, le=10**16)] | None = None
    expected_surface: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_axes(self) -> WindowGroundingRequest:
        if self.discover_values and self.discover_positions:
            raise ValueError("Choose numeric or positional discovery for this reading.")
        if (self.discover_values or self.discover_positions) and (self.features is not None or self.anchors is not None):
            raise ValueError("Choose automatic discovery or supply explicit measurement features.")
        if self.value_scale is not None and not self.discover_values:
            raise ValueError("A discovery scale needs automatic value discovery.")
        if self.anchors is not None and self.features is None:
            raise ValueError("Checking state definitions requires control selectors.")
        if self.outcome_region is not None:
            if self.features is None or self.anchors is not None:
                raise ValueError("Checking a region requires explicit control selectors and no named states.")
            if self.outcome_region.keys() - self.features.keys() or any(lo > hi for lo, hi in self.outcome_region.values()):
                raise ValueError("A region needs declared measurement axes and ordered bounds.")
        if self.expected_surface is not None and self.features is None:
            raise ValueError("Repeating a window reading requires the original measurement features.")
        for bounds in (self.anchors or {}).values():
            if bounds.keys() - (self.features or {}).keys() or any(lo > hi for lo, hi in bounds.values()):
                raise ValueError("Each state needs declared measurement axes and ordered bounds.")
        return self


@dataclass(frozen=True, slots=True)
class ObservedWindowControl:
    selector: WindowControlSelector
    properties: tuple[str, ...]
    kind: str

    @property
    def action_hint(self) -> str:
        if not self.kind:
            return ""
        identity = {"selector": asdict(self.selector), "kind": self.kind}
        return f"control:{canonical_request_hash(identity)}"


@dataclass(frozen=True, slots=True)
class WindowControls:
    capture_sha256: str
    controls: tuple[ObservedWindowControl, ...]
    unresolved_controls: int
    omitted_controls: int


@dataclass(frozen=True, slots=True)
class WindowGrounding:
    status: str
    reason: str = ""
    measurement: CapturedMeasurement | None = None
    anchor: str | None = None
    candidates: tuple[str, ...] = ()
    next_axis: str | None = None
    next_measurement: dict[str, Any] | None = None
    missing_axes: tuple[str, ...] = ()
    discovery: WindowControls | None = None
    feature_labels: dict[str, str] | None = None
    feature_scales: dict[str, int] | None = None
    repeat_request: WindowGroundingRequest | None = None
    region_status: RegionStatus | None = None
    region_axes: tuple[str, ...] = ()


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


def _measured_surface(app: str, title: str, window_scope: str) -> str:
    return canonical_request_hash({"scope": window_scope, "app": app, "window": title})


def _visible_control_context(element: ScreenElement) -> str:
    return canonical_request_hash({"kind": element.kind, "before": element.before})


def _control_label(selector: WindowControlSelector | WindowMeasurement) -> str:
    label = " / ".join((*selector.under, selector.name)) + f" ({selector.role})"
    if isinstance(selector, WindowMeasurement) and selector.property in ("x", "y"):
        return f"{label} {selector.property}"
    return label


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
        if feature.visible_control_context is not None and (
            _visible_control_context(element) != feature.visible_control_context
            or (feature.property != "visible" and (element.in_view is not True or not element.enabled))
        ):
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
    visible_controls = discover_window_controls(inventory, window_scope=window_scope)
    hints = sorted(hint for control in visible_controls.controls if (hint := control.action_hint)) if visible_controls else []
    return CapturedMeasurement(
        surface=_measured_surface(inventory.app, inventory.window, window_scope),
        epoch=canonical_request_hash({axis: {"role": f.role, "name": f.name, "under": f.under, "property": f.property,
                                             **({"scale": f.scale} if f.scale is not None else {}),
                                             **({"visible_control_context": f.visible_control_context}
                                                if f.visible_control_context is not None else {}),
                                             **({"normalize_by_reference": True} if f.normalize_by_reference else {}),
                                             **({"relative_to": {key: value for key, value in asdict(f.relative_to).items()
                                                                 if value is not None}} if f.relative_to is not None else {})}
                                      for axis, f in features.items()}),
        sequence=sequence,
        capture_sha256=canonical_request_hash({"at": inventory.captured_at, "elements": witnesses, "observed": readings,
                                               **({"control_hints": hints} if hints else {})}),
        measurements=readings, layout_axes=sorted(features), action_hints=hints,
    )


def discover_window_controls(
    inventory: ElementInventory, *, window_scope: str, numeric_only: bool = False, positions_only: bool = False,
) -> WindowControls | None:
    """Find reusable selectors and measurable properties without testing an action."""
    if not inventory.is_fresh() or not 0 < inventory.captured_at <= time.time() or not window_scope:
        return None
    elements = tuple(element for element in inventory.elements if element.source == "accessibility")
    counts = Counter(
        (element.role, element.name, element.before[-size:] if size else ())
        for element in elements for size in range(min(8, len(element.before)) + 1)
    )
    controls = []
    unresolved = 0
    for element in elements:
        if element.in_view is False or not element.enabled or not element.interactable:
            continue
        numeric = element.kind in {"slide", "toggle"} and _DECIMAL.fullmatch(element.value.strip()) is not None
        if numeric_only and not numeric:
            continue
        if element.in_view is not True:
            unresolved += 1
            continue
        position_known = _screen_coordinate(element, "x") is not None
        if positions_only and not position_known:
            unresolved += 1
            continue
        if not all(text.strip() and len(text) <= 128 and text.isprintable() for text in (element.name, element.role)):
            unresolved += 1
            continue
        for size in range(min(8, len(element.before)) + 1):
            under = element.before[-size:] if size else ()
            if counts[element.role, element.name, under] == 1 and all(
                text.strip() and len(text) <= 128 and text.isprintable() for text in under
            ):
                break
        else:
            unresolved += 1
            continue
        properties = ["visible"]
        if position_known:
            properties.extend((*_POSITION_OFFSETS, "width", "height"))
        if numeric:
            properties.append("value")
        controls.append(ObservedWindowControl(
            WindowControlSelector(role=element.role, name=element.name, under=under), tuple(properties),
            element.kind if element.kind in {"press", "type", "choose", "toggle", "slide"} else "",
        ))
    selected = tuple(controls[:24])
    digest = canonical_request_hash({
        "surface": window_scope, "captured_at": inventory.captured_at,
        "controls": [asdict(control) for control in selected],
        "unresolved": unresolved, "omitted": len(controls) - len(selected),
    })
    return WindowControls(digest, selected, unresolved, len(controls) - len(selected))


def read_window_grounding(request: WindowGroundingRequest) -> WindowGrounding:
    """Use the accessibility tree of the named foreground window under screen policy."""
    expected_surface = request.expected_surface
    if expected_surface is None:
        reading = read_foreground_inventory(request.application, within_s=0.75)
    else:
        reading = read_foreground_inventory(
            request.application, within_s=0.75,
            admit_window=lambda identity, app, title:
            _measured_surface(app, title, canonical_request_hash(identity)) == expected_surface,
        )
    if reading.inventory is None or reading.window_identity is None:
        return WindowGrounding(reading.status, reading.reason)
    window_scope = canonical_request_hash(reading.window_identity)
    if (expected_surface is not None
            and _measured_surface(reading.inventory.app, reading.inventory.window, window_scope) != expected_surface):
        return WindowGrounding("window_changed", "The current window does not match the earlier reading.")
    if request.features is None:
        discovery = discover_window_controls(
            reading.inventory, window_scope=window_scope, numeric_only=request.discover_values,
            positions_only=request.discover_positions,
        )
        if discovery is None:
            return WindowGrounding("inventory_unavailable", "The window did not supply a fresh control reading.")
        observed = _read_discovered_features(reading.inventory, discovery, window_scope, request)
        if request.discover_values or request.discover_positions:
            return observed
        return replace(observed, status="controls_observed", reason="", discovery=discovery)
    labels = ({axis: _control_label(feature) for axis, feature in request.features.items()}
              if request.expected_surface is not None else None)
    measurement = measure_window(reading.inventory, request.features, sequence=time.monotonic_ns(), window_scope=window_scope)
    if measurement is None:
        return WindowGrounding("no_measurement", missing_axes=tuple(sorted(request.features)), feature_labels=labels,
                               region_status="unresolved" if request.outcome_region is not None else None,
                               region_axes=tuple(sorted(request.outcome_region or {})))
    scales = {axis: request.features[axis].scale or 1 for axis in measurement.measurements}
    missing = tuple(sorted(request.features.keys() - measurement.measurements.keys()))
    if request.outcome_region is not None:
        relation, axes = classify_measured_region(measurement.measurements, request.outcome_region)
        return WindowGrounding("region_unresolved" if relation == "unresolved" else "region_observed",
                               measurement=measurement, missing_axes=missing, feature_scales=scales,
                               feature_labels=labels, region_status=relation, region_axes=tuple(axes))
    if request.anchors is None:
        if missing:
            return WindowGrounding("measurement_partial", measurement=measurement, next_axis=missing[0],
                                   missing_axes=missing, feature_scales=scales, feature_labels=labels)
        return WindowGrounding("measurement_observed", measurement=measurement,
                               feature_scales=scales, feature_labels=labels)
    anchor, candidates = match_measured_anchors(request.anchors, measurement.measurements)
    if anchor is not None:
        return WindowGrounding("grounded", measurement=measurement, anchor=anchor, candidates=(anchor,),
                               missing_axes=missing, feature_scales=scales, feature_labels=labels)
    axes, next_measurement = distinguish_anchors(request.anchors, measurement.measurements, candidates)
    return WindowGrounding("anchor_unresolved", measurement=measurement, candidates=tuple(candidates),
                           next_axis=next_measurement["axis"] if next_measurement else next(iter(axes), None),
                           next_measurement=next_measurement, missing_axes=missing,
                           feature_scales=scales, feature_labels=labels)


def _read_discovered_features(
    inventory: ElementInventory, discovery: WindowControls, window_scope: str, request: WindowGroundingRequest,
) -> WindowGrounding:
    if request.discover_positions:
        properties, description = ("x", "y"), "control coordinates"
    elif request.discover_values:
        properties, description = ("value",), "numeric controls"
    else:
        properties, description = ("visible",), "visible controls"
    required_properties = set(properties)
    features_by_control = {}
    for control in discovery.controls:
        if not required_properties.issubset(control.properties):
            continue
        selector = control.selector
        element = _unique_control(inventory.elements, selector)
        if element is None:
            continue
        context = _visible_control_context(element)
        identity = canonical_request_hash({**asdict(selector), "visible_control_context": context})
        features = {}
        for prop in properties:
            if prop == "visible":
                value = Fraction(1)
            elif prop == "value":
                value = Fraction(element.value.strip())
            else:
                value = _screen_coordinate(element, prop)
            if value is None:
                break
            # Keep a pair together. The same selectors, units and scales are
            # preserved on the repeat request when the window is observed again.
            scale = request.value_scale if request.value_scale is not None else value.denominator
            axis = identity
            if request.discover_positions:
                magnitude = max(1, math.ceil(abs(value)))
                scale = max(1, min(scale, 10**16, ((1 << 63) - 1) // magnitude))
                axis = canonical_request_hash({"control": identity, "property": prop})
            features[axis] = WindowMeasurement(
                role=selector.role, name=selector.name, under=selector.under, property=prop,
                scale=scale if scale > 1 or request.value_scale is not None else None,
                visible_control_context=context,
            )
        if len(features) == len(properties):
            features_by_control[identity] = features
    selected = {}
    for identity in sorted(features_by_control)[:16 // len(properties)]:
        selected.update(features_by_control[identity])
    if not selected:
        return WindowGrounding("no_measurement", f"The window supplied no uniquely identifiable {description}.")
    measurement = measure_window(inventory, selected, sequence=time.monotonic_ns(), window_scope=window_scope)
    if measurement is None:
        return WindowGrounding("no_measurement", "The discovered controls supplied no readings within the supported bounds.")
    unread = sum(len(features) for features in features_by_control.values()) - len(measurement.measurements)
    reason = f"{unread} discovered measurements were outside the measurement limits." if unread else ""
    if discovery.omitted_controls or discovery.unresolved_controls:
        reason += (" " if reason else "") + "Some controls were outside the report, had unverified visibility, or could not be identified uniquely."
    status = "discovered_values_partial" if reason else "discovered_values"
    return WindowGrounding(status, reason, measurement=measurement,
                           feature_labels={axis: _control_label(selected[axis]) for axis in measurement.measurements},
                           feature_scales={identity: selected[identity].scale or 1 for identity in measurement.measurements},
                           repeat_request=WindowGroundingRequest(
                               schema=request.version, application=request.application,
                               features=selected, expected_surface=measurement.surface,
                           ))
