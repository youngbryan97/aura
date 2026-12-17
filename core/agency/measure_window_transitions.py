"""Measure accessibility state without granting an action against a window."""
from __future__ import annotations

import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from core.cognition.grounded_finite_trace import CapturedMeasurement
from core.perception.element_inventory import ElementInventory
from core.runtime.chat_delivery_journal import canonical_request_hash

_INTEGER = re.compile(r"[+-]?[0-9]{1,19}(?:\.0{1,16})?")


@dataclass(frozen=True, slots=True)
class WindowMeasurement:
    role: str
    name: str
    property: Literal["value", "visible"] = "value"
    under: tuple[str, ...] = ()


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
            value = int(element.in_view) if type(element.in_view) is bool else None
        elif feature.property == "value":
            raw = element.value.strip()
            value = int(raw.partition(".")[0]) if element.kind in {"slide", "toggle"} and _INTEGER.fullmatch(raw) else None
            if value is not None and not -(1 << 63) <= value < 1 << 63:
                value = None
        else:
            raise ValueError("the window measurement asks for an unsupported property")
        if value is not None:
            readings[axis] = [value, value]
            witnesses[axis] = element.element_id
    if not readings:
        return None
    return CapturedMeasurement(
        surface=canonical_request_hash({"scope": window_scope, "app": inventory.app, "window": inventory.window}),
        epoch=canonical_request_hash({axis: {"role": f.role, "name": f.name, "under": f.under, "property": f.property}
                                      for axis, f in features.items()}),
        sequence=sequence,
        capture_sha256=canonical_request_hash({"at": inventory.captured_at, "elements": witnesses, "observed": readings}),
        measurements=readings,
    )
