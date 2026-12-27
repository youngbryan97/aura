"""Exact values shared only by explicitly linked, registered pure computations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, get_args, get_origin

from core.agency.task_result_bindings import ResultPort, registered_result_port

_NUMERIC = (int, bool, float)
_MAX_VALUES = 64
CalculationOutput = str | tuple[str, ...]


def calculation_output_names(output: CalculationOutput) -> tuple[str, ...]:
    if isinstance(output, str):
        return (output,) if output else ()
    return output


def calculation_result_text(values: Mapping[str, Any]) -> str:
    if len(values) == 1:
        return str(next(iter(values.values())))
    return "\n".join(f"{name}: {values[name]}" for name in sorted(values))


def calculation_type(annotation: Any) -> Any:
    if annotation in _NUMERIC:
        return annotation
    args = get_args(annotation)
    if get_origin(annotation) is list and len(args) == 1 and args[0] in _NUMERIC:
        return list[args[0]]
    raise ValueError("A calculation requires a numeric or Boolean scalar or homogeneous list.")


def calculation_input(registration: Any, name: str) -> Any:
    from core.cognition.invoking_herself import form_of

    form = form_of(registration)
    if form is None or name not in form.model_fields:
        raise ValueError("The receiving calculation no longer declares this input.")
    return calculation_type(form.model_fields[name].annotation)


def checked_value(annotation: Any, value: Any) -> Any:
    """Check before validation can promote integers to floats. Never alias a producer's list."""
    kind = calculation_type(annotation)
    series = get_origin(kind) is list
    if series and (type(value) is not list or len(value) > _MAX_VALUES):
        raise ValueError("The result needs a bounded list.")
    item = get_args(kind)[0] if series else kind
    values = value if series else (value,)
    if any(type(v) is not item or (item is float and not math.isfinite(v)) for v in values):
        raise ValueError("The result does not contain exactly the declared value type.")
    return list(values) if series else value


@dataclass(frozen=True, slots=True)
class _Series:
    name: str
    annotation: Any

    def __call__(self, result: Any) -> list:
        if (not isinstance(result, Mapping) or result.get("ok") is not True
                or result.get(f"{self.name}_truncated") or result.get("truncated")):
            raise ValueError("The producer did not return a complete series.")
        return checked_value(self.annotation, result.get(self.name))


def calculation_port(registration: Any, name: str) -> ResultPort:
    from core.cognition.invoking_herself import result_form_of

    form = result_form_of(registration)
    if form is None or name not in form.model_fields:
        raise ValueError("The producing calculation no longer declares this output.")
    kind = calculation_type(form.model_fields[name].annotation)
    if kind in _NUMERIC:
        return registered_result_port(registration, name)
    return ResultPort(kind, _Series(name, kind), contract_version=f"calculation-series-v1:{name}")
