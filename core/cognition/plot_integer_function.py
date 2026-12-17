"""Sample a declared integer function using the same metered program as the Floor."""

from __future__ import annotations

import json
import re
from itertools import pairwise, product
from math import prod

from pydantic import BaseModel, ConfigDict, Field

_VARIABLE = r"[A-Za-z][A-Za-z0-9_]{0,24}"
_INTEGER = r"[+-]?[0-9]{1,16}"


def _axis_pattern(suffix: str = "") -> str:
    return (
        rf"(?P<variable{suffix}>{_VARIABLE})\s+in\s+"
        rf"\[\s*(?P<lower{suffix}>{_INTEGER})\s*,\s*(?P<upper{suffix}>{_INTEGER})\s*\]"
    )


_FUNCTION_PLOT = re.compile(
    rf"plot\s+(?P<expression>[^\r\n]+?)\s+for\s+{_axis_pattern()}"
    rf"(?:\s+and\s+{_axis_pattern('_second')})?",
    re.IGNORECASE,
)


class IntegerPlotAxis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    variable: str = Field(pattern=rf"^{_VARIABLE}$")
    lower: int = Field(gt=-(1 << 53), lt=1 << 53)
    upper: int = Field(gt=-(1 << 53), lt=1 << 53)

    @property
    def size(self) -> int:
        return self.upper - self.lower + 1

    def samples(self, limit: int) -> range | tuple[int, ...]:
        if self.size <= limit:
            return range(self.lower, self.upper + 1)
        return tuple(self.lower + (self.size - 1) * index // (limit - 1) for index in range(limit))


class IntegerFunctionPlot(IntegerPlotAxis):
    expression: str = Field(min_length=1, max_length=512)
    second_axis: IntegerPlotAxis | None = None

    @property
    def axes(self) -> tuple[IntegerPlotAxis, ...]:
        return (self,) if self.second_axis is None else (self, self.second_axis)


def read_written_plot(said: str) -> str | None:
    """Bind the whole request as written notation and leave prose to chat."""
    if len(said) > 700 or (match := _FUNCTION_PLOT.fullmatch(said.strip().removesuffix("?"))) is None:
        return None
    expression = match["expression"]
    if len(expression) > 512 or not re.fullmatch(r"[\w \t()+*/^%−÷×-]+", expression):
        return None
    inputs: dict[str, object] = {
        "expression": expression, "variable": match["variable"],
        "lower": int(match["lower"]), "upper": int(match["upper"]),
    }
    if match["variable_second"] is not None:
        inputs["second_axis"] = {
            "variable": match["variable_second"],
            "lower": int(match["lower_second"]), "upper": int(match["upper_second"]),
        }
    return json.dumps({"schema": "aura.native_problem.v1", "backend": "integer function plot", "inputs": inputs})


def _sample_grid_faces(choices: tuple, points: list[list[int]]) -> list[list[int]]:
    """Join only adjacent sampled cells whose four corners are defined."""
    if len(choices) != 2:
        return []
    index = {(x, y): offset for offset, (x, y, _value) in enumerate(points)}
    faces = []
    for left, right in pairwise(choices[0]):
        for bottom, top in pairwise(choices[1]):
            corners = ((left, bottom), (right, bottom), (right, top), (left, top))
            if all(corner in index for corner in corners):
                a, b, c, d = (index[corner] for corner in corners)
                faces.extend(([a, b, c], [a, c, d]))
    return faces


def sample_integer_function(spec: IntegerFunctionPlot) -> tuple[str, dict]:
    from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck, _Meter, run
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    source = spec.expression.strip().translate(str.maketrans("−÷×", "-/*")).replace("^", "**")
    axes = spec.axes
    if any(axis.size < 1 for axis in axes):
        raise ValueError("Each plot axis needs an increasing interval.")
    variables = tuple(axis.variable for axis in axes)
    if len(set(variables)) != len(variables):
        raise ValueError("Each plot axis needs a distinct variable.")
    program = compile_open_integer_expression(source, scope=variables)
    if program is None:
        raise ValueError("The expression must use the declared variables and integer arithmetic.")
    count = prod(axis.size for axis in axes)
    choices = tuple(axis.samples(96 if len(axes) == 1 else 10) for axis in axes)
    sampled = prod(len(axis_samples) for axis_samples in choices)
    meter = _Meter(80_000, integer_bits=4096)
    points: list[list[int]] = []
    missing: list[int | list[int]] = []
    for inputs in product(*choices):
        try:
            # Floor addresses the last declared variable at lexical index zero.
            output = run(program.code, inputs[::-1], meter=meter)
        except Stuck:
            missing.append(inputs[0] if len(inputs) == 1 else list(inputs))
            continue
        except (OutOfFuel, FloorResourceLimit):
            return "The plot reached its calculation budget.", {"status": "unresolved"}
        if type(output) is not int or abs(output).bit_length() > 53:
            return "The result exceeds the coordinate range of this chart.", {"status": "unresolved"}
        points.append([*inputs, output])
    if not points:
        return "The expression is undefined at every sampled input.", {"status": "unresolved"}
    if len(axes) == 2:
        scope = (
            "Every integer coordinate pair in the supplied rectangle was tried." if count == sampled
            else f"Showing {sampled} coordinate pairs on a sampled integer grid, including the corners."
        )
    else:
        scope = (
            "Every integer input in the supplied interval was tried." if count == sampled
            else f"Showing {sampled} evenly spaced integer inputs, including both ends of the interval."
        )
    if missing:
        scope += f" The expression was undefined at {len(missing)} of the tried inputs."
    receipt = {"status": "proved", "points": points, "undefined_inputs": missing, "interval_size": count,
               "sampled_inputs": sampled}
    if faces := _sample_grid_faces(choices, points):
        receipt["sample_faces"] = faces
    return scope, receipt
