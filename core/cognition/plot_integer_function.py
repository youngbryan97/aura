"""Sample a declared integer function using the same metered program as the Floor."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, ConfigDict, Field

_FUNCTION_PLOT = re.compile(
    r"plot\s+(?P<expression>.+?)\s+for\s+(?P<variable>[A-Za-z][A-Za-z0-9_]*)\s+in\s+"
    r"\[\s*(?P<lower>[+-]?[0-9]{1,16})\s*,\s*(?P<upper>[+-]?[0-9]{1,16})\s*\]",
    re.IGNORECASE,
)


class IntegerFunctionPlot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    expression: str = Field(min_length=1, max_length=512)
    variable: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,24}$")
    lower: int = Field(gt=-(1 << 53), lt=1 << 53)
    upper: int = Field(gt=-(1 << 53), lt=1 << 53)


def read_written_plot(said: str) -> str | None:
    """Bind the whole request as written notation and leave prose to chat."""
    if len(said) > 600 or (match := _FUNCTION_PLOT.fullmatch(said.strip().removesuffix("?"))) is None:
        return None
    expression, variable = match["expression"], match["variable"]
    if (len(variable) > 25 or len(expression) > 512
            or not re.fullmatch(r"[\w \t()+*/^%−÷×-]+", expression)):
        return None
    return json.dumps({"schema": "aura.native_problem.v1", "backend": "integer function plot", "inputs": {
        "expression": expression, "variable": variable,
        "lower": int(match["lower"]), "upper": int(match["upper"]),
    }})


def sample_integer_function(spec: IntegerFunctionPlot) -> tuple[str, dict]:
    from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck, _Meter, run
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    source = spec.expression.strip().translate(str.maketrans("−÷×", "-/*")).replace("^", "**")
    if spec.lower > spec.upper:
        raise ValueError("the plot needs an increasing interval")
    program = compile_open_integer_expression(source, scope=(spec.variable,))
    if program is None:
        raise ValueError("the expression must use the declared variable and integer arithmetic")
    count = spec.upper - spec.lower + 1
    stride = min(count, 96)
    choices = (range(spec.lower, spec.upper + 1) if stride == count else
               (spec.lower + (count - 1) * index // (stride - 1) for index in range(stride)))
    meter = _Meter(80_000, integer_bits=4096)
    points: list[list[int]] = []
    missing: list[int] = []
    for value in choices:
        try:
            output = run(program.code, (value,), meter=meter)
        except Stuck:
            missing.append(value)
            continue
        except (OutOfFuel, FloorResourceLimit):
            return "The plot reached its calculation budget.", {"status": "unresolved"}
        if type(output) is not int or abs(output).bit_length() > 53:
            return "The result exceeds the coordinate range of this chart.", {"status": "unresolved"}
        points.append([value, output])
    if not points:
        return "The expression is undefined at every sampled input.", {"status": "unresolved"}
    scope = (
        "Every integer input in the supplied interval was tried." if count == stride
        else f"Showing {stride} evenly spaced integer inputs, including both ends of the interval."
    )
    if missing:
        scope += f" The expression was undefined at {len(missing)} of the tried inputs."
    return scope, {"status": "proved", "points": points, "undefined_inputs": missing, "interval_size": count,
                   "sampled_inputs": stride}
