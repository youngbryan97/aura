"""What a formula says of itself: the bounds of a quantity, and a versioned model with its units, premises and reference.

A list of reviewed formulas needs nothing of her besides this and the units they are measured in.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

from core.engineering.units import DIMENSIONLESS, Dimension, DimensionError, rational_unit_scale


def _sha(value: dict[str, Any]) -> Any:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                  allow_nan=False).encode()).hexdigest()


def _rational(value: Any) -> Any:
    if type(value) not in {int, float, str, Fraction} or isinstance(value, bool):
        raise ValueError("quantity bounds must be finite rational numbers")
    if type(value) is float and not math.isfinite(value):
        raise ValueError("quantity bounds must be finite rational numbers")
    if isinstance(value, str):
        if len(value) > 2048:
            raise ValueError("quantity arithmetic exceeds the declared size bound")
        if "e" in value.lower():
            try:
                magnitude = Decimal(value)
            except InvalidOperation as exc:
                raise ValueError("quantity bounds must be finite rational numbers") from exc
            if not magnitude.is_finite() or abs(magnitude.as_tuple().exponent) > 4096:
                raise ValueError("quantity arithmetic exceeds the declared size bound")
    result = Fraction(str(value)) if type(value) is float else Fraction(value)
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 4096:
        raise ValueError("quantity arithmetic exceeds the declared size bound")
    return result


@dataclass(frozen=True, slots=True)
class QuantityBounds:
    """An enclosing rational interval in SI units, with the shared SI dimensions."""

    lower: Fraction
    upper: Fraction
    dimension: Dimension = DIMENSIONLESS

    def __post_init__(self) -> None:
        object.__setattr__(self, "lower", _rational(self.lower))
        object.__setattr__(self, "upper", _rational(self.upper))
        if self.lower > self.upper or not isinstance(self.dimension, Dimension):
            raise ValueError("quantity bounds or dimensions are invalid")

    @classmethod
    def of(
        cls, lower: int | float | str | Fraction, upper: int | float | str | Fraction | None = None, unit: str = "count",
    ) -> QuantityBounds:
        scale, dimension = rational_unit_scale(unit)
        return cls(_rational(lower) * scale,
                   _rational(lower if upper is None else upper) * scale, dimension)

    def to_dict(self) -> dict[str, Any]:
        return {"lower": str(self.lower), "upper": str(self.upper),
                "si_dimension": [str(value) for value in self.dimension.exponents]}

    def __add__(self, other: Any) -> Any:
        if self.dimension != other.dimension:
            raise DimensionError("computed sum has incompatible dimensions")
        return QuantityBounds(self.lower + other.lower, self.upper + other.upper, self.dimension)

    def __neg__(self) -> Any:
        return QuantityBounds(-self.upper, -self.lower, self.dimension)

    def __sub__(self, other: Any) -> Any:
        return self + -other

    def __mul__(self, other: Any) -> Any:
        products = [left * right for left in (self.lower, self.upper)
                    for right in (other.lower, other.upper)]
        return QuantityBounds(min(products), max(products), self.dimension * other.dimension)

    def __truediv__(self, other: Any) -> Any:
        if other.lower <= 0 <= other.upper:
            raise ValueError("division interval includes zero; consequence is unproved")
        reciprocal = QuantityBounds(1 / other.upper, 1 / other.lower,
                                    DIMENSIONLESS / other.dimension)
        return self * reciprocal

    def __pow__(self, power: Any) -> Any:
        if type(power) is not int or not -4 <= power <= 4:
            raise ValueError("computed power exceeds the declared expression grammar")
        if power < 0:
            return QuantityBounds.of(1) / self ** -power
        values = [self.lower ** power, self.upper ** power]
        if power > 0 and power % 2 == 0 and self.lower <= 0 <= self.upper:
            values.append(Fraction(0))
        return QuantityBounds(min(values), max(values), self.dimension ** power)


def _expression_dimension(text: Any, units: dict[str, Any]) -> Any:
    tree = ast.parse(text, mode="eval")
    if len(tuple(ast.walk(tree))) > 128:
        raise ValueError("computed expression exceeds its node bound")

    def walk(node: Any) -> Any:
        if isinstance(node, ast.Name):
            if node.id not in units:
                raise ValueError("computed expression names an undeclared input")
            return rational_unit_scale(units[node.id])[1]
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            value = ast.get_source_segment(text, node) if isinstance(node.value, float) else node.value
            _rational(value)
            return DIMENSIONLESS
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return walk(node.operand)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
                power = node.right.value
                QuantityBounds.of(1) ** power
                return walk(node.left) ** power
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if left != right:
                    raise DimensionError("computed expression combines incompatible dimensions")
                return left
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError("computed expression contains an unsupported operation")
    return walk(tree.body)


@dataclass(frozen=True, slots=True)
class ComputationModel:
    """A versioned formula; model validity is an explicit premise, never a default."""

    identity: str
    field: str
    inputs: tuple[tuple[str, str], ...]
    output_unit: str
    expression: str
    assumptions: tuple[str, ...]
    reference: str
    nonnegative: tuple[str, ...] = ()
    positive: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (any(not isinstance(value, str) or not value.strip()
                for value in (self.identity, self.field, self.reference, self.output_unit, self.expression))
                or not isinstance(self.inputs, tuple) or len(self.inputs) > 64
                or any(not isinstance(pair, tuple) or len(pair) != 2
                    or any(not isinstance(value, str) or not value for value in pair)
                    for pair in self.inputs)
                or any(not isinstance(items, tuple) or any(not isinstance(value, str) or not value
                    for value in items) for items in (self.assumptions, self.nonnegative, self.positive))):
            raise ValueError("computed model declaration must be immutable named data")
        names = tuple(name for name, _unit in self.inputs)
        if (not self.identity or not self.field or not self.reference or not self.inputs
                or len(names) != len(set(names)) or len(self.expression) > 1024
                or len(set(self.assumptions)) != len(self.assumptions)
                or not set((*self.nonnegative, *self.positive)) <= set(names)):
            raise ValueError("computed model declaration is invalid")
        # Declaration checks must not assume arbitrary numeric inputs are valid.
        if _expression_dimension(self.expression, dict(self.inputs)) != rational_unit_scale(self.output_unit)[1]:
            raise DimensionError("computed model output dimension differs")

    @property
    def identity_sha256(self) -> Any:
        return _sha({name: getattr(self, name) for name in self.__dataclass_fields__})
