"""Calculate scoped consequences without upgrading assumptions into observations."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Literal

from core.engineering.units import DIMENSIONLESS, Dimension, DimensionError, rational_unit_scale
from core.verify.invariants import invariant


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


@dataclass(frozen=True, slots=True)
class ScopedPremise:
    """A caller-identified observation, given, estimate, or hypothetical premise."""

    identity: str
    scope: str
    value: QuantityBounds | bool
    origin: str
    ref: str
    kind: str = "given"
    proposition: str = ""
    valid_from: float | None = None
    valid_until: float | None = None
    dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (any(not isinstance(value, str) or not value.strip()
                for value in (self.identity, self.scope, self.origin, self.ref))
                or not isinstance(self.value, QuantityBounds) and type(self.value) is not bool
                or self.kind not in {"given", "measurement", "estimate", "assumption"}
                or not isinstance(self.proposition, str)
                or type(self.value) is bool and not self.proposition
                or not isinstance(self.dependencies, tuple)
                or len(set(self.dependencies)) != len(self.dependencies)
                or any(not isinstance(item, str) or not item for item in self.dependencies)):
            raise ValueError("computed knowledge premise lacks scope or provenance")
        for timestamp in (self.valid_from, self.valid_until):
            if timestamp is not None and (type(timestamp) not in {int, float}
                                         or not math.isfinite(timestamp)):
                raise ValueError("premise validity requires finite timestamps")
        if (self.valid_from is not None and self.valid_until is not None
                and self.valid_from > self.valid_until):
            raise ValueError("premise validity interval is reversed")

    def to_dict(self) -> dict[str, Any]:
        return {"identity": self.identity, "scope": self.scope, "origin": self.origin,
                "ref": self.ref, "kind": self.kind, "proposition": self.proposition,
                "value": self.value.to_dict() if isinstance(self.value, QuantityBounds) else self.value,
                "valid_from": self.valid_from, "valid_until": self.valid_until,
                "dependencies": self.dependencies}


@dataclass(frozen=True, slots=True)
class KnowledgeContext:
    scope: str
    now: float
    premises: tuple[ScopedPremise, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.scope, str) or not self.scope
                or type(self.now) not in {int, float} or not math.isfinite(self.now)
                or not isinstance(self.premises, tuple) or len(self.premises) > 256
                or any(not isinstance(item, ScopedPremise) for item in self.premises)
                or len({item.identity for item in self.premises}) != len(self.premises)):
            raise ValueError("computed knowledge context is invalid or repeats a premise")

    def premise(self, identity: Any) -> Any:
        item = next((item for item in self.premises if item.identity == identity), None)
        if (item is None or item.scope != self.scope
                or item.valid_from is not None and self.now < item.valid_from
                or item.valid_until is not None and self.now > item.valid_until):
            raise ValueError("computed knowledge premise is absent, stale, or in another scope")
        return item

    def to_dict(self) -> dict[str, Any]:
        return {"scope": self.scope, "now": self.now,
                "premises": [item.to_dict() for item in self.premises]}


@dataclass(frozen=True, slots=True)
class _QuantityEvaluation:
    bounds: QuantityBounds
    axes: frozenset[str] = frozenset()
    attained: bool = True


def _evaluate_expression(
    text: str, values: Mapping[str, QuantityBounds], bindings: Mapping[str, str] | None = None,
) -> _QuantityEvaluation:
    """Evaluate one box, reusing premises when multiple expressions name the same input."""
    from core.reasoning.linear_arithmetic import linear_form

    tree = ast.parse(text, mode="eval")
    if len(tuple(ast.walk(tree))) > 128:
        raise ValueError("computed expression exceeds its node bound")
    axes = {name: bindings[name] if bindings is not None else name for name in values}
    quantities = {axes[name]: value for name, value in values.items()}

    def affine_terms(node: ast.AST) -> tuple[dict[str, Fraction], Fraction] | None:
        source = ast.get_source_segment(text, node)
        if source is None:
            return None
        try:
            coefficients, constant = linear_form(source)
        except (SyntaxError, ValueError):
            return None
        weights: dict[str, Fraction] = {}
        for name, weight in coefficients.items():
            identity = axes[name]
            bounds = quantities[identity]
            if bounds.lower == bounds.upper:
                constant += weight * bounds.lower
            else:
                weights[identity] = weights.get(identity, Fraction(0)) + weight
        return {identity: weight for identity, weight in weights.items() if weight}, constant

    def affine(node: ast.AST, dimension: Dimension) -> _QuantityEvaluation | None:
        if (terms := affine_terms(node)) is None:
            return None
        weights, constant = terms
        low = high = constant
        for identity, weight in weights.items():
            bounds = quantities[identity]
            ends = weight * bounds.lower, weight * bounds.upper
            low += min(ends)
            high += max(ends)
        return _QuantityEvaluation(QuantityBounds(low, high, dimension), frozenset(weights))

    def quadratic_product(node: ast.BinOp, axis: str, dimension: Dimension) -> _QuantityEvaluation | None:
        left, right = affine_terms(node.left), affine_terms(node.right)
        if left is None or right is None:
            return None
        first, a = left
        second, b = right
        if set(first) != {axis} or set(second) != {axis}:
            return None
        m, n = first[axis], second[axis]
        quadratic, linear = m * n, m * b + n * a
        interval = quantities[axis]
        vertex = -linear / (2 * quadratic)
        points = [interval.lower, interval.upper]
        if interval.lower < vertex < interval.upper:
            points.append(vertex)
        values = [(quadratic * point + linear) * point + a * b for point in points]
        return _QuantityEvaluation(QuantityBounds(min(values), max(values), dimension), frozenset((axis,)))

    def walk(node: ast.AST) -> _QuantityEvaluation:
        if isinstance(node, ast.Name):
            bounds = values[node.id]
            varying = frozenset({axes[node.id]}) if bounds.lower != bounds.upper else frozenset()
            return _QuantityEvaluation(bounds, varying)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            value = ast.get_source_segment(text, node) if isinstance(node.value, float) else node.value
            return _QuantityEvaluation(QuantityBounds.of(value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            part = walk(node.operand)
            return _QuantityEvaluation(-part.bounds, part.axes, part.attained)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
                part = walk(node.left)
                bounds = part.bounds ** node.right.value
                return (_QuantityEvaluation(bounds) if bounds.lower == bounds.upper
                        else _QuantityEvaluation(bounds, part.axes, part.attained))
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                bounds = left.bounds + right.bounds
            elif isinstance(node.op, ast.Sub):
                bounds = left.bounds - right.bounds
            elif isinstance(node.op, ast.Mult):
                bounds = left.bounds * right.bounds
            elif isinstance(node.op, ast.Div):
                bounds = left.bounds / right.bounds
            else:
                raise ValueError("computed expression contains an unsupported operation")
            if bounds.lower == bounds.upper:
                return _QuantityEvaluation(bounds)
            shared = left.axes & right.axes
            optimized = affine(node, bounds.dimension) if shared else None
            if isinstance(node.op, ast.Mult) and len(shared) == len(left.axes | right.axes) == 1:
                optimized = quadratic_product(node, next(iter(shared)), bounds.dimension)
            if optimized is not None:
                if not bounds.lower <= optimized.bounds.lower <= optimized.bounds.upper <= bounds.upper:
                    raise ValueError("exact result contradicts interval evaluation")
                return optimized
            return _QuantityEvaluation(bounds, left.axes | right.axes,
                                       left.attained and right.attained and not shared)
        raise ValueError("computed expression contains an unsupported operation")
    return walk(tree.body)


def _expression(text: str, values: Mapping[str, QuantityBounds]) -> QuantityBounds:
    """Read the ordinary interval result for arithmetic replay callers."""
    return _evaluate_expression(text, values).bounds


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


def premise_closure(context: KnowledgeContext, identities: tuple[Any, ...]) -> Any:
    """A derived value keeps the freshness and uncertainty of all its ancestors."""
    checked, active = {}, set()

    def visit(identity: Any) -> None:
        if identity in active:
            raise ValueError("computed knowledge premise dependencies are cyclic")
        if identity in checked:
            return
        item = context.premise(identity)
        active.add(identity)
        for ancestor in item.dependencies:
            visit(ancestor)
        active.remove(identity)
        checked[identity] = item
    for identity in identities:
        visit(identity)
    return checked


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


@dataclass(frozen=True, slots=True)
class ComputationRequest:
    identity: str
    model: ComputationModel
    bindings: tuple[tuple[str, str], ...]
    assumption_bindings: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if (not isinstance(self.identity, str) or not self.identity
                or not isinstance(self.model, ComputationModel)
                or any(not isinstance(rows, tuple) or any(not isinstance(row, tuple)
                    or len(row) != 2 or any(not isinstance(value, str) or not value for value in row)
                    for row in rows) for rows in (self.bindings, self.assumption_bindings))):
            raise ValueError("computation request lacks a model or named premise bindings")


@dataclass(frozen=True, slots=True)
class ComputedKnowledge:
    request: ComputationRequest
    context: KnowledgeContext
    result: QuantityBounds
    premise_ids: tuple[str, ...]
    hard_constraint: bool
    exact_on_input_box: bool

    def to_dict(self) -> dict[str, Any]:
        body = {"schema": "aura.computed_knowledge.v1", "identity": self.request.identity,
                "scope": self.context.scope, "context_sha256": _sha(self.context.to_dict()),
                "model_sha256": self.request.model.identity_sha256,
                "model": self.request.model.identity, "reference": self.request.model.reference,
                "bindings": self.request.bindings, "assumption_bindings": self.request.assumption_bindings,
                "premise_ids": self.premise_ids, "result": self.result.to_dict(),
                "hard_constraint": self.hard_constraint, "exact_on_input_box": self.exact_on_input_box,
                "claim": "enclosing_consequence_conditional_on_scoped_premises_and_model",
                "source_interpretation_proven": False, "general_transfer_proven": False}
        return {**body, "receipt_sha256": _sha(body)}


QuantityRelation = Literal["<", "<=", "=", "!=", ">=", ">"]
_SATISFYING_ORDERS: dict[QuantityRelation, frozenset[int]] = {
    "<": frozenset({-1}), "<=": frozenset({-1, 0}), "=": frozenset({0}),
    "!=": frozenset({-1, 1}), ">=": frozenset({0, 1}), ">": frozenset({1}),
}


def check_quantity_guarantee(
    knowledge: ComputedKnowledge, relation: QuantityRelation, threshold: QuantityBounds,
) -> dict[str, Any]:
    """Check a universal comparison over the computed model and its supplied premises."""
    knowledge = verify_computed_knowledge(knowledge, scope=knowledge.context.scope, now=knowledge.context.now)
    if threshold.dimension != knowledge.result.dimension or threshold.lower != threshold.upper:
        raise DimensionError("quantity guarantee requires a point in the result's dimension")
    holds = _SATISFYING_ORDERS[relation]
    target = threshold.lower
    low, high = knowledge.result.lower, knowledge.result.upper
    possible = set()
    if low < target:
        possible.add(-1)
    if low <= target <= high:
        possible.add(0)
    if high > target:
        possible.add(1)

    witness = None
    if possible <= holds:
        status, basis = "proved", "enclosure_satisfies"
    elif possible.isdisjoint(holds):
        status, basis = "refuted", "enclosure_excludes"
    else:
        status, basis = "unresolved", "enclosure_overlaps"
        if knowledge.exact_on_input_box:
            for endpoint in (low, high):
                relative_order = (endpoint > target) - (endpoint < target)
                if relative_order not in holds:
                    status, basis = "refuted", "attained_endpoint"
                    witness = str(endpoint)
                    break
    return {
        "schema": "aura.quantity_guarantee.v1",
        "status": status,
        "basis": basis,
        "relation": relation,
        "threshold": threshold.to_dict(),
        "counterexample_output_si": witness,
        "computation_receipt_sha256": knowledge.to_dict()["receipt_sha256"],
    }


def compute_knowledge(request: ComputationRequest, context: KnowledgeContext) -> ComputedKnowledge:
    """Execute bounded arithmetic and retain every input and applicability premise."""
    if not isinstance(request, ComputationRequest) or not request.identity:
        raise ValueError("computed knowledge requires an identified request")
    model = request.model
    bindings, guards = dict(request.bindings), dict(request.assumption_bindings)
    if (len(bindings) != len(request.bindings) or len(guards) != len(request.assumption_bindings)
            or set(bindings) != {name for name, _unit in model.inputs}
            or set(guards) != set(model.assumptions)):
        raise ValueError("computed knowledge bindings or model assumptions are incomplete")
    premises = premise_closure(context, (*bindings.values(), *guards.values()))
    used = tuple(sorted(premises))
    for proposition, identity in guards.items():
        item = premises[identity]
        if item.proposition != proposition or item.value is not True:
            raise ValueError("computed model applicability is contradicted or unestablished")
        for peer in context.premises:
            if (peer.scope == context.scope and peer.proposition == proposition and peer.value is False
                    and peer.kind in {"given", "measurement"}
                    and (peer.valid_from is None or context.now >= peer.valid_from)
                    and (peer.valid_until is None or context.now <= peer.valid_until)):
                raise ValueError("computed model applicability has contradictory evidence")
    values = {}
    for name, unit in model.inputs:
        value = premises[bindings[name]].value
        if not isinstance(value, QuantityBounds) or value.dimension != rational_unit_scale(unit)[1]:
            raise DimensionError("computed input differs from the required quantity dimension")
        if (name in model.nonnegative and value.lower < 0
                or name in model.positive and value.lower <= 0):
            raise ValueError("computed inputs extend outside the model's declared domain")
        values[name] = value
    evaluation = _evaluate_expression(model.expression, values, bindings)
    if evaluation.bounds.dimension != rational_unit_scale(model.output_unit)[1]:
        raise DimensionError("computed consequence lost the model's dimensions")
    # A derived interval can enclose unattainable values or share an input
    # with another operand. Only the enclosure survives without its producer.
    point_result = evaluation.bounds.lower == evaluation.bounds.upper
    measured_inputs = all(
        value.lower == value.upper or not premises[bindings[name]].dependencies
        for name, value in values.items()
    )
    return ComputedKnowledge(request, context, evaluation.bounds, used,
                             all(item.kind in {"given", "measurement"} for item in premises.values()),
                             evaluation.attained and (point_result or measured_inputs))


def verify_computed_knowledge(knowledge: ComputedKnowledge, *, scope: str, now: float) -> Any:
    """Recompute the consequence and recheck scope and time before selection."""
    if not isinstance(knowledge, ComputedKnowledge) or knowledge.context.scope != scope:
        raise ValueError("computed consequence belongs to another problem")
    refreshed = KnowledgeContext(scope, now, knowledge.context.premises)
    replay = compute_knowledge(knowledge.request, refreshed)
    if (replay.result != knowledge.result or replay.premise_ids != knowledge.premise_ids
            or replay.hard_constraint != knowledge.hard_constraint
            or replay.exact_on_input_box != knowledge.exact_on_input_box):
        raise ValueError("computed consequence differs from arithmetic replay")
    return replay


async def compute_knowledge_batch(requests: tuple[Any, ...], context: Any) -> Any:
    """Move independent calculation cells off the live loop; preserve request order."""
    from core.runtime.executors import off_the_loop
    requests = tuple(requests)
    if (not requests or len(requests) > 128
            or len({request.identity for request in requests}) != len(requests)):
        raise ValueError("computed batch is empty, excessive, or repeats a cell")
    return await off_the_loop(lambda: tuple(compute_knowledge(request, context) for request in requests))


def estimated_computation_receipt() -> dict[str, Any]:
    """Replay the same estimate for invariant and organism checks."""
    context = KnowledgeContext("request", 0., (
        ScopedPremise("speed", "request", QuantityBounds.of(9, 11, "m/s"), "sensor", "speed:1", "estimate"),
        ScopedPremise("time", "request", QuantityBounds.of(2, unit="s"), "clock", "time:1"),
    ))
    model = ComputationModel("constant_speed.v1", "motion", (("v", "m/s"), ("t", "s")),
                             "m", "v*t", (), "definition of constant speed")
    measured = compute_knowledge(ComputationRequest("distance", model, (("v", "speed"), ("t", "time"))), context)
    assert measured.result == QuantityBounds.of(18, 22, "m") and not measured.hard_constraint
    return measured.to_dict()


@invariant("reasoning.computation_does_not_promote_estimates", scope="reasoning",
           owner="core/reasoning/computational_knowledge.py", observational=False)
def _estimate_is_not_exact() -> tuple:
    estimated_computation_receipt()
    return ()
