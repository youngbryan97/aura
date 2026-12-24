"""A problem given to one of her exact engines, worked out in a process of its own that can be stopped.

Her exact engines work a problem out rather than say what its answer sounds like. A hard one can take long, and worked
out in her own process it would hold what else she is doing, and could not be stopped: a thread cannot be. So each is
worked out apart. It is stopped where its time is up or nobody waits for it any more. It stops itself where it takes
more memory than it may, or more time than it was given, which is what ends it where she is closed meanwhile.

The problem goes in by its input and never on its command line, which any program on the machine can read. What comes
back says what was asked, as it was asked, beside the answer and how it is known: a problem put to an engine wrongly
has an exact answer too, and what was asked is how that is seen. That something does not follow is said only with a
case that shows it, checked exactly. On 29 November 2026 the prover of inequalities said the same where there was no
proof as where it had run out of room.

Nothing here asks a model. A problem an engine cannot take is none of its kind, and nothing comes back.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.cognition.boolean_expression import evaluate_boolean_expression
from core.cognition.boolean_law import apply_boolean_law, derive_boolean_law
from core.cognition.paired_delimiters import complete_delimiter_prefix
from core.cognition.predicate_reading import solve_predicate_question

__all__ = ["DeferredWork", "ENGINES", "Worked", "worked_apart"]

_MODULE = "core.cognition.worked_apart"
_ROOT = Path(__file__).resolve().parents[2]
#: What marks the answer among whatever else the process writes as it starts.
_ANSWER = "@@worked@@"
#: The most memory one may take. On 29 November 2026 known problems put to each engine took 77 MB at
#: their most; this is some thirteen times that.
MOST_BYTES = 1 << 30


@dataclass(frozen=True)
class Worked:
    """What an engine worked out: what it was asked, what it came to, and how that is known."""

    engine: str
    asked: str
    answer: str
    how: str
    evidence: dict[str, Any] | None = None

    @property
    def established(self) -> bool:
        """Whether a consumer can use this result as a settled computation."""
        if self.engine == "floor":
            return self.evidence is not None and self.answer in ("proved", "refuted")
        if self.engine == "observed_procedure":
            return self.evidence is not None and self.answer == "checked"
        return bool(self.answer.strip()) and (
            self.evidence is None or self.evidence.get("status") in ("proved", "refuted")
        )

    def __str__(self) -> str:
        return f"{self.asked}: {self.answer} ({self.how})"


@dataclass(frozen=True)
class DeferredWork:
    """A computation that stopped at an admission or execution budget."""

    admission: dict[str, Any]

    @property
    def explanation(self) -> str:
        if self.admission.get("reason") == "execution_budget_exhausted":
            return "The specialist reached its time limit before returning a checked result."
        if self.admission.get("reason") == "worker_memory_gate":
            return "The specialist stopped at its memory gate before returning a checked result."
        return "The specialist was deferred under the current resource budget."


def _mathematics(given: Mapping[str, Any]) -> _EngineAnswer:
    import sympy as sp

    from core.reasoning.read_as_mathematics import read_expression

    do, text, unknown = str(given["do"]), str(given["expression"]), str(given.get("unknown") or "x")
    symbol = sp.Symbol(unknown)
    if do == "sum":
        from core.reasoning.counting import sum_by_formula

        first, last = int(given["first"]), str(given["last"])
        return (f"{text} added up for every whole {unknown} from {first} to {last}", sum_by_formula(text, unknown, first, last),
                "by a formula proved by induction: it is right at the first, and each step adds the next")
    if do == "solve":
        from core.reasoning.symbolic_bridge import SymbolicBridge

        solved = SymbolicBridge().solve_equation(text, unknown)
        if not solved.ok:
            raise ValueError("no solution was established")
        asked = f"solve {text} for {unknown}"
        answer = str(solved.result) if solved.result != [] else "no solutions"
        if solved.provisional:
            return asked, f"Candidate solutions: {answer}", solved.proof_trace, {"status": "unresolved"}
        return asked, answer, solved.proof_trace
    expression = read_expression(text)
    if do == "simplify":
        return f"simplify {text}", str(sp.simplify(expression)), "simplified symbolically"
    if do == "differentiate":
        return f"differentiate {text} by {unknown}", str(sp.diff(expression, symbol)), "differentiated symbolically"
    if do == "integrate":
        answer = sp.integrate(expression, symbol)
        if answer.has(sp.Integral):
            raise ValueError("no integral was found in closed form")
        return f"integrate {text} by {unknown}", f"{answer} + C", "integrated symbolically"
    if getattr(expression, "is_number", False) and not getattr(expression, "is_Rational", False):
        return f"the value of {text}", f"{expression}, about {sp.N(expression)}", "worked out symbolically"
    return f"the value of {text}", str(expression), "worked out exactly"


def _a_case_where(constraints: list[Any]) -> dict[str, Any] | None:
    """Numbers for which every one of these linear constraints holds, checked in exact fractions; None where none was
    found. A solver in floating point says where to look, and what it says is never taken without the check."""
    from fractions import Fraction

    from scipy.optimize import linprog

    names = sorted({name for constraint in constraints for name, _ in constraint.coeffs})
    if not names:
        return {} if all((0 < c.rhs) if c.strict else (0 <= c.rhs) for c in constraints) else None
    at = {name: i for i, name in enumerate(names)}
    # The last unknown is how much room every strict one is left with, made as large as it can be, up to one.
    rows, limits = [], []
    for constraint in constraints:
        row = [0.0] * len(names) + [1.0 if constraint.strict else 0.0]
        for name, value in constraint.coeffs:
            row[at[name]] += float(value)
        rows.append(row)
        limits.append(float(constraint.rhs))
    found = linprog([0.0] * len(names) + [-1.0], A_ub=rows, b_ub=limits, bounds=[(None, None)] * len(names) + [(None, 1.0)])
    if not found.success:
        return None
    for power in range(13):
        case = {name: Fraction(float(found.x[i])).limit_denominator(10 ** power) for name, i in at.items()}
        sums = [(sum((value * case[name] for name, value in c.coeffs), Fraction(0)), c) for c in constraints]
        if all(total < c.rhs if c.strict else total <= c.rhs for total, c in sums):
            return case
    return None


def _inequalities(given: Mapping[str, Any]) -> tuple[str, str, str]:
    from core.reasoning.linear_arithmetic import negate_constraint, parse_constraint, prove_linear

    premises, goal = [str(p) for p in given["premises"]], str(given["goal"])
    proof = prove_linear(premises, goal)
    asked = f"whether {goal} follows from {'; '.join(premises)}"
    if proof.provable and proof.verdict is not None and proof.verdict.verified:
        return asked, "it follows", "proved, and the proof checked apart from the search that found it"
    # The search says the same where there is no proof as where it ran out of room, so only a case settles that there
    # is none.
    case = _a_case_where([*(c for p in premises for c in parse_constraint(p)), negate_constraint(parse_constraint(goal)[0])])
    if case is None:
        raise ValueError("neither a proof nor a case against it was found")
    where = ", ".join(f"{name} = {value}" for name, value in case.items())
    return asked, "it does not follow", f"with {where}, all that is given holds and it does not, checked exactly"


def _is_so(formula: Any, case: Mapping[str, bool]) -> bool:
    """Whether a formula holds in a case, letters it says nothing of being false."""
    from core.reasoning.natural_deduction import And, Atom, Bot, Implies, Not, Or

    if isinstance(formula, Atom):
        return bool(case.get(formula.name, False))
    if isinstance(formula, Bot):
        return False
    if isinstance(formula, Not):
        return not _is_so(formula.f, case)
    if isinstance(formula, And):
        return _is_so(formula.a, case) and _is_so(formula.b, case)
    if isinstance(formula, Or):
        return _is_so(formula.a, case) or _is_so(formula.b, case)
    if isinstance(formula, Implies):
        return not _is_so(formula.a, case) or _is_so(formula.b, case)
    raise ValueError("a part of a formula with no meaning here")


def _read_logic(given: Mapping[str, Any], key: str) -> tuple[list[Any], str, dict[str, str]]:
    """The formulas under ``key``, what their letters stand for in words, and that by letter. Every letter must say
    what it stands for, so that how the words were put into logic can be seen."""
    from core.reasoning.natural_deduction import atoms, parse

    stands = {str(one["letter"]): str(one["says"]) for one in given["letters"]}
    formulas = [parse(str(text)) for text in given[key]]
    if any(name not in stands for formula in formulas for name in atoms(formula)):
        raise ValueError("a letter that stands for nothing")
    return formulas, ", ".join(f"{letter}: {says}" for letter, says in stands.items()), stands


def _case_said(formulas: list[Any], case: Mapping[str, bool], stands: Mapping[str, str]) -> str:
    from core.reasoning.natural_deduction import atoms

    letters = sorted({name for formula in formulas for name in atoms(formula)})
    return ", ".join(f"\"{stands[letter]}\" {'true' if case.get(letter, False) else 'false'}" for letter in letters)


_DEDUCTION_SCHEMA = "aura.logic_analysis.v1"


def _report_deduction(
    asked: str, answer: str, premises: list[Any], goal: Any, certificate: Any, *, show_conflict: bool = False,
) -> tuple[str, str, str, dict[str, Any]]:
    """Let a kernel verdict settle the claim and identify the grounds it used."""
    from core.reasoning.proof_kernel import check_proof

    checked = check_proof(premises, goal, certificate) if certificate is not None else None
    if checked is None or not checked.verified:
        reason = "missing_certificate" if checked is None else "rejected_certificate"
        detail = "The search returned no certificate." if checked is None else "The proof kernel rejected the certificate."
        return asked, "The proof remains open.", detail, {
            "schema": _DEDUCTION_SCHEMA, "status": "unresolved", "reason": reason,
        }
    if show_conflict:
        answer = f"{answer}. The proof used {', '.join(checked.used_premises)}."
    return asked, answer, "proved, and the proof checked apart from the search that found it", {
        "schema": _DEDUCTION_SCHEMA, "status": "proved", "kernel": checked.to_dict(),
    }


def _logic(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.reasoning.natural_deduction import prove

    premises, meanings, stands = _read_logic(given, "premises")
    (goal,), _, _ = _read_logic({**given, "goal": [given["goal"]]}, "goal")
    asked = f"with {meanings}: whether {goal} follows from {'; '.join(map(str, premises)) or 'nothing'}"
    proof = prove(premises, goal)
    if proof.provable:
        return _report_deduction(asked, "it follows", premises, goal, proof.certificate)
    case = proof.countermodel or {}
    if not all(_is_so(premise, case) for premise in premises) or _is_so(goal, case):
        raise ValueError("the case against it does not stand")
    return asked, "it does not follow", f"with {_case_said([*premises, goal], case, stands)}, all that is given holds and it does not"


def _together(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.reasoning.natural_deduction import Bot, prove

    claims, meanings, stands = _read_logic(given, "claims")
    if len(claims) < 2:
        raise ValueError("there are not two claims")
    asked = f"with {meanings}: whether these can all be so: {'; '.join(map(str, claims))}"
    contradiction = Bot()
    proof = prove(claims, contradiction)
    if proof.provable:
        return _report_deduction(asked, "they cannot all be so", claims, contradiction, proof.certificate, show_conflict=True)
    case = proof.countermodel or {}
    if not all(_is_so(claim, case) for claim in claims):
        raise ValueError("the case in which they all hold does not stand")
    return asked, "they can all be so", f"with {_case_said(claims, case, stands)}, each of them holds"


def _arrangement(given: Mapping[str, Any]) -> tuple[str, str, str]:
    import ast

    from core.reasoning.mechanisms import holds, solve_constraints

    stands = {str(one["name"]): str(one["says"]) for one in given["unknowns"]}
    values = {str(one["name"]): [int(value) for value in one["values"]] for one in given["unknowns"]}
    rules = [str(rule) for rule in given["rules"]]
    apart = [[str(name) for name in group] for group in given.get("all_different") or []]
    if not values or not (rules or apart):
        raise ValueError("there is nothing to find, or nothing to find it by")

    def of(rule: str) -> list[str]:
        named = sorted({node.id for node in ast.walk(ast.parse(rule, mode="eval")) if isinstance(node, ast.Name)} & set(values))
        if not named:
            raise ValueError("a rule about none of the unknowns")
        return named

    held = [(of(rule), lambda *told, rule=rule, named=of(rule): holds(rule, dict(zip(named, told, strict=True)))) for rule in rules]
    found = solve_constraints(values, held, all_different=apart, limit=2)
    for one in found:
        if not all(holds(rule, dict(one)) for rule in rules) or any(len({one[n] for n in group}) < len(group) for group in apart):
            raise ValueError("what was found does not keep every rule")
    asked = (f"with {', '.join(f'{name}: {says}' for name, says in stands.items())}: what keeps {'; '.join(rules)}"
             + "".join(f"; {', '.join(group)} all different" for group in apart))
    said = [", ".join(f"{name} = {one[name]}" for name in values) for one in found]
    if not said:
        return asked, "nothing does", "every possibility was gone through"
    if len(said) == 1:
        return asked, said[0], "the only one, every possibility having been gone through, and it keeps every rule"
    return asked, f"more than one does, such as {said[0]}, or {said[1]}", "each of these keeps every rule"


def _grid(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.reasoning.grid_puzzles import GridPuzzle, describe_grid_answer, parse_grid_puzzle, solve_grid_puzzle

    if "rows" in given:
        rows = given["rows"]
        side = len(rows)
        if (side not in (4, 9) or any(len(row) != side for row in rows)
                or any(type(cell) is not int or not 0 <= cell <= side for row in rows for cell in row)):
            raise ValueError("the supplied grid has invalid dimensions or cells")
        puzzle = GridPuzzle(side, tuple(cell for row in rows for cell in row))
    else:
        puzzle = parse_grid_puzzle(str(given["text"]))
        if puzzle is None:
            raise ValueError("not a grid to fill")
    settled = solve_grid_puzzle(puzzle, budget_s=max(0.5, float(given["within_s"]) / 2.0))
    checked = settled.proven or len(settled.solutions) > 1
    status = ("proved" if settled.solution is not None else "refuted") if checked else "unresolved"
    answer = (describe_grid_answer(puzzle, settled) if checked or settled.solution is not None
              else "The work ended before a solution or contradiction was established.")
    return "the grid filled", answer, settled.why, {"status": status, "solutions_seen": len(settled.solutions)}


def _how_sure(given: Mapping[str, Any]) -> tuple[str, str, str]:
    from core.engineering.uncertainty import Uncertain, propagate
    from core.reasoning.mechanisms import exact

    expression = str(given["expression"])
    inputs = {str(one["name"]): Uncertain(float(one["value"]), float(one["plus_or_minus"])) for one in given["inputs"]}
    if (not inputs or len(inputs) != len(given["inputs"])
            or any(not math.isfinite(one.value) or not math.isfinite(one.standard) or one.standard < 0
                   for one in inputs.values())):
        raise ValueError("uncertainty needs distinct finite inputs and nonnegative standard uncertainties")
    budget = propagate(lambda **values: float(exact(expression, dict(values))), inputs, strict=True)
    said = ", ".join(f"{name} = {u.value:g} ± {u.standard:g}" for name, u in inputs.items())
    estimate = f"{budget.result.value:g} ± {budget.result.standard:g}"
    if budget.result.standard > 0:
        name, _, contribution = max(budget.contributions, key=lambda row: abs(row[2]))
        if contribution ** 2 > budget.result.standard ** 2 / 2:
            estimate += f", most of it from {name}"
        else:
            estimate += f", with the largest contribution from {name}"
    return (f"{expression} with {said}", estimate,
            "standard uncertainties carried through to first order, taking the inputs not to depend on each other")


def _quantity(given: Mapping[str, Any]) -> _EngineAnswer:
    from fractions import Fraction

    from core.engineering.units import point_unit_frame

    value, unit, to = given["value"], given["unit"], given["to"]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("quantity conversion requires a finite numeric input")
    scale, pi_power, what, origin = point_unit_frame(unit)
    target_scale, target_power, other, target_origin = point_unit_frame(to)
    asked = f"{value} {unit} in {to}"
    if what != other:
        return asked, "it cannot be: they measure different things", "their dimensions were compared"
    terms: dict[int, Fraction] = {pi_power - target_power: Fraction(str(value)) * scale / target_scale}
    terms[-target_power] = terms.get(-target_power, Fraction(0)) + (origin - target_origin) / target_scale
    result = sum(
        (coefficient * math.pi ** power if power else coefficient
         for power, coefficient in terms.items() if coefficient),
        start=Fraction(0),
    )
    # Keep the worker's established magnitude boundary. Exact arithmetic
    # also preserves integers and small differences that binary64 would erase.
    visible_number = float(result)
    if not math.isfinite(visible_number):
        raise ValueError("the converted magnitude cannot be represented")
    approximate = not isinstance(result, Fraction)
    if approximate:
        formatted = f"approximately {result:.10g}"
    else:
        decimal = str(visible_number)
        formatted = decimal if result.denominator > 1 and Fraction(decimal) == result else str(result)
    return asked, f"{formatted} {to}", "converted between compatible dimensions", {
        "status": "proved", "arithmetic": "approximate" if approximate else "rational",
        "magnitude": str(result), "unit": to,
    }


def bound_supplied_quantity(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Evaluate a supplied interval formula and retain the comparison proof."""
    import ast
    from fractions import Fraction

    from core.reasoning.computational_knowledge import (
        ComputationModel,
        ComputationRequest,
        KnowledgeContext,
        QuantityBounds,
        ScopedPremise,
        check_quantity_guarantee,
        compute_knowledge,
    )
    from core.runtime.chat_delivery_journal import canonical_request_hash

    expression, output_unit, inputs = given["expression"], given["to"], given["inputs"]
    scope = canonical_request_hash({"expression": expression, "inputs": inputs, "to": output_unit})
    model = ComputationModel(
        "supplied_interval_formula.v1", "quantity bounds", tuple((name, row["unit"]) for name, row in inputs.items()),
        output_unit, expression, (), "Formula supplied with the request",
    )
    context = KnowledgeContext(scope, 0.0, tuple(
        ScopedPremise(name, scope, QuantityBounds.of(row["lower"], row["upper"], row["unit"]),
                      "supplied_input", f"{scope}:{name}", "assumption")
        for name, row in inputs.items()
    ))
    request = ComputationRequest("result", model, tuple((name, name) for name in inputs))
    computed = compute_knowledge(request, context)
    scale = QuantityBounds.of(1, unit=output_unit).lower
    lower, upper = computed.result.lower / scale, computed.result.upper / scale
    interval = str(lower) if lower == upper else f"[{lower}, {upper}]"
    assumptions = ", ".join(f"{name} in [{row['lower']}, {row['upper']}] {row['unit']}" for name, row in inputs.items())
    range_kind = ("the attainable range over independently variable inputs"
                  if computed.exact_on_input_box else "an enclosing range whose endpoints may be unattainable")
    method = f"This is {range_kind}"

    names = [node.id for node in ast.walk(ast.parse(expression, mode="eval")) if isinstance(node, ast.Name)]
    if len(names) != len(set(names)):
        method += " where each repeated input keeps the same value throughout the calculation"
    evidence = {"status": "proved", "computation": computed.to_dict()}
    if (guarantee := given.get("guarantee")) is not None:
        relation, value, unit = guarantee["relation"], guarantee["value"], guarantee["unit"]
        comparison = check_quantity_guarantee(computed, relation, QuantityBounds.of(value, unit=unit))
        evidence["guarantee"] = comparison
        method += f", and the claim that the result is {relation} {value} {unit} is {comparison['status']}"
        if comparison["counterexample_output_si"] is not None:
            counterexample = Fraction(comparison["counterexample_output_si"]) / scale
            method += f" because {counterexample} {output_unit} is attainable in the supplied model"
    else:
        method += ", with no assumed probability distribution"
    return (
        f"bound {expression} with {assumptions}", f"{interval} {output_unit}",
        method, evidence,
    )


def _lattice_path(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.lattice_paths import LatticePathSpec, describe_lattice_reach

    result = LatticePathSpec.model_validate({key: value for key, value in given.items() if key != "within_s"}).prove(fuel=50_000)
    if result["status"] != "proved":
        return "check the supplied path", "unresolved", str(result["reason"]), result
    return ("check the supplied lattice path", str(result["samples"]) + " reachable samples",
            describe_lattice_reach(result, show_plot=True), result)


def _lattice_tiles(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.lattice_tiles import LatticeTilesSpec, describe_tile_permutation

    result = LatticeTilesSpec.model_validate({key: value for key, value in given.items() if key != "within_s"}).prove(
        fuel=50_000,
    )
    if result["status"] != "proved":
        return "check the supplied tile permutation", "unresolved", str(result["reason"]), result
    return ("check the supplied tile permutation", str(result["moved_positions"]) + " moved positions",
            describe_tile_permutation(result), result)


def _integer_function_plot(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.plot_integer_function import IntegerFunctionPlot, sample_integer_function

    spec = IntegerFunctionPlot.model_validate({key: value for key, value in given.items() if key != "within_s"})
    ranges = " and ".join(f"{axis.variable} in [{axis.lower}, {axis.upper}]" for axis in spec.axes)
    asked = f"plot {spec.expression} over {ranges}"
    try:
        description, result = sample_integer_function(spec)
    except ValueError as error:
        return asked, "plot unresolved", str(error), {"status": "unresolved"}
    if result["status"] != "proved":
        return asked, "plot unresolved", description, result
    series = {"label": "Integer samples", "mode": "points", "points": result["points"]}
    caption = description
    if faces := result.get("sample_faces"):
        series.update(mode="surface", faces=faces)
        caption += " Faces connect adjacent samples. The checked values are the vertices."
    plot = {
        "title": spec.expression if len(spec.expression) <= 100 else "Function values",
        "caption": caption, "basis": "computed",
        "axes": [*(axis.variable for axis in spec.axes), "Value"], "interactive": True,
        "series": [series],
    }
    if spec.second_axis is not None:
        plot["scale"] = "axis"
        plot["caption"] += " Each axis uses its own scale."
    rendered = f"```aura-plot\n{json.dumps(plot, ensure_ascii=False, separators=(',', ':'))}\n```"
    low = min(point[-1] for point in result["points"])
    high = max(point[-1] for point in result["points"])
    values = f"The sampled output was {low} throughout." if low == high else f"The sampled outputs range from {low} to {high}."
    return asked, f"{len(result['points'])} checked points", f"{description} {values}\n\n{rendered}", result


def _scale_diagram(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.scale_diagram import ScaleDiagram, checked_scale_comparison

    spec = ScaleDiagram.model_validate({key: value for key, value in given.items() if key != "within_s"})
    try:
        description, evidence = checked_scale_comparison(spec)
    except ValueError as error:
        return "Compare the circles", "an unresolved plot", str(error), {"status": "unresolved"}
    rendered = f"```aura-plot\n{json.dumps(evidence['plot'], separators=(',', ':'))}\n```"
    return "Compare the supplied circles", "a scale diagram", f"{description}\n\n{rendered}", evidence


def _thermal_equilibration(given: Mapping[str, Any]) -> _EngineAnswer:
    from fractions import Fraction

    from core.cognition.thermal_equilibration import ThermalEquilibration, check_thermal_equilibration

    spec = ThermalEquilibration.model_validate({key: value for key, value in given.items() if key != "within_s"})
    result = check_thermal_equilibration(spec)
    states = result["states"]
    a, b = spec.initial_kelvin
    capacity_a, capacity_b = spec.heat_capacity_j_per_k
    retention = Fraction(*spec.retention)
    last = states[-1]
    initial_gap = result["initial_temperature_gap_kelvin"]
    equation = rf"\[|\Delta T_k| = {initial_gap}\left({retention}\right)^k\ \mathrm{{K}}\]"
    explanation = (
        f"I used two isolated reservoirs starting at {a:,} K and {b:,} K, with constant heat capacities "
        f"of {capacity_a:,} and {capacity_b:,} J/K. Each step retains {retention} of the temperature difference. "
        f"After {spec.steps} steps, the gap is {last['gap_kelvin']} K. The model conserves thermal energy. "
        "As the temperatures equalize, that energy becomes less available to drive a heat engine. "
        "\n\n"
        f"{equation}"
    )
    label = "Thermal equilibration"
    caption = "Exact model samples plotted as decimal coordinates. The horizontal axis counts model steps."
    if spec.framing == "heat_death_illustration":
        label = "Heat death illustration"
        explanation = (
            f"{explanation}\n\n"
            "This illustrates one mechanism behind heat death. The steps have no conversion to years. "
            "The model leaves out cosmic expansion, gravity, stars, black holes, and horizons. "
            "[Thermodynamic reference](https://openstax.org/books/university-physics-volume-2/pages/4-6-entropy) "
            "· [Cosmological context](https://arxiv.org/abs/astro-ph/9701131)"
        )
    plot = {
        "title": label, "caption": caption, "basis": "computed",
        "axes": ["Model step", "Temperature (K)"], "interactive": True,
        "series": [
            {"label": name, "mode": "line",
             "points": [[state["step"], float(Fraction(state[axis]))] for state in states]}
            for name, axis in (("Reservoir A", "a_kelvin"), ("Reservoir B", "b_kelvin"))
        ],
    }
    rendered = f"```aura-plot\n{json.dumps(plot, separators=(',', ':'))}\n```"
    return label, f"an equilibrium temperature of {result['equilibrium_kelvin']} K", f"{explanation}\n\n{rendered}", result


def _numeric_scale(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.numeric_scale import NumericScale, check_numeric_scale

    spec = NumericScale.model_validate({key: value for key, value in given.items() if key != "within_s"})
    result = check_numeric_scale(spec)
    limit = result["decimal_budget_digits"]
    if spec.exponent is None:
        exponent = result["example_exponent"]
        return (
            "Checking the exact arithmetic backend",
            f"an exact {result['example_decimal_digits']}-digit example",
            f"The backend evaluated $10^{{{exponent}}}+1$ and confirmed the difference from $10^{{{exponent}}}$ is exactly 1. "
            "There is no largest integer in mathematics. An exact symbolic expression, its expanded digits, and "
            "a list of all positions up to it have different costs. "
            f"This worker caps expanded decimal output at {limit:,} digits. "
            "The size of a double-precision float does not set that limit.",
            result,
        )
    asked = f"Checking $(10^{{{spec.exponent}}})!$"
    if result["materialization"] == "exceeds_decimal_budget":
        lower = int(result["digits_at_least"])
        bound = f"{lower:,}" if lower < 10**12 else rf"$10^{{{len(str(lower)) - 1}}}$"
        return asked, "a proof that the expanded output exceeds the worker's budget", (
            f"It has at least {bound} decimal digits, derived from the final half of the factorial's factors. "
            f"The worker allows {limit:,} decimal digits. I computed the bound without expanding the factorial."
        ), result
    if result["materialization"] == "exact":
        return asked, f"an exact result with {result['digits']:,} digits", f"```text\n{result['value']}\n```", result
    return asked, "an unresolved expansion", "The arithmetic backend declined to expand it within its resource bound.", result


def _python_syntax(given: Mapping[str, Any]) -> _EngineAnswer:
    import ast
    import hashlib

    text = given["source"]
    digest = hashlib.sha256(text.encode()).hexdigest()
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        detail = f"the parser rejected the source at line {exc.lineno}, column {exc.offset}"
        return "parse the supplied Python module", detail, "reported by the Python syntax parser", {
            "status": "refuted", "source_sha256": digest, "line": exc.lineno, "column": exc.offset, "reason": exc.msg,
        }
    calls = sum(isinstance(node, ast.Call) for node in ast.walk(tree))
    statements = tuple(type(statement).__name__ for statement in tree.body)
    method = (
        f"the syntax tree contains {len(statements)} top-level statement(s) and "
        f"{calls} explicit call expression(s). This check observed source structure. "
        "It recorded no execution or physical measurements"
    )
    return "parse the supplied Python module", "the parser accepted the source", method, {
        "status": "proved", "source_sha256": digest, "top_level_statements": statements,
        "explicit_call_expressions": calls, "execution_observed": False,
    }


def _game(given: Mapping[str, Any]) -> tuple[str, str, str]:
    from core.reasoning.finite_game import GameSpec, Move, Variable, solve_game

    numbers = tuple(Variable(str(n["name"]), int(n["starts"]), int(n["least"]), int(n["most"])) for n in given["numbers"])
    moves = tuple(Move(str(m["name"]), {str(c["number"]): int(c["by"]) for c in m["changes"]}, (int(m["fewest"]), int(m["most"])))
                  for m in given["moves"])
    spec = GameSpec("a game", numbers, moves, bool(given["stuck_loses"]))
    # Taken as put, and refused where it makes no sense: one changed to make sense is another game.
    wrong = spec.problems()
    if wrong or len({n.name for n in numbers}) < len(numbers) or any(len(m["changes"]) != len(move.deltas) for m, move in zip(given["moves"], moves, strict=True)):
        raise ValueError("not a game that can be gone through")
    solved = solve_game(spec)
    if solved is None:
        raise ValueError("not a game that can be gone through")
    asked = ("two players in turn, from " + ", ".join(f"{n.name} = {n.initial} (kept from {n.low} to {n.high})" for n in numbers) + "; "
             + "; ".join(f"{m.name}: " + ", ".join(f"{name} by {by:+d}" for name, by in m.deltas.items())
                         + (f", {m.steps[0]} to {m.steps[1]} times over" if m.steps != (1, 1) else "") for m in moves)
             + f"; who cannot move {'loses' if spec.stuck_loses else 'wins'}")
    through = f"all {solved.positions_examined} positions that can be reached were gone through, back from where it ends"
    theory = solved.by_theory
    how = "; ".join([*([theory.why] if theory else []), *([through] if solved.positions_examined else [])])
    if solved.drawn:
        return asked, "neither can force a win", how
    if solved.first_player_wins:
        runs = theory.winning if theory else [(name, step, step) for name, step in solved.winning_moves]
        best = ", or ".join(name + ("" if fewest == most == 1 else f" {fewest} times over" if fewest == most
                                    else f" from {fewest} to {most} times over") for name, fewest, most in runs)
        return asked, f"the first player wins, by {best}" if best else "the first player wins, having no move to make", how
    return asked, "the second player wins", how


def _of(modulo: int) -> str:
    return f", by its remainder on division by {modulo}" if modulo else ""


def _total(given: Mapping[str, Any]) -> tuple[str, str, str]:
    from core.reasoning.counting import Piece, ways_to_make

    total, in_order, modulo = int(given["total"]), bool(given["in_order"]), int(given.get("remainder_by") or 0)
    kinds = [(str(k["name"]), Piece(int(k["size"]), None if k.get("at_most") is None else int(k["at_most"]))) for k in given["pieces"]]
    came = ways_to_make(total, [piece for _, piece in kinds], in_order=in_order, modulo=modulo)
    said = ", ".join(f"{name} of {piece.size}" + ("" if piece.at_most is None else f" (at most {piece.at_most})") for name, piece in kinds)
    return (f"how many ways there are to make {total} from {said}, where the order they come in {'makes another way' if in_order else 'does not matter'}{_of(modulo)}",
            str(came), "worked out from a generating function, and a total small enough to count came to the same counted")


def _sequence(given: Mapping[str, Any]) -> tuple[str, str, str]:
    from core.reasoning.counting import far_term

    first, before = [int(term) for term in given["first_terms"]], [int(share) for share in given["times_those_before"]]
    plus, at, wanted = int(given.get("plus") or 0), int(given["numbered_from"]), int(given["wanted"])
    modulo = int(given.get("remainder_by") or 0)
    came = far_term(first, before, wanted - at, plus=plus, modulo=modulo)
    rule = " + ".join(f"{share} times the one {back} before" for back, share in enumerate(before, 1)) + (f" + {plus}" if plus else "")
    return (f"term {wanted} of {', '.join(map(str, first))} and so on, numbered from {at}, where each is {rule}{_of(modulo)}", str(came),
            "reached by halving how far off it is each time, and a term near enough to reach one by one came to the same")


def _how_many(given: Mapping[str, Any]) -> tuple[str, str, str]:
    from core.reasoning.counting import how_many_fit

    rule, name, first, last = str(given["rule"]), str(given["name"]), int(given["first"]), int(given["last"])
    came, repeats = how_many_fit(rule, name, first, last)
    how = (f"which of them do repeats every {repeats}, so one stretch of that many was counted" if repeats
           else "every one of them was gone through")
    return f"how many whole numbers {name} from {first} to {last} fit {rule}", str(came), how


def _floor(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    from core.cognition.floor_policy_memory import floor_policy_memory
    from core.cognition.floor_problem import FloorProblemRequest, floor_proof_outcome, seal_floor_result
    from core.cognition.floor_procedure import analyze_observed_floor_problem
    from core.cognition.procedure import get_procedure_registry

    request = FloorProblemRequest.model_validate(given["request"])
    roots = given["roots"]
    if not isinstance(roots, list) or any(not isinstance(root, str) or not root for root in roots):
        raise ValueError("a Floor problem needs known observation roots")
    try:
        receipt = analyze_observed_floor_problem(request, get_procedure_registry(), roots=frozenset(roots),
                                                 memory=floor_policy_memory())
    except ValueError as exc:
        receipt = seal_floor_result(request, {"status": "invalid", "reason": str(exc)[:280]})
    outcome = floor_proof_outcome(request, receipt)
    return request.problem.kind, outcome.disposition, "checked by the integer Floor", receipt


def _count_relations(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.count_relations import solve_count_relations

    return solve_count_relations({key: value for key, value in given.items() if key != "within_s"})


def _observation_prediction(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.observation_prediction import predict_from_observations

    return predict_from_observations({"text": given.get("text")})


def _observed_procedure(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    from core.learning.observed_procedure import work_observed_procedure

    text, path, apply = given["text"], given["path"], given["apply"]
    if not isinstance(text, str) or not isinstance(path, str) or type(apply) is not bool:
        raise ValueError("A procedure needs a complete observed text source and an operation.")
    status, summary, receipt = work_observed_procedure(
        text, path, apply=apply, retained_artifact=given.get("retained_artifact"),
        prior_artifacts=tuple(given.get("prior_artifacts", ())),
    )
    operation = "apply the checked procedure" if apply else "derive a procedure from observed examples"
    return operation, status, summary, receipt


def _observed_procedure_comparison(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.learning.observed_procedure import compare_checked_procedures

    status, summary, evidence = compare_checked_procedures(given["left"], given["right"])
    return "compare the independently checked procedures", status, summary, evidence


def _procedure_observation(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.learning.active_procedure import what_to_observe
    from core.learning.procedure_induction import PRIMITIVE_SET_SHA, TaskInstance
    from core.runtime.chat_delivery_journal import canonical_request_hash

    support = tuple(TaskInstance(tuple(row["inputs"]), row["output"]) for row in given["support"])
    probes = tuple(tuple(row) for row in given["probes"])
    costs = given.get("probe_costs")
    result = what_to_observe(
        support, probes, depth=given["depth"], observations_left=given["observations_left"],
        probe_costs=tuple(costs) if costs is not None else None, observation_budget=given.get("observation_budget"),
    )
    scope = f"within the supplied pool and expression depth {given['depth']}"
    if result.probe is not None:
        value = f"observe {json.dumps(result.probe)} next"
        method = f"At most {result.worst_remaining} of {result.viable_behaviors} computed behaviors would remain {scope}"
        if result.observations_planned > 1:
            method += (f". With up to {result.observations_planned} observations chosen from the preceding outcomes, "
                       f"at most {result.worst_after_plan} would remain")
        if result.observation_budget is not None:
            method += f". This observation costs {result.probe_cost} of the {result.observation_budget} remaining units"
        if result.minimum_plan_cost is not None:
            method += f". The minimum worst-case cost for that reduction within the supplied pool is {result.minimum_plan_cost} units"
    elif result.budget_exhausted:
        value = "no affordable observation"
        method = f"Every remaining probe exceeds the budget of {result.observation_budget} {scope}"
    elif result.consensus is not None:
        value = result.consensus.describe()
        method = f"One predicted behavior remains {scope}"
    else:
        value = "no discriminating observation"
        method = (f"The affordable probes cannot distinguish the {result.viable_behaviors} remaining behaviors {scope}"
                  if result.viable_behaviors > 1 else f"No alternative predictions were established {scope}")
    if not result.complete_search:
        method += ". The bounded search did not finish"
    if not result.complete_plan:
        method += ". The policy budget permitted only the first observation"
    evidence = {
        "status": "proved" if result.complete_search and result.complete_plan and not result.budget_exhausted else "unresolved",
        "problem_sha256": canonical_request_hash(dict(given)),
        "primitive_set": PRIMITIVE_SET_SHA,
        "probe": result.probe,
        "viable_behaviors": result.viable_behaviors,
        "worst_remaining": result.worst_remaining,
        "observations_planned": result.observations_planned,
        "worst_after_plan": result.worst_after_plan,
        "evaluated": result.evaluated,
        "search_complete": result.complete_search,
        "policy_complete": result.complete_plan,
        "consensus": result.consensus.to_dict() if result.consensus else None,
    }
    if result.observation_budget is not None or result.probe_cost is not None:
        evidence.update(probe_cost=result.probe_cost, observation_budget=result.observation_budget,
                        budget_exhausted=result.budget_exhausted)
    if result.minimum_plan_cost is not None:
        evidence["minimum_plan_cost"] = result.minimum_plan_cost
    return "choose the next observation", value, method, evidence


def _finite_state_abstraction(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld,
        abstract_finite_outcomes,
        abstract_finite_world,
    )

    world = FiniteObservationWorld.model_validate({key: given[key] for key in ("states", "start")})
    memory = FiniteOutcomeMemory()
    solve = abstract_finite_outcomes if given.get("outcome_only") else abstract_finite_world
    receipt = solve(world, memory=memory)
    asked, answer, method, receipt = _finite_abstraction_result(
        receipt, "derive behavior classes from the observed finite world",
        show_certificate=given.get("show_certificate") is True, asked_start=world.start,
    )
    return asked, answer, method + memory.report(), receipt


def _distinct_placements(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.distinct_placements import (
        DistinctPlacementInput,
        address_distinct_placement,
    )
    from core.cognition.the_floor_she_stands_on import OutOfFuel

    asked = "address a placement of distinct groups in exclusive slots"
    try:
        spec = DistinctPlacementInput.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = address_distinct_placement(spec)
    except ValueError as exc:
        return asked, "the placement is unresolved", str(exc), {"status": "unresolved"}
    except OutOfFuel as exc:
        return asked, "the placement count is unresolved", str(exc), {"status": "unresolved"}
    if "orbits" in result:
        return (
            "count classes of distinct placements under the checked symmetry",
            f"{result['orbits']} exact equivalence classes",
            f"Counted {result['position_count']} placements through {result['group_order']} slot permutations.",
            result,
        )
    method = f"The checked address has ordinal {result['address']['numerator']}. Its placement is {result['placement']}."
    return asked, f"{result['position_count']} exact placements", method, result


def _finite_history_game(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_game_history import FiniteHistoryGame, solve_finite_history
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory

    memory = FiniteOutcomeMemory()
    asked = "solve the game under the supplied history rules"
    try:
        spec = FiniteHistoryGame.model_validate({key: value for key, value in given.items() if key != "within_s"})
        receipt = solve_finite_history(spec, memory=memory)
    except ValueError as exc:
        return asked, "history game unresolved", str(exc), {"status": "unresolved"}
    if receipt["status"] == "unresolved":
        return asked, "history game unresolved", receipt["reason"], receipt
    _, answer, method, _ = _finite_abstraction_result(
        receipt["certificate"], asked, show_certificate=False, asked_start="0",
    )
    return asked, answer, method + memory.report(), receipt


def _finite_product_game(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    asked = "solve the supplied product extension of an observed finite game"
    try:
        spec = FiniteProductGame.model_validate({key: value for key, value in given.items() if key != "within_s"})
        receipt = solve_finite_product(spec)
    except ValueError as exc:
        return asked, "product game unresolved", str(exc), {"status": "unresolved"}
    moves = receipt["optimal_actions"]
    method = f"At the supplied address the game value is {receipt['outcome']}."
    if receipt["distance"] >= 0:
        method += f" Optimal play reaches its terminal value in {receipt['distance']} actions."
    if moves:
        method += f" The optimal local actions are {json.dumps(moves)}."
    if (program := receipt.get("program")) is not None:
        if program["available"]:
            method += f" The composed program reaches address {program['address']['numerator']}/{program['address']['denominator']}."
        else:
            method += " The composed program meets an unavailable action from this address."
    for name, observation in receipt.get("collective_observations", {}).items():
        label = json.dumps(name)
        if observation["checked_projected_edges"] == 0:
            method += f" {label} is {observation['residue']} at this address. The declared scope has no legal transitions."
        elif observation["conserved"]:
            method += f" Every legal action preserves {label} at its current residue {observation['residue']}."
        else:
            action = json.dumps(observation["counterexample"]["action"])
            method += f" The checked counterexample changes {label} by taking {action}."
    for modulus, invariants in receipt.get("discovered_invariants", {}).items():
        method += (f" The affine action maps conserve {len(invariants['basis'])} independent linear measurements "
                   f"modulo {modulus}.")
    return asked, f"exact outcomes across {receipt['represented_positions']} positions", (
        f"I solved {receipt['examined_base_states']} states in the projected game."
        " Each projected state preserves the available choices and successors for all the positions it represents."
        f" {method}"
    ), receipt


def settle_transition_account(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    from core.cognition.transition_account import TransitionAccount, decode_account, trial_question

    source = TransitionAccount.model_validate({key: value for key, value in given.items() if key != "within_s"})
    reading = decode_account(source.text)
    if reading is None:
        return ("learn a finite transition model from observed trials", "model unresolved",
                "The account needs identifiable trials with a stated goal and starting state.", {"status": "unresolved"})
    spec, explanation = reading
    asked, _, method, receipt = _finite_trace_model(spec.model_dump(mode="json"), use_memory=False)
    method = explanation + method
    if receipt["status"] != "proved":
        if question := trial_question(receipt.get("next_observation")):
            method += " " + question
        return asked, "The trials leave the question open.", method, receipt
    proof = receipt["abstraction"]
    value, _ = proof["outcomes"][proof["start_class"]]
    conclusion = ("The model guarantees reaching the goal." if value == 1
                  else "No policy guarantees reaching the goal in this model.")
    premise = ("This assumes the listed outcomes are exhaustive." if spec.require_outcome_inventories
               else "This assumes that repeating a choice in the same state always has the same result.")
    return asked, conclusion, f"{premise} {method}", receipt


def _finite_trace_model(
    given: Mapping[str, Any], *, use_memory: bool = True,
) -> tuple[str, str, str, dict[str, Any]]:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.finite_trace_model import (
        FiniteTraceSpec,
        learn_finite_trace,
        winning_policy_diagram,
    )

    memory = FiniteOutcomeMemory() if use_memory else None
    asked = "learn a finite transition model from observed trials"
    spec = FiniteTraceSpec.model_validate({key: value for key, value in given.items() if key != "within_s"})
    try:
        receipt = learn_finite_trace(spec, memory=memory, retain_outcomes=use_memory)
    except ValueError as exc:
        return asked, "model unresolved", str(exc), {"status": "unresolved"}
    if receipt.get("contradictory_read") is not None:
        return asked, "model unresolved", "The observations disagree about a state or route.", receipt
    if receipt["status"] == "proved":
        _, answer, method, _ = _finite_abstraction_result(receipt["abstraction"], asked, show_certificate=False)
        if receipt.get("environment_choices"):
            method += (" The policy covers every listed and observed outcome. The environment's choices are "
                       "adversarial in this calculation. Transition distances include their resolution steps.")
        if receipt.get("reuse") == "rechecked":
            method += " The prior certificate was rechecked against this transition model."
        elif receipt.get("reuse") == "recomputed":
            method += " The prior certificate did not cover this model. The worker proved the result from the current trials."
    else:
        answer = "model unresolved"
        missing_states = receipt.get("missing_state_observations", ())
        missing_inventories = receipt.get("missing_action_inventories", ())
        conflicting_inventories = receipt.get("conflicting_action_inventories", {})
        if missing_inventories or conflicting_inventories:
            method = f"Trials cover {receipt['observed_state_actions']} state and action pairs."
            if missing_inventories:
                method += f" The full list of legal actions at {missing_inventories[0]!r} is still unknown."
            if conflicting_inventories:
                name = next(iter(conflicting_inventories))
                method += f" Observations disagree about which actions are legal at {name!r}."
        else:
            method = f"{receipt['observed_state_actions']} of {receipt['declared_state_actions']} legal choices were observed."
        if receipt["missing"]:
            state, action = receipt["missing"][0]
            method += f" One unobserved choice is {action!r} at {state!r}."
        if receipt["conflicts"]:
            conflict = receipt["conflicts"][0]
            method += f" Trials of {conflict['action']!r} at {conflict['state']!r} disagree on the successor."
        if receipt.get("undeclared_outcome_inventories"):
            state, action = receipt["undeclared_outcome_inventories"][0]
            method += f" The outcome inventory for {action!r} at {state!r} still needs an admitted legal action."
        if receipt.get("conflicting_outcome_inventories"):
            conflict = receipt["conflicting_outcome_inventories"][0]
            method += f" The outcome readings for {conflict['action']!r} at {conflict['state']!r} conflict."
        if receipt.get("missing_outcomes"):
            missing_outcome = receipt["missing_outcomes"][0]
            method += (f" The listed outcome {missing_outcome['successors'][0]!r} for "
                       f"{missing_outcome['action']!r} at {missing_outcome['state']!r} has not been observed.")
        if missing_states:
            method += f" The trace identifies {len(missing_states)} states that still need descriptions."
        if observation := receipt.get("next_observation"):
            kind, state = observation["kind"], observation["state"]
            path = observation["path"]
            distance = len(path)
            if distance == 0:
                location = "at the starting state"
            else:
                steps = "action" if distance == 1 else "actions"
                location = f"{distance} {steps} from the start"
            method += f" The nearest gap is {location}."
            if observation.get("conditional_route"):
                method += " Reaching it depends on which outcomes occur along the route."
            if kind == "observe_state":
                method += f" Observe the state {state!r} and whether it is terminal."
            elif kind == "observe_actions":
                method += f" Observe the full list of legal actions at {state!r}."
            elif kind == "probe_action":
                method += f" Check whether {observation['action']!r} is available at {state!r} and observe its result if available."
            elif kind == "reconcile_actions":
                method += f" Reconcile the observations of legal actions at {state!r}."
            elif kind == "reconcile_outcomes":
                method += f" Reconcile the outcome inventory for {observation['action']!r} at {state!r}."
            elif kind == "observe_outcome_inventory":
                method += f" Obtain the full list of possible outcomes of {observation['action']!r} at {state!r}."
            elif kind == "observe_outcome":
                method += f" Obtain a trial of a missing outcome for {observation['action']!r} at {state!r}."
            else:
                verb = "Reconcile the trials of" if kind == "reconcile" else "Observe"
                method += f" {verb} {observation['action']!r} at {state!r}."
            if path:
                edge = path[-1]
                method += f" The supplied trial of {edge['action']!r} at {edge['before']!r} reached {edge['after']!r}."
    if spec.coverage == "reachable":
        method += (
            f" This check covers {receipt['states_in_scope']} states reached through observed trials."
            f" The inventory lists {receipt['states_in_inventory']} states."
        )
    if memory is not None:
        method += memory.report()
    if spec.show_policy and receipt["status"] == "proved":
        if diagram := winning_policy_diagram(receipt):
            method += ("\n\nOne checked policy reaches the goal for every response in the model."
                       f"\n\n```aura-policy\n{diagram}\n```")
        else:
            method += " The result has no winning policy that fits the chat diagram."
    if spec.show_certificate:
        method += f"\n\n```json\n{json.dumps(receipt, ensure_ascii=True, sort_keys=True)}\n```"
    return asked, answer, method, receipt


def _grounded_finite_trace(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.grounded_finite_trace import GroundedFiniteTrace, ground_finite_trace

    memory = FiniteOutcomeMemory()
    asked = "check a transition model from the supplied captures"
    try:
        spec = GroundedFiniteTrace.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = ground_finite_trace(spec, memory=memory)
    except ValueError as exc:
        return asked, "the capture model remains open", str(exc), {"status": "unresolved"}
    if result["status"] == "proved":
        certificate = result["model"]["abstraction"]
        source = "the exact state signatures and observed controls" if spec.anchors is None else "the supplied anchors and controls"
        detail = f"The repeated captures support {certificate['classes']} outcome classes under {source}."
        if spec.anchors is None:
            detail += " The coordinates identify observed states. The captures supply no terminal values."
        if result["model"].get("environment_choices"):
            detail += " The policy accounts for every independently observed and listed outcome of each variable action."
        if outcome := result.get("outcome"):
            verdict = "holds" if outcome["status"] == "proved" else "is refuted"
            if "outcome_region_targets" in result:
                states = len(result["outcome_region_targets"])
                detail += f" The measured outcome region contains {states} reachable {'state' if states == 1 else 'states'}."
            detail += f" The requested {outcome['question']} claim {verdict} under the checked reachable model."
        return asked, "a checked transition model", detail + memory.report(), result
    gap = result.get("next_observation")
    detail = "The observations do not yet establish the requested scope."
    if gap and gap.get("kind") == "observe_outcome_inventory":
        detail += f" Obtain the full list of possible outcomes of {gap['action']!r} at {gap['state']!r}."
    elif gap and gap.get("kind") == "reconcile_transition":
        pairs = [f"{witness['before_sequence']} → {witness['after_sequence']}" for witness in gap["witnesses"]]
        detail += (f" Trials of {gap['action']!r} from the same measured state reached different successors."
                   f" Compare capture pairs {' and '.join(pairs)} for an unmeasured distinction or a variable outcome.")
    elif gap and gap.get("kind"):
        detail += f" The next evidence gap is {gap['kind'].replace('_', ' ')}."
        axes = sorted(set(gap.get("sample_axes", ())) | set(gap.get("before_sample_axes", ()))
                      | set(gap.get("after_sample_axes", ())))
        recommended = [(stage, gap.get(key)) for stage, key in (
            ("at the start", "next_measurement"), ("before the action", "before_next_measurement"),
            ("after the action", "after_next_measurement"),
        )]
        for stage, measurement in recommended:
            if measurement is not None:
                if (joint := measurement.get("joint_measurement")) is not None:
                    count = joint["max_compatible_anchors"]
                    names = [json.dumps(axis) for axis in joint["axes"]]
                    labels = ", ".join(names[:-1]) + " and " + names[-1]
                    detail += (f" Exact readings of {labels} in one capture {stage} would leave at most"
                               f" {count} candidate {'state' if count == 1 else 'states'} under these anchors.")
                    continue
                count = measurement['max_compatible_anchors']
                label = json.dumps(measurement['axis'])
                if (fewest := measurement.get("min_compatible_anchors")) is not None:
                    detail += (f" An exact reading of {label} {stage} could leave as few as {fewest} candidate"
                               f" {'state' if fewest == 1 else 'states'}. Overlapping values can still leave all {count}.")
                else:
                    detail += (f" An exact reading of {label} {stage} would leave at most"
                               f" {count} candidate {'state' if count == 1 else 'states'} under these anchors.")
        if axes and not any(measurement for _, measurement in recommended):
            labels = ", ".join(json.dumps(axis) for axis in axes)
            if spec.anchors is None:
                detail += f" State discovery needs exact readings on {labels}."
            else:
                detail += f" A fresh or more precise reading could distinguish the remaining anchors on {labels}."
    return asked, "the capture model remains open", detail, result


def _observed_task_evaluation(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.observed_task_learning import (
        ObservedTaskEvaluation, describe_observed_task_evaluation, evaluate_observed_task,
    )

    memory = FiniteOutcomeMemory()
    asked = "fit an outcome evaluator from the observed trials"
    spec = ObservedTaskEvaluation.model_validate({key: value for key, value in given.items() if key != "within_s"})
    try:
        receipt = evaluate_observed_task(spec, memory=memory)
    except ValueError as error:
        return asked, "an unresolved fit", str(error), {"status": "unresolved"}
    return (*describe_observed_task_evaluation(receipt), receipt)


def _finite_trace_acquisition(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.finite_trace_acquisition import FiniteTraceAcquisitionSpec, explore_finite_snapshot

    spec = FiniteTraceAcquisitionSpec.model_validate({key: value for key, value in given.items() if key != "within_s"})
    memory = FiniteOutcomeMemory()
    result = explore_finite_snapshot(spec, memory=memory)
    asked = "acquire a policy by exploring the supplied simulated world"
    if (success := result.get("replayed_success")) is not None:
        route = " → ".join(json.dumps(action) for action in success["actions"])
        method = f"The route {route} reached the goal in two reset trials." if route else "The starting point was the goal in two reset visits."
        if result["model"]["status"] != "proved":
            method += " The rest of the world model remains open."
        if visits := result.get("control_visits"):
            method += f" I used {visits} separate control readings to find actions the ordinary observations did not expose."
        return asked, "a replayed route to the goal", method + memory.report(), result
    if result["status"] == "proved":
        _, answer, method, _ = _finite_abstraction_result(result["model"]["abstraction"], asked, show_certificate=False)
        if (replay := result.get("checked_policy_replay")) is not None:
            if replay["status"] == "verified":
                count = len(replay["actions"])
                unit = "action" if count == 1 else "actions"
                method += f" A fresh simulator run confirmed the goal after {count} policy {unit}."
            else:
                method += f" A fresh run left policy execution unresolved ({replay['reason'].replace('_', ' ')})."
    else:
        answer = "model unresolved"
        if result["model"].get("contradictory_read") is not None:
            method = "The observations disagree about a state or route. I could not verify a policy for it."
        elif result["termination"] == "control_inventory_needed":
            path = result["next_observation"]["path"]
            route = " → ".join(json.dumps(step["action"]) for step in path)
            location = f"after {route}" if route else "at the starting state"
            method = f"A complete reading of the available controls is still needed {location}."
        elif result["termination"] == "outcome_inventory_needed":
            gap = result["next_observation"]
            method = f"Obtain the full list of possible outcomes of {gap['action']!r} at {gap['state']!r}."
        else:
            method = f"Acquisition stopped with {result['termination'].replace('_', ' ')}."
    source = (
        " using action histories and the controls each visit exposed"
        if result.get("state_representation") == "public_action_history" else ""
    )
    return asked, answer, f"Collected {result['visits']} visits{source}. {method}{memory.report()}", result


def _motion_investigation(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.observed_dynamics import (
        MotionInvestigation,
        investigate_dynamics,
        position_history_observer,
        pursue_observed_target,
    )
    from core.embodiment.simulator_bridge import LocalPhysics2DSimulator

    spec = MotionInvestigation.model_validate({key: value for key, value in given.items() if key != "within_s"})
    simulator = LocalPhysics2DSimulator()
    target = (0.0, 0.0)
    resets = 0

    def read_reset(seed: int) -> tuple[float, ...]:
        nonlocal resets, target
        observation = simulator.reset(seed)
        resets += 1
        target = observation.target
        return observation.position if spec.position_only else (*observation.position, *observation.velocity)

    def read_step(action: tuple[float, ...]) -> tuple[float, ...]:
        observation = simulator.step((action[0], action[1]))
        return observation.position if spec.position_only else (*observation.position, *observation.velocity)

    reset, advance = read_reset, read_step
    if spec.position_only:
        reset, advance = position_history_observer(reset, advance, controls=2)
    result = investigate_dynamics(reset, advance, controls=2, seed=spec.seed, tolerance=1e-5)
    asked = "investigate how the local simulator's motion responds to its controls"
    evidence = {"status": result["status"], "law": result}
    if spec.position_only:
        evidence.update(state_representation="position_history", reset_probe_steps=resets)
    if result["status"] != "proved":
        return asked, "the transition law is unresolved", "The fitted law failed its identification or prediction check.", (
            evidence if spec.position_only else result
        )
    count, checks = len(result["fit"]), len(result["checks"])
    state_description = "position and displacement between observations" if spec.position_only else "position and velocity"
    method = (
        f"I fitted {state_description} from {count} observed interventions, then predicted {checks} new steps."
        f" The largest held-out error was {result['maximum_error']:.3g} in simulator coordinates."
        " The result covers the region probed in these trials."
    )
    if not spec.try_goal:
        return asked, "a checked local transition law", method, evidence if spec.position_only else result
    state = reset(spec.seed * 16 + 12)
    pursuit = pursue_observed_target(
        result, state, target, advance, steps=160, arrival_error=.02,
        stationary_error=.002 if spec.position_only else .02,
    )
    evidence.update(status=pursuit["status"], pursuit=pursuit)
    if spec.position_only:
        evidence["reset_probe_steps"] = resets
    detail = f"On a new reset I checked {len(pursuit['trials'])} control steps."
    target = "the target was reached" if pursuit["status"] == "proved" else "the target remains unresolved"
    return asked, target, f"{method} {detail}", evidence


def _stochastic_choice_acquisition(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.stochastic_choice_acquisition import (
        StochasticChoiceWorld, describe_stochastic_comparison, explore_stochastic_snapshot,
    )

    spec = StochasticChoiceWorld.model_validate({key: value for key, value in given.items() if key != "within_s"})
    result = explore_stochastic_snapshot(spec)
    return (*describe_stochastic_comparison(spec, result),
            {"status": result["status"], "statistical_comparison": result})


def _finite_abstraction_transfer(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_state_abstraction import (
        AmbiguousActionCorrespondence,
        FiniteCompositionCheck,
        FiniteObservationWorld,
        FiniteOutcomeSource,
        compose_finite_outcomes,
        discover_finite_action_correspondence,
        discover_finite_correspondences,
        recheck_finite_outcome_composition,
        repair_finite_outcomes,
        transfer_finite_abstraction,
        transfer_finite_outcomes,
    )
    from core.runtime.chat_delivery_journal import canonical_request_hash

    asked = "check reuse of the retained behavior classes"
    discover = given.get("discover_actions") is True
    discover_observations = given.get("discover_observations") is True
    observations = given.get("observations", {})
    observation_anchors = observations
    try:
        target = FiniteObservationWorld.model_validate(given["target"])
        states, actions = given.get("states"), given.get("actions", {})
        repair = given.get("repair_changed") is True
        if repair and given.get("outcome_only") is not True:
            raise ValueError("changed dependencies can be repaired for outcome certificates")
        supplied = given.get("sources")
        composition_receipt = given.get("composition_receipt")
        if composition_receipt is not None and supplied is None:
            raise ValueError("composition replay needs its source proofs")
        if supplied is not None and (not repair or given.get("source") is not None or given.get("receipt") is not None):
            raise ValueError("multiple source proofs require outcome repair and replace the single source and receipt")
        source = FiniteObservationWorld.model_validate(given.get("source")) if supplied is None else None
        if given.get("outcome_only") is True:
            if states is not None or actions or observations or discover or discover_observations or given.get("composition"):
                raise ValueError("outcome transfer compares choices and results without matching individual operations")
            if repair:
                if source is None:
                    if not isinstance(supplied, list) or not 2 <= len(supplied) <= 8:
                        raise ValueError("supply between two and eight source proofs")
                    sources = [FiniteOutcomeSource.model_validate(item) for item in supplied]
                    if composition_receipt is not None:
                        if not isinstance(composition_receipt, dict) or not recheck_finite_outcome_composition(
                            sources, target, composition_receipt,
                        ):
                            raise ValueError("the composition receipt does not match its sources and target")
                        _, answer, method, _ = _finite_abstraction_result(
                            composition_receipt["certificate"], asked,
                            show_certificate=given.get("show_certificate") is True, asked_start=target.start,
                        )
                        return "replay the composed outcome proof", answer, (
                            f"{method} Rechecked {composition_receipt['reused_classes']} reused classes against the source proofs."
                        ), composition_receipt
                    result = compose_finite_outcomes(sources, target)
                else:
                    result = repair_finite_outcomes(source, given["receipt"], target)
                _, answer, method, _ = _finite_abstraction_result(
                    result["certificate"], asked, show_certificate=given.get("show_certificate") is True,
                    asked_start=target.start,
                )
                return "repair the outcome proof after a change", answer, (
                    f"{method} Reused {result['reused_classes']} checked classes and "
                    f"worked out {result['resolved_classes']} affected classes."
                ), result
            receipt = transfer_finite_outcomes(source, given["receipt"], target)
            return _finite_abstraction_result(
                receipt, asked, show_certificate=given.get("show_certificate") is True, asked_start=target.start,
            )
        if discover or discover_observations:
            if states is not None:
                raise ValueError("symbol discovery derives the state correspondence from the two observed worlds")
            if discover_observations:
                actions, observations = discover_finite_correspondences(
                    source, target, actions, observations, discover_actions=discover,
                )
            else:
                actions = discover_finite_action_correspondence(
                    source, target, actions, observation_correspondence=observations,
                )
        raw_composition = given.get("composition")
        composition = FiniteCompositionCheck.model_validate(raw_composition) if raw_composition is not None else None
        transferred = transfer_finite_abstraction(
            source, given["receipt"], target, states, actions, observation_correspondence=observations,
            composition=composition,
        )
    except AmbiguousActionCorrespondence as exc:
        alternatives = " or ".join(json.dumps(name) for name in exc.source_candidates)
        method = (f"{exc}. {json.dumps(exc.target_action)} could correspond to {alternatives}. "
                  "An observation that distinguishes those choices would let me check the correspondence.")
        return asked, "transfer unresolved", method, {
            "status": "unresolved",
            "next_observation": {"kind": f"distinguish_{exc.kind}", exc.kind: exc.target_action,
                                 "alternatives": exc.source_candidates},
        }
    except ValueError as exc:
        return asked, "transfer unresolved", str(exc), {"status": "unresolved"}
    effect = transferred["composition"] if composition is not None else None
    receipt = transferred["certificate"] if effect is not None else transferred
    show_certificate = given.get("show_certificate") is True
    result = _finite_abstraction_result(receipt, asked, show_certificate=show_certificate and effect is None)
    if not (discover or observations or discover_observations or effect is not None):
        return result
    question, answer, method, certificate = result
    evidence: dict[str, Any] = {"actions": actions, "certificate_sha256": receipt["receipt_sha256"]}
    if observation_anchors:
        evidence["declared_observations"] = observation_anchors
    if discover_observations:
        evidence["observations"] = observations
    observed = {**evidence, "correspondence_sha256": canonical_request_hash(evidence)}
    correspondence = ", ".join(f"{json.dumps(name)} ↔ {json.dumps(actions[name])}" for name in sorted(actions))
    description = f"The observed action correspondence is {correspondence}. " if correspondence else ""
    if discover_observations:
        description += "The observation labels were matched by their place in the transition models. "
    elif observations:
        description += "This check uses the supplied correspondence between observation labels. "
    proof: dict[str, Any] = {
        "status": "proved", "certificate": certificate, "observed_correspondence": observed,
    }
    if effect is None:
        return question, answer, f"{description}{method}", proof
    proof["composition"] = effect
    proof["status"] = effect["status"]
    answer = {
        "proved": "The composed operations preserve behavior",
        "refuted": "The composed operations differ",
        "unresolved": "Neither complete program is available from any corresponding state",
    }[effect["status"]]
    scope = (f"Checked {effect['states_checked']} target states. Both complete programs reach the same behavior "
             f"from {effect['applicable_states']} starts. "
             f"Both are unavailable from {effect['blocked_states']} starts.")
    if effect["programs"].get("comparison") == "checkpoints":
        scope += " The comparison covers the end of every repeated block."
    if witness := effect["counterexample"]:
        source_after = witness["source_after_class"]
        target_after = witness["target_after_class_in_source"]
        if source_after is None or target_after is None:
            blocked_world = "source" if source_after is None else "target"
            difference = f"only the {blocked_world} program is unavailable"
        else:
            difference = f"the source ends in class {source_after} and the target ends in source class {target_after}"
        at = f", at block {witness['checkpoint']}," if "checkpoint" in witness else ","
        scope += f" From target state {json.dumps(witness['target_state'])}{at} {difference}."
    if show_certificate:
        scope += f"\n\n```json\n{json.dumps(proof, ensure_ascii=True, sort_keys=True)}\n```"
    return "check whether composed operations preserve behavior", answer, f"{description}{method} {scope}", proof


def _finite_abstraction_result(
    receipt: dict[str, Any], asked: str, *, show_certificate: bool, asked_start: str = "",
) -> _EngineAnswer:
    value, turns = receipt["outcomes"][receipt["start_class"]]
    moves = (receipt["optimal_actions"][receipt["start_class"]] if "optimal_actions" in receipt
             else receipt["optimal_actions_by_state"][asked_start])
    if turns < 0:
        terminal = "At the start, the model's optimal choices have value 0. No terminal distance was established."
    elif turns == 0:
        terminal = f"The starting state is already terminal, with value {value}."
    else:
        actions = "action" if turns == 1 else "actions"
        terminal = f"With optimal choices in the model, the starting state reaches terminal value {value} in {turns} {actions}."
    if moves:
        description = "An optimal first action is" if len(moves) == 1 else "The optimal first actions are"
        named = json.dumps(moves[0] if len(moves) == 1 else moves)
        terminal += f" {description} {named}."
    basis = ("The classes preserve who acts, terminal values and reachable successor classes. "
             "Each state keeps its own legal actions." if asked_start and "optimal_actions_by_state" in receipt
             else "Every class preserves observations, legal actions and successor classes in the supplied model.")
    method = f"{basis} {terminal}"
    if show_certificate:
        method += f"\n\n```json\n{json.dumps(receipt, ensure_ascii=True, sort_keys=True)}\n```"
    states, classes = receipt["states"], receipt["classes"]
    return (
        asked,
        f"{classes} exact classes covering {states} states",
        method,
        receipt,
    )


def _definitions(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.what_is_defined import worked_out
    from core.reasoning.defined_operations import UnreadError

    asked = "; ".join(given["asked"])
    evidence = {"schema": "aura.defined_values.v1", "definitions": len(given["definitions"]), "examples": len(given["examples"])}
    try:
        values = worked_out(given)
    except UnreadError as why:
        return asked, "unresolved", f"The definitions do not settle this: {why}.", {**evidence, "status": "unresolved"}
    return asked, "; ".join(values), "It is worked out exactly from the definitions given.", {**evidence, "status": "proved", "values": values}


def _changes_of_hands(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.reasoning.what_changes_hands import worked_out

    return worked_out(given)


def _count_of_a_kind(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.how_many_of_a_kind import worked_out

    return worked_out(given)


def _plain_statements(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.what_plain_statements_come_to import engine_answer

    return engine_answer(given)


def _statements(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.reasoning.what_is_said import NOT_SETTLED, what_follows

    came_to = what_follows(given)
    asked = "; ".join(question["words"] for question in given["asked"])
    evidence = {"schema": "aura.what_follows.v1", "status": "unresolved" if None in came_to else "proved", "answers": came_to,
                "statements": len(given["claims"])}
    if None in came_to:
        return asked, "unresolved", "The statements that were read leave this open, or cannot all hold.", evidence
    said = "; ".join(", ".join(f"{part['name']}: {one}" if part["name"] else one for part, one in zip(question["parts"], found, strict=True))
                     for question, found in zip(given["asked"], came_to, strict=True))
    open_ = any(NOT_SETTLED in one for one in came_to if one)
    how = "more than one way fits all of them where it is not settled" if open_ else "nothing else is possible"
    return asked, said, f"All {len(given['claims'])} statements were put together, and {how}.", evidence


#: Each engine, by name: what it is given, to what it was asked, what it came to and how that is known.
def _strict_comparison_order(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.strict_comparisons import StrictComparisonProblem, premises_written, prove_comparison_order

    spec = StrictComparisonProblem.model_validate({key: value for key, value in given.items() if key != "within_s"})
    asked = f"find the {spec.find} in the supplied order for {spec.dimension}"
    proof = prove_comparison_order(spec)
    if proof["status"] == "proved":
        return asked, proof["answer"], f"The strict order of {proof['items']} items has one {spec.find}, from {premises_written(proof, spec.dimension)}.", proof
    if "cycle" in proof:
        return asked, "unresolved", "The comparisons contain a strict cycle.", proof
    return asked, "unresolved", f"The comparisons permit {len(proof['possible'])} different answers.", proof


def _integer_list_function(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.integer_list_function import IntegerListFunction, compile_integer_list_function

    asked = "construct the supplied integer list function"
    spec = IntegerListFunction.model_validate({key: value for key, value in given.items() if key != "within_s"})
    try:
        code, primitive, proof = compile_integer_list_function(spec)
    except ValueError as exc:
        return asked, "unresolved", str(exc), {"status": "unresolved"}
    return asked, f"```python\n{code}\n```", f"The function applies Python's {primitive} to the declared input.", proof


def _finite_nonloss(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_nonloss import FiniteNonLoss, prove_finite_nonloss

    spec = FiniteNonLoss.model_validate({key: value for key, value in given.items() if key != "within_s"})
    asked = "prove a defensive strategy in the supplied finite game"
    proof = prove_finite_nonloss(spec)
    if proof["status"] != "proved":
        return asked, "non-loss unresolved", proof["reason"], proof
    direction = "at least" if spec.side == "hers" else "at most"
    return asked, f"a checked guarantee of a value {direction} zero", (
        f"The strategy stays within {len(proof['invariant'])} observed states against every permitted response."
    ), proof


def _finite_strategy_repair(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_outcome_laws import FiniteStrategyRepair, repair_finite_strategy

    asked = "check whether the strategy can avoid the specified outcomes"
    try:
        spec = FiniteStrategyRepair.model_validate({key: value for key, value in given.items() if key != "within_s"})
        proof = repair_finite_strategy(spec)
    except ValueError as exc:
        return asked, "the strategy is unresolved", str(exc), {"status": "unresolved"}
    path = proof.get("counterexample")
    example = ""
    if path:
        steps = " → ".join(json.dumps(edge["action"]) for edge in path[:5])
        example = f" One route to a forbidden outcome begins {steps}." if len(path) > 5 else (
            f" One route to a forbidden outcome is {steps}."
        )
    if not proof["guaranteed"]:
        return asked, "no defensive strategy can guarantee avoidance from the supplied start", (
            "The checked counterstrategy reaches one of the specified outcomes against every legal defense." + example
        ), proof
    coverage = proof["coverage"]
    guarantee = (
        f"The checked safe region covers {coverage['state_count']} states and "
        f"{coverage['action_count']} allowed actions grouped by successor."
    )
    if proof["original"]["status"] == "proved":
        return asked, "the preferred choices admit a guaranteed defense", guarantee, proof
    count = len(proof["changes"])
    change = next(iter(proof["changes"].values()))
    revision = f"I changed {json.dumps(change['before'])} to {json.dumps(change['after'])}"
    if count > 1:
        revision += f" and changed {count - 1} other preferred choices"
    return asked, "a revised strategy guarantees avoidance", (
        f"{revision}. {guarantee}{example}"
    ), proof


def _finite_outcome_law(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_outcome_laws import FiniteOutcomeLaw, prove_finite_outcome_law

    asked = "check the requested outcome under the declared transition rules"
    try:
        spec = FiniteOutcomeLaw.model_validate({key: value for key, value in given.items() if key != "within_s"})
        proof = prove_finite_outcome_law(spec)
    except ValueError as exc:
        return asked, "the outcome is unresolved", str(exc), {"status": "unresolved"}
    yes, no = {
        "possible": ("the target is reachable", "the target is impossible from this start"),
        "inevitable": ("the target is inevitable", "some continuations avoid the target"),
        "force": ("the named side can force the target", "the named side cannot force the target"),
        "avoid": ("the named side can prevent the target indefinitely", "the named side cannot guarantee avoiding the target"),
    }[spec.question]
    return asked, yes if proof["status"] == "proved" else no, (
        f"The checked claim holds at {len(proof['passing_states'])} of {len(spec.world.states)} declared states. "
        "The proof checks the governing choices without calculating an optimal duration."
    ), proof


def _finite_impossibility(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_outcome_laws import FiniteImpossibility, prove_finite_impossibility

    asked = "test which declared restrictions make an outcome impossible"
    try:
        spec = FiniteImpossibility.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = prove_finite_impossibility(spec)
    except ValueError as exc:
        return asked, "impossibility is unresolved", str(exc), {"status": "unresolved"}
    if result["status"] == "refuted":
        return asked, "the outcome is possible", "The receipt gives a legal path under the original rules.", result
    return asked, "the outcome is impossible in the checked scope", (
        f"The proof survives waiving {len(result['waived_assumptions'])} restrictions. "
        "Each remaining restriction excludes a concrete path within this catalogue of alternatives."
    ), result


def _finite_outcome_bounds(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_outcome_laws import FiniteOutcomeBounds, prove_finite_outcome_bounds

    asked = "establish the requested game-value bounds"
    try:
        spec = FiniteOutcomeBounds.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = prove_finite_outcome_bounds(spec)
    except ValueError as exc:
        return asked, "outcome bounds are unresolved", str(exc), {"status": "unresolved"}
    lower, upper = result["value_bounds"]
    answer = f"the value is {lower}" if lower == upper else f"the value lies between {lower} and {upper}"
    return asked, answer, "The checked strategy certificates establish the bound without a distance calculation.", result


def _finite_outcome_transfer(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_outcome_laws import FiniteOutcomeTransfer, transfer_finite_outcome_law

    asked = "check whether the outcome law carries over to the concrete rules"
    try:
        spec = FiniteOutcomeTransfer.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = transfer_finite_outcome_law(spec)
    except ValueError as exc:
        return asked, "outcome transfer is unresolved", str(exc), {"status": "unresolved"}
    if result["status"] == "unresolved":
        reason = result.get("reason") or result["witness"]["reason"]
        return asked, "outcome transfer is unresolved", reason.capitalize() + ".", result
    if (path := result.get("path")) is not None:
        steps = f" in {len(path)} steps" if path else " at the starting state"
        return asked, "the target is reachable", f"The concrete witness reaches it{steps}.", result
    if result["status"] == "refuted":
        answer = {
            "possible": "the target remains unreachable",
            "inevitable": "there is a way the target can be avoided",
            "force": "the target cannot be forced",
            "avoid": "the other side can force the target",
        }[result["question"]]
    else:
        answer = "the checked guarantee carries over"
    return asked, answer, f"I checked the necessary conditions in {result['checked_states']} concrete states.", result


def _finite_outcome_refinement(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_state_abstraction import FiniteOutcomeRefinement, refine_finite_outcomes

    spec = FiniteOutcomeRefinement.model_validate({key: value for key, value in given.items() if key != "within_s"})
    asked = "test and refine the proposed outcome classes"
    result = refine_finite_outcomes(spec)
    if spec.features is not None:
        asked = ("find the least costly sufficient readout" if spec.feature_costs is not None
                 else "find the smallest sufficient set of declared features")
        if result["status"] != "proved":
            return asked, "feature ablation unresolved", result["reason"].capitalize() + ".", result
        proof = result["certificate"]
        if spec.preserve != "transitions":
            cost = (
                f" The verified minimum under the supplied costs is {result['realized_cost']}."
                if "realized_cost" in result else ""
            )
            return asked, f"{len(result['kept_features'])} retained features", (
                f"The retained features determine the checked {spec.preserve} across {proof['states']} observed "
                f"states. This readout establishes equivalence for that consequence alone.{cost}"
            ), result
        return asked, f"{len(result['kept_features'])} retained features", (
            f"The checked representation preserves outcomes and legal optimal actions across "
            f"{proof['states']} observed states in {proof['classes']} classes."
        ), result
    if result["status"] == "proved":
        proof = result["certificate"]
        return asked, f"{proof['classes']} independently checkable classes", (
            f"I checked {proof['states']} observed states. The initial abstraction required {result['rounds']} refinements."
        ), result
    gap = result["counterexamples"][-1]
    return asked, "abstraction unresolved", (
        f"The refinement budget ended with {gap['first']} and {gap['second']} disagreeing on {gap['difference']}."
    ), result


def _finite_consequence_query(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_state_abstraction import FiniteConsequenceQuery, query_finite_consequence

    spec = FiniteConsequenceQuery.model_validate({key: value for key, value in given.items() if key != "within_s"})
    result = query_finite_consequence(spec)
    asked = "determine whether the available observations settle the outcome"
    if result["status"] == "proved":
        return asked, f"checked consequence {result['consequence']}", (
            f"The result agrees across all {result['compatible_states']} compatible states in the checked family."
        ), result
    if observation := result.get("next_observation"):
        return asked, "the outcome remains open", (
            f"Measure {json.dumps(observation['feature'])} next. It starts a procedure with minimum worst-case "
            f"remaining cost {result['remaining_worst_case_cost']} under the supplied costs and checked alternatives."
        ), result
    return asked, "the outcome remains open", result["reason"].capitalize() + ".", result


def _finite_consequence_transfer(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_state_abstraction import FiniteConsequenceTransfer, transfer_finite_consequences

    asked = "verify whether the earlier feature readout still answers the same question after a change"
    try:
        spec = FiniteConsequenceTransfer.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = transfer_finite_consequences(spec)
    except ValueError as exc:
        return asked, "consequence transfer unresolved", str(exc), {"status": "unresolved"}
    counts = result["states_by_result"]
    return asked, f"the prior readout is {result['transfer']}", (
        f"It gives the same {result['preserves']} in {counts['preserved']} states. "
        f"There are {counts['changed']} changed results and {counts['uncovered']} unseen feature combinations."
    ), result


def _ranked_threshold_game(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.ranked_threshold_game import RankedThresholdGame, solve_ranked_threshold_game

    asked = "solve the alternating game with the declared linear stopping condition"
    try:
        spec = RankedThresholdGame.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = solve_ranked_threshold_game(spec)
    except ValueError as exc:
        return asked, "ranked game unresolved", str(exc), {"status": "unresolved"}
    distance = result["distance"]
    answer = "the opponent can keep the target out of reach" if distance is None else f"{distance} actions under optimal play"
    change = -int(result["rank_decrease_per_round"])
    return asked, answer, (
        f"The starting amount above the threshold is {result['initial_rank']}. "
        f"The signed change over one full round of optimal play is {change}. "
        "I checked for the first crossing after either player's action."
    ), result


def _finite_subgoals(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_subgoal import FiniteSubgoal, prove_finite_subgoals

    asked = "find necessary intermediate states on the way to the declared goal"
    try:
        spec = FiniteSubgoal.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = prove_finite_subgoals(spec)
    except ValueError as exc:
        return asked, "the subgoal check is unresolved", str(exc), {"status": "unresolved"}
    necessary = result["mandatory_intermediate_states"]
    if not result["reaches_goal"]:
        return asked, "no successful path", "The goal is unreachable in the declared transition graph.", result
    explanation = f"The states common to every successful path are {json.dumps(necessary)}."
    if (check := result.get("waypoint_check")) is not None:
        if check["necessary_to_guarantee_goal"]:
            explanation += " A strategy that guarantees success cannot also guarantee avoiding the proposed waypoints."
        elif check["can_force_goal_while_avoiding"]:
            explanation += " There is a strategy that guarantees success while avoiding the proposed waypoints."
        else:
            explanation += " The original start has no strategy that guarantees reaching the goal."
    return asked, f"{len(necessary)} necessary intermediate states", explanation, result


def _finite_product_comparison(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_product_game import FiniteProductComparison, compare_finite_products

    asked = "measure the effect of a rule change on the declared population"
    try:
        spec = FiniteProductComparison.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = compare_finite_products(spec)
    except ValueError as exc:
        return asked, "the population comparison is unresolved", str(exc), {"status": "unresolved"}
    population = result["represented_positions"]
    return asked, f"{result['changed_positions']} positions changed", (
        f"Compared the exact {spec.consequence} across {population} positions by checking "
        f"{result['examined_classes']} shared classes. Each kind of change has a concrete example in the receipt."
    ), result


def _finite_product_barrier(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_product_game import FiniteProductBarrier, prove_finite_product_barrier

    asked = "check whether a conserved property forbids reaching the target family"
    try:
        spec = FiniteProductBarrier.model_validate({key: value for key, value in given.items() if key != "within_s"})
        proof = prove_finite_product_barrier(spec)
    except ValueError as exc:
        return asked, "the barrier is unresolved", str(exc), {"status": "unresolved"}
    if proof["status"] != "proved":
        return asked, "the barrier is unresolved", proof["reason"].capitalize() + ".", proof
    if proof.get("method") == "control reachability":
        return asked, "the target family is unreachable", "No sequence of declared actions enters the target control state.", proof
    if "state_potentials" in proof:
        return asked, "the target family is unreachable", (
            f"The coordinate residue adjusted for the control state stays at {proof['origin_residue']} modulo {proof['modulus']}. "
            f"At the specified target state, every point in the target family instead has adjusted residue {proof['target_residue']}."
        ), proof
    return asked, "the target family is unreachable", (
        f"Every allowed transition preserves a residue of {proof['origin_residue']} modulo {proof['modulus']}. "
        f"Every point in the target family has residue {proof['target_residue']}."
    ), proof


def _finite_strategic_progress(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_progress import FiniteProgress, discover_finite_progress

    asked = "find a decreasing measure that guarantees reaching the goal"
    try:
        spec = FiniteProgress.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = discover_finite_progress(spec)
    except ValueError as exc:
        return asked, "the progress proof is unresolved", str(exc), {"status": "unresolved"}
    if result["status"] != "proved":
        return asked, "the progress proof is unresolved", result["reason"].capitalize() + ".", result
    return asked, f"success is guaranteed within {result['upper_bound']} actions", (
        f"The checked strategy decreases a measure of {len(result['coefficients'])} observed features at every step. "
        f"The receipt covers the strategy and every opposing reply across {len(result['proved_region'])} states."
    ), result


def _symbolic_strategy(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.symbolic_strategy import SymbolicStrategy, SymbolicStrategyInput, prove_symbolic_strategy

    asked = "The symbolic strategy check"
    try:
        submitted = SymbolicStrategyInput.model_validate({key: value for key, value in given.items() if key != "within_s"})
        spec = SymbolicStrategy.model_validate(submitted.model_dump(exclude={"sources"}))
        result = prove_symbolic_strategy(spec, sources=submitted.sources)
    except ValueError as exc:
        return asked, "the strategy is unresolved", str(exc), {"status": "unresolved"}
    if result["status"] != "proved":
        gap = result.get("first_unproved_obligation", result.get("reason"))
        return asked, "the strategy is unresolved", f"I could not establish {gap}.", result
    conclusion = "a verified winning strategy" if spec.objective == "win" else "a verified non-loss strategy"
    population = result["initial_configurations"]
    power = len(population) - 1
    count = f"10^{power}" if power > 6 and population == "1" + "0" * power else f"{int(population):,}"
    reused = result.get("reused_obligations")
    return asked, conclusion, (
        f"The strategy holds across all {count} starting configurations. "
        f"I checked {result['obligations']} algebraic obligations covering the strategy and every legal opposing reply."
        + (f" {len(reused)} used previously verified witnesses." if reused else "")
    ), result


def _symbolic_strategy_transfer(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.symbolic_strategy import SymbolicStrategyTransfer, transfer_symbolic_strategy

    asked = "The strategy transfer check"
    try:
        spec = SymbolicStrategyTransfer.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = transfer_symbolic_strategy(spec)
    except ValueError as exc:
        return asked, "an unresolved correspondence", str(exc), {"status": "unresolved"}
    if result["status"] != "proved":
        return asked, "an unresolved correspondence", result["reason"].capitalize() + ".", result
    return asked, "a verified strategy in the target coordinates", (
        f"I rechecked {result['obligations']} algebraic obligations using the original witnesses. "
        "I reused the checked policy without solving for a new one."
    ), result


def _finite_time(given: Mapping[str, Any]) -> _EngineAnswer:
    from core.cognition.finite_time import FiniteTime, advance_finite_time, verify_first_arrivals

    asked = "find the possible destinations after composing the supplied transitions"
    try:
        spec = FiniteTime.model_validate({key: value for key, value in given.items() if key != "within_s"})
        result = advance_finite_time(spec)
    except ValueError as exc:
        return asked, "the time calculation is unresolved", str(exc), {"status": "unresolved"}
    if result["status"] != "proved":
        return asked, "the time calculation is unresolved", result["reason"].capitalize() + ".", result
    if spec.horizon == "within":
        if not verify_first_arrivals(spec, result["first_arrivals"]):
            return asked, "the time calculation is unresolved", (
                "The earliest steps did not pass the transition check."
            ), {"status": "unresolved", "reason": "first_arrival_verification_failed"}
        description = (
            f"I found the states reachable within {result['steps']} steps by checking first arrivals "
            f"in {result['frontier_rounds']} rounds. The receipt gives the earliest step for each state."
        )
        from collections import Counter

        arrivals = Counter(result["first_arrivals"].values())
        if len(arrivals) > 1:
            steps = sorted(arrivals)
            # A point is an exact count at a visited horizon. Large graphs
            # retain every arrival in the receipt and show up to 128 steps.
            shown = {steps[index * (len(steps) - 1) // 127] for index in range(128)}
            points: list[list[int]] = []
            count = 0
            for step in steps:
                count += arrivals[step]
                if step in shown:
                    points.append([step, count])
            plot = {
                "title": "Reachable states by step", "basis": "computed", "interactive": True,
                "caption": "Each point gives the exact number of states reachable by that step in the supplied model.",
                "axes": ["Step", "Distinct reachable states"],
                "series": [{"label": "Possible destinations", "mode": "points", "points": points}],
            }
            description += f"\n\n```aura-plot\n{json.dumps(plot, separators=(',', ':'))}\n```"
        return asked, f"{result['reachable_states']} possible destinations", description, result
    return asked, f"{result['reachable_states']} possible destinations", (
        f"I computed the states reachable after exactly {result['steps']} steps by composing the transition relation "
        f"in {result['squared_relations']} rounds of squaring over {result['relation_states']} states "
        "reachable from the supplied starts. The receipt names every resulting state."
    ), result


_EngineAnswer = tuple[str, str, str] | tuple[str, str, str, dict[str, Any]]
# These workers are pure, deterministic, and cheap enough that the result
# can be derived again both on receipt and when retained evidence is used.
_REPLAYABLE_ENGINES: dict[str, Callable[[Mapping[str, Any]], _EngineAnswer]] = {
    "scale diagram": _scale_diagram,
    "paired delimiters": complete_delimiter_prefix,
    "count relations": _count_relations,
    "finite predicate reading": solve_predicate_question,
    "finite transition account": settle_transition_account,
    "prediction from observations": _observation_prediction,
    "boolean expression": evaluate_boolean_expression,
    "boolean law": derive_boolean_law,
    "boolean law application": apply_boolean_law,
}


def passes_required_replay(engine: str, given: Mapping[str, Any], claimed: tuple[Any, ...]) -> bool:
    """Enforce an exact replay wherever the worker declares one.

    Other specialists retain their existing result contracts. A replay of
    one of these workers has to reproduce the answer and evidence, including
    the types of the serialized values.
    """
    replay = _REPLAYABLE_ENGINES.get(engine)
    if replay is None:
        return True
    from core.runtime.chat_delivery_journal import canonical_request_hash

    try:
        # Map the tuple into a named envelope so receipt hashing keeps each
        # field and JSON value type distinct.
        return canonical_request_hash({"result": replay(given)}) == canonical_request_hash({"result": claimed})
    except (TypeError, ValueError, KeyError, RecursionError):
        return False


ENGINES: dict[str, Callable[[Mapping[str, Any]], _EngineAnswer]] = {
    "mathematics": _mathematics, "inequalities": _inequalities, "logic": _logic, "together": _together,
    "strict comparison order": _strict_comparison_order, "integer list function": _integer_list_function,
    "arrangement": _arrangement, "statements": _statements, "definitions": _definitions, "changes of hands": _changes_of_hands,
    "count of a kind": _count_of_a_kind, "plain statements": _plain_statements,
    "grid": _grid, "game": _game, "total": _total, "sequence": _sequence,
    "how many": _how_many, "how sure": _how_sure, "quantity": _quantity, "floor": _floor,
    "observed_procedure": _observed_procedure, "observed procedure comparison": _observed_procedure_comparison,
    "procedure observation": _procedure_observation,
    "finite state abstraction": _finite_state_abstraction, "finite outcome refinement": _finite_outcome_refinement,
    "finite consequence transfer": _finite_consequence_transfer, "finite consequence query": _finite_consequence_query,
    "ranked threshold game": _ranked_threshold_game,
    "finite subgoals": _finite_subgoals,
    "finite product comparison": _finite_product_comparison, "finite product barrier": _finite_product_barrier,
    "finite strategic progress": _finite_strategic_progress,
    "symbolic strategy": _symbolic_strategy, "symbolic strategy transfer": _symbolic_strategy_transfer,
    "finite time": _finite_time, "distinct placements": _distinct_placements,
    "finite history game": _finite_history_game,
    "finite non-loss": _finite_nonloss,
    "finite outcome law": _finite_outcome_law,
    "finite strategy repair": _finite_strategy_repair,
    "finite impossibility": _finite_impossibility,
    "finite outcome bounds": _finite_outcome_bounds,
    "finite outcome transfer": _finite_outcome_transfer,
    "grounded finite trace": _grounded_finite_trace,
    "observed task evaluation": _observed_task_evaluation,
    "finite product game": _finite_product_game, "finite trace model": _finite_trace_model, "finite trace acquisition": _finite_trace_acquisition,
    "finite transition account": settle_transition_account,
    "stochastic choice acquisition": _stochastic_choice_acquisition,
    "motion investigation": _motion_investigation,
    "finite abstraction transfer": _finite_abstraction_transfer,
    "quantity bounds": bound_supplied_quantity, "python syntax": _python_syntax,
    "integer function plot": _integer_function_plot, **_REPLAYABLE_ENGINES,
    "thermal equilibration": _thermal_equilibration,
    "numeric scale": _numeric_scale,
    "lattice path": _lattice_path, "lattice tiles": _lattice_tiles,
}


async def worked_apart(engine: str, given: Mapping[str, Any], *, within_s: float) -> Worked | DeferredWork | None:
    """Work within a shared admission and execution budget."""
    import asyncio

    from core.runtime.control_plane import AdmissionPriority, AdmissionRequest, WorkClass
    from core.runtime.service_access import optional_service
    from core.runtime.turn_outcome import current_turn

    if engine not in ENGINES or not math.isfinite(within_s) or within_s <= 0.0:
        return None
    admission = optional_service("resource_admission")
    if admission is None:
        return await _run_worker(engine, given, within_s=within_s)

    turn = current_turn()
    foreground = turn is not None and turn.origin == "user_chat"
    owner = asyncio.current_task()
    worker: asyncio.Task[Worked | DeferredWork | None] | None = None
    preempted = ""

    def yield_worker(reason: str) -> None:
        nonlocal preempted
        if not preempted and (worker is None or not worker.done()):
            preempted = reason
            if worker is not None:
                worker.cancel()

    request = AdmissionRequest(
        owner="cognition.worked_apart",
        work_class=WorkClass.EXACT_COMPUTE,
        lane="specialist_cpu",
        priority=AdmissionPriority.FOREGROUND if foreground else AdmissionPriority.BACKGROUND,
        timeout_s=within_s if foreground else 0.0,
        lease_ttl_s=within_s,
        preemptible=not foreground,
        estimated_memory_mb=MOST_BYTES / (1 << 20),
        metadata={"backend": engine},
    )
    deadline = time.monotonic() + within_s
    try:
        async with asyncio.timeout(within_s):
            decision = await admission.acquire(request, holder_task=owner, on_preempt=yield_worker)
    except TimeoutError:
        held = {"request_id": request.request_id, "outcome": "timed_out", "reason": "admission_budget_exhausted",
                "capacity": request.to_dict()}
        if turn is not None:
            turn.record_receipt("specialist_resource_admission", {"backend": engine, **held})
        return DeferredWork(held)

    held = {key: value for key, value in decision.to_dict().items()
            if key in {"request_id", "outcome", "reason", "receipt_id", "pressure"}}
    try:
        if turn is not None:
            turn.record_receipt("specialist_resource_admission", {"backend": engine, **held})
        if not decision.admitted:
            return DeferredWork({**held, "capacity": request.to_dict()})
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return DeferredWork({**held, "outcome": "timed_out", "reason": "admission_budget_exhausted",
                                 "capacity": request.to_dict()})
        if not preempted:
            worker = asyncio.create_task(_run_worker(engine, given, within_s=remaining))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                if owner is not None and owner.cancelling():
                    if not worker.done() and not worker.cancelling():
                        worker.cancel()
                    # Keep the lease until the subprocess gateway has reaped
                    # the child, including when a preemption raced this cancel.
                    while not worker.done():
                        try:
                            await asyncio.wait({worker})
                        except asyncio.CancelledError:
                            continue
                    raise
                if not preempted:
                    raise
        return DeferredWork({**held, "outcome": "preempted", "reason": preempted, "capacity": request.to_dict()})
    finally:
        if decision.admitted:
            await admission.release(decision.lease_id, reason=preempted or "specialist_cpu_released",
                                    preempted=bool(preempted))


async def _run_worker(engine: str, given: Mapping[str, Any], *, within_s: float) -> Worked | DeferredWork | None:
    import asyncio
    import logging
    import signal
    import subprocess

    from core.cognition.finite_outcome_memory import finite_outcome_scope
    from core.governance_context import local_internal_governed_scope
    from core.runtime.constrained_exec import scrubbed_env
    from core.runtime.state_ownership import state_root
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    logger = logging.getLogger("Aura.Cognition.WorkedApart")
    problem = json.dumps({"engine": engine, "given": {**given, "within_s": within_s}})
    family = finite_outcome_scope()
    # This namespace comes from the admitted conversation. A form cannot
    # choose which other principal's work is available to the worker.
    env = scrubbed_env(AURA_STATE_ROOT=str(state_root()), AURA_FINITE_OUTCOME_SCOPE=family)
    try:
        with local_internal_governed_scope("cognition.worked_apart", domain="tool_execution", receipt_prefix="worked-apart",
                                           constraints={"artifact": "aura.worked_apart.v1", "operation": engine}):
            done = await get_subprocess_gateway().run_async(
                [sys.executable, "-m", _MODULE], cwd=_ROOT, env=env,
                timeout=within_s, input=problem, source="cognition.worked_apart", accelerator_capability="none")
    except (TimeoutError, subprocess.TimeoutExpired):
        logger.info("%s was not worked out in the %.0f s there were", engine, within_s)
        return DeferredWork({"outcome": "timed_out", "reason": "execution_budget_exhausted", "budget_s": within_s})
    if done.returncode in {-signal.SIGALRM, -signal.SIGXCPU}:
        return DeferredWork({"outcome": "timed_out", "reason": "execution_budget_exhausted", "budget_s": within_s})
    if done.returncode == 3:
        return DeferredWork({"outcome": "stopped", "reason": "worker_memory_gate", "limit_bytes": MOST_BYTES})
    if done.returncode:
        logger.info("%s worker exited with status %s", engine, done.returncode)
        return None
    frames = [line[len(_ANSWER):] for line in (done.stdout or "").splitlines() if line.startswith(_ANSWER)]
    if len(frames) != 1:
        logger.info("%s worker produced %d result frames", engine, len(frames))
        return None
    try:
        came = json.loads(frames[0])
    except (ValueError, RecursionError) as exc:
        logger.info("%s worker returned an unreadable result (%s)", engine, type(exc).__name__)
        return None
    if not isinstance(came, dict) or not all(isinstance(came.get(key), str) for key in ("asked", "answer", "how")):
        logger.info("%s worker did not return a complete answer", engine)
        return None
    evidence = came.get("evidence")
    if engine in _REPLAYABLE_ENGINES and not await asyncio.to_thread(
        passes_required_replay, engine, given, (came["asked"], came["answer"], came["how"], evidence),
    ):
        logger.info("%s worker's result failed its required replay", engine)
        return None
    return Worked(engine, came["asked"], came["answer"], came["how"], evidence if isinstance(evidence, dict) else None)


def _hold_it(within_s: float) -> None:
    """Ends this process where it takes more time or memory than it may, whether or not anything waits for it."""
    import logging
    import resource
    import signal
    import threading

    from core.runtime.resource_observation import self_peak_rss_bytes

    if not math.isfinite(within_s) or within_s <= 0.0:
        raise ValueError("exact worker needs a finite positive deadline")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, within_s)
    cpu = max(1, math.ceil(within_s))
    inherited_soft, inherited_hard = resource.getrlimit(resource.RLIMIT_CPU)
    hard = cpu + 1 if inherited_hard == resource.RLIM_INFINITY else min(cpu + 1, inherited_hard)
    soft = min(cpu, hard) if inherited_soft == resource.RLIM_INFINITY else min(cpu, hard, inherited_soft)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    logger = logging.getLogger("Aura.Cognition.WorkedApart")

    def under_limit() -> bool:
        try:
            return 0 < self_peak_rss_bytes() <= MOST_BYTES
        except OSError:
            logger.exception("Could not read the exact worker's peak memory")
            return False

    if not under_limit():
        os._exit(3)

    def watch() -> None:
        while under_limit():
            time.sleep(0.05)
        os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


def main() -> int:
    problem = json.loads(sys.stdin.read())
    _hold_it(float(problem["given"]["within_s"]))
    try:
        asked, answer, how, *evidence = ENGINES[problem["engine"]](problem["given"])
        came: dict[str, Any] = {"asked": asked, "answer": answer, "how": how}
        if evidence:
            came["evidence"] = evidence[0]
    # Whatever an engine cannot take is none of its kind: what went wrong can quote the problem, so only its sort is said.
    except Exception as why:  # noqa: BLE001
        came = {"none": type(why).__name__}
    print(_ANSWER + json.dumps(came), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
