"""Text given to her exact engines is read as mathematics, and is never run as code or left to grow without end.

Found on 29 November 2026: her symbolic engine handed text to SymPy's ``sympify``, which evaluates it as Python, and
what it was given came from questions and from answers being checked. Her exact evaluator ran no code, and would have
worked out ``9**9**9`` until the process ran out of memory.
"""
from __future__ import annotations

import builtins
import signal
from fractions import Fraction
from pathlib import Path

import pytest

from core.brain.tool_augmented_reasoning import solve_exact
from core.reasoning.mechanisms import exact
from core.reasoning.read_as_mathematics import TooLargeError, digits_allowed, read_expression
from core.reasoning.symbolic_bridge import SymbolicBridge

pytestmark = pytest.mark.unit

MARK = "__import__('builtins').ran_as_code.append(1)"
CODE = [MARK, f"{MARK} or 1", f"[{MARK}]", f"(lambda: {MARK})()", f"1 if {MARK} else 2", f"abs({MARK})", "().__class__",
        "x.__class__", "x.real", "'text'", "x['a']", "f(x)", "eval('1')", "Symbol('x')", "abs(x=1)", "sin", "__x__",
        "{1: 2}", "[i for i in (1, 2)]", "True", "1j", "x and y", "1 < 2 < 3", "", "1 +"]
TOO_LARGE = ["9**9**9", "(9**9)**(9**9)", "x**(10**9)", "2**(10**6 + 1/2)", "9.0**9.0**9.0**9.0", "exp(exp(exp(9)))",
             "factorial(10**7)", "binomial(10**7, 10**6)", "cosh(10**9)", "pi**(10**9)", "(1/3)**(10**6)", "1+" * 3000 + "1"]


@pytest.fixture(autouse=True)
def _ends():
    """A test that would run without end fails instead."""
    def late(*_args):
        raise AssertionError("it was still working on it after 30 s")

    before = signal.signal(signal.SIGALRM, late)
    signal.alarm(30)
    builtins.ran_as_code = []
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)
    del builtins.ran_as_code


@pytest.mark.parametrize("text", CODE)
def test_what_is_not_mathematics_is_refused_and_nothing_is_run(text):
    with pytest.raises(ValueError):
        read_expression(text)
    bridge = SymbolicBridge()
    bridge.evaluate(text), bridge.simplify_math(text), bridge.solve_equation(text), bridge.solve_equation(f"{text} = 0")
    assert builtins.ran_as_code == []


def test_a_question_that_carries_code_runs_none_of_it():
    for question in (f"solve {MARK} = 0", f"solve x + 1 = {MARK}", f"calculate {MARK} + 1 * 2"):
        solve_exact(question)
    assert builtins.ran_as_code == []


@pytest.mark.parametrize("text", TOO_LARGE)
def test_what_would_be_too_large_is_refused_before_it_is_made(text):
    with pytest.raises(TooLargeError):
        read_expression(text)
    result = SymbolicBridge().evaluate(text)
    assert not result.ok and result.proof_trace == "too_large"


@pytest.mark.parametrize("text", ["9**9**9", "(1/3)**(10**6)", "2**-(10**7)"])
def test_her_exact_evaluator_refuses_a_power_too_large_to_write_out(text):
    with pytest.raises(ValueError, match="too large"):
        exact(text)


def test_a_number_as_long_as_may_be_written_out_is_still_worked_out():
    longest = digits_allowed() - 1
    assert SymbolicBridge().evaluate(f"10**{longest}").result == 10 ** longest
    assert exact("2**100 + (1/3)**2") == 2 ** 100 + Fraction(1, 9)
    assert exact("(-1)**(10**9) + 0**5 + 1**(10**12)") == 2, "a power of nothing, or of one, is never long"


@pytest.mark.parametrize(("text", "value"), [
    ("17*23 + 4", "395"), ("47 * 89", "4183"), ("2^10", "1024"), ("1/3 + 1/6", "1/2"), ("7 % 4", "3"), ("-7 // 2", "-4"),
    ("factorial(5)", "120"), ("binomial(5, 2)", "10"), ("gcd(84, 36)", "12"), ("lcm(4, 6)", "12"), ("max(3, 9, 4)", "9"),
    ("sqrt(16)", "4"), ("log(100, 10)", "2"), ("cos(pi)", "-1"), ("abs(-3)", "3"), ("2 < 3", "True"), ("2 == 3", "False"),
])
def test_mathematics_comes_to_what_it_should(text, value):
    result = SymbolicBridge().evaluate(text)
    assert result.ok and str(result.result) == value, result


def test_numbers_that_are_not_exact_and_unknowns_are_kept_as_they_are():
    bridge = SymbolicBridge()
    assert float(bridge.evaluate("exp(1) + 0.5").result) == pytest.approx(3.2182818, abs=1e-6)
    assert float(bridge.evaluate("sqrt(2)").result) == pytest.approx(1.4142136, abs=1e-6)
    assert str(bridge.evaluate("x + x").result) == "2*x"
    # A name that SymPy gives a meaning of its own is an unknown here, as it was written.
    assert str(bridge.solve_equation("2*N - 6 = 0", "N").result) == "[3]"


def test_equations_are_solved_and_expressions_made_simple():
    bridge = SymbolicBridge()
    assert str(bridge.solve_equation("x**2 - 5*x + 6 = 0").result) == "[2, 3]"
    assert str(bridge.simplify_math("(x**2 - 1)/(x - 1)").result) == "x + 1"
    assert solve_exact("solve x^2 - 5x + 6 = 0").ok is False, "a product is written with its sign, as it always was"
    assert solve_exact("solve x^2 - 5*x + 6 = 0").answer == "[2, 3]"
    assert solve_exact("what is 47 * 89?").answer == "4183"


def test_no_part_of_her_reads_text_by_running_it_as_mathematics():
    """SymPy's own readers of text evaluate it. What reads mathematics here is read_as_mathematics."""
    import ast
    from unicodedata import normalize

    root, found, forbidden = Path(__file__).resolve().parents[1], [], {"sympify", "parse_expr", "nsimplify"}
    for folder in ("core", "interface", "skills"):
        for path in (root / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            # Python takes a name in the letters it normalizes to, so a file that holds none of them so written calls none.
            if not any(name in (text if text.isascii() else normalize("NFKC", text)) for name in forbidden):
                continue
            for node in ast.walk(ast.parse(text)):
                name = getattr(node, "func", None)
                called = getattr(name, "attr", getattr(name, "id", "")) if isinstance(node, ast.Call) else ""
                if called in forbidden:
                    found.append(f"{path.relative_to(root)}:{node.lineno}")
    assert found == []


@pytest.mark.parametrize(("equation", "roots"), [
    ("((x - 1)/(x - 1)) * (x - 1) * (x - 2) = 0", "[2]"),
    ("1/(1/x) = 0", "[]"),
    ("x/(x-x) = 2", "[]"),
    ("(x - 2)**-1 * (x - 2)**2 = 0", "[]"),
    ("0.1000000000000000001 + x = 0.3", "[1999999999999999999/10000000000000000000]"),
    ("(x - 2) * (x - 2) * (x + 2) = 0", "[-2, 2]"),
])
def test_exact_equations_preserve_original_domains_and_literal_precision(equation, roots):
    result = SymbolicBridge().solve_equation(equation)
    assert result.ok and not result.provisional
    assert str(result.result) == roots
    assert solve_exact(f"solve {equation}").answer == roots


def test_a_cancelled_identity_keeps_its_entire_domain_as_a_condition():
    import sympy as sp

    from core.cognition.her_ways_of_thinking import _written_as_mathematics

    expression = "(x - 2)**-2 * (x - 2)**2 = 1"
    problem = _written_as_mathematics(expression)
    assert problem == {"do": "solve", "expression": expression, "unknown": "x"}
    result = SymbolicBridge().solve_equation(expression)
    assert result.ok and not result.provisional
    assert result.result.contains(2) == sp.S.false
    assert result.result.contains(3) == sp.S.true
    assert SymbolicBridge().solve_equation("x = x").result == sp.S.Complexes


def test_an_open_symbolic_search_does_not_become_a_settled_result():
    from core.cognition.worked_apart import Worked, _mathematics

    expression = "sin(x) = 0"
    fallback = SymbolicBridge().solve_equation(expression)
    assert fallback.ok and fallback.provisional
    assert not solve_exact(f"solve {expression}").ok
    worked = Worked("mathematics", *_mathematics({"do": "solve", "expression": expression, "unknown": "x"}))
    assert worked.answer and not worked.established


def test_ordinary_symbolic_evaluation_uses_each_digits_place_value():
    assert read_expression("0.1 + 0.2 - 0.3") == 0
    assert read_expression("0.1000000000000000001 - 0.1") == Fraction(1, 10**19)
