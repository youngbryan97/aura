"""Root counts have to account for multiplicity, scope and additional premises."""
from itertools import product

import pytest
import sympy as sp

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.number_counts import count_real_inputs
from core.cognition.words_of_numbers import TESTS, State, holds_where, with_this
from core.reasoning.numbers_that_fit import NoOneValueError, Things, _so
from core.reasoning.polynomial_fibers import real_input_count


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question, expected", [
    ("Let $g(t)=t^2-2$. How many distinct real numbers $z$ satisfy $g(g(g(z)))=0$?", "8"),
    ("How many real numbers $y$ satisfy $y^5-2y+1=0$?", "3"),
    ("Let $u(t)=t^2-1$. How many real numbers $x$ satisfy $u(u(x))=0$?", "3"),
    ("How many real numbers $w$ satisfy $w^2+1=0$?", "0"),
    ("Let $p(r)=r^2+1$. How many real numbers $t$ satisfy $p(p(t))=2$?", "1"),
    (r"How many real numbers $x$ satisfy $\frac{x^2-4}{x-2}=4$?", "0"),
    (r"How many real numbers $t$ satisfy $\frac{t}{t-3}=t$?", "2"),
    (r"Find the number of real solutions to the equation $\frac{x^2-4}{x-2}=4$.", "0"),
    (r"How many real roots does $\frac{t}{t-3}-t$ have?", "2"),
    (r"How many real numbers $x$ satisfy $\frac{x-1}{x-1}+\frac{x-2}{x-2}+\cdots+\frac{x-5}{x-5}=x+2$?", "0"),
    (r"Find the number of real solutions to $\frac{2}{x-1}+\frac{4}{x-2}+\cdots+\frac{50}{x-25}=3x+1$.", "26"),
])
def test_count_in_transported_prose(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


def test_shared_preimages_and_open_closed_endpoints():
    x = sp.Symbol("x")
    roots = (-3, -1, 0, 2, 5)
    p = sp.prod((x - r)**2 for r in roots) * (x**2 + 1)
    q = sp.prod((x - r) for r in roots[:-1]) * (x + 11)
    for low, high, start, end in product((-4, -3, -1), (0, 2, 6), (sp.Ge, sp.Gt), (sp.Le, sp.Lt)):
        interval = (start(x, low), end(x, high))
        expected = sum(1 for r in roots[:-1] if r != 0 and start(r, low) and end(r, high))
        assert real_input_count(x, (sp.Eq(p, 0), sp.Ne(x, 0), sp.Eq(q, 0), *interval), {}) == expected


def test_function_arguments_bound_simultaneously_and_locally():
    x, y = sp.symbols("x y")
    f, h = sp.Function("f"), sp.Function("h")
    functions = {"f": ((y, x), y**2 - x), "h": ((x,), f(x, 3))}
    assert real_input_count(x, (sp.Eq(f(h(x), 4), 0),), functions) == 4
    assert real_input_count(x, (sp.Eq(f(x, y), 0),), functions) is None
    assert real_input_count(x, (sp.Eq(h(x), 0),), {"h": ((x,), h(x))}) is None
    assert real_input_count(x, (sp.Eq(f(x), 0),), {}) is None
    assert _so(sp.Eq(f(1), 3, evaluate=False)) is None


def test_unsupported_test_does_not_get_projected_away():
    x = sp.Symbol("x")
    domain = with_this(Things(x, whole=False), holds_where(x, TESTS["real"]))
    state = State(relations=(sp.Eq(x**2, 2),))
    assert count_real_inputs(domain, state) == 2
    assert count_real_inputs(domain.also(low=0), state) == 1
    assert count_real_inputs(domain, state.holding(holds_where(x, TESTS["rational"]))) is None
    assert count_real_inputs(Things(x), state) is None


def test_excludes_poles_in_both_equations_and_inequalities():
    x = sp.Symbol("x")
    roots = sp.Eq((x - 1) * (x - 3) * (x - 5), 0)
    assert real_input_count(x, (roots, sp.Gt(1 / (x - 3), 0)), {}) == 1
    assert real_input_count(x, (roots,), {}, required_nonzero=(x - 3,)) == 2
    assert real_input_count(x, (roots, sp.Ge((x - 5) / (x - 3), 0)), {}) == 2


@pytest.mark.parametrize("scale, intercept, sign", product((-2, 0), (-1, 0, 2), (-1, 1)))
def test_pole_count_matches_polynomial_elimination(scale, intercept, sign):
    from core.reasoning.monotone_pole_count import count_across_poles

    x = sp.Symbol("x")
    expression = sign * (scale * x + intercept + 2 / (x + 6) + 3 / (x - 1) + 4 / (2 * x - 5))
    equation = sp.Eq(expression, 0)
    numerator, _ = sp.fraction(sp.together(expression))
    assert count_across_poles(x, equation, ()) == sp.Poly(numerator, x).count_roots()
    assert count_across_poles(x, equation, (x - 4,)) is None


def test_nested_growth_is_bounded_before_expansion():
    x = sp.Symbol("x")
    f = sp.Function("f")
    with pytest.raises(NoOneValueError):
        real_input_count(x, (sp.Eq(f(f(f(x))), 0),), {"f": ((x,), (x+1)**12)})
