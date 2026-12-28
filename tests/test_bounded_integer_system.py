"""Finite conclusions from exact bounds, with an independent enumeration oracle."""
from itertools import product

import pytest
import sympy as sp

from core.cognition.mathematics_asked import (
    binds_to_its_words,
    read_mathematics,
    work_out_mathematics,
)
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.bounded_integer_system import bounded_integer_points
from core.reasoning.integer_equation_filter import integer_equation_filter
from core.reasoning.integer_region import RemainderTest
from core.reasoning.numbers_that_fit import FURTHEST, Things, Told, _span, solutions


def test_integer_filter_is_an_exact_necessary_condition_with_reordered_axes():
    x, y, z = sp.symbols("x y z")
    for rhs in (-9, 0, 11, 81):
        equation = sp.Eq((x-y)**2 + x*y, rhs)
        eligible = integer_equation_filter([y, x], [equation, sp.Eq(x, z)])
        assert eligible
        for a, b in product(range(-7, 8), repeat=2):
            assert eligible((b, a)) == bool(equation.subs({x: a, y: b}))
    assert integer_equation_filter([x], [sp.Eq(1/x, 2), sp.Eq(x, z), sp.Eq(sp.sin(x), 0)]) is None


def test_integer_filter_never_replaces_the_original_membership_tests():
    x, y = sp.symbols("x y")
    domains = {x: Things(x, low=10, high=99), y: Things(y, low=10, high=99)}
    given = Told([sp.Eq(x*y, 42*85)], domains, [(frozenset({x}), lambda p: p[x] % 3 == 0)])
    actual = {(p[x], p[y]) for p in solutions(given, (x, y))}
    assert actual == {(a,b) for a,b in product(range(10,100), repeat=2) if a*b == 42*85 and a % 3 == 0}


def test_integer_valued_fraction_keeps_only_actual_witnesses():
    x = sp.Symbol("x")
    value = (3*x + 20) / (2*x - 1)
    test = RemainderTest(value, 0, 1)
    complement = RemainderTest(x, 1, 2)
    told = Told([], {x: Things(x, tests=(test,))}, [(frozenset({x}), complement)])
    assert {solution[x] for solution in solutions(told, (x,))} == {
        k for k in range(-43, 44) if k % 2 and (3*k+20) % (2*k-1) == 0
    }


def test_fraction_projection_replays_a_typed_domain_before_adding_values():
    text = r"What is the sum of all positive integer values of $r$ such that $\frac{r+20}{r}$ is an integer?"
    payload = read_mathematics(text)
    assert payload and work_out_mathematics(payload)[1] == "42"


def test_proportional_or_unsupported_denominators_do_not_prove_a_finite_domain():
    from core.reasoning.integer_fraction_support import fraction_support

    x = sp.Symbol("x")
    assert fraction_support(RemainderTest(3*x/x, 0, 1), x) is None
    assert fraction_support(RemainderTest(1/(x**2+1), 0, 1), x) is None


@pytest.mark.parametrize(("left_power", "right_power", "original"), [
    (2, 2, (3, -2)), (2, 3, (2, -3)), (3, 4, (-2, 1)), (1, 3, (0, 2)),
])
def test_power_coordinates_pull_back_to_all_and_only_integer_witnesses(left_power, right_power, original):
    x, y = sp.symbols("x y")
    expected_product = (2 * original[0]**left_power - 3) * (3 * original[1]**right_power + 5)
    relation = sp.Eq((2*x**left_power-3)*(3*y**right_power+5), expected_product)
    told = Told([relation], {x: Things(x), y: Things(y)})
    actual = bounded_integer_points(told, (x, y))
    assert actual is not None
    assert {(p[x], p[y]) for p in actual} == {
        (a, b) for a, b in product(range(-300, 301), repeat=2)
        if (2*a**left_power-3)*(3*b**right_power+5) == expected_product
    }


def test_no_coercion_of_nonpower_coordinates_or_zero_products():
    x, y = sp.symbols("x y")
    domains = {x: Things(x), y: Things(y)}
    for relation in [sp.Eq((x**2-1)*(y**2-1), 0), sp.Eq((x**2+x)*(y**2-y), 64)]:
        assert bounded_integer_points(Told([relation], domains), (x, y)) is None


def test_named_power_coordinates_reach_the_native_reader():
    text = r"Let $p$ and $q$ be integers such that $q^2+2p^2q^2=80p^2+769$. Find $p^2q^2$."
    read = asked_in_numbers(words_of(text), text)
    assert read and come_to(read) and come_to(read)[0] == "484"


def test_join_preserves_pairs_when_independent_projections_exceed_replay_budget():
    a, b, c, d = sp.symbols("a b c d")
    told = Told([sp.Eq(a*b, 360), sp.Eq(c*d, 840)], {x: Things(x, low=1) for x in (a, b, c, d)})
    points = bounded_integer_points(told, (a,))
    assert points is not None
    assert {(p[a], p[b], p[c], p[d]) for p in points} == {
        (i, 360//i, j, 840//j)
        for i, j in product(range(1, 361), range(1, 841))
        if 360 % i == 0 and 840 % j == 0
    }


@pytest.mark.parametrize("text", [
    r"Let $A$, $B$, $C$ and $D$ be distinct positive integers such that the product $AB=42$, the product $CD=28$, and $A-B=C+D$. What is $A$?",
    r"If $A$, $B$, $C$ and $D$ are distinct positive integers and the product $CD=28$ and the product $AB=42$ and $A-B=C+D$, find $A$.",
])
def test_product_context_resolves_named_factors_in_full_clauses(text):
    payload = read_mathematics(text)
    assert payload
    assert work_out_mathematics(payload)[1] == "14"


def test_power_enclosures_are_exact_after_replaying_the_original_rows():
    x, y = sp.symbols("x y")
    for ceiling in (0, 1, 8, 13, 20):
        for a, b, condition, check in [
            (Things(x), Things(y), x**2 + 2*y**2 <= ceiling, lambda i, j: i*i + 2*j*j <= ceiling),
            (Things(x, low=1), Things(y, low=1), x**2*y < ceiling, lambda i, j: i*i*j < ceiling),
            (Things(x, high=-1), Things(y, low=1), y - 2*x**3 < ceiling, lambda i, j: j-2*i**3 < ceiling),
            (Things(x, low=1), Things(y, low=1), 2*x + y**2/3 <= ceiling, lambda i, j: 6*i+j*j <= 3*ceiling),
        ]:
            actual = bounded_integer_points(Told([condition], {x: a, y: b}), (y,))
            expected = {(i, j) for i, j in product(range(-24, 25), repeat=2)
                        if (a.low is None or i >= a.low) and (a.high is None or i <= a.high)
                        and (b.low is None or j >= b.low) and check(i, j)}
            assert actual is not None and {(point[x], point[y]) for point in actual} == expected


def test_zero_factors_unknown_signs_and_open_tails_never_prove_an_enclosure():
    x, y = sp.symbols("x y")
    for constraint in (x*y < 20, x**2-y**2 <= 2, x**2+y**2 >= 7, x**3 + y**2 < 20):
        assert bounded_integer_points(Told([constraint], {x: Things(x), y: Things(y)}), (x,)) is None
    nonnegative = {axis: Things(axis, low=0) for axis in (x, y)}
    assert bounded_integer_points(Told([x*y <= 0], nonnegative), (x, y)) is None
    assert bounded_integer_points(Told([x**2 <= 1, 1/x > 0], {x: Things(x)}), (x,)) is None


def test_alternating_affine_and_product_bounds_are_independent_of_clause_order():
    x, y, z = sp.symbols("x y z")
    domains = {x: Things(x, low=1), y: Things(y), z: Things(z)}
    relations = [x*y <= 12, sp.Eq(y+z, 5), z**2 <= 4]
    expected = {(a, 5-c, c) for a in range(1, 5) for c in range(-2, 3) if a*(5-c) <= 12}
    for rows in [relations, relations[::-1]]:
        points = bounded_integer_points(Told(rows, domains), (x,))
        assert points and {(p[x], p[y], p[z]) for p in points} == expected


def test_affine_constraints_bound_all_axes_before_nonlinear_search():
    x, y, z = sp.symbols("x y z")
    indices = x, y, z
    domains = {letter: Things(letter, low=1) for letter in indices}
    for total in (7, 10, 16, 19):
        for threshold in (4, 9, 17):
            relations = [sp.Eq(x + 2*y + z, total), x + z < threshold, z >= y, x*z <= 24]
            actual = {tuple(point[letter] for letter in indices) for point in bounded_integer_points(Told(relations, domains), (z,))}
            expected = {(a,b,c) for a,b,c in product(range(1,total), repeat=3)
                        if a+2*b+c==total and a+c<threshold and c>=b and a*c<=24}
            assert actual == expected


def test_elimination_respects_linked_tests_and_divisibility():
    x, y, z = sp.symbols("x y z")
    domains = {x: Things(x, low=0, every=2), y: Things(y, low=1), z: Things(z, low=1)}
    system = Told([sp.Eq(3*x + y, 21), sp.Eq(y + z, 23)], domains, [(frozenset({x, z}), lambda point: point[x]*point[z] < 38)])
    assert {tuple(point[key] for key in (x,y,z)) for point in solutions(system, (y,))} == {(0,21,2),(2,15,8)}


def test_unknown_or_budgets_are_not_proof_of_absence():
    x, y = sp.symbols("x y")
    domains = {x: Things(x, low=0), y: Things(y, low=0)}
    assert bounded_integer_points(Told([x-y > 0], domains), (x,)) is None
    assert bounded_integer_points(Told([sp.Eq(x+y, 2**200)], domains), (x,)) is None
    assert _span(Told([sp.Eq(x+y, 4*FURTHEST)], domains), x) is None
    assert _span(Told([sp.Eq(x+y, 11)], domains), x) == (0, 11)


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("text, expected", [
    ("Three positive integers average 11 and have a product of 1320. What is their sum?", "33"),
    ("Let $x,y,z$ be positive integers with sum 8. Suppose $x<y<z$ and $xyz=12$. Find $z$.", "4"),
    ("Let $a,b,c$ be positive integers with sum 10. Suppose $ab=6$ and $a<b<c$. Find $c$.", "5"),
    (r"Let $x,y$ be positive integers with sum 3. Find $\frac{x-y}{x-y}$.", "1"),
    (r"Let $x,y$ be positive integers with sum 5 and product 6. What is their geometric mean?", r"\sqrt{6}"),
    (r"Let $x\in\mathbb{Z}$ and $-1<x<2$. Find $\frac{x-2}{x-2}$.", "1"),
])
def test_coupled_bounds_reach_the_native_math_reader(text, expected):
    packet = read_mathematics(text)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.usefixtures("grammars_loaded")
def test_one_undefined_integer_assignment_prevents_cancellation():
    text = r"Let $x,y$ be positive integers with sum 4. Find $\frac{x-y}{x-y}$."
    reading = asked_in_numbers(words_of(text), text)
    assert reading and come_to(reading) is None
