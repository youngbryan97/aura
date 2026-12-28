"""Original operation semantics must survive the trip through algebra."""
import pytest
import sympy as sp

from core.cognition.mathematics_asked import (
    binds_to_its_words,
    read_mathematics,
    work_out_mathematics,
)
from core.cognition.operation_conditions import operation_condition
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.cognition.words_of_numbers import PendingNumberOperation, State, not_so
from core.reasoning.numbers_described import settled
from core.reasoning.numbers_that_fit import NoOneValueError, Told

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("text,expected", [
    ("The geometric mean of $u$ and $v$ is 6. Their sum is 13. Find $u^2+v^2$.", "97"),
    ("Real numbers $p$ and $q$ have an arithmetic mean of 13 and a geometric mean of 12. Find $p^2+q^2$.", "388"),
    ("Two positive numbers have a sum of 9 and a harmonic mean of 4. Find their product.", "18"),
    ("The range of $x$ and 4 is 3. If $x^2=49$, find $x$.", "7"),
    ("Positive integers $x$, $y$, and $z$ satisfy $x+y+z=4$. Find $xyz$.", "2"),
    ("Find all positive integers $n$ such that $n^2=3n+4$.", "4"),
    ("Find all real numbers $x$ such that $x^2-25=0$.", "-5, 5"),
    ("What is the average (arithmetic mean) of 8, 10, and 24?", "14"),
    ("The least common multiple of $n$, 4 and 6 is 36. What is the greatest possible value of $n$?", "36"),
])
def test_project_only_the_requested_quantity(text, expected):
    packet = read_mathematics(text)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.parametrize("text", [
    "Positive integers $x$ and $y$ satisfy $x=3$ and $y=-2$. Find $x+y$.",
    "Real numbers $x$ and $y$ have a sum of $-10$ and a geometric mean of 4. Find $xy$.",
    "Two real numbers have a sum of 10 and a geometric mean of $-4$. Find their product.",
    "Two real numbers have a sum of 7 and a harmonic mean of 0. Find their product.",
    "The greatest common divisor of $x$ and 8 is 2. If $x^2=16$, find $x^2$.",
    "The range of $x$ and 4 is 3. If $x^2=36$, find $x$.",
    "Find a real number $x$ such that $x^2-25=0$.",
    "What is the average (median) of 1, 2, and 9?",
    "What is the average (plus 2) of 1, 2, and 9?",
])
def test_incomplete_or_conflicting_certificate_stays_open(text):
    read = asked_in_numbers(words_of(text), text)
    assert read is None or come_to(read) is None


def test_polynomial_root_does_not_certify_the_partial_operation():
    a, b, result = sp.symbols("a b result")
    condition = operation_condition(PendingNumberOperation("geometric mean", (a, b)), result)
    domain, replay = condition.as_test()
    assert domain == {a, b, result}
    operands = {a: sp.Integer(2), b: sp.Integer(8)}
    assert replay({**operands, result: sp.Integer(4)})
    other_root = {**operands, result: sp.Integer(-4)}
    assert condition.relations[0].xreplace(other_root) is sp.true
    assert not replay(other_root)
    with pytest.raises(NoOneValueError):
        replay({a: sp.Integer(-2), b: sp.Integer(-8), result: sp.Integer(4)})


def test_a_failed_reduction_is_no_evidence_for_the_negation():
    x, y = sp.symbols("x y")
    claim = operation_condition(PendingNumberOperation("geometric mean", (x, y)), sp.Integer(2))
    _, reject = not_so(claim).as_test()
    with pytest.raises(NoOneValueError):
        reject({x: -sp.S.One, y: sp.S.One})


def test_outright_value_needs_a_joint_witness():
    a, t = sp.symbols("a t")
    claim = operation_condition(PendingNumberOperation("geometric mean", (1 + a*t**2, sp.S.One)), -sp.S.One)
    told = Told(relations=list(claim.relations), tests=list(claim.tests))
    with pytest.raises(NoOneValueError):
        settled(a, told)
    told.relations.extend([sp.Eq(t, 1), sp.Eq(a, 0)])
    with pytest.raises(NoOneValueError):
        settled(sp.Integer(42), told)
    with pytest.raises(NoOneValueError):
        settled(a, told)


def test_inverse_bounds_are_local_to_assertions_and_bare_operands():
    x, y = sp.symbols("x y")
    claim = operation_condition(PendingNumberOperation("least common multiple", (x, y + 2)), sp.Integer(12))
    state = State()
    domains = state.holding(claim).told().things
    assert set(domains) == {x}
    assert (domains[x].low, domains[x].high) == (-12, 12)
    assert not state.holding(not_so(claim)).told().things
    assert not state.holding(claim | not_so(claim)).told().things
    assert not state.things


@pytest.mark.parametrize("concrete", [False, True])
def test_empty_and_direct_assignments_replay_ground_tests(concrete):
    x = sp.Symbol("x")
    expression = x if concrete else sp.Integer(37)
    equations = [sp.Eq(x, 37)] if concrete else []
    claim = Told(relations=equations, tests=[(frozenset(), lambda point: True)])
    assert settled(expression, claim) == 37
    claim.tests.append((frozenset(), lambda point: False))
    with pytest.raises(NoOneValueError):
        settled(expression, claim)
