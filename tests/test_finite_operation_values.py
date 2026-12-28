"""A requested operation may have one value when its operands have several."""
import pytest
import sympy as sp

from core.cognition.mathematics_asked import read_mathematics, work_out_mathematics
from core.cognition.what_numbers_come_to import resolve_number_operation, worked_by_name
from core.cognition.words_of_numbers import Condition, PendingNumberOperation, State
from core.reasoning.numbers_that_fit import NoOneValueError, Things


@pytest.mark.parametrize(("question", "answer"), [
    ("Let $x^2=9$. What is the harmonic mean of $5+x$ and $5-x$?", r"\frac{16}{5}"),
    ("If $x^2=2$, find the geometric mean of $2+x$ and $2-x$.", r"\sqrt{2}"),
    ("Let $x^2=9$. Find the median of $5+x$, $5-x$ and 7.", "7"),
    ("Find the range of $5+x$ and $5-x$ if $x^2=9$.", "6"),
    ("Let $k=2$ or $k=8$. What is the mode of $k$, $10-k$ and 8?", "8"),
    ("What is the greatest common divisor of $5+x$ and $5-x$ if $x^2=9$?", "2"),
    ("Let $z^2=4$. What is the least common multiple of $6+z$ and $6-z$?", "8"),
    ("If $x^2=9$, find the remainder when $5+x$ is divided by 6.", "2"),
    ("Find the square of the median of $x,2x,3x$ if $x^2=9$.", "36"),
    ("Let $x^2=4$. What is the square of the median of $x$, $2x$ and $3x$?", "16"),
    ("Find the median of $5+x$, 7 and 9 if $x^2=9$ and $x>0$.", "8"),
])
def test_the_whole_operation_agrees_across_exact_assignments(question, answer):
    request = read_mathematics(question)
    assert request
    assert work_out_mathematics(request)[:2] == (question, answer)


@pytest.mark.parametrize("question", [
    "Let $x^2=9$. Find the median of $5+x$, 7 and 9.",
    "Let $x=0$ or $x=4$. Find the harmonic mean of $x$ and 2.",
    "Let $x=2$ or $x=4$. What is the mode of $x$, 2 and 5?",
    "Find the range of $5+x$ and $5-x$ if $x^2=-1$.",
    "Find the range of $5+x$ and $5-x$ if $x^2<9$.",
    "Find the greatest common divisor of $5+x$ and $5-x$ if $x^2=2$.",
    "Find the reciprocal of the reciprocal of the mode of $x,0,0$ if $x^2=4$.",
    "Find the square of the square root of the mode of $x,-1,-1$ if $x^2=9$.",
    "Let $k=1$ or $k=2$ or $k=3$. Find the median of $k$, $4-k$ and 5.",
])
def test_disagreement_missing_points_and_undefined_operations_stay_open(question):
    request = read_mathematics(question)
    assert request
    with pytest.raises(ValueError, match="no one answer"):
        work_out_mathematics(request)


def test_domain_and_extra_conditions_restrict_the_same_coordinate():
    x = sp.Symbol("x")
    op = worked_by_name("median", (5 + x, sp.Integer(7), sp.Integer(9)))
    assert isinstance(op, PendingNumberOperation)
    point = State(relations=(sp.Eq(x**2, 9),), things={x: Things(x, low=1)})
    assert resolve_number_operation(op, point) == 8
    no_points = point.holding(Condition(tests=((frozenset({x}), lambda known: known[x] < 0),)))
    with pytest.raises(NoOneValueError):
        resolve_number_operation(op, no_points)
    evens = State(relations=(sp.Eq(x, 2) | sp.Eq(x, 3),), things={x: Things(x, every=2)})
    assert resolve_number_operation(op, evens) == 7


def test_integer_program_replays_each_point_and_stops_on_disagreement(monkeypatch):
    from core.cognition.number_program import BoundNumberProgram

    x = sp.Symbol("x")
    operation = PendingNumberOperation("square", (x,))
    state = State(relations=(sp.Eq(x**2, 25),))
    points = []
    execute = BoundNumberProgram.execute

    def observe(self, source):
        points.append(self.inputs)
        return execute(self, source)

    monkeypatch.setattr(BoundNumberProgram, "execute", observe)
    assert resolve_number_operation(operation, state, source="square the value") == 25
    assert sorted(points) == [(-5,), (5,)]
    monkeypatch.setattr(BoundNumberProgram, "execute", lambda self, source: execute(
        BoundNumberProgram(self.program, (7,)), source,
    ))
    with pytest.raises(NoOneValueError, match="disagrees"):
        resolve_number_operation(operation, state, source="square the value")
