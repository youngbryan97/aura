"""The operation named in a question must survive through exact evaluation."""
import pytest
import sympy as sp

from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to
from core.cognition.what_numbers_come_to import resolve_number_operation, worked_by_name
from core.cognition.words_of_numbers import PendingNumberOperation, State, Word, operation_named
from core.reasoning.numbers_described import OPERATIONS, NoOneValueError


@pytest.mark.parametrize(("phrase", "expected"), [
    ("mean", "5"), ("average", "5"), ("mean value", "5"), ("arithmetic mean", "5"),
    ("geometric mean", "4"), ("harmonic mean", r"\frac{16}{5}"),
    ("golden mean", None), ("mean deviation", None), ("weighted mean", None),
    ("total", "10"),
])
def test_the_complete_noun_phrase_selects_the_operation(phrase, expected):
    *modifiers, head = phrase.split()
    words = [
        Word("find", "find", "VB", begins=True), Word("the", "the", "DT"),
        *(Word(word, word, "JJ") for word in modifiers), Word(head, head, "NN"),
        Word("of", "of", "IN"), Word("2", "2", "CD"), Word("and", "and", "CC"),
        Word("8", "8", "CD"), Word(".", ".", "."),
    ]
    reading = asked_in_numbers([words], f"Find the {phrase} of 2 and 8.")
    result = reading and come_to(reading)
    assert (result and result[0]) == expected


@pytest.mark.parametrize(("kind", "equation", "expected"), [
    ("geometric", "x^2-13x+36=0", "6"), ("harmonic", "x^2-13x+36=0", r"\frac{72}{13}"),
    ("geometric", "x^2+13x+36=0", None), ("harmonic", "x^2-13x=0", None),
])
def test_mean_of_a_collection_checks_every_solution(kind, equation, expected):
    words = [
        Word("find", "find", "VB", begins=True), Word("the", "the", "DT"),
        Word(kind, kind, "JJ"), Word("mean", "mean", "NN"), Word("of", "of", "IN"),
        Word("the", "the", "DT"), Word("roots", "root", "NNS"), Word("of", "of", "IN"),
        Word("Xb", "Xb", "MATH", equation), Word(".", ".", "."),
    ]
    reading = asked_in_numbers([words], f"Find the {kind} mean of the roots of ${equation}$.")
    assert reading is not None
    result = come_to(reading)
    assert (result and result[0]) == expected


def test_a_mean_can_take_exact_fractions_and_repeated_values():
    geometric = OPERATIONS["geometric mean"]
    harmonic = OPERATIONS["harmonic mean"]
    assert geometric(sp.Rational(1, 2), sp.Integer(3)) == sp.sqrt(6) / 2
    assert geometric(sp.Integer(2), sp.Integer(2), sp.Integer(16)) == 4
    assert geometric(sp.S.Zero, sp.Integer(8)) == 0
    assert harmonic(sp.S.One, sp.S.One, sp.Rational(1, 2)) == sp.Rational(3, 4)


@pytest.mark.parametrize("name", ["geometric mean", "harmonic mean"])
def test_check_each_operand_after_binding_it(name):
    x, y = sp.symbols("x y")
    expression = worked_by_name(name, (x, y))
    assert isinstance(expression, PendingNumberOperation)
    state = State(relations=(sp.Eq(x, 2), sp.Eq(y, 8)))
    expected = 4 if name == "geometric mean" else sp.Rational(16, 5)
    assert resolve_number_operation(expression, state) == expected
    for invalid in ((), (-sp.S.One, -sp.S.One), (sp.I, -sp.I), (sp.oo, sp.S.One), (x, y)):
        with pytest.raises(NoOneValueError):
            OPERATIONS[name](*invalid)
    if name == "harmonic mean":
        with pytest.raises(NoOneValueError):
            OPERATIONS[name](sp.S.Zero, sp.S.One)


def test_a_distribution_cannot_be_assumed_uniform():
    assert operation_named("expected_value") is None
