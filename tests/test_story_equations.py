"""The equations, the prose and the question have one shared set of quantities."""
import pytest
import sympy as sp

from core.cognition.amounts_in_a_story import asked_of_amounts
from core.cognition.formal_quantities import in_numeric_prose, quantities
from core.cognition.values_in_words import exact_in
from core.cognition.what_each_input_is import held_in

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("facts, question, answer", [
    ("Rosa has $u$ cards. Jun has $v$ cards. $u+v=10$.",
     "How many cards do they have together?", "10."),
    ("Rosa has $u$ cards. Jun has $v$ cards. Together they have 10 cards.",
     "What is the value of $u+v$?", "10."),
    ("Rosa has $u$ cards. Jun has $v$ cards. $u+v=10$. $u-v=4$.",
     "How many cards does Jun have?", "3."),
    ("$x=12$. Rosa has $x$ cards. Jun has three times as many cards as Rosa.",
     "How many cards does Jun have?", "36."),
    ("Theo has $t$ stamps. $t=w+3$. $2w=10$.",
     "How many stamps does Theo have?", "8."),
    ("Rosa has $a$ cards. $a=3.$", "How many cards does Rosa have?", "3."),
])
def test_a_unique_projection_needs_a_witness_not_unique_coordinates(facts, question, answer):
    text = f"{facts} {question}"
    result = asked_of_amounts(text)
    assert result and result.answers == (((len(facts) + 1, len(text)), answer),)


@pytest.mark.parametrize("constraint, query", [
    ("$u+v=10$.", "How many cards does Rosa have?"),
    ("$u+v=10$. $u-v=3$.", "How many cards does Jun have?"),
    ("$2u+2v=7$.", "What is the value of $2u+2v$?"),
    ("$u+v=10$. $u=-1$.", "What is the value of $v$?"),
    ("$u+v=10$. $u+v=11$.", "How many cards do they have together?"),
    ("$u=10$. $w=1$.", "How many cards does Rosa have?"),
    ("$u=10$?", "How many cards does Rosa have?"),
    ('"$u=10$."', "How many cards does Rosa have?"),
    ("Not $u=10$.", "How many cards does Rosa have?"),
    ("Assume $u=10$ for now.", "How many cards does Rosa have?"),
    ("$u/v=2$. $v=0$.", "How many cards does Rosa have?"),
    ("$u^2-u^2+u=12$.", "How many cards does Rosa have?"),
    ("$u+v=v+12$.", "How many cards does Rosa have?"),
])
def test_proof_obligations_cannot_be_dropped_for_a_constant_projection(constraint, query):
    text = f"Rosa has $u$ cards. Jun has $v$ cards. {constraint} {query}"
    assert asked_of_amounts(text) is None


def test_an_equation_can_never_supply_a_literal_tool_input():
    text = "Review $u=19$ samples."
    item, = quantities(text)
    assert item.relation == sp.Eq(sp.Symbol("u"), 19)
    assert item.value is None and item.expression is None
    assert not [one for one in exact_in(text, held_in(text)) if one.sort == "number"]
    projection = in_numeric_prose(text)
    (start, stop), (low, high) = projection.replacements[0]
    assert text[start:stop] == "$u=19$"
    assert projection.source_span(low, high) == (start, stop)
    assert projection.source_span(low + 1, high) is None
