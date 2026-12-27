"""Infer a quantity from complete prose relations and check what the relations determine."""

import pytest

from core.cognition.stated_quantities import asked_about_quantities


@pytest.mark.parametrize(("question", "value"), [
    ("The total of amber, basalt and chalk is thirty-six. Amber equals twice basalt. "
     "Chalk is four more than basalt. What is amber plus chalk?", "28"),
    ("Reserve and demand together equal 21. Demand is 5 less than reserve. What is reserve?", "13"),
    ("Indigo plus copper is 2.75. Copper is half of indigo. How much is copper?", "11/12"),
    ("The sum of orange and mauve is 25. What is mauve plus orange?", "25"),
    ("The chilled crate equals one third of the warm crate. The warm crate equals 7. What is the chilled crate?", "7/3"),
    ("The sum of wire and cord is 30. Wire is two thirds of cord. What is cord?", "18"),
    ("What is canvas? Linen is 1/3 of canvas. The total of canvas plus linen is thirty-two.", "24"),
    ("First box is 2 times last box. First box minus last box is 7/3. What is the first box?", "14/3"),
])
def test_natural_relations_compose_without_external_facts(question, value):
    reading = asked_about_quantities(question)
    (span, answer), = reading.answers
    assert answer == value and question[slice(*span)].endswith("?")


def test_proof_distinguishes_a_fixed_linear_combination_from_an_underdetermined_operand():
    ask = "Fence plus railing is 48. How much is railing?"
    assert asked_about_quantities(ask).answers[0][1] == "The stated quantities do not determine one value."
    bad = ask.replace("How much", "Fence plus railing is 51. How much")
    assert asked_about_quantities(bad).answers[0][1] == "The stated quantities are inconsistent."
    enough = ask.replace("railing?", "railing plus fence?")
    assert asked_about_quantities(enough).answers[0][1] == "48"


@pytest.mark.parametrize("problem", [
    "Copper plus iron is about 30. What is copper?",
    "Copper plus iron is either 27 or 30. What is copper?",
    "Copper plus iron is 30. If tomorrow is sunny, copper is 6. What is copper?",
    "Copper plus iron is 30. Copper is 6 or iron is 6. What is copper?",
    "Copper plus iron is 30. Copper is 6. What is zinc?",
    "Copper plus iron is 30. Copper is 6. What is copper? And email the result.",
])
def test_unstated_assumptions_and_unbound_operations_are_not_evaluated(problem):
    assert asked_about_quantities(problem) is None


@pytest.mark.usefixtures("grammars_loaded")
def test_real_reader_keeps_all_the_premises_and_serves_the_exact_result():
    from core.cognition.settled_from_the_words import settled_parts

    request = "East hopper plus west hopper is 13. East hopper is three more than west hopper. What is west hopper?"
    result, = settled_parts(request)
    assert result.answer == "5"
    assert len(result.premises) == 2
