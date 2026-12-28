"""The sample solver counts events once and respects draw order and scope."""
from fractions import Fraction
from itertools import permutations, product
from random import Random

import pytest

from core.cognition.drawn_at_random import asked_of_a_draw
from core.reasoning.position_samples import position_probability


def test_projection_agrees_with_enumerating_distinct_items():
    rng = Random(19211)
    for replacement in (False, True):
        for _ in range(24):
            population = tuple(rng.randint(1, 3) for _ in range(rng.randrange(2, 4)))
            draws = rng.randint(2, min(4, sum(population)))
            categories = tuple(index for index, size in enumerate(population) for _ in range(size))
            options = tuple(range(len(population)))
            events = tuple(
                tuple((position, frozenset(rng.sample(options, rng.randint(0, len(options)))))
                      for position in rng.sample(range(draws), rng.randint(1, draws)))
                for _ in range(3)
            )
            source = range(len(categories))
            trials = list(product(source, repeat=draws) if replacement else permutations(source, draws))
            valid = sum(any(all(categories[trial[position]] in eligible for position, eligible in clause)
                            for clause in events) for trial in trials)
            assert position_probability(population, draws, events, replacement=replacement) == Fraction(valid, len(trials))


def test_limits_and_repeated_constraints():
    both = (((0, frozenset({0})), (0, frozenset({1}))),)
    assert position_probability((2, 3), 3, both, replacement=False) == 0
    with pytest.raises(ValueError):
        position_probability((2, 3), 3, (((3, frozenset({0})),),), replacement=False)


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question,expected", [
    ("A bag contains 4 red marbles and 3 blue marbles. Aisha draws three marbles without replacement. What is the probability that the first marble is red and the third is blue?", "2/7."),
    ("A bag contains four red marbles and three blue marbles. Two marbles are drawn at random. What is the probability that the second is red?", "4/7."),
    ("A jar holds 5 white buttons and 7 black buttons. Two buttons are selected. How likely is it that the first button is black but the second one is white?", "35/132."),
    ("A bag contains 4 red marbles and 3 blue marbles. Two marbles are drawn. What is the probability that they are not the same color?", "4/7."),
    ("A bag contains 4 red marbles and 3 blue marbles. Two marbles are drawn. What is the probability that the first is not red or the second is not blue?", "5/7."),
    ("A bucket has twelve green beads and eight white beads. Four beads are drawn at random with replacement. What is the probability that the first is white and the fourth is green?", "6/25."),
    ("A bin contains 3 red cubes and 2 blue cubes. Two cubes are selected. Find the probability that the first is red or the second is red.", "9/10."),
    ("A bag contains 4 red marbles and 3 blue marbles. Two marbles are drawn. What is the probability that the fourth is blue?", None),
    ("A bag contains 4 red marbles and 3 blue marbles. Two marbles are drawn. What is the probability that the first is blue given the second is red?", None),
    ("A bag contains 4 red marbles and 3 blue marbles. Two marbles are drawn. What is the probability that the first is yellow?", None),
    ("A bag contains 4 red marbles and 3 blue marbles. Two marbles are drawn. What is the probability that the first is blue and email it?", None),
])
def test_positional_and_group_predicates_use_the_stated_inventory(question, expected):
    read = asked_of_a_draw(question)
    assert (read and read.answers[0][1]) == expected


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("event, expected", [
    ("either the first or the second marble is red", "6/7."),
    ("neither the first nor the second marble is red", "1/7."),
    ("the first and the third marbles are red", "2/7."),
    ("the first or the third marble is blue and the second is red", "16/35."),
    ("the first is red but the third is not blue", "2/7."),
])
def test_the_normal_reply_path_applies_shared_predicates_to_each_position(event, expected):
    from core.cognition.settled_from_the_words import settled_parts

    text = ("A bag contains 4 red marbles and 3 blue marbles. Three marbles are drawn. "
            f"What is the probability that {event}?")
    results = settled_parts(text)
    assert len(results) == 1
    assert results[0].producer == "working out the chance of a draw"
    assert results[0].answer == expected


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question,expected,edit", [
    ("What is the probabilty that the second is red?", "4/7.", "probabilty"),
    ("How likley is it that neither the first nor the second marble is red?", "1/7.", "likley"),
    ("What is the probabilty that the firts is red?", None, None),
    ("What is the probabilty that the second is reed?", None, None),
    ("What is the probabilty that the first is red given the second is blue?", None, None),
])
def test_probability_repairs_keep_the_inventory_and_the_original_question(question, expected, edit):
    context = "A bag has 4 red marbles and 3 blue marbles. Two marbles are drawn. "
    request = context + question
    result = asked_of_a_draw(request)
    if expected is None:
        assert result is None
    else:
        assert result and result.answers == (((len(context), len(request)), expected),)
        assert edit in result.how
        from core.cognition.settled_from_the_words import settled_parts

        through_reply = settled_parts(request)
        assert len(through_reply) == 1 and through_reply[0].answer == expected
