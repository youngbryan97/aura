"""Set declarations compose without enumerating large integer populations."""
from random import Random

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.number_collections import SetConnective, SetExpression, set_totals
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.cognition.words_of_numbers import NumberCollection
from core.reasoning.integer_region import IntegerRegion


def test_integer_region_summary_agrees_with_explicit_sets():
    rng = Random(81110)
    for _ in range(30):
        left = (rng.randint(-30, 20), rng.randint(1, 12), rng.randint(1, 30))
        right = (rng.randint(-30, 20), rng.randint(1, 12), rng.randint(1, 30))
        a = {left[0]+i*left[1] for i in range(left[-1])}
        b = {right[0]+i*right[1] for i in range(right[-1])}
        x = NumberCollection(IntegerRegion((left,)), True)
        y = NumberCollection(IntegerRegion((right,)), True)
        combined = x.members.intersection(y.members)
        assert (combined.count, combined.total) == (len(a & b), sum(a & b))
        for kind, expected in [
            (SetConnective.UNION, a | b), (SetConnective.INTERSECTION, a & b),
            (SetConnective.DIFFERENCE, a - b), (SetConnective.SYMMETRIC, a ^ b),
        ]:
            expr = NumberCollection(SetExpression(kind, x, y), True)
            assert set_totals(expr, lambda leaf, _: leaf.members,
                              lambda leaf: leaf.members.envelope()) == (len(expected), sum(expected))


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question,expected", [
    (r"Let $S$ be the set of positive integers less than 8. Let $T$ be the set of multiples of 3 between 1 and 19. What is the cardinality of $S\cap T$?", "2"),
    ("Let $S$ be the set of positive integers less than 8. Let $T$ be the set of multiples of 3 between 1 and 19. Let $R$ be the intersection of $S$ and $T$. What is its sum?", "9"),
    (r"Let $A$ be the set $\{1,2,3\}$. Let $B$ be the set $\{2,3,4\}$. Let $C$ be the set $\{4,7\}$. What is the sum of $(A\cup B)\cap C$?", "4"),
    (r"Let $A$ be the set $\{1,2,3\}$. Let $B$ be the set $\{2,3,4\}$. Let $C$ be the set $\{4,7\}$. What is the sum of $A\cup B\cap C$?", "10"),
    (r"Let $A$ be the set $\{1,2,3\}$. What is the sum of $A\setminus A$?", "0"),
    (r"Let $A$ be the set $\{1,4\}$. Let $B$ be the set $\{4,6\}$. Let $C$ be the set $\{4,9\}$. What is the sum of $(A\cup B)\setminus C$?", "7"),
    (r"Let $A$ be the set $\{1,4\}$. Let $B$ be the set $\{4,6\}$. Let $C$ be the set $\{4,9\}$. What is the sum of $A\cup(B\setminus C)$?", "11"),
    (r"Let $A$ be the set $\{1,2,3\}$. What is the product of $A\setminus A$?", "1"),
    ("Let $S$ be the set of integers from 1 to 1000000000000. What is the sum of $S$?", "500000000000500000000000"),
    ("Let $S$ be the set of multiples of 3 from 1 to 1000000000000. Let $T$ be the set of multiples of 5 from 1 to 1000000000000. What is the cardinality of the union of $S$ and $T$?", "466666666667"),
    (r"Let $S$ be the set of integers from 1 to 1000000000000. Let $T$ be the set $\{1,2,3\}$. What is the sum of $S\setminus T$?", "500000000000499999999994"),
])
def test_every_operator_and_binding_survives_the_native_worker(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question", [
    (r"Let $A$ be the set $\{1,2,3\}$. Let $B$ be the list $2,3,4$. What is the sum of $A\cup B$?"),
    (r"Let $A$ be the set $\{1,2,3\}$. What is the sum of $A\cup B$?"),
    (r"Let $A$ be the set $\{1,2,3\}$. What is $A-A+4$?"),
    # Whether 4 is taken from both sets or from the second alone is not said.
    (r"Let $A$ be the set $\{1,4\}$. Let $B$ be the set $\{4,6\}$. Let $C$ be the set $\{4,9\}$. What is the sum of $A\cup B\setminus C$?"),
    ("Let $A$ be the set of positive integers. Let $B$ be the set of positive integers less than ten. What is the cardinality of the union of $A$ and $B$?"),
])
def test_an_untyped_or_unbounded_operand_cannot_turn_into_a_scalar(question):
    read = asked_in_numbers(words_of(question), question)
    assert not read or not come_to(read)
