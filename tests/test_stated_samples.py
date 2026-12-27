"""Check category probabilities on independently constructed cases."""

from fractions import Fraction
from itertools import combinations, product
from random import Random

import pytest

from core.cognition.stated_samples import asked_about_sample
from core.reasoning.counting_samples import count_samples


@pytest.mark.parametrize(("text", "probability"), [
    ("A bag contains 2 blue pins and 2 red pins. We draw 2 pins at random without replacement, "
     "what is the probability of exactly 1 blue pin?", "2/3"),
    ("A bag contains 2 blue pins and 2 red pins. We draw 2 pins at random with replacement, "
     "what is the probability of exactly 1 blue pin?", "1/2"),
    ("The deck contains seven silver cards, twelve gold cards and one amber card. "
     "If you pick one card uniformly at random without replacement, what is the probability of at least one amber card?", "1/20"),
    ("If you sample twenty one tiles uniformly at random without replacement, what is the probability of at most nineteen white tiles? "
     "The box contains twenty white tiles and one black tile.", "0"),
    ("A carton holds one hundred and five red tags and 15 cream tags. You draw 1 tag at random with replacement, "
     "what is the probability of exactly one cream tag?", "1/8"),
    ("There are three red tokens and three blue tokens. You sample three tokens at random without replacement, "
     "what is the probability of at least two red tokens?", None),
    ("A box contains three red tokens and three blue tokens. You sample three tokens at random without replacement, "
     "what is the probability of at least two red tokens and fewer than two red tokens?", "0"),
])
def test_an_ordinary_question_produces_an_exact_probability(text, probability):
    read = asked_about_sample(text)
    if probability is None:
        assert read is None
    else:
        (span, answer), = read.answers
        assert answer == probability and text[slice(*span)].endswith("?")


@pytest.mark.parametrize("event", [
    "maybe two red tags", "two or three red tags", "exactly two round tags", "at least one red tag and green tag",
    "at most one green tag or more than one red tag",
])
def test_overlaps_uncertainty_and_unknown_categories_need_an_explicit_model(event):
    read = asked_about_sample("A drawer holds 4 red tags and 3 green tags. We draw 3 tags at random without replacement, "
                              f"what is the probability of {event}?")
    assert read is None


def test_counts_match_independent_enumeration_for_both_sampling_models():
    random = Random(319)
    for _ in range(80):
        populations = tuple(random.randint(1, 3) for _ in range(3))
        draws = random.randint(1, 4)
        bounds = tuple(tuple(sorted(random.choices(range(draws + 1), k=2))) for _ in populations)
        if draws > sum(populations):
            continue
        items = tuple(category for category, count in enumerate(populations) for _ in range(count))
        for replacement in (False, True):
            samples = product(range(len(items)), repeat=draws) if replacement else combinations(range(len(items)), draws)
            total = favorable = 0
            for sample in samples:
                selected = [items[index] for index in sample]
                total += 1
                favorable += all(low <= selected.count(category) <= high for category, (low, high) in enumerate(bounds))
            assert count_samples(populations, bounds, draws, replacement=replacement) == (favorable, total)
            assert 0 <= Fraction(favorable, total) <= 1
