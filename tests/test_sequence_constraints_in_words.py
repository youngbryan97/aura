"""Use the sequence counter through its normal prose reader without templates."""
from collections import Counter
from itertools import permutations, product

import pytest

from core.cognition.sequence_constraints_in_words import sequence_space
from core.cognition.stated_strings import asked_about_strings

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def _words(stock):
    return {"".join(word) for word in permutations(stock)}


@pytest.mark.parametrize("text,count", [
    ('How many orderings of the letters in "BANANA" put "B" first?',
     sum(word.startswith("B") for word in _words("BANANA"))),
    ('In how many ways can you arrange the letters of "BANANA" so that the result starts with "B"?',
     sum(word.startswith("B") for word in _words("BANANA"))),
    ('How many different orders can the letters of "BANANA" be put in?', len(_words("BANANA"))),
    ('The only symbols are "ABC". Each sequence contains six symbols. '
     'How many sequences begin with "B" and end with "C"?',
     sum(word[0] == "B" and word[-1] == "C" for word in product("ABC", repeat=6))),
    ('Every word in this alphabet has length eight. The alphabet contains only "AB". '
     'How many words have exactly three occurrences of "A"?',
     sum(Counter(word)["A"] == 3 for word in product("AB", repeat=8))),
    ('There are five positions in each sequence. The alphabet is "ABC". Count the sequences that end in "A".', 81),
    ('How many sequences over "AB" of length four contain "AA"?',
     sum("AA" in "".join(word) for word in product("AB", repeat=4))),
    ('How many arrangements of "BANANA" have exactly two occurrences of "AN"?',
     sum(sum(word[offset:].startswith("AN") for offset in range(len(word))) == 2 for word in _words("BANANA"))),
    ('The alphabet is "abc". Each string has length four. How many strings do not contain "aa"?',
     sum("aa" not in "".join(word) for word in product("abc", repeat=4))),
])
def test_exact_result_across_grammatical_roles(text, count):
    assert sequence_space(text)
    result = asked_about_strings(text)
    assert result and int(result.answers[0][1]) == count
    assert result.certificate["forward"]["accepted"] == result.certificate["reverse"]["accepted"]


@pytest.mark.parametrize("text", [
    'The alphabet is "ABC". Each sequence contains six symbols. How many sequences begin with "B" or end with "C"?',
    'The alphabet includes "AB". Each sequence contains six symbols. How many sequences begin with "B"?',
    'The alphabet is "AB". The alphabet is "BC". A sequence contains two symbols. How many sequences begin with "B"?',
    'The alphabet is "ABC". Each sequence has length four. How many sequences begin with "A" and resemble English?',
    'The alphabet is "ABC". Each sequence has length four. How many sequences begin with "A"? Send the result.',
])
def test_open_scope_and_conflicts_still_decline(text):
    assert asked_about_strings(text) is None
