"""Which line of her code said something is found from the code. Everything said here is made up."""
from __future__ import annotations

import itertools
import random
import re
import textwrap
import time

import pytest

from core.self_modification.where_her_code_says_it import (
    Said,
    _could_have_said,
    who_said,
    words_to_look_for,
)

pytestmark = pytest.mark.unit

SOURCE = textwrap.dedent('''
    """Nothing in here could be opened."""
    NOTE = "there was no room for it"


    class Shed:
        """The shed could not be opened today."""

        def opens(self, key, times):
            """It was opened by the key."""
            if not key:
                return "the shed could not be opened"
            if times > 3:
                return f"{times} of {self.most} tries at the lock were made, and " + f"it stayed {self.how}"
            return dict(what=f"the {key} key was tried first" if times else "no key was tried")

        async def shuts(self):
            def inner():
                return ("the door was shut "
                        "again")
            return [inner(), f"{inner()} then {'it was locked up too' if self.most else ''}"]
''')


def _said(said, **more):
    found = who_said(said, {"shed.py": SOURCE, **more})
    return (found.qualname, found.line) if found is not None else None


def _line(words):
    return next(n for n, text in enumerate(SOURCE.splitlines(), 1) if words in text and '"""' not in text)


@pytest.mark.parametrize(("said", "function", "at"), [
    ("the shed could not be opened", "Shed.opens", '"the shed could not be opened"'),
    ("It ended: the shed could not be opened.", "Shed.opens", '"the shed could not be opened"'),
    ("4 of 9 tries at the lock were made, and it stayed shut", "Shed.opens", "tries at the lock"),
    ("the brass key was tried first", "Shed.opens", "key was tried first"),
    ("no key was tried", "Shed.opens", "no key was tried"),
    ("the door was shut again", "Shed.shuts.inner", "the door was shut"),
    ("the door  was\nshut again", "Shed.shuts.inner", "the door was shut"),
    ("what it was then it was locked up too", "Shed.shuts", "it was locked up too"),
    ("there was no room for it", "", "there was no room"),
])
def test_it_is_the_line_whose_words_are_in_what_was_said(said, function, at):
    assert _said(said) == (function, _line(at))


@pytest.mark.parametrize("said", [
    "", "the shed", "something else was said", "the lock was shut again",
    "Nothing in here could be opened.", "The shed could not be opened today.", "It was opened by the key.",  # they explain the code
    "tries at the lock were made, and 4 of 9 it stayed",  # in another order
])
def test_what_no_line_said_is_said_by_none(said):
    assert _said(said) is None


def test_it_is_the_one_with_the_most_written_there_and_neither_of_two_with_as_much():
    longer = 'def f(x):\n    return f"{x}: the shed could not be opened"\n'
    assert who_said("no: the shed could not be opened", {"shed.py": SOURCE, "b.py": longer}) == Said("b.py", "f", 2, 30)
    same = 'def f():\n    return "the shed could not be opened"\n'
    assert _said("the shed could not be opened", **{"b.py": same}) is None
    assert _said("the shed could not be opened", **{"b.py": "def f(:"}) == ("Shed.opens", _line('"the shed could not be opened"'))


def test_words_a_line_compares_with_are_not_said_by_it():
    asks = textwrap.dedent('''
        def reads(why):
            if why == "the shed could not be opened" or why in ("no key was tried", "the door was shut again"):
                return why.startswith("the shed could not be opened")
            match why:
                case "the shed could not be opened":
                    return why.count("the shed could not be opened")
    ''')
    assert who_said("the shed could not be opened", {"b.py": asks}) is None
    assert _said("the shed could not be opened", **{"b.py": asks}) == ("Shed.opens", _line('"the shed could not be opened"'))
    assert _said("no key was tried", **{"b.py": asks}) == ("Shed.opens", _line("no key was tried"))


def test_words_kept_under_a_name_are_said_where_the_name_is_used():
    source = textwrap.dedent('''
        LOCKED = "the gate was locked by "
        TURNED = "the {what} turned {who} away at the door"
        NEVER = "nobody ever says this one"

        def by_name(who):
            return LOCKED + who

        def in_a_line(who):
            return f"{who} said {LOCKED}the keeper"

        def filled_in(who):
            return TURNED.format(what="guard", who=who)

        def there(who):
            return "{} came back for the {}".format(who, "ladder")

        def asks(why):
            return why == LOCKED
    ''')
    def by(said):
        found = who_said(said, {"gate.py": source})
        return found.qualname if found is not None else None

    assert by("the gate was locked by Ada") == "by_name"
    assert by("Ada said the gate was locked by the keeper") == "in_a_line"
    assert by("the guard turned Ada away at the door") == "filled_in"
    assert by("Ada came back for the ladder") == "there"
    assert by("the guard turned Ada in at the door") is None
    assert by("nobody ever says this one") == ""  # it is kept, and no line uses it


def test_a_text_that_only_looks_like_one_to_fill_in_is_read_as_nothing():
    assert who_said("a set of } braces here", {"a.py": 'def f():\n    return "a set of } braces here".format()\n'}) is None


def test_words_too_few_to_tell_a_line_by_are_not_taken_to_say_it():
    source = 'def f(x):\n    return f"{x} it broke"\n\n\ndef g(x):\n    return f"{x} it broke off"\n'
    assert who_said("here it broke", {"a.py": source}) is None
    assert who_said("here it broke off", {"a.py": source}).qualname == "g"


def test_only_a_file_with_some_of_the_words_could_have_said_it():
    assert words_to_look_for("the shed  could\nnot") == ["the shed could", "shed could not"]
    assert words_to_look_for("the shed") == [] and words_to_look_for("a a a a") == ["a a a"]


def test_what_is_written_is_found_in_its_order_as_a_pattern_with_gaps_would_find_it():
    """Against the pattern it replaced, on short made-up lines, where that one is quick."""
    def by_pattern(parts, said):
        pattern = "".join(".*?" if part is None else r"\s+".join(re.escape(word) for word in re.split(r"\s+", part)) for part in parts)
        return re.search(pattern.removeprefix(r"\s+").removesuffix(r"\s+"), said, re.S) is not None

    rng = random.Random(13)
    pieces = [None, None, "a", " a", "a ", " ", "", "b a", " a b ", "a\n b", "b", "(a", "a."]
    seen = {True: 0, False: 0}
    for _ in range(20_000):
        parts = [rng.choice(pieces) for _ in range(rng.randint(1, 6))]
        said = " ".join("".join(rng.choice("ab(. ") for _ in range(rng.randint(0, 14))).split())
        found = _could_have_said(parts, said)
        assert found == by_pattern(parts, said), (parts, said)
        seen[found] += 1
    assert min(seen.values()) > 2_000, seen


def test_a_long_reason_that_nearly_fits_a_line_with_many_gaps_takes_no_time():
    """Four gaps and an ending that is never there. The pattern shared 3,000 words out among them in every way there is."""
    parts = list(itertools.chain.from_iterable((None, " of ") for _ in range(4))) + [None, " and that was all of it"]
    began = time.perf_counter()
    assert not _could_have_said(parts, " ".join(["one of two"] * 1_000))
    assert time.perf_counter() - began < 0.1
