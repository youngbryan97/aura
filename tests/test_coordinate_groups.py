"""A collective subject keeps its arity, member restrictions and order."""
import pytest

from core.cognition.coordinate_groups import _arity
from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def test_only_direct_members_establish_cardinality():
    assert _arity("product") is None
    assert _arity("sum") is None
    assert _arity("pair") == 2
    assert _arity("triplet") == 3
    assert _arity("quadruple") == 4


@pytest.mark.parametrize("question, expected", [
    ("How many pairs of positive integers $(u,v)$ satisfy $u^2+v<17$?", "34"),
    ("How many ordered triples of positive integers $(p,q,r)$ satisfy $p+q+r=8$?", "21"),
    ("How many ordered pairs of positive integers $(m,n)$ are there such that $m^2+n=15$?", "3"),
    ("How many pairs of integers $(a,b)$ satisfy $a^2+b^2<9$?", "25"),
    ("For how many pairs of positive integers $(x,y)$ is $x+y=6$?", "5"),
    ("Find the ordered pair of integers $(t,u)$ for which $t+u=9$ and $t-u=3$.", "(6, 3)"),
    ("Let $(t,u)$ be an ordered pair of real numbers such that $t+u=5$ and $t-u=1$. Find $u$.", "2"),
    ("Let $(a,b)$ be a pair of positive integers. Their sum is 10 and their difference is 2. Find $ab$.", "24"),
])
def test_coordinate_proof_reaches_the_source_bound_route(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


def test_the_worker_needs_no_grammar_for_what_was_read_already(monkeypatch):
    """A process handed the words of a question had to load a grammar for the word "pair", 5 of the 6 seconds it is given."""
    import core.language.english_grammar as grammar
    from core.cognition import coordinate_groups

    packet = read_mathematics("How many ordered pairs of positive integers $(u,v)$ satisfy $u+v=9$?")
    assert packet["sizes"]["pair"] == 2
    coordinate_groups._arity_by_definition.cache_clear()
    monkeypatch.setattr(grammar, "parse", lambda *_a, **_k: pytest.fail("the worker asked for the grammar"))
    assert work_out_mathematics(packet)[1] == "8"


def test_sizes_that_were_changed_on_the_way_are_not_the_question_that_was_read():
    packet = read_mathematics("How many ordered pairs of positive integers $(u,v)$ satisfy $u+v=9$?")
    assert binds_to_its_words(packet) and not binds_to_its_words({**packet, "sizes": {"pair": 3}})


@pytest.mark.parametrize("question", [
    "Find the ordered pair of integers $(a,b)$ for which $a+b=7$ and $a-b=2$.",
    "Find the ordered pair of integers $(a,b)$ for which $a+b=7$.",
    "How many ordered pairs of integers $(x,x)$ satisfy $x^2<10$?",
    "How many ordered pairs of positive integers $(x,y,z)$ satisfy $x+y+z=7$?",
    "How many ordered triples of positive integers $(x,y)$ satisfy $x+y=7$?",
    "How many pairs of integers $(x,y)$ satisfy $x^2-y^2<25$?",
    "How many pairs of nonnegative integers $(x,y)$ satisfy $xy<7$?",
    "How many pairs of positive integers $(x,y)$ satisfy $x^2+y<z$?",
    "How many unordered pairs of integers $(a,b)$ satisfy $a^2+b^2<9$?",
])
def test_ambiguous_group_or_unproved_search_space_stays_open(question):
    reading = asked_in_numbers(words_of(question), question)
    assert reading is None or come_to(reading) is None
