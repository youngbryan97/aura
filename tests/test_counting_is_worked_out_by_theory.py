"""What can be worked out by theory is not counted one by one, and it comes to what counting it would.

Bryan, 29 November 2026: "Theoretical calculations too, yeah? Physically counting is a lot of computation." Every answer
here that is small enough is checked against one counted another way.
"""
from __future__ import annotations

import ast
import itertools
import operator
import random
from fractions import Fraction

import pytest

from core.reasoning import counting
from core.reasoning.counting import Piece, far_term, how_many_fit, sum_by_formula, ways_to_make
from core.reasoning.mechanisms import holds
from core.reasoning.pile_games import Pile, Take, decided_by_theory
from core.reasoning.read_as_mathematics import TooLargeError

pytestmark = pytest.mark.unit


# ── the ways to make a total ────────────────────────────────────────────────


def _ways_one_by_one(total: int, pieces: list[Piece], in_order: bool) -> int:
    if in_order:
        return 1 if not total else sum(_ways_one_by_one(total - piece.size, pieces, True) for piece in pieces if piece.size <= total)
    most = [total // piece.size if piece.at_most is None else min(piece.at_most, total // piece.size) for piece in pieces]
    return sum(sum(count * piece.size for count, piece in zip(counts, pieces, strict=True)) == total
               for counts in itertools.product(*(range(one + 1) for one in most)))


def test_the_ways_to_make_a_total_are_as_many_as_there_are_one_by_one():
    for seed in range(300):
        pick = random.Random(seed)
        in_order = pick.random() < 0.4
        pieces = [Piece(pick.randint(1, 5), None if in_order or pick.random() < 0.5 else pick.randint(0, 4))
                  for _ in range(pick.randint(1, 3))]
        total = pick.randint(0, 13 if in_order else 24)
        assert ways_to_make(total, pieces, in_order=in_order) == _ways_one_by_one(total, pieces, in_order), seed


def test_a_total_nobody_could_count_to_is_no_harder():
    # From pieces of 1 and 2, half the total and one more, whatever it is.
    assert ways_to_make(10 ** 15, [Piece(1), Piece(2)], in_order=False) == 10 ** 15 // 2 + 1
    # No more of the 2s than there are: one way for each number of them.
    assert ways_to_make(10 ** 15, [Piece(1), Piece(2, 10 ** 9)], in_order=False) == 10 ** 9 + 1
    # In every order, the ways are the Fibonacci numbers.
    assert ways_to_make(10 ** 15, [Piece(1), Piece(2)], in_order=True, modulo=97) == far_term([1, 1], [1, 1], 10 ** 15, modulo=97)


# ── a far term ──────────────────────────────────────────────────────────────


def test_a_term_is_what_going_there_one_by_one_comes_to():
    for seed in range(300):
        pick = random.Random(seed)
        order = pick.randint(1, 4)
        first, before = [pick.randint(-5, 5) for _ in range(order)], [pick.randint(-3, 3) for _ in range(order)]
        plus, n, modulo = pick.choice([0, pick.randint(-4, 4)]), pick.randint(0, 40), pick.choice([0, pick.randint(1, 50)])
        terms = list(first)
        while len(terms) <= n:
            terms.append(sum(share * terms[-1 - back] for back, share in enumerate(before)) + plus)
        assert far_term(first, before, n, plus=plus, modulo=modulo) == (terms[n] % modulo if modulo else terms[n]), seed


def test_the_last_digits_of_a_term_too_long_to_write_are_still_told():
    with pytest.raises(TooLargeError):
        far_term([0, 1], [1, 1], 10 ** 12)
    # The last digits of Fibonacci numbers come round every 1,500 for three of them.
    assert far_term([0, 1], [1, 1], 10 ** 12, modulo=1000) == far_term([0, 1], [1, 1], 10 ** 12 % 1500, modulo=1000)


# ── how many fit a rule ─────────────────────────────────────────────────────


RULES = ["n % {a} == {x}", "n % {a} == {x} or n % {b} == {y}", "n % {a} != {x} and not n % {b} == {y}",
         "(n*n + {x}) % {a} == {y}", "(n**2 - 3*n) % {a} < {y}", "(n % {a}) % {b} == {y}", "(n + n % {a}) % {b} == {y}",
         "(n * (n % {a})) % {b} == {y}", "abs(n % {a} - {x}) < 2", "max(n % {a}, n % {b}) == {y}", "n % {a} == n % {b}",
         "(n // {a}) % {b} == {y}", "(n / {a}) % {b} == {y}", "n > {x} and n % {a} == {y}"]


def test_as_many_fit_a_rule_as_there_are_one_by_one():
    repeated = set()
    for seed in range(400):
        pick = random.Random(seed)
        form = pick.choice(RULES)
        rule = form.format(a=pick.randint(1, 9), b=pick.randint(1, 9), x=pick.randint(0, 5), y=pick.randint(0, 5))
        first = pick.randint(-60, 60)
        last = first + pick.randint(0, 300)
        came, repeats = how_many_fit(rule, "n", first, last)
        assert came == sum(holds(rule, {"n": n}) for n in range(first, last + 1)), (seed, rule)
        if repeats:
            repeated.add(form)
    # Where a rule is about a part of the number or how large it is, it is not known to repeat, and is gone through.
    assert repeated == set(RULES[:11])


def test_how_long_the_range_is_makes_it_no_harder():
    assert how_many_fit("(n % 3 == 0 or n % 5 == 0) and n % 7 != 0", "n", 1, 105 * 10 ** 12) == (42 * 10 ** 12, 105)


@pytest.mark.parametrize("rule", ["n % 3", "m % 3 == 0", "n % m == 0", "True", "n % 3 == 0 or 1", "max % 3 == 0", "len(n) == 1"])
def test_what_is_not_a_rule_about_the_number_is_refused(rule):
    with pytest.raises((ValueError, KeyError)):
        how_many_fit(rule, "n", 1, 10)


# ── a sum by a formula ──────────────────────────────────────────────────────


@pytest.mark.parametrize(("expression", "first"), [
    ("k", 1), ("k**2", -4), ("k**3 - k", 0), ("2**k", 0), ("(1/2)**k", 0), ("1/(k*(k+1))", 1), ("k*2**k", 1), ("(-1)**k", 0), ("5", 2),
])
def test_a_formula_comes_to_what_adding_up_does(expression, first):
    import sympy as sp

    from core.reasoning.read_as_mathematics import read_expression

    in_n, term = read_expression(sum_by_formula(expression, "k", first, "n")), read_expression(expression)
    for last in range(first, first + 8):
        added = sum((term.subs(sp.Symbol("k"), k) for k in range(first, last + 1)), sp.Integer(0))
        assert sp.simplify(in_n.subs(sp.Symbol("n"), last) - added) == 0
        assert sp.simplify(read_expression(sum_by_formula(expression, "k", first, str(last))) - added) == 0


def test_a_sum_too_long_to_add_up_is_worked_out():
    assert sum_by_formula("k", "k", 1, str(10 ** 12)) == str(10 ** 12 * (10 ** 12 + 1) // 2)


def _worked_out(formula: str, n: Fraction) -> Fraction:
    """The formula's value in exact fractions, read here and not by the code under test."""
    does = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}

    def value(node: ast.expr) -> Fraction:
        if isinstance(node, ast.BinOp):
            return Fraction(does[type(node.op)](value(node.left), value(node.right)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.Name) and node.id == "n":
            return n
        assert isinstance(node, ast.Constant) and isinstance(node.value, int), ast.unparse(node)
        return Fraction(node.value)

    return value(ast.parse(formula, mode="eval").body)


def test_a_decimal_is_read_as_the_fraction_it_writes():
    formula = sum_by_formula("0.3*k**2 - 0.07*k", "k", 1, "n")
    for n in range(1, 30):
        by_hand = sum(Fraction(3, 10) * k * k - Fraction(7, 100) * k for k in range(1, n + 1))
        assert _worked_out(formula, Fraction(n)) == by_hand, formula


@pytest.mark.parametrize(("expression", "first", "last"), [
    ("1/(k*(k+1))", -3, "5"),       # it divides by nothing at -1 and 0
    ("1/(k - m)", 1, "n"),          # and may here
    ("2**k", 0, str(10 ** 12)),     # too long to write out
    ("1/k", 1, "n"),                # there is no such formula
    ("k == 1", 1, "n"),
    ("k", 5, "3"),
    ("k", 1, "k"),
    ("k", 1, "n + 1"),
    ("sin(k)", 1, "n"),
    ("__import__('os')", 1, "n"),
])
def test_a_sum_with_no_formula_that_can_be_proved_is_refused(expression, first, last):
    with pytest.raises(ValueError):
        sum_by_formula(expression, "k", first, last)


def test_a_formula_that_is_wrong_is_not_told(monkeypatch):
    import sympy as sp

    right = sp.summation
    monkeypatch.setattr(sp, "summation", lambda *asked: right(*asked) + 1)
    with pytest.raises(ValueError, match="could not be proved"):
        sum_by_formula("k", "k", 1, "n")


# ── both ways ───────────────────────────────────────────────────────────────


def test_where_the_two_ways_disagree_nothing_is_told(monkeypatch):
    right = counting.rational_coefficient
    monkeypatch.setattr(counting, "rational_coefficient", lambda *asked: right(*asked) + 1)
    for work in (lambda: far_term([0, 1], [1, 1], 10), lambda: far_term([0, 1], [1, 1], 10 ** 6, modulo=97),
                 lambda: ways_to_make(10, [Piece(1), Piece(2)], in_order=False),
                 lambda: ways_to_make(10 ** 6, [Piece(1), Piece(2)], in_order=True, modulo=97)):
        with pytest.raises(ArithmeticError):
            work()


# ── games of taking away ────────────────────────────────────────────────────


def _taken(pile: Pile) -> list[tuple[str, int, int]]:
    return [(take.name, times, take.each * times) for take in pile.takes for times in range(take.fewest, take.most + 1)]


def _one_by_one(piles: list[Pile], stuck_loses: bool) -> tuple[bool, set[tuple[str, int]]]:
    """Who wins, and the winning moves, with every position looked at and no theorem used."""
    known: dict[tuple[int, ...], bool] = {}

    def after(sizes: tuple[int, ...]):
        for at, pile in enumerate(piles):
            for name, times, gone in _taken(pile):
                if gone <= sizes[at]:
                    yield name, times, (*sizes[:at], sizes[at] - gone, *sizes[at + 1:])

    def wins(sizes: tuple[int, ...]) -> bool:
        if sizes not in known:
            following = [new for _, _, new in after(sizes)]
            known[sizes] = (not stuck_loses) if not following else any(not wins(new) for new in following)
        return known[sizes]

    start = tuple(pile.holds for pile in piles)
    return wins(start), {(name, times) for name, times, new in after(start) if not wins(new)}


def test_theory_says_what_going_through_a_game_does_and_every_winning_move():
    decided = set()
    for seed in range(500):
        pick = random.Random(seed)
        piles = []
        for at in range(pick.randint(1, 3)):
            takes = []
            for move in range(pick.randint(0, 2)):
                fewest = pick.randint(1, 3)
                takes.append(Take(f"{at}-{move}", pick.randint(1, 3), fewest, fewest + pick.randint(0, 3)))
            piles.append(Pile(f"pile {at}", pick.randint(0, 9), tuple(takes)))
        stuck_loses = pick.random() < 0.6
        came = decided_by_theory(piles, stuck_loses=stuck_loses)
        moving = [pile for pile in piles if pile.takes]
        if not moving or (not stuck_loses and len(moving) > 1):
            assert came is None, seed
            continue
        first, winning = _one_by_one(piles, stuck_loses)
        assert came is not None and came.first_player_wins is first, seed
        assert {(name, times) for name, fewest, most in came.winning for times in range(fewest, most + 1)} == winning, seed
        decided.add((stuck_loses, first, len(moving) > 1))
    assert {(True, True, True), (True, False, True), (True, True, False), (True, False, False), (False, True, False), (False, False, False)} == decided


def test_a_worth_that_repeats_is_the_same_far_on_as_it_is_worked_out_to_be():
    # As large as can be worked out from nothing up, against the same size told by its repeating.
    takes = (Take("two", 2, 1, 1), Take("five", 5, 1, 1), Take("nine", 9, 1, 1))
    lost = [True]
    for size in range(1, 3000):
        lost.append(not any(by <= size and lost[size - by] for by in (2, 5, 9)))
    for size in range(0, 3000, 7):
        came = decided_by_theory([Pile("pile", size, takes)], stuck_loses=True)
        assert came is not None and came.first_player_wins is not lost[size]
    far = decided_by_theory([Pile("pile", 10 ** 15 + 3, takes)], stuck_loses=True)
    assert far is not None and "repeats every 7" in far.why and far.first_player_wins is not lost[(10 ** 15 + 3) % 7]


def test_piles_nobody_could_go_through_are_decided():
    nim = [Pile(name, size, (Take(f"take {name}", 1, 1, size),)) for name, size in (("a", 10 ** 12), ("b", 10 ** 12 + 1), ("c", 1))]
    even = decided_by_theory(nim, stuck_loses=True)
    assert even is not None and not even.first_player_wins and not even.winning
    ahead = decided_by_theory(nim[:2], stuck_loses=True)
    assert ahead is not None and ahead.winning == (("take b", 1, 1),)
    # Whole runs of sizes win where a take cannot be small.
    run = decided_by_theory([Pile("pile", 10 ** 12 + 5, (Take("take", 1, 10 ** 12, 2 * 10 ** 12),))], stuck_loses=True)
    assert run is not None and run.winning == (("take", 10 ** 12, 10 ** 12 + 5),)


def test_one_whose_worths_are_not_found_to_repeat_in_time_is_left_undecided():
    takes = (Take("one", 1, 1, 1), Take("far", 2_999_998, 1, 1))
    assert decided_by_theory([Pile("pile", 10 ** 12, takes)], stuck_loses=True) is None
