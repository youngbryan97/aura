"""A sum written with dots takes each term's sign from its place, and is given up at once where its terms do not go on evenly."""
from __future__ import annotations

import time

import pytest
import sympy as sp

from core.reasoning.mathematics_in_tex import NotReadError, read_tex


def _comes_to(text):
    return sp.simplify(read_tex(text).statements[0])


@pytest.mark.parametrize(("written", "every_term"), [
    (r"1 + 2 - 3 + 4 + 5 - 6 + \cdots + 97 + 98 - 99", [-k if k % 3 == 0 else k for k in range(1, 100)]),
    (r"1 + 2 + 3 - 4 + 5 + 6 + 7 - 8 + \cdots + 97 + 98 + 99 - 100", [-k if k % 4 == 0 else k for k in range(1, 101)]),
    (r"-1 + 2 - 3 + 4 - \cdots + 100", [(-1) ** k * k for k in range(1, 101)]),
    (r"-3 - 5 - 7 - \cdots - 21", [-k for k in range(3, 22, 2)]),
    (r"100 - 99 + 98 - 97 + \cdots + 2 - 1", [(-1) ** k * k for k in range(1, 101)]),
    (r"1 - 2 + \cdots - 100", [-(-1) ** k * k for k in range(1, 101)]),
    (r"1^2 - 2^2 + 3^2 - \cdots - 10^2", [-(-1) ** k * k * k for k in range(1, 11)]),
])
def test_every_term_has_the_sign_of_its_place(written, every_term):
    assert _comes_to(written) == sum(every_term)


@pytest.mark.parametrize("written", [
    r"1 - 2 + 3 - \cdots + 100",
    r"1 + 2 - 3 + 4 + 5 - 6 + \cdots + 99",
    r"1 + 2 - 3 + \cdots + 99",
    r"5 + 5 + 5 + \cdots + 5",
    r"(x-1)^{5}+2(x-2)^{4}+\cdots+5(x-5)",
])
def test_what_does_not_go_on_as_it_begins_is_left(written):
    with pytest.raises(NotReadError):
        read_tex(written)


@pytest.mark.parametrize("written", [
    r"(x-1)^{3001}+2(x-2)^{3000}+\cdots+3001(x-3001)",
    r"(x-1)^{3001}+2(x-2)^{3000}+3(x-3)^{2999}+\cdots+3000(x-3000)^2+3001(x-3001)",
])
def test_long_powers_are_not_multiplied_out_to_find_that(written):
    began = time.perf_counter()
    with pytest.raises(NotReadError):
        read_tex(written)
    assert time.perf_counter() - began < 5


def test_a_power_of_a_sum_is_still_counted():
    x = sp.Symbol("x")
    assert sp.expand(read_tex(r"(x+1)^2 + 2(x+1)^2 + 3(x+1)^2 + \cdots + 10(x+1)^2").statements[0] - 55 * (x + 1) ** 2) == 0
