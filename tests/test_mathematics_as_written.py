"""Mathematics as pages write it, read as read_expression reads it (core/reasoning/mathematics_as_written.py)."""
from __future__ import annotations

import pytest
import sympy as sp

from core.reasoning.mathematics_as_written import (
    LETTERS,
    PHRASES,
    TEX,
    chains_read,
    equations_in,
    read_written,
    typed,
)

a, b, h, i, n, C, R, V = sp.symbols("a b h i n C R V")


def _sides(written: str, reading: str) -> list[str]:
    return [str(s) for way, sides in chains_read(written) if way == reading for s in sides]


@pytest.mark.parametrize(("written", "expected"), [
    (r"\frac{C}{(1+i)^n}", C / (1 + i) ** n),
    (r"\dfrac{a+b}{2} h", (a + b) / 2 * h),
    (r"{1 \over 2} a b", a * b / 2),
    (r"\sqrt{a^2 + b^2}", sp.sqrt(a**2 + b**2)),
    (r"\left[1-\dfrac{1}{(1+i)^n}\right]", 1 - 1 / (1 + i) ** n),
    (r"V \times \frac{V}{R}", V**2 / R),
])
def test_tex_is_read_as_the_expression_it_writes(written, expected):
    assert sp.simplify(read_written(written)[0] - expected) == 0


def test_a_name_tex_writes_out_in_words_or_under_a_letter_stays_one_name():
    assert _sides(r"\text{Cost} = \frac{\text{Distance}}{\text{MPG}} \times \text{Price per Gallon}", TEX) == [
        "Cost", "Distance*Price_per_Gallon/MPG"]
    assert _sides(r"P = V_{rms} I_{rms}", TEX) == ["P", "I_rms*V_rms"]


def test_plain_type_is_read_by_its_letters_and_by_its_phrases():
    written = "Fuel cost = (distance / MPG) x price"
    assert _sides(written, PHRASES) == ["Fuel_cost", "distance*price/MPG"]
    assert _sides("p = mv", LETTERS) == ["p", "m*v"]


def test_what_a_number_or_a_quantity_is_counted_in_is_not_a_factor():
    assert _sides("Power (Watts) = Voltage (Volts) × Current (Amperes)", PHRASES) == ["Power", "Current*Voltage"]
    assert _sides("A = (4 + 1.675) × 6 / 2 = 17.026 cm²", PHRASES)[-1] == "17.0260000000000"


def test_thousands_percentages_and_money_are_read_as_numbers():
    assert _sides("ROI = $20,000 ÷ $200,000 = 10%", PHRASES)[1:] == ["1/10", "1/10"]


def test_a_constant_name_or_a_keyword_on_a_page_stays_the_page_s_letter():
    got = read_written("P = V × I")[0]
    assert {s.name for s in got.free_symbols} == {"P", "V", "I"}


def test_what_is_not_arithmetic_is_not_read():
    assert read_written(r"\int_0^1 x\,dx") == []
    assert typed("2 + 2") == "2+2"


def test_equations_are_found_where_a_page_sets_them_apart_and_on_lines_of_their_own():
    page = "The formula is\n\\[ PV = \\frac{FV}{(1+i)^n} \\]\nwhere\nFV = Future value\nSome prose with no sum in it.\n"
    found = equations_in(page)
    assert r"PV = \frac{FV}{(1+i)^n}" in found and "FV = Future value" in found
    assert all("prose" not in e for e in found)


def test_lines_tex_sets_out_together_are_each_an_equation():
    page = r"\begin{aligned} &\text{ROI} = \dfrac{\text{Gain}-\text{Cost}}{\text{Cost}}\\ &d = 2c \end{aligned}"
    found = equations_in(page)
    assert [str(read_written(e)[0]) for e in found] == ["Eq(ROI, (-Cost + Gain)/Cost)", "Eq(d, 2*c)"]


@pytest.mark.parametrize(("written", "expected"), [
    ("V = ⁴⁄₃πr³", "4*pi*r**3/3"),
    ("F = Gm₁m₂/r²", "G*m_1*m_2/r**2"),
    ("G = 6.67×10⁻¹¹", "6.67e-11"),
    ("A = ½bh", "b*h/2"),
])
def test_type_set_above_and_below_the_line_is_read_as_what_it_raises_or_lowers(written, expected):
    # The same quantity, as SymPy has it: 6.67e-11 prints with fifteen figures once multiplied out.
    assert sp.sympify(expected).equals(read_written(written)[0].rhs)


def test_pi_is_a_number_and_joins_no_phrase():
    """"πr²" was read as one quantity named pi_r, and "2πr" as 2 counted in pi r."""
    assert sp.sympify("pi*r**2").equals(read_written("area = πr²")[-1].rhs)
    assert sp.sympify("2*pi*r").equals(read_written("circumference = 2πr")[-1].rhs)


@pytest.mark.parametrize("cut_off", ["x = \\", "x = \\frac{1}", "x = \\sqrt[3", "y = 2 \\frac\\"])
def test_tex_cut_off_in_the_middle_is_not_written_and_raises_nothing(cut_off):
    """A page's text can end inside a command. The reader raised AttributeError on a backslash with nothing after it,
    and a whole request's pages went unread (10 December 2026)."""
    assert not chains_read(cut_off)
