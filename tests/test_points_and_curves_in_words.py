"""Points, lines, circles and other curves told of in words are read and worked out exactly. Every question here is made up."""
from __future__ import annotations

import pytest

from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of


def _said(asked: str) -> str | None:
    read = asked_in_numbers(words_of(asked), asked)
    came = read and come_to(read)
    return came[0] if came else None


@pytest.mark.parametrize(("asked", "said"), [
    ('What is the distance between the points $(0,4)$ and $(3,0)$?', '5'),
    ('Find the distance between the points $(2,1,-4)$ and $(5,8,-3)$.', '\\sqrt{59}'),
    ('What is the midpoint of the segment with endpoints $(1,2)$ and $(5,8)$?', '(3, 5)'),
    ('What is the area of the triangle with vertices $(0,0)$, $(4,0)$, and $(0,6)$?', '12'),
    ('What is the radius of the circle with equation $x^2+y^2-6x+8y=0$?', '5'),
    ('Find the center of the circle with equation $x^2 - 2x + y^2 - 4y - 28 = 0$.', '(1, 2)'),
    ('Convert the point $\\left( 8, \\frac{7 \\pi}{6} \\right)$ in polar coordinates to rectangular coordinates.', '(- 4 \\sqrt{3}, -4)'),
    ('What is the $x$-intercept of the line $2x+5y=20$?', '10'),
    ('Find the $y$-intercept of the line $2x+5y=20$.', '4'),
    ('What is the slope of the line $4x+7y=28$?', '- \\frac{4}{7}'),
    ('What is the slope of the line through $(1,2)$ and $(5,10)$?', '2'),
    ('Find the area of the circle with equation $x^2+y^2=9$.', '9 \\pi'),
    ('What is the vertex of the parabola $y = x^2-6x+5$?', '(3, -4)'),
    ('Find the focus of the parabola $y = \\frac{x^2}{8}$.', '(0, 2)'),
    ('What is the length of the major axis of the ellipse $x^2+4y^2=36$?', '12'),
    ('What is the base-10 integer 300 when expressed in base 7?', '606_7'),
    ('Convert $300$ to base 7.', '606_7'),
    ('Convert $524_7$ to base 10.', '263'),
    ('Express the base-10 number 300 in base 7.', '606_7'),
    ('What is the base 7 representation of $300$?', '606_7'),
    ('Find the base-two representation of 13.', '1101_2'),
    ('What is the base-ten number represented by $524_7$?', '263'),
    ('What is the units digit of the base 7 representation of $300$?', '6'),
    ('What is $300$ in base 7?', '606_7'),
    ('Express $1101_2$ in base 10.', '13'),
    ('How many distinct solutions are there to the equation $|x-3| = |x+5|$?', '1'),
    ('Find the largest value of $x$ that satisfies the equation $|x-4|=9$.', '13'),
    ('Let $p,$ $q,$ $r$ be the roots of $x^3 - 2x^2 + x - 5 = 0.$ Find $p^2 + q^2 + r^2.$', '2'),
    ('Let $a,$ $b,$ $c$ be the roots of $2x^3 - 4x^2 + 6x - 8 = 0.$ Find $ab + ac + bc.$', '3'),
    ('The function $f(x)$ satisfies \\[f(x) + 2f(1 - x) = 3x^2\\]for all real numbers $x.$ Find $f(2).$', '-2'),
    ('What is the sum of all the solutions of $x = \\left|2x-|40-2x|\\right|$?', '\\frac{184}{3}'),
    ('Suppose $\\sqrt{x+7} = 5$; find $x$.', '18'),
    ('How many integers satisfy the inequality $(x+4)^{2}\\leq 4$?', '5'),
    ('Find the residue of $13\\cdot 12 - 5\\pmod{11}$.', '8'),
    ('What is the sum of all of the positive even factors of $60$?', '144'),
    ('How many positive two-digit integers are multiples of 6 and of 9?', '5'),
    ('What value of $x$ will give the minimum value for $x^2- 14x + 3$?', '7'),
    ('For what value of $x$ is the expression $x^2-8x+1$ minimized?', '4'),
    ('How many numbers are in the list $ 4, 7, 10, \\ldots, 31, 34?$', '11'),
    ('For what values of $x$ is $\\frac{\\log{(5-x)}}{\\sqrt{x-2}}$ defined?', '(2,5)'),
    ('What is the square of the third smallest prime number?', '25'),
    ('Let $a=\\frac{3}{4}$ and let $b=\\frac{2}{3}$. Compute $a^{2}b^{-1}.$', '\\frac{27}{32}'),
    ('How many integers between 100 and 300 have both 9 and 14 as factors?', '2'),
    ('Let $p$ and $q$ satisfy $pq=8$ and $p+q=6$. What is the value of $p^2 + q^2$?', '20'),
    ('How many whole numbers lie between $\\frac{5}{3}$ and $3\\pi$?', '8'),
    ('The function $f(x)$ is defined by $f(x)=x^{2}+x$. What is the value of $f(4)$?', '20'),
    ('Find the distance between the foci of the ellipse \\[x^2 + 4y^2 = 100.\\]', '10 \\sqrt{3}'),
    ('For what real value of $v$ is $3$ a root of $x^2-7x+v$?', '12'),
    ('What is the digit in the tens place when $7^{105}$ is expressed in decimal notation?', '0'),
    ('The operation $\\&$ is defined as $a \\& b = (a+b)(a-b)$. What is the value of $7 \\& 2$?', '45'),
    ('The equation of a parabola is $y = x^2 + 6x + 5.$ Find the vertex of the parabola.', '(-3, -4)'),
    ('What is the value of $a$ if the lines $2y - 2a = 6x$ and $y + 1 = (a + 5)x$ are parallel?', '-2'),
    ('The equations $2x+5=3$ and $bx-7=-2$ have the same solution $x$. What is the value of $b$?', '-5'),
    ('What is the smallest positive integer that satisfies the congruence $5x \\equiv 3 \\pmod{11}$?', '5'),
    ('For what values of $x$ is \\[\\frac{x-3}{8-x}\\]nonnegative? Answer as an interval.', '[3,8)'),
    ('A function $f$ has the property that $f(2x-1)=x^2+x$ for all real numbers $x$. What is $f(5)$?', '12'),
    ('How many different primes are in the prime factorization of $6\\cdot 35\\cdot 14$?', '4'),
    ('What is the largest value of $x$ such that $|x-2|=7$?', '9'),
])
def test_it_is_worked_out(asked, said):
    assert _said(asked) == said


@pytest.mark.parametrize("asked", [
    'What is the center of the circle?',
    'The endpoints of a diameter of a circle are $(1,2)$ and $(5,6)$. What is the slope of the line?',
])
def test_what_does_not_settle_it_is_left_open(asked):
    assert _said(asked) is None
