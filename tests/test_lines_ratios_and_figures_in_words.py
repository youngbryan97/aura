"""Lines told of by what is so of them, functions told by some of their values, ratios, digits, angles and the most a figure can hold. Every question here is made up."""
from __future__ import annotations

import pytest

from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of


def _said(asked: str) -> str | None:
    read = asked_in_numbers(words_of(asked), asked)
    came = read and come_to(read)
    return came[0] if came else None


@pytest.mark.parametrize(("asked", "said"), [
    ('If $4! \\cdot 2! = 2n$, what is the value of $n$?', '24'),
    ('Find the largest prime divisor of 9! + 10!', '11'),
    ('What is $c$ if the lines $y=2x+1$, $y=-x+7$ and $y=4x+c$ intersect at the same point?', '-3'),
    ('The lines $y=2x+1$, $y=-x+7$ and $y=4x+c$ intersect at the same point. What is the value of $c$?', '-3'),
    ('Compute the smallest positive integer $n$ such that $n^2 > 200.$', '15'),
    ('Tom knows that $8 = 2^{r+1}$. What is the value of $r$?', '2'),
    ('The nonzero roots of the equation $x^2 + 9x + k = 0$ are in the ratio $2:1$. What is the value of $k$?', '18'),
    ("A circle has an area of $9\\pi$ square units. What is the length of the circle's diameter, in units?", '6'),
    ('The product of two consecutive positive integers is 156. What is the larger integer?', '13'),
    ('Two complementary angles are in the ratio $4:1$. What is the measure of the smaller angle, in degrees?', '18'),
    ('How many different four-digit integers can be formed using the digits 3, 3, 7 and 8?', '12'),
    ('What is the sum of the squares of the first 5 positive integers?', '55'),
    ('Three positive integers have a sum of 60 and are in the ratio 1:2:3. What is the least of these three integers?', '10'),
    ('When $\\frac{7}{400}$ is written as a decimal, how many zeros are there between the decimal point and the first non-zero digit?', '1'),
    ('Let $x$ and $y$ be real numbers such that $x+y=5$ and $xy=6$. Find $x^2+y^2$.', '13'),
    ('If $z = 3+4i$, find $|z|$.', '5'),
    ('How many different four-digit integers can be formed using the digits 0, 3, 7 and 8?', '18'),
    ('If $\\frac{3}{80}$ is expressed as a decimal, how many non-zero digits are to the right of the decimal point?', '3'),
    ('The graphs of $y=x^2$ and $y=2x+3$ intersect at the point $(a,b)$ and $a>0$. What is $b$?', '9'),
    ('What is the sum of the cubes of the first 4 positive integers?', '100'),
    ('If $a,b,c$ satisfy the system of equations \\begin{align*}b + c &= 10-2a \\\\ a+c &= 6 - 2b \\\\ a+b &= 4 - 2c, \\end{align*} what is $a + b + c$?', '5'),
    ('How many points of intersection are there between the graphs of the following equations: \\begin{align*} y &=x^2, \\\\ y &= x+2 \\end{align*}', '2'),
    ('A line has a slope of $-2$ and contains the point $(3,1)$. The equation of this line can be written in the form $y = mx+b$. What is the value of $m+b$?', '5'),
    ('A line with slope 4 passes through the point $(1,2)$. What is its $y$-intercept?', '-2'),
    ('What is the $y$-intercept of the line that passes through the points $(1,5)$ and $(3,9)$?', '3'),
    ('At what point does the line containing the points $(1, 5)$ and $(3, 9)$ intersect the $y$-axis? Express your answer as an ordered pair.', '(0, 3)'),
    ('Line $m$ has the equation $y = 2x + 9$. Line $n$ has the equation $y = kx - 6$. Lines $m$ and $n$ intersect at the point $(-3, 3)$. What is the value of $k$?', '-3'),
    ('The quadratic $2x^2+3x-9$ has two real roots. What is the sum of the squares of these roots?', '\\frac{45}{4}'),
    ('Define the operation $\\spadesuit$ as $a\\,\\spadesuit\\,b = |a- b|$. What is the value of $3\\, \\spadesuit\\,(9\\,\\spadesuit\\,4)$?', '2'),
    ('For each pair of real numbers $a \\ne b$, define the operation $\\star$ as \\[ (a \\star b) = \\frac{a + b}{a - b}. \\]What is the value of $((1 \\star 3) \\star 2)$?', '0'),
    ('Suppose that $f$ is a function and $f^{-1}$ is the inverse of $f$. If $f(1)=6$, $f(6)=2$, and $f(2)=3$, evaluate $f^{-1}(f^{-1}(2))$.', '1'),
    ('The sum of the first $n$ terms in the infinite geometric sequence $\\left\\{\\frac{1}{2},\\frac{1}{4},\\frac{1}{8},\\dots \\right\\}$ is $\\frac{31}{32}$. Find $n$.', '5'),
    ('Two supplementary angles are in the ratio $5:4$. What is the measure of the larger angle, in degrees?', '100'),
    ('Find all $c$ which satisfy $\\frac{c}{2} \\le 3+c < -2(1+c).$ Express your answer in interval notation, simplifying any fractions which occur in your answer.', '[-6,- \\frac{5}{3})'),
    ('The graph of the quadratic $y = ax^2 + bx + c$ is a parabola that passes through the points $(0,3)$, $(1,4)$, and $(2,7)$. What is $a$?', '1'),
    ('The graph of a certain quadratic $y = ax^2 + bx + c$ is a parabola with vertex $(-2,0)$ which passes through the point $(1,-18)$. What is the value of $a$?', '-2'),
    ('The sum of three numbers $a$, $b$, and $c$ is 30, $a = 2b$ and $c = 3b$. What is $b$?', '5'),
    ('A square has an area of $36.$ A rectangle has the same width as the square. The length of the rectangle is double its width. What is the area of the rectangle?', '72'),
    ('The quotient of two positive integers is $\\frac{3}{2}$ and their product is 96. What is the value of the larger of the two integers?', '12'),
    ('If $y<0$, find the value of $y$ such that $y^2 = 16$.', '-4'),
    ('What is the remainder when $5^{20}$ is divided by $7$?', '4'),
    ('The measures of a pair of supplementary angles are in the ratio of 7:2. How many degrees are in the measure of the smaller angle?', '40'),
    ('Two complementary angles are in a ratio of 7 to 2. What is the measure, in degrees, of the larger angle?', '70'),
    ('What is the sum of the first 5 terms in the infinite geometric sequence $\\left\\{\\frac{1}{2},\\frac{1}{4},\\frac{1}{8},\\dots \\right\\}$?', '\\frac{31}{32}'),
    ('A square has an area of 49. A rectangle has the same width as the square. The length of the rectangle is 10. What is the area of the rectangle?', '70'),
    ('In triangle $PQR$, $PQ=3$, $QR=4$, and $PR=5$. In triangle $QPS$, $QS=6$ and $PS=7$. What is the perimeter of triangle $QPS$?', '16'),
    ('In triangle $PQR$, $\\angle P = 90^\\circ$, $PQ=5$ and $PR=12$. What is $QR$?', '13'),
    ('The perimeter of a rectangle is 40. What is the largest possible area of the rectangle?', '100'),
    ('Let $x,$ $y$ be real numbers such that $x + 2y = 8.$ Find the maximum value of $xy.$', '8'),
    ('Let $x,$ $y,$ $z$ be real numbers such that $x + y + z = 6.$ Find the maximum value of \\[xy + xz + yz.\\]', '12'),
    ('Let $x$ and $y$ be real numbers such that $x + y = 4.$ Find the minimum value of $x^2 + y^2.$', '8'),
    ('Let $\\theta$ be the angle between the planes $x + 2y - 2z + 3 = 0$ and $2x + y + 2z - 5 = 0.$ Find $\\cos \\theta.$', '0'),
    ('Let $\\theta$ be the angle between the planes $x + 2y + 2z + 3 = 0$ and $2x + y + 2z - 5 = 0.$ Find $\\cos \\theta.$', '\\frac{8}{9}'),
    ('Find the angle between the vectors $\\begin{pmatrix} 1 \\\\ 0 \\end{pmatrix}$ and $\\begin{pmatrix} 1 \\\\ 1 \\end{pmatrix},$ in degrees.', '45'),
    ('What is the area of the triangle with vertices $(0,0)$, $(4,0)$ and $(0,3)$?', '6'),
    ('A triangle has vertices at $(0,0),(4,0),(0,3)$. How many square units are in the area of the triangle?', '6'),
    ('A triangle has vertices at $(0,0),(5,0),(0,3)$. How many square units are in the area of the triangle? Express your answer as a decimal to the nearest tenth.', '7.5'),
    ('The endpoints of a diameter of circle $M$ are $(-1,-4)$ and $(-7,6)$. What are the coordinates of the center of circle $M$?', '(-4, 1)'),
    ('The endpoints of a diameter of a circle are $(1,2)$ and $(5,6)$. What is the center of the circle?', '(3, 4)'),
    ('In a triangle, two of the side lengths are 3 and 5, and the angle between them is $120^\\circ.$ Find the length of the third side.', '7'),
    ('Two sides of a triangle are 3 and 5, and the angle between them is $60^\\circ$. What is the length of the third side?', '\\sqrt{19}'),
    ('What is the diameter of the circle inscribed in triangle $ABC$ if $AB = 3,$ $AC=4,$ and $BC=5$?', '2'),
    ('In triangle $ABC$, $AB = 5$, $BC = 7$, and $\\angle B = 60^\\circ$. Find $AC$.', '\\sqrt{39}'),
    ('What is the distance between the points $(1,2,3)$ and $(1,5,7)$?', '5'),
    ('What is the radius of the circle inscribed in triangle $ABC$ if $AB = 5,$ $AC=12,$ and $BC=13$?', '2'),
    ('What is the area of triangle $ABC$ if $AB = 5,$ $AC=12,$ and $BC=13$?', '30'),
    ('What is $\\log_{2} (5-1)!$ minus $\\log_2 3$?', '3'),
    ('What is the sum of the greatest common divisor of $12$ and $18$ and the least common multiple of $12$ and $18$?', '42'),
    ('Let $a_n=3^{n}+5^{n}$. Determine the remainder upon dividing $a_ {12}$ by $7$.', '2'),
    ('Let $a_n = 2n + 1$. What is $a_{10} + a_{20}$?', '62'),
    ('The function $f(x)$ satisfies \\[f(xy) = xf(y)\\]for all real numbers $x$ and $y.$ If $f(1) = 4,$ find $f(9).$', '36'),
    ('The function $f(x)$ satisfies \\[xf(y) = yf(x)\\]for all real numbers $x$ and $y.$ If $f(10) = 30,$ find $f(4).$', '12'),
    ('If $5! \\cdot 3! = n!$, what is the value of $n$?', '6'),
    ('Define $a \\Delta b = a^2 - b$. What is the value of $(3 \\Delta 2) \\Delta 5$?', '44'),
    ('Given $\\delta(x) = 2x + 1$ and $\\phi(x) = x + 4$, what is $x$ if $\\delta(\\phi(x)) = 7$?', '-1'),
    ('What is the least common multiple of 12 and 18?', '36'),
    ('What is the sum of the last two digits of $8^{12} + 12^{12}?$', '11'),
    ('What are the last two digits of $8^{12} + 12^{12}?$', '92'),
    ('What is the product of the last two digits of $3^7$?', '56'),
    ('What is the sum of the last three digits of $2^{10}$?', '6'),
    ('What is the units digit of $7^{10}$?', '9'),
])
def test_it_is_worked_out(asked, said):
    assert _said(asked) == said


@pytest.mark.parametrize("asked", [
    'If $f(1)=6$ and $f(6)=2$, evaluate $f(5)$.',
    'If $f(1)=6$ and $f(3)=6$, evaluate $f^{-1}(6)$.',
    'What is the largest possible area of the rectangle?',
    'Let $x$ and $y$ be real numbers such that $x + y = 4.$ Find the minimum value of $xy.$',
    'Two angles are in the ratio $4:1$. What is the smaller angle?',
    'A line with slope 4 passes through a point. What is its $y$-intercept?',
    'The quadratic $2x^2+3x-9$ has three real roots. What is the sum of these roots?',
    'If $n! = 100$, what is $n$?',
    'The function $f(x)$ satisfies $f(xy) = xf(y)$ for all real numbers $x$ and $y$. Find $f(9)$.',
    # Two rows and three columns have no square. It is left open, and nothing breaks.
    'The matrix $\\begin{pmatrix} 1 & 2 & 3 \\\\ 4 & 5 & 6 \\end{pmatrix}$ is squared. What is the result?',
])
def test_what_does_not_settle_it_is_left_open(asked):
    assert _said(asked) is None
