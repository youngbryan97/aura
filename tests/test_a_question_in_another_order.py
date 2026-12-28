"""Contest questions said in many orders and wordings are read to their last word and worked out exactly. Every question here is made up."""
from __future__ import annotations

import pytest

from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of


def _said(asked: str) -> str | None:
    read = asked_in_numbers(words_of(asked), asked)
    came = read and come_to(read)
    return came[0] if came else None


@pytest.mark.parametrize(("asked", "said"), [
    ('Add $4.75$ to $18.6$.', '\\frac{467}{20}'),
    ('Add $41.38$ to $7.294$ and round your answer to the nearest tenth.', '48.7'),
    ('Subtract $2.5$ from $11.25$. Express the result as a decimal to the nearest hundredth.', '8.75'),
    ('Round $12.3456$ to the nearest hundredth.', '12.35'),
    ('12 is what percent of 48?', '25'),
    ('Nine is 36$\\%$ of what number?', '25'),
    ('What percent of 64 is 16?', '25'),
    ('Simplify $\\tan 20^\\circ \\tan 40^\\circ \\tan 80^\\circ$.', '\\sqrt{3}'),
    ('Simplify $\\cos 36^\\circ - \\cos 72^\\circ$.', '\\frac{1}{2}'),
    ('Simplify $\\sin 40^\\circ$.', '\\sin{\\left(\\frac{2 \\pi}{9} \\right)}'),
    ('Simplify $\\frac{\\sqrt{7}}{6}-\\frac{1}{6}$.', '\\frac{-1 + \\sqrt{7}}{6}'),
    ('Simplify $\\frac{\\sqrt{3}}{2}+\\frac{1}{3}$.', '\\frac{2 + 3 \\sqrt{3}}{6}'),
    ('Simplify $\\sqrt{7-2\\sqrt{10}}$.', '- \\sqrt{2} + \\sqrt{5}'),
    ('Simplify $\\sqrt{5+\\sqrt{3}}$.', '\\sqrt{\\sqrt{3} + 5}'),
    ('Simplify $\\sqrt{11+6\\sqrt2}+\\sqrt{11-6\\sqrt2}$.', '6'),
    ('What percentage of 50 is 60?', '120'),
    ('Seven is what percentage of 28?', '25'),
    ('What fraction of 45 is 18?', '\\frac{2}{5}'),
    ('18 is what fraction of 45?', '\\frac{2}{5}'),
    ('Fifteen percent of what number is thirty?', '200'),
    ('The expression $\\frac{x-5}{2x}$ is equal to zero for what value of $x$?', '5'),
    ('The expression $2^5 \\cdot 2^4$ equals 2 raised to what power?', '9'),
    ('For what values of $x$ is $3x+2\\le 11$?', '(-\\infty,3]'),
    ('What value of $y$ satisfies $4y - 3 = 17$?', '5'),
    ('What is the value of $m$ in the equation $m + (m+2) = 20$?', '9'),
    ('Find the integer $n$, $0 \\le n \\le 6$, such that \\[n \\equiv 100 \\pmod{7}.\\]', '2'),
    ('What is the largest three-digit integer congruent to $5 \\pmod{17}$?', '991'),
    ('Find the remainder of $18 \\cdot 7 - 4 \\pmod{11}$.', '1'),
    ('Determine the remainder upon dividing $3^{20}$ by $25$.', '1'),
    ('How many distinct solutions are there to the equation $|x-3| = |x+5|$?', '1'),
    ('How many solutions does the equation $x^2 - 5x + 6 = 0$ have?', '2'),
    ('How many positive integer values of $x$ are solutions to the inequality $5 < -x + 12$?', '6'),
    ('What is the positive difference between $\\frac{3}{4}$ and $\\frac{5}{2}$?', '\\frac{7}{4}'),
    ('Without using a calculator, find the largest prime factor of $7^4 - 1$.', '5'),
    ('Compute without using a calculator: $\\dfrac{8!}{5!3!}$', '56'),
    ('Factor completely: $x^4 - 16$.', '\\left(x - 2\\right) \\left(x + 2\\right) \\left(x^{2} + 4\\right)'),
    ('Rationalize the denominator: $$\\frac{1}{\\sqrt[3]{3}+\\sqrt[3]{24}}$$', '\\frac{\\sqrt[3]{9}}{9}'),
    ('Rationalize the denominator of $\\frac{6}{\\sqrt{12}}$.', '\\sqrt{3}'),
    ('Simplify and write the result as a common fraction: $$\\sqrt{\\frac{1}{4} \\cdot \\frac{4}{25}}$$', '\\frac{1}{5}'),
    ('What is the following value when expressed as a common fraction: $$\\frac{1}{2}+\\frac{1}{6}?$$', '\\frac{2}{3}'),
    ('Find all real values of $x$ that satisfy $x^2 - 4x \\le 0.$ (Give your answer in interval notation.)', '[0,4]'),
    ('Write $2 \\cdot 3^2 - 5$ as an integer.', '13'),
    ('What is the greater of the solutions to the equation $x^2 - 3x - 10 = 0$?', '5'),
    ('Solve for $x:\\ 3x + 5 = 20.$', '5'),
    ('Sixteen is 32$\\%$ of what number?', '50'),
    ('The expression $x^2+6x$ can be written in the form $a(x-h)^2+k$. What is $k$?', '-9'),
    ('If we express $2x^2+8x+3$ in the form $a(x-h)^2+k$, then what is $a+h+k$?', '-5'),
    ('The quadratic $x^2+10x+4$ can be written in the form $(x+b)^2+c$, where $b$ and $c$ are constants. What is $b+c$?', '-16'),
    ('If $2a+3b=7$ and $a-b=1$, what is $a$ equal to?', '2'),
    ('What is the base-ten number represented by $524_7$?', '263'),
    ('What is the units digit of the base 7 representation of $300$?', '6'),
    ('What is the sum of the digits of the base 6 representation of $500$?', '10'),
    ('Find the value of $a$ that satisfies the equation $25_{a}+34_{a}=62_{a}$.', '7'),
    ('What is the value of ${6 \\choose 2}$?', '15'),
    ('How many one-fifths are in $\\frac{7}{10}$?', '\\frac{7}{2}'),
    ('How many one-thirds are there in $\\frac{5}{6}$?', '\\frac{5}{2}'),
    ('Find $y$ so that the vectors $\\begin{pmatrix} 2 \\\\ 3 \\end{pmatrix}$ and $\\begin{pmatrix} 6 \\\\ y \\end{pmatrix}$ are orthogonal.', '-4'),
    ('What is the inverse of $f(x)=7-2x$?', '\\frac{7}{2} - \\frac{x}{2}'),
    ('How many positive integers less than 200 are multiples of both 6 and 8?', '8'),
    ('What is the smallest whole number that has a remainder of 2 when divided by 5 and a remainder of 3 when divided by 7?', '17'),
    ('What is the 50th digit to the right of the decimal point in the decimal representation of $\\frac{2}{7}$?', '8'),
    ('How many zeros are at the end of the product $25 \\times 240$?', '3'),
    ('What is the constant term in the expansion of $\\left(x+\\frac{2}{x}\\right)^{4}$?', '24'),
    ('What is the degree of the polynomial $(3 + 2x^5 + \\pi x^2)$?', '5'),
    ('For what positive integer $n$ is $\\frac{n}{3}+\\frac{27}{n}$ smallest?', '9'),
    ('The value of $\\frac{n}{3}+\\frac{27}{n}$ is smallest for which positive integer $n$?', '9'),
    ('For what value of $n$ is the three-digit number $41n$ divisible by 9?', '4'),
    ('For how many digits $C$ is the three-digit number $2C4$ a multiple of 3?', '4'),
    ('Write $\\frac{2+3c}{5}+1$ as a single fraction.', '\\frac{3 c + 7}{5}'),
    ('How many distinct factors does $2^3 \\cdot 5^2$ have?', '12'),
    ('How many distinct prime factors does $2^3 \\cdot 5^2$ have?', '2'),
    ('If the parabola $y = ax^2 + 4$ is tangent to the line $y = 2x$, find $a$.', '\\frac{1}{4}'),
    ('Find the inverse of the function $g(x) = \\frac{x-1}{3}$.', '3 x + 1'),
    ('In simplified radical form, what is $\\sqrt{72}$?', '6 \\sqrt{2}'),
    ('Express $\\frac{3}{8}$ as a decimal.', '0.375'),
    ('What is the greatest three-digit multiple of 13?', '988'),
    ('Let $a$ and $b$ be the roots of $x^2-5x+3=0$. Find $a^2+b^2$.', '19'),
    ('If $a$, $b$, and $c$ are the roots of $x^3-6x^2+11x-6=0$, compute $abc$.', '6'),
    ('Let $r$ and $s$ be the solutions of $2x^2+3x-7=0$. What is $\\frac{1}{r}+\\frac{1}{s}$?', '\\frac{3}{7}'),
    ('What is the remainder when $x^3+2x+1$ is divided by $x-2$?', '13'),
    ('What is $f(3)$ if $f(x)=x^2-1$?', '8'),
    ('What is the domain of $\\sqrt{x-3}$?', '[3,\\infty)'),
])
def test_it_is_worked_out(asked, said):
    assert _said(asked) == said


@pytest.mark.parametrize("asked", [
    'Enter the ordered pair $(a,b)$',
    'The sum of two integers is 10. What is the larger integer?',
])
def test_what_does_not_settle_it_is_left_open(asked):
    assert _said(asked) is None
