"""An expression wanted in another form, matrices, series and triangles in words: read whole and worked out exactly. Every question here is made up."""
from __future__ import annotations

import pytest

from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of


def _said(asked: str) -> str | None:
    read = asked_in_numbers(words_of(asked), asked)
    came = read and come_to(read)
    return came[0] if came else None


@pytest.mark.parametrize(("asked", "said"), [
    ('Find all $s$ such that $x-s$ is a factor of $x^2-5x+6.$ Enter your answer as a list separated by commas.', '2, 3'),
    ('Find $\\frac{\\frac{1}{2} + \\frac{1}{5}}{\\frac{3}{4} - \\frac{1}{3}}$. Express your answer as a fraction in simplest form.', '\\frac{42}{25}'),
    ('Simplify $(8 \\times 10^7) \\div (4 \\times 10^2)$. (Your answer should be a single number, with no products or quotients.)', '200000'),
    ('Find all the integer roots of \\[x^3 - 6x^2 + 11x - 6 = 0.\\]Enter all the integer roots, separated by commas.', '1, 2, 3'),
    ('Compute the product of $0.\\overline{45}$ and $11$, and write your result as a fraction in simplified form.', '5'),
    ('Compute the multiplicative inverse of $7$ modulo $31$. Express your answer as an integer from $0$ to $30$.', '9'),
    ('Find all solutions to the inequality \\[\\frac{(x-1)(x-4)}{x} \\ge 0.\\](Give your answer in interval notation.)', '(0,1] \\cup [4,\\infty)'),
    ('Find all real numbers $x$ such that \\[2 \\le \\frac{x}{x-3} < 5.\\](Give your answer in interval notation.)', '(\\frac{15}{4},6]'),
    ('Let $p$ and $q$ denote the two real roots of $x^2 - 6x + 4 = 0.$ Then determine $p^3 + q^3.$', '144'),
    ('Let $\\mathbf{M} = \\begin{pmatrix} 1 & 2 \\\\ 0 & 3 \\end{pmatrix}.$ Find $\\mathbf{M}^{3} - 2 \\mathbf{M}^{2}.$', '\\begin{pmatrix} -1 & 10 \\\\ 0 & 9 \\end{pmatrix}'),
    ('Let $\\mathbf{u} = \\begin{pmatrix} 2 \\\\ 1 \\\\ 3 \\end{pmatrix}$ and $\\mathbf{w} = \\begin{pmatrix} 1 \\\\ 0 \\\\ 4 \\end{pmatrix}.$ Find $\\mathbf{u} \\cdot \\mathbf{w}.$', '14'),
    ('Let $\\mathbf{u} = \\begin{pmatrix} 2 \\\\ 1 \\\\ 3 \\end{pmatrix}$ and $\\mathbf{w} = \\begin{pmatrix} 1 \\\\ 0 \\\\ 4 \\end{pmatrix}.$ Compute $\\mathbf{u} \\times \\mathbf{w}.$', '\\begin{pmatrix} 4 \\\\ -5 \\\\ -1 \\end{pmatrix}'),
    ('Find the matrix that corresponds to rotating about the origin by an angle of $90^\\circ$ counter-clockwise.', '\\begin{pmatrix} 0 & -1 \\\\ 1 & 0 \\end{pmatrix}'),
    ('Find the projection of $\\begin{pmatrix} 3 \\\\ 4 \\end{pmatrix}$ onto $\\begin{pmatrix} 1 \\\\ 1 \\end{pmatrix}.$', '\\begin{pmatrix} \\frac{7}{2} \\\\ \\frac{7}{2} \\end{pmatrix}'),
    ('Compute $\\operatorname{proj}_{\\begin{pmatrix} 1 \\\\ 1 \\end{pmatrix}} \\begin{pmatrix} 3 \\\\ 4 \\end{pmatrix}.$', '\\begin{pmatrix} \\frac{7}{2} \\\\ \\frac{7}{2} \\end{pmatrix}'),
    ('If $\\det \\mathbf{B} = 3,$ then find $\\det (\\mathbf{B}^4).$', '81'),
    ('Find the inverse of the matrix \\[\\begin{pmatrix} 2 & 1 \\\\ 4 & 2 \\end{pmatrix}.\\]If the inverse does not exist, then enter the zero matrix.', '\\begin{pmatrix} 0 & 0 \\\\ 0 & 0 \\end{pmatrix}'),
    ('Find the inverse of the matrix \\[\\begin{pmatrix} 2 & 1 \\\\ 5 & 3 \\end{pmatrix}.\\]If the inverse does not exist, then enter the zero matrix.', '\\begin{pmatrix} 3 & -1 \\\\ -5 & 2 \\end{pmatrix}'),
    ('The matrices \\[\\begin{pmatrix} a & 1 \\\\ 5 & 3 \\end{pmatrix} \\quad \\text{and} \\quad \\begin{pmatrix} 3 & -1 \\\\ b & 2 \\end{pmatrix}\\]are inverses.  Enter the ordered pair $(a,b).$', '(2, -5)'),
    ('Find the distance between the planes $x + 2y + 2z = 3$ and $x + 2y + 2z = 12.$', '3'),
    ('The graph of \\[r = 4 \\cos \\theta\\]is a circle. Find the area of the circle.', '4 \\pi'),
    ('The graph of $y=\\frac{x+1}{x^2-5x+6}$ has vertical asymptotes at $x = a$ and $x = b$. Find $a + b$.', '5'),
    ('How many vertical asymptotes does the graph of $y=\\frac{x+1}{x^2-5x+6}$ have?', '2'),
    ('The vertex of the parabola described by the equation $y=2x^2-12x+7$ is $(m,n)$. What is $n$?', '-11'),
    ('A parabola with equation $y=x^2+bx+c$ passes through the points $(1,2)$ and $(3,4)$. What is $c$?', '4'),
    ('For what value of $k$ does the equation $2(3x-k) = 6x+10$ have infinitely many solutions $x$?', '-5'),
    ('An infinite geometric series has common ratio $1/4$ and sum 40. What is the first term of the series?', '30'),
    ('A geometric sequence starts $16$, $-24$, $36$, $-54$. What is the common ratio of this sequence?', '- \\frac{3}{2}'),
    ('What is the eighth term of the arithmetic sequence $5, 9, 13, \\dots$?', '33'),
    ('What is the sixth term of the geometric sequence $3, 6, 12, \\dots$?', '96'),
    ('The least common multiple of $x$, $6$ and $15$ is $90$. What is the greatest possible value of $x$?', '90'),
    ('How many divisors of 36 are also divisors of 60?', '6'),
    ('The roots of the equation $x^2+kx+6 = 0$ differ by $5$. Find the greatest possible value of $k$.', '7'),
    ('How many real solutions are there for $x$ in the following equation: $$(x-3)^2 = 4$$', '2'),
    ('Let $z$ be a complex number such that $z + \\frac{1}{z} = 1.$ Find $z^{3}.$', '-1'),
    ('What is the volume, in cubic inches, of a cube with edge length 5 inches?', '125'),
    ('The sum of three consecutive odd integers is 63. What is the largest of the integers?', '23'),
    ('If $x$ is doubled, increased by $5$, and then divided by $3$, the result is $7$. What is the value of $x$?', '8'),
    ('In triangle $PQR,$ $PQ = 6$, $QR = 8$, $PR = 10$. What is the area of the triangle?', '24'),
    ('In right triangle $PQR$ with $\\angle R = 90^\\circ$, we have $PQ = 13$ and $QR = 5$. Find $\\sin Q$.', '\\frac{12}{13}'),
    ('In triangle $PQR,$ $PQ = 6$, $QR = 8$, and $PR = 10$. What is the area of the triangle?', '24'),
    ('In triangle $PQR$, $\\angle P = 60^\\circ$ and $\\angle Q = 70^\\circ$. What is $\\angle R$, in degrees?', '50'),
    ('In triangle $ABC,$ $AB = 5,$ $AC = 8,$ and $\\angle A = 60^\\circ.$ Find $BC.$', '7'),
    ('In triangle $KLM,$ $\\angle K = 45^\\circ,$ $\\angle L = 30^\\circ,$ and $KM = 6.$ Find $LM.$', '6 \\sqrt{2}'),
    ('In triangle $ABC$, $AB = 7$, $BC = 8$ and $AC = 9$. Find $\\cos A$.', '\\frac{11}{21}'),
    ('In right triangle $XYZ$, we have $\\angle X = \\angle Y$ and $XY = 8\\sqrt{2}$. What is the area of $\\triangle XYZ$?', '32'),
    ('In triangle $ABC$, $\\angle C = 90^\\circ$, $AC = 6$ and $BC = 8$. What is $AB$?', '10'),
    ('What is $5+6$? Your answer should be a single number.', '11'),
])
def test_it_is_worked_out(asked, said):
    assert _said(asked) == said


@pytest.mark.parametrize("asked", [
    'In triangle $PQR$, $PQ=1$, $QR=2$ and $PR=9$. What is $\\angle P$?',
    'Find the inverse of the matrix.',
])
def test_what_does_not_settle_it_is_left_open(asked):
    assert _said(asked) is None
