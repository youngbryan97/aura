"""Check complete coefficient maps, their domains and the source replay."""
from dataclasses import replace

import pytest
import sympy as sp

from core.cognition.mathematics_asked import read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.cognition.words_of_numbers import LeftError, _with_their_columns
from core.reasoning.mathematics_in_tex import NotReadError, read_tex


def _answer(text):
    parsed = asked_in_numbers(words_of(text), text)
    reply = parsed and come_to(parsed)
    if reply:
        return read_tex(reply[0]).statements[0]
    return None


def _matrix(body):
    return r"\begin{bmatrix}" + body + r"\end{bmatrix}"


@pytest.mark.parametrize("body", [
    r"2\mathbf{u} = M", r"(\mathbf{K}+1) \mathbf{u}=M", r"\mathbf{u}=M+M",
    r"\mathbf{u}=M^2", r"\mathbf{u}=M=M", r"\mathbf{u}=M\mathbf{K}",
])
def test_only_a_complete_declaration_binds_a_name(body):
    source = body.replace("M", _matrix(r"3 \\ 5"))
    original = [(0, 1, source), (2, 3, r"\mathbf{u}")]
    assert _with_their_columns(original) == original


def test_recursive_and_duplicate_definitions_cannot_win_by_order():
    with pytest.raises(LeftError):
        _with_their_columns([(0, 1, r"\mathbf{u}=" + _matrix(r"3 \\ \mathbf{u}"))])
    spans = [(0, 1, "A=" + _matrix("1")), (2, 3, "A=" + _matrix("2")), (4, 5, "A")]
    assert _with_their_columns(spans) == spans


def test_a_polynomial_map_survives_transport_and_preserves_rationals():
    text = (r"Let $\mathbf{D} = \begin{pmatrix} 0 & 2 \\ 5 & 0 \end{pmatrix}.$ "
            r"Find the vector $\mathbf{w}$ such that "
            r"\[(\mathbf{D}^{4} - 2\mathbf{D}^{2} + \mathbf{I})\mathbf{w}"
            r"=\begin{bmatrix} 3 \\ -9 \end{bmatrix}.\]")
    given = read_mathematics(text)
    assert given is not None
    saved, answer, _ = work_out_mathematics(given)
    assert saved == text
    assert read_tex(answer).statements == [sp.Matrix([sp.Rational(1, 27), -sp.Rational(1, 9)])]


@pytest.mark.parametrize(("equation", "expected"), [
    (r"2u=\begin{pmatrix} 3 \\ -7 \end{pmatrix}", sp.Matrix([sp.Rational(3, 2), -sp.Rational(7, 2)])),
    (r"\begin{pmatrix} 4 \\ 8 \end{pmatrix}=\begin{pmatrix} 3&2 \\ 1&0 \end{pmatrix}u", sp.Matrix([8, -10])),
    (r"\begin{pmatrix} 2&1 \\ 0&4 \\ 2&3 \end{pmatrix}u=\begin{pmatrix} 4 \\ 8 \\ 8 \end{pmatrix}", sp.Matrix([1, 2])),
    (r"u+\begin{pmatrix}1 \\ 2 \\ 3\end{pmatrix}=\begin{pmatrix}9 \\ 7 \\ 5\end{pmatrix}", sp.Matrix([8, 5, 2])),
])
def test_shape_follows_the_full_map(equation, expected):
    assert _answer(r"Find the vector $u$ such that \[" + equation + r".\]") == expected


@pytest.mark.parametrize("map_", [
    r"\begin{pmatrix}1 & 2 \\ 2 & 4\end{pmatrix}u",
    r"\begin{pmatrix}1 & 2 & 3\\ 3 & 4 & 5\end{pmatrix}u",
    r"\begin{pmatrix}1 & 0 \\ 0 & 1 \\ 3 & 0\end{pmatrix}u",
    r"(\begin{pmatrix}1 & 2 \\ 2 & 4\end{pmatrix}+\mathbf{J})u",
    r"(\begin{pmatrix}1 & 2 \\ 2 & 4\end{pmatrix}+I)u",
    r"\mathbf{I}u", r"\mathbf{K}u", r"u-u", r"u^2", r"u/0",
])
def test_unsupported_ambiguous_or_singular_maps_decline(map_):
    assert _answer(r"Find the vector $u$ such that \[" + map_ + r"=\begin{pmatrix}2\\4\end{pmatrix}.\]") is None


def test_a_third_row_can_refute_the_first_two():
    assert _answer(r"Find the vector $z$ such that \[\begin{pmatrix}2&1\\0&4\\2&3\end{pmatrix}z"
                   r"=\begin{pmatrix}4\\8\\9\end{pmatrix}.\]") is None


@pytest.mark.parametrize("question", [
    r"Find the number $z$ such that $2z=\begin{pmatrix}1\\2\end{pmatrix}$.",
    r"Find the vector $z$ such that $\begin{pmatrix}z\end{pmatrix}=\begin{pmatrix}1\\2\end{pmatrix}$.",
    r"Find the vector $z$ such that $\frac{z}{z}=\begin{pmatrix}1\\2\end{pmatrix}$.",
    r"Find the vector $z$ such that $2z=\begin{pmatrix}1\\2\\3\\4\\5\end{pmatrix}$.",
])
def test_column_shapes_respect_scalar_slots_and_size_limits(question):
    assert _answer(question) is None


def test_replay_rejects_tampered_coordinate_equations():
    text = r"Find the vector $z$ such that \[3z=\begin{pmatrix}12\\15\end{pmatrix}.\]"
    read = asked_in_numbers(words_of(text), text)
    assert read and come_to(read)
    state, = read.ways
    forged = tuple(sp.Eq(x, 0, evaluate=False) for x in state.asked[1])
    assert come_to(replace(read, ways=(replace(state, relations=forged),))) is None


@pytest.mark.parametrize("suffix", ["+1", "^{99999}", "^{1/2}", r"^{-1}"])
def test_unsupported_matrix_arithmetic_is_rejected(suffix):
    with pytest.raises(NotReadError):
        read_tex(_matrix(r"1&1 \\ 1&1") + suffix)


@pytest.mark.parametrize(("target", "expected"), [
    (r"\mathbf{x}\times(2\mathbf{y})", sp.Matrix([6, -4, 14])),
    (r"(2\mathbf{x})\times(4\mathbf{y})", sp.Matrix([24, -16, 56])),
    (r"\mathbf{y}\times(4\mathbf{x})", sp.Matrix([-12, 8, -28])),
    (r"(\mathbf{y}\times\mathbf{x})\cdot\begin{pmatrix}2\\0\\1\end{pmatrix}", -13),
    (r"\mathbf{x}\cdot\mathbf{y}", None),
    (r"\mathbf{x}", None),
    (r"\mathbf{x}\times\mathbf{z}", None),
])
def test_observed_cross_product_fixes_only_its_projections(target, expected):
    source = r"If $\mathbf{x}\times\mathbf{y}=\begin{pmatrix}3\\-2\\7\end{pmatrix}$, find $"
    assert _answer(source + target + "$.") == expected


def test_reversed_observation_with_rational_scale_and_zero_side():
    for entries, result in [(r"6\\8\\-2", sp.Matrix([-3, -4, 1])), (r"0\\0\\0", sp.zeros(3, 1))]:
        text = (r"Given $\begin{pmatrix}" + entries + r"\end{pmatrix}=(2\mathbf{x})\times\mathbf{y}$,"
                r" compute $\mathbf{y}\times\mathbf{x}$.")
        assert _answer(text) == result
