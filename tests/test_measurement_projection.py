"""Transfer equation certificates to dimensioned systems without selecting an arbitrary solution."""
import pytest

from core.cognition.measured_equations import asked_in_units
from core.cognition.settled_from_the_words import AMOUNTS, asks_nothing_else, settled_parts

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("text,answer", [
    ("If $x+y=z$ and $z=20$ kg, what is the sum of $x$ and $y$ in grams?", "20000 gram."),
    ("Given $x+y=z$ and $z=40$ kg and $x-y=w$ and $w=4$ kg, what is $x$ in kg?", "22 kg."),
    ("Suppose $x+y=t$ and $x-y=r$ and $r=8$ cm and $t=1$ m. Find $y$ in mm.", "460 mm."),
    ("If $r=20$ J and $s=2$ J and $p=10$ s and $t=1$ s and $r=px+ty$ and $s=px-ty$, what is $x$ in W?", "11/10 W."),
    ("If $v=20$ g and $w=3$ g and $a+b=v$ and $3a+b=w$, what is $a$ in g?", "-17/2 g."),
    ("If $t=ab+cd$ and $s=ab-cd$ and $c=4$ A and $a=2$ s and $s=6$ J and $t=18$ J, what is $b$ in W?", "6 W."),
    ("If $t=ab+cd$ and $s=ab-cd$ and $c=4$ A and $a=2$ s and $s=6$ J and $t=18$ J, what is $d$ in V*s?", "3/2 V*s."),
])
def test_coupled_equations_replay_the_joint_result(text, answer):
    reading = asked_in_units(text)
    assert reading and reading.answers[0][1] == answer


@pytest.mark.parametrize("text", [
    "If $x+y=z$ and $z=20$ kg, what is $x$ in kg?",
    "If $x+y=z$ and $z=20$ kg, what is $x+y$ in meters?",
    "If $x+y=z$ and $z=20$ kg, what is $x-y$ in kg?",
    "If $x+y=z$ and $z=20$ kg and $x+y=v$ and $v=21$ kg, what is $x+y$ in kg?",
    "If $t=3$ m and $p=5$ s and $x+y=t$ and $x-y=p$, what is $x$ in m?",
    "If $x+y=z$ and $z=20$ kg, what is $xy$ in kg^2?",
    "If $x+y=z$ and $z=20$ kg, what is $x/x$ in percent?",
    "If $x+y=z$ and $z=20$ kg and $x+y=w$ and $w=20$ s, what is $x+y$ in kg?",
    "If $x=5$ m and $y=2$ s and $z=xy$ and $w=x+y$ and $q=z/w$, what is $q$ in s?",
])
def test_ambiguous_inconsistent_and_non_affine_residuals_are_not_answers(text):
    assert asked_in_units(text) is None


def test_a_row_projection_uses_the_shared_proof_machine(monkeypatch):
    from core.cognition import measurement_projection as projection

    original = projection.deduce_linear_value
    seen = []

    def checked(matrix, right, target, offset):
        seen.append((matrix, right, target, offset))
        return original(matrix, right, target, offset)

    monkeypatch.setattr(projection, "deduce_linear_value", checked)
    request = "If $a+b=z$ and $z=1$ h, what is the sum of $a$ and $b$ in minutes?"
    parts = settled_parts(request)
    assert [part.producer for part in parts] == [AMOUNTS.producer]
    assert asks_nothing_else(request, parts)
    assert seen and all(row == ([[1, 1]], [3600], [1, 1], 0) for row in seen)
    assert "60 minute" in parts[0].answer

    # Even a forged value returned by the helper fails at equation replay.
    monkeypatch.setattr(projection, "deduce_linear_value", lambda *_: ("3", "", True))
    assert not asked_in_units(request)
