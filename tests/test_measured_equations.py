"""A supplied relationship transfers without any equation specific to the subject."""
import pytest

from core.cognition.measured_equations import asked_in_units
from core.cognition.settled_from_the_words import AMOUNTS, asks_nothing_else, settled_parts

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def answer(request):
    read = asked_in_units(request)
    if read is None:
        return None
    assert len(read.answers) == 1 and read.answers[0][0] == (0, len(request))
    return read.answers[0][1]


@pytest.mark.parametrize("request_text,expected", [
    ("If $F=ma$ and $m=2$ kg and $a=3$ m/s^2, what is $F$ in N?", "6 N."),
    ("Given $P=F/A$, $A=4$ m^2 and $F=80$ N, what is $P$ in Pa?", "20 Pa."),
    ("Given $v=d/t$, $d=5$ km and $v=10$ m/s, what is $t$ in s?", "500 s."),
    ("If $p$ is 12 kPa and $v$ is 3 L, what is $pv$ in J?", "36 J."),
    ("If $w$ is 500 grams and $z$ is 700 grams, what is $w+z$ in kg?", "6/5 kg."),
    ("If $d=120$ km and $t=3$ h, what is $d/t$ in km/h?", "40 km/h."),
    ("Given $Q=ab$ and $b=500$ ms and $Q=4$ J, what is $a$ in W?", "8 W."),
    ("If $x=5$ m and $y=5$ s, what is the ratio of $x$ to $y$ in m/s?", "1 m/s."),
    ("If $y=600$ cm and $x=8$ m, what is the sum of the squares of $x$ and $y$ in m^2?", "100 m^2."),
    ("If $x=4$ m and $y=2$ s, what is $x/y^2$ in cm/s^2?", "100 cm/s^2."),
    ("Suppose $v=d/t$. Let $d$ be 180 km. Let $t$ be 2 hours. Find $v$ in m/s.", "25 m/s."),
    ("If $r=2$ mm and $s=8$ mm, what is $r/s$ in percent?", "25 percent."),
    ("If $x=12$ V and $y=4$ A, what is $x/y$ in ohm?", "3 ohm."),
    ("If $q=2$ m and $w=5$ m, what is $q-w$ in cm?", "-300 cm."),
    ("If $q=12$ km and $w=200$ s, what is $q/w$ in meters per second?", "60 meter/second."),
    ("What is the sum of 5 kilometers and 7 meters in cm?", "500700 cm."),
    ("What is the product of 12 newtons and 800 millimeters in J?", "48/5 J."),
    ("Suppose $x=ab$ and $y=x/t$ and $t=2$ min and $a=4$ V and $b=10$ A. What is $y$ in W/s?", "1/3 W/s."),
    ("Given $E=mc^2$ and $m=4$ g and $c=1000$ m/s, what is $E$ in J?", "4000 J."),
    ("If $v=10$ meters per second and $t=1$ minute, what is $vt$ in m?", "600 m."),
    ("If $v=12$ cm and $k=3$ mm, what is the difference between $v$ and $k$ in mm?", "117 mm."),
    ("If $f=ma$, $m=1.4$ kg and $a=2.5$ m/s^2, what is $f$ in N?", "7/2 N."),
    ("If $x=8$ meters and $y=0$ m, what is $xy$ in m^2?", "0 m^2."),
    ("Given $x=5$ m and $y=2$ s, what is the quotient of $x$ and $y$ in cm/s?", "250 cm/s."),
])
def test_statement_operands_move_through_typed_relations(request_text, expected):
    assert answer(request_text) == expected


@pytest.mark.parametrize("text", [
    "If $m=2$ kg and $a=3$ m/s^2, what is $F$ in N?",
    "If $F=ma$ and $m=2$ kg and $a=3$ m/s^2, what is $F$ in J?",
    "If $d=12$ m and $t=6$ s, what is $d+t$ in m?",
    "If $d=12$ m and $t=6$ s, what is $d/t$ in m?",
    "If $d=12$ m and $t=0$ s, what is $d/t$ in m/s?",
    "If $d=0$ m and $t=0$ s and $v=d/t$, what is $v$ in m/s?",
    "If $d=12$ m and $t=6$ s and $v=d/t$ and $v=3$ m/s, what is $v$ in m/s?",
    "If $d=12$ m and $t=6$ s and $v=d/t$ and $v=2$ kg, what is $v$ in kg?",
    "If $d=12$ m and $t=6$ s, what is $d/t$ in m/s and why?",
    "If $d=12$ m and $t=6$ s, what is $d/t$ in m/s? What is $d$ in cm?",
    "If $x=2$ m and $y=2$ s, what is $x$ in cm?",
    "If $x=2$ m and $y=2$ s, what is $x+y-y$ in m?",
    "If $x=3$ m and $t=2$ s and $v=x/t$, what is $x+t-t+vt$ in m?",
    "If $x=3$ m and $t=2$ s and $v=x/t$, what is $v+(x+t-x-t)$ in m/s?",
    "If $r=3$ m and $t=0$ s, what is $r(t/t)$ in m?",
    "If $x=3$ meters and $y=4$ seconds, what is $x/y$ in dollars?",
    "If $x=3$ degC and $y=4$ degC, what is $x+y$ in K?",
    "If $x=2$ m and $y=3$ s, what is $x/y$ in m/s/s?",
    "If $x=3$ m and $x=3$ s, what is $x$ in m?",
    "If $u_{0}=2$ m and $t=2$ s, what is $u_{0}/t$ in m/s?",
])
def test_untyped_unused_unresolved_and_contradictory_inputs_stay_open(text):
    assert answer(text) is None


def test_dimensioned_relations_reach_the_shared_reply():
    text = "If $p$ is 12 kPa and $v$ is 3 L, what is $pv$ in J?"
    parts = settled_parts(text)
    assert [part.producer for part in parts] == [AMOUNTS.producer]
    assert asks_nothing_else(text, parts)
    assert "36 J" in parts[0].answer
