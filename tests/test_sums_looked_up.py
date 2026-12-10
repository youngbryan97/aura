"""The reckon kit's sums are looked up and read where a page bears them out (core/making/sums_looked_up.py), and her model
writes none of them.

Bryan, 1 December 2026: her model does not fill in what something is given. The pages here are written for the test; her
entailment reader and her encoder are stood in for, and the grammar is her own.
"""
from __future__ import annotations

import math

import pytest
import sympy as sp

from core.making import sums_looked_up as looked
from core.reasoning.formulas_on_a_page import read_page

FUEL_A = """How much will the trip cost?
Fuel cost = (Distance / MPG) x Price per gallon
MPG - fuel economy
"""
FUEL_B = r"""The trip's cost
\[ \text{Trip cost} = \frac{\text{Distance}}{\text{MPG}} \times \text{Price per gallon} \]
"""
SPEED = """Speed = Distance / Time"""
GALLONS = """Gallons = Distance / MPG
MPG - fuel economy
"""


@pytest.fixture
def readers(monkeypatch):
    """Her entailment reader and her encoder, stood in for: a hypothesis follows where every word in a pair is in the
    premise and the hypothesis, and words are alike by the words they share."""
    from core.epistemics import what_her_record_refutes
    from core.language import learned_matcher

    pairs: list[tuple[str, str]] = []

    def how_likely_each_follows(premise, hypotheses):
        return [0.95 if any(a in premise.lower() and b in h.lower() for a, b in pairs) else 0.05 for h in hypotheses]

    def embed_sentences(sentences):
        vocabulary = sorted({w for s in sentences for w in s.lower().split()})
        return [[float(w in s.lower().split()) for w in vocabulary] for s in sentences]

    monkeypatch.setattr(what_her_record_refutes, "how_likely_each_follows", how_likely_each_follows)
    monkeypatch.setattr(learned_matcher, "embed_sentences", embed_sentences)
    return pairs


def _value(sums, given):
    found = sums["found"][0]["sum"].replace("^", "**")
    return float(sp.sympify(found).evalf(subs={sp.Symbol(k): v for k, v in given.items()}))


def test_a_formula_two_sites_give_under_their_own_names_is_borne_out_and_built(readers):
    readers += [("trip", "cost")]
    pages = [read_page(FUEL_A, "Fuel <https://a.example/fuel>"), read_page(FUEL_B, "Trip <https://b.example/trip>")]
    got = looked.read("A fuel cost calculator for a road trip.", pages)
    assert got.sums is not None, got.gaps
    names = {g["name"] for g in got.sums["given"]}
    assert names in ({"Distance", "Fuel economy", "Price per gallon"}, {"Distance", "MPG", "Price per gallon"}), names
    keys = {g["name"]: g["name"].lower().replace(" ", "_") for g in got.sums["given"]}
    given = {keys[n]: v for n, v in {"Distance": 300, "Price per gallon": 3.5}.items()}
    given[next(k for n, k in keys.items() if n not in ("Distance", "Price per gallon"))] = 30
    assert math.isclose(_value(got.sums, given), 35.0), got.sums
    assert "borne out by 2 sites" in got.said[0]


def test_one_site_alone_bears_nothing_out_and_nothing_is_built(readers):
    readers += [("trip", "cost")]
    got = looked.read("A fuel cost calculator for a road trip.", [read_page(FUEL_A, "Fuel <https://a.example/fuel>")])
    assert got.sums is None and "none is borne out" in got.gaps[0]


def test_two_relations_of_one_shape_that_work_out_different_things_do_not_bear_each_other_out(readers):
    """Speed is distance over time and gallons are distance over miles per gallon: one shape, two relations."""
    pages = [read_page(SPEED, "Speed <https://a.example/speed>"), read_page(GALLONS, "Gallons <https://b.example/gallons>")]
    assert looked.borne_out(looked.candidates(pages)) == []


def test_a_formula_borne_out_that_is_not_what_was_asked_is_not_built(readers):
    pages = [read_page(FUEL_A, "Fuel <https://a.example/fuel>"), read_page(FUEL_B, "Trip <https://b.example/trip>")]
    got = looked.read("A calculator for how long a loan takes to pay off.", pages)
    assert got.sums is None and "none more likely than not works it out" in got.gaps[0]


def test_a_formula_is_turned_round_to_work_out_any_of_its_letters(readers):
    page = read_page("""Ohm's law
V = I × R
V - voltage
I - current
R - resistance
Example: V = I × R = 2 × 5 = 10
""", "Ohm <https://a.example/ohm>")
    found = looked.candidates([page])
    current = next(c for c in found if c.target == "I")
    assert sp.simplify(current.expression - sp.Symbol("V") / sp.Symbol("R")) == 0 and current.shown
