"""Composed count statements, exact solutions and independently checked bounds."""

import itertools
import random

import pytest

from core.cognition.count_relations import read_count_relations, solve_count_relations
from core.reasoning.count_constraints import CountEquation, prove_count
from core.reasoning.linear_arithmetic import FarkasCertificate, check_farkas

FORWARD = ("Each crate holds 6 trays. Every tray contains 4 sockets. There are 5 crates. "
           "How many sockets are there in total?")
REVERSE = "Each kit contains 2 modules. Each module contains 7 valves. There are 28 valves. How many kits are there?"
COMBINED = ("There are 4 more blue tokens than green tokens. "
            "The total number of blue tokens and green tokens is 30. How many green tokens are there?")
RATIO = ("For every 7 amber lamps, there are 3 clear lamps. There are 10 more clear lamps than red lamps. "
         "There are 2 red lamps. How many amber lamps?")
EMBEDDED = "Each chip has 2 contacts. There are 10 chips per strip. How many contacts are there in 3 strips?"


@pytest.mark.parametrize(("text", "result"), [
    ("Each station requires 3 panels. Each panel requires 2 rods. How many rods are needed for 5 stations?", 30),
    (FORWARD, 120), (REVERSE, 2), (COMBINED, 13), (RATIO, 28), (EMBEDDED, 60),
    ("Each goose has 2 wings. There are 6 geese. How many wings are there?", 12),
    ("There are 3 crates in total. There are twice as many boxes as crates. How many boxes are there?", 6),
    ("There are 3 fewer rows than columns. There are 8 columns. How many rows?", 5),
    ("There are 3 times as many pins as pads. There are 0 pins. How many pads?", 0),
])
def test_the_original_sentences_anchor_both_sides_of_the_answer(text, result):
    assert read_count_relations(text) == {"text": text}
    _, value, _, result_data = solve_count_relations({"text": text})
    assert int(value) == result == result_data["result"]
    assert result_data["status"] == "proved"
    a, b = result_data["question_span"]
    assert text[a:b].strip().startswith("How many")
    equations = [CountEquation(row["terms"], row["total"]) for row in result_data["relations"]]
    assert "".join(text[s:e] for s, e in (row["span"] for row in result_data["relations"])) in (text, text[:a])
    premises = [eq.bound(direction) for eq in equations for direction in (1, -1)]
    for side, sign in (("upper", -1), ("lower", 1)):
        cert = FarkasCertificate.from_dict(result_data["bounds"][side])
        goal = CountEquation({result_data["target"]: 1}, result)
        assert check_farkas([*premises, goal.bound(sign, strict=True)], cert).verified
        assert not check_farkas([*premises, goal.bound(-sign, strict=True)], cert).verified


def test_reordering_every_premise_and_replacing_every_noun_keeps_the_answer():
    items = RATIO.replace("amber lamps", "teal flags").replace("clear lamps", "round disks").replace("red lamps", "buttons")
    *facts, query = items.split(". ")
    for ordered in itertools.permutations(facts):
        answer = solve_count_relations({"text": ". ".join((*ordered, query))})[3]
        assert answer["result"] == 28
        assert answer["assignment"] == {"teal flags": 28, "round disks": 12, "buttons": 2}


def test_unique_requested_count_does_not_require_every_other_count_to_be_unique():
    eqs = [CountEquation({"u": 1, "v": 1}, 9), CountEquation({"t": 1, "u": -2, "v": -2}, 3)]
    result = prove_count(eqs, "t")
    assert result["result"] == 21 and result["determined"] == ["t"]
    with pytest.raises(ValueError, match="undetermined"):
        prove_count(eqs, "v")


def test_checked_results_match_an_exhaustive_oracle_on_small_systems():
    rng = random.Random(9791)
    verified = 0
    for _ in range(90):
        total = rng.randrange(1, 20)
        a, b = rng.sample(range(-12, 13), 2)
        f = rng.randrange(total + 1)
        rhs = a * f + b * (total - f) + rng.choice([0, 0, 0, 1])
        possible = [x for x in range(total + 1) if a * x + b * (total - x) == rhs]
        eqs = [CountEquation({"x": 1, "y": 1}, total), CountEquation({"x": a, "y": b}, rhs)]
        rng.shuffle(eqs)
        if possible:
            assert [prove_count(eqs, "x")["result"]] == possible
            verified += 1
        else:
            with pytest.raises(ValueError):
                prove_count(eqs, "x")
    assert verified > 40


@pytest.mark.parametrize("text", [
    FORWARD.replace("6 trays", "up to 6 trays"),
    FORWARD.replace("6 trays", "at least 6 trays"),
    FORWARD.replace("5 crates", "5 crates or 6 crates"),
    FORWARD.replace("4 sockets", "4 sockets and 7 bolts"),
    FORWARD.replace("4 sockets", "4.5 sockets"),
    FORWARD.replace("contains", "sometimes contains"),
    FORWARD.replace("5 crates", "5 black crates"),
    FORWARD.replace("How many", "There are 4 apples. How many"),
    FORWARD.replace("How many", "Save this. How many"),
    FORWARD + " Send it to the manager?",
    "There are 2 bolts. How many bolts?",
])
def test_unaccounted_material_does_not_become_a_solved_problem(text):
    assert read_count_relations(text) is None


@pytest.mark.parametrize("text", [
    REVERSE.replace("28 valves", "27 valves"),  # no verified whole assignment
    COMBINED.replace("is 30", "is 2"),  # negative count
    "Each frame holds 3 panels. How many panels are there?",  # free scale
    FORWARD.replace("How many", "There are 4 crates. How many"),  # inconsistent
])
def test_no_explosion_from_impossible_premises_or_missing_information(text):
    assert read_count_relations(text)
    result = solve_count_relations({"text": text})[3]
    assert result["status"] == "unresolved" and "result" not in result and "bounds" not in result


@pytest.mark.parametrize("text", [
    ("Each red crate contains 2 bolts. Each blue crate contains 3 bolts. There are 3 red crates. "
     "There are 2 blue crates. How many bolts are there?"),
    ("For every 2 red crates, there are 4 bolts. For every 2 blue crates, there are 6 bolts. "
     "There are 3 red crates. There are 2 blue crates. How many bolts are there?"),
    "Each dog has 4 legs. Each cat has 4 legs. There are 4 cats. How many dogs are there?",
    "There are 3 fewer ducks than geese. There are 5 geese. How many ducks are there in 5 geese?",
    "There are 5 balls. There are 2 more red balls than balls. How many red balls are there?",
    "Each bin contains 2 trays. Each tray contains 2 bins. How many trays in 4 bins?",
    "Each kit contains 2 modules. How many kits are there in 6 modules?",
    "For every 2 wheels, there are 4 tires. How many tires in 6 wheels?",
    "Each cabinet requires 2 hinges. There are 8 cabinets. How many hinges are there?",
    "Each cabinet requires 2 hinges. How many hinges are there in 8 cabinets?",
    "Each box contains 4 pins. How many pins are needed for 4 boxes?",
    "Each shelf requires 2 nails. There are 4 nails. How many nails are required for 2 shelves?",
])
def test_an_equation_alone_cannot_establish_population_or_membership(text):
    assert read_count_relations(text) is None
    assert solve_count_relations({"text": text})[3]["status"] == "unresolved"


def test_expose_the_scope_of_the_equations():
    assert "full totals" in solve_count_relations({"text": RATIO})[2]
    assert "without overlap" in solve_count_relations({"text": REVERSE})[2]
    assert solve_count_relations({"text": EMBEDDED})[3]["dependencies"] == {
        "contacts": ["chips", "count"], "chips": ["strips", "count"],
    }


def test_a_bound_can_have_a_nonnegative_witness_outside_the_zero_free_assignment():
    eqs = [
        CountEquation({"boards": 1, "pins": -1}, -10_000_000),
        CountEquation({"blocks": 2, "pins": -1}, -9_999_999),
        CountEquation({"shelves": 1, "boards": -1, "pins": 1}, 10_000_008),
    ]
    checked = prove_count(eqs, "shelves")
    assert checked["result"] == 8
    assert checked["assignment"] == {
        "boards": 1, "blocks": 1, "pins": 10_000_001, "shelves": 8,
    }
    for eq in eqs:
        assert sum(checked["assignment"][name] * weight for name, weight in eq.terms.items()) == eq.total


def test_integral_witness_can_require_combining_two_sparse_residues():
    eqs = [
        CountEquation({"pallets": 257, "units": -1}, 6),
        CountEquation({"racks": 269, "units": -1}, 6),
        CountEquation({"spare": 1, "units": 1}, 70_000),
        CountEquation({"stores": 1}, 8),
    ]
    checked = prove_count(eqs, "stores")
    assert checked["result"] == 8
    assert checked["assignment"] == {
        "pallets": 269, "racks": 257, "spare": 873, "stores": 8, "units": 69_127,
    }
    eqs[2] = CountEquation({"spare": 1, "units": 1}, 69_000)
    with pytest.raises(ValueError, match="could not verify"):
        prove_count(eqs, "stores")


def test_incompatible_residues_cannot_supply_a_count_witness():
    with pytest.raises(ValueError, match="could not verify"):
        prove_count([
            CountEquation({"bins": 6, "units": -1}, 4),
            CountEquation({"crates": 8, "units": -1}, 3),
            CountEquation({"stores": 1}, 8),
        ], "stores")


def test_disjoint_parameter_witnesses_compose_and_replay_together():
    eqs = [
        CountEquation({"blue pallets": 257, "blue units": -1}, 6),
        CountEquation({"blue racks": 269, "blue units": -1}, 6),
        CountEquation({"red racks": 503, "red units": -1}, 8),
        CountEquation({"red trays": 499, "red units": -1}, 8),
        CountEquation({"stores": 1, "blue pallets": -257, "blue units": 1,
                       "red racks": -503, "red units": 1}, -6),
    ]
    checked = prove_count(eqs, "stores")
    assert checked["result"] == 8
    assert checked["assignment"]["blue units"] == 69_127
    assert checked["assignment"]["red units"] == 250_989
    for eq in eqs:
        assert sum(checked["assignment"][name] * weight for name, weight in eq.terms.items()) == eq.total
