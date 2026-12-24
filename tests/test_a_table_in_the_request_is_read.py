"""Questions about a table that stands in the request are worked out from its cells (core/cognition/what_a_table_says.py), in tables and
words made here, and compared with a calculation of their own."""
from __future__ import annotations

import random
from fractions import Fraction

import pytest

from core.cognition.what_a_table_says import asked_of_a_table
from core.language.a_table_in_text import tables_in
from core.language.what_a_word_measures import measured_by

pytestmark = pytest.mark.usefixtures("grammars_loaded")

CITIES = """| City | Country | Population | Area (km2) |
|---|---|---|---|
| Oslo | Norway | 709,000 | 454 |
| Bergen | Norway | 291,000 | 465 |
| Turku | Finland | 202,000 | 306 |
| New Porto | Italy | 1,100,000 | 41.5 |
"""
MUGS = """Here are the mugs we sell:
Name, Price ($), Weight (g), Stock
Tall Blue, 12.50, 340, 4
Plain, 7.25, 300, 19
Travel, 18.00, 410, 0
"""
STAFF = "name\tage\tsalary\nAna\t34\t52000\nBen\t29\t48000\nCal\t41\t61000\nDee\t34\t58500\n"


def answer(text: str) -> str | None:
    sheet = asked_of_a_table(text)
    return " / ".join(said for _, said in sheet.answers) if sheet is not None else None


@pytest.mark.parametrize(("table", "question", "expected"), [
    (CITIES, "Which city has the largest population?", "New Porto."),
    (CITIES, "What is the population of New Porto?", "1,100,000."),
    (CITIES, "How many cities have a population above 250,000?", "3."),
    (CITIES, "What is the total area?", "1,266.5 km2."),
    (CITIES, "Which city is in Finland?", "Turku."),
    (CITIES, "How many cities are in Norway?", "2."),
    (CITIES, "What is the total population of the cities in Norway?", "1,000,000."),
    (MUGS, "Which mug is the cheapest?", "Plain."),
    (MUGS, "Which mug costs the most?", "Travel."),
    (MUGS, "How much does Tall Blue cost?", "$12.5."),
    (MUGS, "Which mug is heavier than Tall Blue?", "Travel."),
    (MUGS, "How many mugs weigh more than 0.32 kg?", "2."),
    (MUGS, "Is Plain cheaper than Travel?", "Yes."),
    (MUGS, "Which is the second most expensive mug?", "Tall Blue."),
    (MUGS, "Which mug is heavier than Travel?", "None of them."),
    (STAFF, "How old is Cal?", "41."),
    (STAFF, "What is Ben's salary?", "48,000."),
    (STAFF, "Who is older than Ben and earns less than 60000?", "Ana and Dee."),
    (STAFF, "What is the total salary of Ana and Ben?", "100,000."),
    (STAFF, "Who is five years older than Ben?", "Ana and Dee."),
    (STAFF, "Which person is older than all the others?", None),
    (STAFF, "Add Eve, 22, 40000 to the table. Who is the youngest?", "Eve."),
    (STAFF, "Remove Cal from the table. Who has the highest salary?", "Dee."),
])
def test_a_question_is_worked_out_from_the_cells(table, question, expected):
    assert answer(f"{table}\n{question}") == expected


@pytest.mark.parametrize("words", [
    "Which city is the coldest?",  # nothing in it is measured in temperature
    "Which country is the largest?",  # the rows are cities
    "Bergen has grown by 10,000 since. Which city has the largest population?",
    "The figures for Oslo are wrong. Which city has the largest population?",
    "Which city would you visit first?",
    "Which city has the largest population, and why?",
    "Not counting Oslo, which city has the largest population?",
    "How many cities have an airport?",
    "Which city is the third smallest in Norway?",
])
def test_what_the_table_does_not_settle_is_left_open(words):
    assert answer(f"{CITIES}\n{words}") is None


def test_prose_with_commas_is_no_table():
    assert tables_in("I bought eggs, milk\nThen bread, butter\nand tea, coffee") == []
    assert tables_in("On Monday, 3 came.\nOn Tuesday, 4 came.\nOn Friday, 9 came.") == []


def test_a_table_that_lost_its_line_ends_is_taken_apart_again():
    text = "The boats are these: name, length (m), crew Heron, 12, 4 Osprey, 9, 3 Tern, 15, 6 How many boats are longer than 10 m?"
    table, = tables_in(text)
    assert [row[0] for row in table.rows] == ["Heron", "Osprey", "Tern"]
    assert answer(text) == "2."


def test_an_example_that_does_not_agree_with_the_table_leaves_it_open():
    said = "For example: the age of Ben is {}. Who is the oldest?"
    assert answer(f"{STAFF}\n{said.format(29)}") == "Cal."
    assert answer(f"{STAFF}\n{said.format(30)}") is None


@pytest.mark.parametrize(("adjective", "of", "end"), [
    ("elderly", "age", 1), ("recent", "age", -1), ("pricey", "price", 1), ("inexpensive", "price", -1), ("hefty", "weight", 1), ("sluggish", "speed", -1),
    ("towering", "height", 1), ("shallow", "depth", -1), ("chilly", "temperature", -1), ("slender", "width", -1), ("cheap", "age", 0),
    ("small", "age", 0), ("heavy", "depth", 0), ("long", "height", 0), ("short", "height", -1), ("short", "length", -1),
])
def test_which_end_of_a_measure_a_word_stands_for(adjective, of, end):
    assert measured_by(adjective, frozenset({of})) == end


NAMES = "Ada Bo Cleo Dov Esme Finn Gil Hana Ivo June Kit Lena".split()
SORTS = [("boat", "length", "m", "long", "short"), ("dog", "age", "", "old", "young"), ("parcel", "weight", "kg", "heavy", "light"), ("tower", "height", "m", "tall", "short"),
         ("lake", "depth", "m", "deep", "shallow"), ("runner", "speed", "km/h", "fast", "slow"), ("lamp", "price", "$", "expensive", "cheap")]


def degree(word: str, ending: str) -> str:
    if word == "expensive":
        return {"er": "more ", "est": "most "}[ending] + word
    return {"heavy": "heavi"}.get(word, word) + ending


@pytest.mark.parametrize("seed", range(12))
def test_random_tables_come_to_what_a_separate_calculation_does(seed):
    rng = random.Random(9100 + seed)
    kind, *_ = SORTS[0]
    checked = 0
    for _ in range(14):
        kind, column, unit, much, little = rng.choice(SORTS)
        other, unit_2, much_2 = next((c, u, m) for k, c, u, m, _ in rng.sample(SORTS, len(SORTS)) if c != column and m != much)
        names = rng.sample(NAMES, rng.randint(3, 8))
        rows = [(name, rng.randint(2, 40), rng.randint(2, 40)) for name in names]
        apart = rng.choice([", ", "\t", " | "])
        head = lambda name, of: f"{name} ({of})" if of else name  # noqa: E731
        table = "\n".join([apart.join(["name", head(column, unit), head(other, unit_2)]), *(apart.join(map(str, row)) for row in rows)])
        first = {name: a for name, a, _ in rows}
        second = {name: b for name, _, b in rows}
        one, limit = rng.choice(names), rng.randint(3, 38)
        gone = rng.choice(names)
        said = lambda found: " and ".join([", ".join(found[:-1]), found[-1]] if len(found) > 1 else found) or "None of them"  # noqa: E731
        top = [name for name in names if first[name] == max(first.values())]
        low = [name for name in names if first[name] == min(first.values())]
        mean = Fraction(sum(first.values()), len(rows))
        without = {name: a for name, a in first.items() if name != gone}
        asked = [
            (f"Which {kind} is the {degree(much, 'est')}?", said(top)),
            (f"Which is the {degree(little, 'est')} {kind}?", said(low)),
            (f"How many {kind}s are {degree(much, 'er')} than {one}?", str(sum(a > first[one] for a in first.values()))),
            (f"Which {kind}s are {degree(little, 'er')} than {one}?", said([name for name in names if first[name] < first[one]])),
            (f"How many {kind}s have a {column} of at least {limit}?", str(sum(a >= limit for a in first.values()))),
            (f"What is the {column} of {one}?", None if unit else str(first[one])),
            (f"What is the {'total' if rng.random() < .5 else 'combined'} {column} of the {kind}s?", f"{'$' if unit == '$' else ''}{sum(first.values())}{'' if unit in ('', '$') else ' ' + unit}"),
            (f"Is {names[0]} {degree(much, 'er')} than {names[1]}?", "Yes" if first[names[0]] > first[names[1]] else "No"),
            (f"What is the name of the last {kind} in alphabetical order?", max(names)),
            (f"How many {kind}s are {degree(much, 'er')} than {one} and have a {other} below {limit}?", str(sum(first[n] > first[one] and second[n] < limit for n in names))),
            (f"We now remove the {kind} named {gone} from the table. Which {kind} is the {degree(much, 'est')}?", said([n for n in names if n != gone and first[n] == max(without.values())])),
            (f"What is the average {column}?", None if mean.denominator not in (1, 2, 4, 5) or unit else f"{float(mean):g}"),
        ]
        question, expected = rng.choice(asked)
        if expected is None:
            continue
        if "short" in question and {column, other} == {"length", "height"}:
            # Short is little length and little height, and the table has both.
            assert answer(f"{table}\n\n{question}") is None
            continue
        intro = rng.choice([f"Here is a table of {kind}s:\n", f"In this table each line is a {kind}:\n"])
        came = answer(f"{intro}{table}\n\n{question}")
        assert came == f"{expected}.", (question, table, came, expected)
        checked += 1
    assert checked > 6
