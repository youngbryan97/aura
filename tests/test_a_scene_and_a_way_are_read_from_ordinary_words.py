"""Things told by what they are like and where they stand, and the way somebody goes, are read from sentences and worked out exactly."""
from __future__ import annotations

import asyncio
import math
import random

import pytest

from core.cognition import what_is_there
from core.cognition.what_is_there import asked_of_what_is_there
from core.cognition.where_the_steps_lead import asked_of_a_walk
from core.language.english_grammar import held, prewarm_binding_grammars


@pytest.fixture(scope="module", autouse=True)
def grammars_loaded():
    asyncio.run(asyncio.to_thread(prewarm_binding_grammars))
    assert held()


def way(text: str) -> list[str]:
    walk = asked_of_a_walk(text)
    return [] if walk is None else [walk.answer(one) for one in walk.asked]


def seen(text: str) -> list[str]:
    scene = asked_of_what_is_there(text)
    return [] if scene is None else [answer for _, answer in scene.answers]


@pytest.mark.parametrize(("text", "answer"), [
    ("Walk 3 blocks north, turn left and walk 4 more. How far are you from the start?", "5 blocks."),
    ("Ana leaves home and walks 3 miles east. She turns right and walks 4 miles. How far is Ana from home?", "5 miles."),
    ("Ana starts at home. She walks 3 miles east. Then she walks 4 miles south. Which direction is she facing?", "South."),
    ("A robot faces north. It moves forward 5 metres, turns 90 degrees clockwise, and moves forward 5 metres. Which way is it facing now?", "East."),
    ("You walk 3 steps before you turn right. You walk 3 steps. How far are you from where you started?", "about 4.24 steps."),
    ("Face north. Walk 4 steps backwards. Walk 4 steps. Do you end up where you began?", "Yes, you do."),
    ("Are you back where you began? Go 2 miles north. Go 2 miles east. Go 2 miles south.", "No, you are not."),
])
def test_where_a_way_leads_is_followed(text, answer):
    assert way(text) == [answer]


@pytest.mark.parametrize("text", [
    # Whoever takes three steps left may have turned, or stepped aside, and the two end in different places.
    "Take 3 steps left. Take 3 steps right. Do you return to the starting point?",
    "Ben walks 6 steps forward, then 8 steps to the right, then turns left. Which way is he facing?",
    "Ana starts at home. She walks 3 miles east. Then she takes a bus. How far is she from home?",
    "Turn 45 degrees left. Take 3 steps. Do you return to the starting point?",
    "Ana walks 3 miles east. Ben walks 3 miles west. How far is he from where he started?",
    "Walk 3 blocks north. How far are you from the start? Walk 3 blocks south.",
])
def test_a_way_that_can_be_taken_in_two_ways_is_left_open(text):
    assert [one for one in way(text) if one] == []


@pytest.mark.parametrize(("text", "answer"), [
    ("On the shelf, you see a red cup and two blue bowls. What color is the cup?", "Red."),
    ("On the shelf, I see a red cup, a green cat toy and a blue bowl. Is the toy red?", "No."),
    ("On the shelf, I see a grey pair of sunglasses and two black pairs of sunglasses. How many pairs of sunglasses are black?", "2."),
    ("On the shelf, I see two red cups, three green cups and a blue bowl. How many things are neither red nor blue?", "3."),
    ("On the shelf, I see two red cups, three green cups and a blue bowl. If I remove all the green things from the shelf, how many cups "
     "remain on it?", "2."),
    ("On the shelf, there are several items arranged in a row: a red cup, a green jug, and a blue bowl. What is the color of the object directly "
     "to the left of the bowl?", "Green."),
    ("On the shelf, you see a red cup, a green jug, and a blue bowl in a row. What is the color of the thing furthest from the cup?", "Blue."),
])
def test_what_is_described_is_picked_out(text, answer):
    assert seen(text) == [answer]


@pytest.mark.parametrize("text", [
    # Nobody said what color the bowl is, or whether the toy is heavy, or which cup is meant, or that they stand in a row.
    "On the shelf, I see two red cups, three green cups and a bowl. How many things are not red?",
    "On the shelf, I see a red cup and a green cat toy. Is the toy heavy?",
    "On the shelf, I see a red cup, a green cup and a blue bowl. What color is the cup?",
    "On the shelf, I see a red cup and a green jug. What color is the leftmost item?",
    "On the shelf, I see a red cup and a green jug. Ana takes the cup. How many things are on the shelf?",
])
def test_what_was_not_told_is_left_open(text):
    assert seen(text) == []


def test_a_word_with_another_meaning_is_a_color_where_her_encyclopedia_titles_it_so(monkeypatch):
    text = "On the shelf, you see a fuchsia cup and a blue bowl. How many things are not blue?"
    titles: dict[str, frozenset[str]] = {}
    monkeypatch.setattr("core.knowledge.what_sort_of_thing.titled_as", lambda name: titles.get(name, frozenset()))
    for known, answer in (({}, []), ({"fuchsia": frozenset({"color", "moth"})}, ["1."])):
        titles.update(known)
        what_is_there._is_a.cache_clear()
        asked_of_what_is_there.cache_clear()
        assert seen(text) == answer
    what_is_there._is_a.cache_clear()
    asked_of_what_is_there.cache_clear()


def test_ways_told_at_random_end_where_they_end():
    rng = random.Random(20261223)
    settled = 0
    for _ in range(120):
        at, facing, told = complex(0, 0), complex(0, 1), []
        sideways = rng.random() < 0.4
        if sideways:
            told.append("Always face forward.")
        for _ in range(rng.randint(2, 8)):
            if sideways:
                name, turn = rng.choice((("forward", 1), ("backward", -1), ("left", 1j), ("right", -1j)))
                far = rng.randint(1, 5)
                told.append(f"Take {far} step{'s' * (far > 1)} {name}.")
                at += far * facing * turn
            elif rng.random() < 0.5:
                name, turn = rng.choice((("Turn left", 1j), ("Turn right", -1j), ("Turn around", -1), ("Turn 90 degrees to the right", -1j)))
                told.append(f"{name}.")
                facing *= turn
            else:
                far = rng.randint(1, 5)
                told.append(rng.choice((f"Take {far} step{'s' * (far > 1)}.", f"Walk forward {far} step{'s' * (far > 1)}.")))
                at += far * facing
        if not any("step" in one for one in told):
            continue
        assert way(f"{' '.join(told)} Do you return to where you started?") == ["Yes, you do." if at == 0 else "No, you do not."], told
        far, = way(f"{' '.join(told)} How far are you from the starting point?")
        assert math.isclose(float(far.removeprefix("about ").split()[0]), abs(at), abs_tol=0.006), (told, far, at)
        settled += 1
    assert settled > 80


def test_scenes_told_at_random_are_counted_as_they_were_told():
    rng = random.Random(20261223)
    colors, kinds = ("red", "blue", "green", "purple", "gold", "teal"), ("cup", "jug", "cat toy", "dog leash", "plate", "teddy bear")
    for _ in range(80):
        row = [(rng.choice(colors), kind) for kind in rng.sample(kinds, rng.randint(3, 6))]
        listed = ", ".join(f"a {color} {kind}" for color, kind in row[:-1]) + f" and a {row[-1][0]} {row[-1][1]}"
        text = f"On the bench you see some things arranged in a row: {listed}. "
        at, color = rng.randrange(len(row)), rng.choice(colors)
        _, kind = row[at]
        assert seen(f"{text}What color is the {kind}?") == [f"{row[at][0].capitalize()}."]
        assert seen(f"{text}How many {color} things are there?") == [f"{sum(one[0] == color for one in row)}."], text
        assert seen(f"{text}How many non-{color} things do you see to the right of the {kind}?") == [f"{sum(one[0] != color for one in row[at + 1:])}."], text
        far = [abs(at - one) for one in range(len(row))]
        assert seen(f"{text}What is the color of the thing furthest from the {kind}?") == (
            [f"{row[far.index(max(far))][0].capitalize()}."] if far.count(max(far)) == 1 or len({row[one][0] for one in range(len(row)) if far[one] == max(far)}) == 1 else []), text
        if at:
            assert seen(f"{text}What is the color of the object directly to the left of the {kind}?") == [f"{row[at - 1][0].capitalize()}."]
        assert seen(f"{text}If I take away all the {color} things, how many things remain on the bench?") == [f"{sum(one[0] != color for one in row)}."], text
