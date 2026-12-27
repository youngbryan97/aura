"""A story of things carried about and people who come and go is followed to its end, or left alone. Every story is made up here."""
from __future__ import annotations

import pytest

from core.cognition.settled_from_the_words import GOT_TO, asks_nothing_else, settled_parts
from core.cognition.where_things_have_got_to import where_things_have_got_to

FOLLOWED = [
    # what is carried goes where the one who carries it goes, until it is put down
    ("Ivo went to the cellar. He picked up the lantern. Then he walked to the attic. Where is the lantern?", ("Ivo", "attic")),
    ("Sara grabbed the football and went to the bedroom. She dropped the football there and went to the kitchen. Where is the football?", ("bedroom",)),
    ("Ravi carried the lamp to the attic. Then he went to the kitchen. Where is the lamp?", ("attic",)),
    ("The car is in the garage. The bike is in the shed. We put the bike in the car. Where is the bike?", ("car", "garage")),
    ("Mary moved to the office. Daniel went to the hallway. Mary travelled to the garden. Where is Mary?", ("garden",)),
    ("The train left Paris and went to Lyon. Then the train went to Nice. Where is the train?", ("Nice",)),
    ("The keys are in the drawer. Tim moves the keys to the shelf. Later Ana puts them in her bag. Where are the keys?", ("her bag",)),
    # who has it
    ("Lea gives her book to Max. Max gives it to Nel. Who has the book?", ("Nel",)),
    ("Omar has a map. Omar lends the map to Priya. Priya gives it back to Omar. Who has the map?", ("Omar",)),
    ("Kim put the ring in the box. Then Kim put the box in the car. Lou took the ring out of the box. Who has the ring?", ("Lou",)),
    ("Bo gave a pen to Cy and a book to Di. Cy gave the pen to Di. What does Di have?", ("pen", "book")),
    # what changes places
    ("The milk was on the top shelf and the juice on the bottom shelf. Tom switched them. Where is the milk now?", ("bottom shelf",)),
    ("I put a key in the blue box and a coin in the red box. Then I swapped what was in the two boxes. What is in the blue box?", ("coin",)),
    ("Nora is in the library. Paul is in the gym. Nora and Paul swap places. Where is Paul?", ("library",)),
    ("Ann has the red ball, Bob has the blue ball and Cat has the green ball. Ann and Bob trade balls. Then Bob and Cat trade balls. Who has the red ball now?", ("Cat",)),
    # what is there now
    ("There is a pen on the desk and a cup on the table. Ola moved the pen to the table and the cup to the desk. What is on the desk?", ("cup",)),
    ("The chef put the soup in the fridge. The waiter put the cake in the fridge. The chef took the soup out of the fridge. What is in the fridge?", ("cake",)),
    ("A bird is on the roof. The bird flies to the tree. The cat climbs onto the roof. What is on the roof?", ("cat",)),
]

LEFT_OPEN = [
    "Ann has the red ball. Ann might give the red ball to Bob. Who has the red ball?",
    "Ann has the red ball and Bob has the blue ball. If Ann and Bob traded balls, who would have the red ball?",
    "Sam had the ball. Sam gave the ball to Kim or Lee. Who has the ball?",
    "Ida put the key in her pocket. Later she lost the key. Where is the key?",
    "Zed threw the ball to Yan. Yan passed it to Xin. Xin dropped the ball. Who has the ball?",
    "Vera had two tickets. She gave one ticket to Hugo. How many tickets does Vera have?",
    "Mary went to the garden. Where is Daniel?",
]


@pytest.mark.parametrize(("story", "says"), FOLLOWED)
def test_everything_is_followed_to_where_it_is_now(story: str, says: tuple[str, ...]) -> None:
    found = where_things_have_got_to(story)
    assert found is not None
    (_, answer), = found.answers
    assert all(one in answer for one in says), answer


@pytest.mark.parametrize("story", LEFT_OPEN)
def test_what_is_not_told_is_left_open(story: str) -> None:
    assert where_things_have_got_to(story) is None


def test_the_order_of_what_happened_matters() -> None:
    taken_after = "Ivo went to the cellar. Ivo picked up the lantern. Ivo went to the attic. Where is the lantern?"
    taken_later = "Ivo went to the cellar. Ivo went to the attic. Ivo picked up the lantern. Ivo went to the porch. Where is the lantern?"
    assert "attic" in where_things_have_got_to(taken_after).answers[0][1]
    assert "porch" in where_things_have_got_to(taken_later).answers[0][1]


def test_the_story_answers_the_whole_of_the_question() -> None:
    story = FOLLOWED[4][0]
    parts = GOT_TO.parts(story)
    assert parts and asks_nothing_else(story, parts) and "garden" in settled_parts(story)[0].answer


def test_nothing_here_names_a_verb_it_follows() -> None:
    """Whether a verb moves, gives or takes is read from what it means. A verb met here for the first time does as well as "went"."""
    for verb in ("strolled", "hurried", "travelled", "drove", "crawled"):
        found = where_things_have_got_to(f"Uma was in the hall. Uma {verb} to the barn. Where is Uma?")
        assert found is not None and "barn" in found.answers[0][1], verb
