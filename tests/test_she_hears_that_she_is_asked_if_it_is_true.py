"""Whether a message asks if something is true, and what (core/language/whether_it_is_true.py).

Patterns of the words such a message opens with heard 52 of the 70 here on 21 December 2026. The reader that took their place was
built on the first half of each list, and read all 35 of the second half when it was first tried on them.
"""
from __future__ import annotations

import pytest

from core.epistemics.what_she_has_verified import checkable
from core.language.search_request import asks_to_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("message", "claim"), [
    ("Is it true that the Titanic sank in 1912?", "the Titanic sank in 1912"),
    ("is it true whales are mammals", "whales are mammals"),
    ("Hey Aura, is it true that penguins are birds?", "penguins are birds"),
    ("verify that Canberra is the capital of Australia", "Canberra is the capital of Australia"),
    ("Can you check that the Titanic sank in 1912?", "the Titanic sank in 1912"),
    ("Could you check whether Ottawa is the capital of Canada?", "Ottawa is the capital of Canada"),
    ("Please confirm that the Eiffel Tower opened in 1889.", "the Eiffel Tower opened in 1889"),
    ("Is it a fact that Mount Everest is the highest mountain?", "Mount Everest is the highest mountain"),
    ("Is it correct to say that Bram Stoker wrote Dracula?", "Bram Stoker wrote Dracula"),
    ("Find out whether Machu Picchu is in Peru.", "Machu Picchu is in Peru"),
    ("I read that Sydney is the capital of Australia. Is that right?", "Sydney is the capital of Australia"),
    ("My teacher told me the Nile flows into the Red Sea. Is that true?", "the Nile flows into the Red Sea"),
    ("The Eiffel Tower is 330 metres tall. Can you verify that for me?", "The Eiffel Tower is 330 metres tall"),
    ("Is the claim that Edison invented the telephone true?", "Edison invented the telephone"),
    ("Is it accurate that Jupiter has 95 moons?", "Jupiter has 95 moons"),
    ("so is it really true that Mozart was born in Salzburg?", "Mozart was born in Salzburg"),
    ("Aura, can you verify that Marie Curie won two Nobel Prizes?", "Marie Curie won two Nobel Prizes"),
    ("See if Neil Armstrong walked on the Moon in 1969.", "Neil Armstrong walked on the Moon in 1969"),
    ("Would you confirm whether the Berlin Wall fell in 1989?", "the Berlin Wall fell in 1989"),
    ("Is it the case that Ottawa is Canada's capital?", "Ottawa is Canada's capital"),
    ("isn't it true that Kilimanjaro is in Tanzania?", 'Kilimanjaro is in Tanzania'),
    ("Please check if Moby-Dick was written by Herman Melville", "Moby-Dick was written by Herman Melville"),
    ("Somebody said the Great Wall is visible from space. Is this correct?", "the Great Wall is visible from space"),
    ("Van Gogh painted The Starry Night. Is that correct?", "Van Gogh painted The Starry Night"),
    ("Double-check that the Suez Canal opened in 1869.", "the Suez Canal opened in 1869"),
    ("Look up whether Frida Kahlo was born in Mexico.", "Frida Kahlo was born in Mexico"),
    ("Is the statement that water boils at 100 degrees Celsius accurate?", "water boils at 100 degrees Celsius"),
    ("It says online that the Hindenburg crashed in 1937. Can you verify this?", "the Hindenburg crashed in 1937"),
    # What is no word of the sentence is still in the claim as it was written.
    ("Is it true that 17 * 23 = 391?", "17 * 23 = 391"),
    ("Is it true that (0.1 + 0.2) / 0.3 = 1?", "(0.1 + 0.2) / 0.3 = 1"),
    ("Can you check that 2 + 2 = 5?", "2 + 2 = 5"),
    ("Verify that 17 times 23 is 391.", "17 times 23 is 391"),
    ("Check if /tmp/aura-file-binding/report.txt is there", "/tmp/aura-file-binding/report.txt is there"),
    ("Re-check whether a car can do 300 km/h.", "a car can do 300 km/h"),
])
def test_what_is_asked_about_is_read_in_its_own_words(message, claim):
    asked = asks_to_check(message, explicit_only=True)
    assert asked.asked and asked.claim.rstrip(".?! ") == claim


@pytest.mark.parametrize("message", [
    "Can you check that?",
    "is that true?",
    "Is that actually right?",
    "double-check that claim for me",
    "Verify it please.",
    "Are you sure that's true?",
    "Can you confirm that for me?",
    "Is this correct?",
    "check it again please",
    "Is that so?",
    "Fact-check that.",
    "Was that true?",
])
def test_that_points_at_what_was_said_before(message):
    asked = asks_to_check(message, explicit_only=True)
    assert asked.asked and asked.points_back and not asked.claim


@pytest.mark.parametrize("message", [
    "check my email",
    "Can you check the oven timer on my screen?",
    "how are you?",
    "What is the capital of Australia?",
    "Remember that my locker code is 6182.",
    "Tell Sam that the meeting is at 3.",
    "Make sure that the file is saved.",
    "I think that Canberra is lovely.",
    "Let me know if you need anything.",
    "Write a story in which the Titanic sank in 1950.",
    "Is it raining in Paris?",
    "Is it OK that I open the window?",
    "It is true that I was late.",
    "Suppose that Rome is in France.",
    "Do you know that Canberra is the capital?",
    "check the weather in London",
    "Is it true love?",
    "Confirm my appointment with Dr Lee.",
    "Ask Tom whether the train left at 5.",
    "Note that the Paris office closes at 6.",
    "Is it right to eat meat?",
    "Tell me a true story about Berlin.",
    "You're right that Rome is old.",
    "Is it likely that Spain wins the World Cup?",
    "Open Safari and check that page.",
    "What makes a claim true?",
    "I doubt that Paris is cheap.",
    "Pretend that Mars has 95 moons.",
    "Is it good that Google bought YouTube?",
    "Turn on the light in the Tokyo office.",
    # Found among the messages in her own tests: asking how a thing is checked, a condition, and a question of what is there.
    "If you were to open a file, how would you verify it?",
    "if I open the browser, will you see it?",
    "Can you check what's on my screen and tell me what app is open?",
    "Imagine the workflow, then verify it.",
    "Confirm it to retry the same request",
])
def test_what_asks_no_such_thing_is_not_heard_as_it(message):
    assert not asks_to_check(message, explicit_only=True).asked


def test_a_second_request_is_no_part_of_the_claim():
    assert asks_to_check("find out whether the ferry runs in winter and tell me", explicit_only=True).claim == "the ferry runs in winter"


@pytest.mark.parametrize("claim", [
    "penguins are birds", "a spider has eight legs", "diamonds are the hardest mineral", "honey never spoils",
    "rice is grown in water", "Gold is a metal", "penguins can swim",
])
def test_a_claim_of_a_kind_of_thing_can_be_checked(claim):
    assert checkable(claim)


@pytest.mark.parametrize("claim", [
    "the invoice arrived", "my dog is asleep", "it works", "the deployment is safe", "you have time", "dogs are barking",
    "eggs are in the fridge", "packages have arrived", "this model is fast", "someone else is here",
])
def test_a_claim_of_one_the_speaker_has_in_mind_is_not_looked_up(claim):
    assert not checkable(claim)
