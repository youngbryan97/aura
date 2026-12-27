"""What came first of the things a text tells of, and the chance of drawing some of them. Every text is made up here."""
from __future__ import annotations

import pytest

from core.cognition.drawn_at_random import asked_of_a_draw
from core.cognition.events_in_time import asked_what_came_first

IN_ORDER = [
    ('The race happened before the lunch. The lunch happened before the speech. Which event came first?', 'The race.'),
    ('They held the race before lunch, and the speech came after lunch. What happened first?', 'The race.'),
    ('Lunch followed the race. The speech followed lunch. Which of the three was earliest?', 'The race.'),
    ('The speech was given after lunch. The race had finished by the time lunch was served. Which came first?', 'The race.'),
    ('First there was a race, then lunch, and finally a speech. What was the first event?', 'The race.'),
    ('The race took place in 1990, the lunch in 1992 and the speech in 1995. Which came first?', 'The race.'),
    ('The parade was followed by a concert. Which came last?', 'The concert.'),
    ('After the storm, the festival began. The festival was over before the fire broke out. What happened last?', 'The fire.'),
    ('The wedding was in 2004. The trial was in 1999. Which came first, the wedding or the trial?', 'The trial.'),
    ('The vote came earlier than the strike. The strike preceded the treaty. Which came first, the vote or the treaty?', 'The vote.'),
    ('Before the meeting, the team had breakfast. The interview took place after the meeting. What came last?', 'The interview.'),
]
NO_ORDER = [
    'There was a race. There was a lunch. Which came first?',
    'The race was before lunch. The speech was before lunch. Which came first?',
    'The race was not before lunch. Which came first?',
    'The race might have come before lunch. Which came first?',
    'The race was before lunch. Lunch was before the race. Which came first?',
    'The race was before lunch. Which was the most popular first?',
]
DRAWN = [
    ('A bag contains 3 red marbles and 2 blue marbles. If you draw 2 marbles at random without replacement, what is the probability of getting exactly 2 red marbles?', '3/10.'),
    ('There are 3 red marbles and 2 blue marbles in a bag. Two are taken out at random without putting any back. What is the probability that both are red?', '3/10.'),
    ('A bag has three red and two blue marbles. Sam picks two of them at random. What are the chances that they are both red?', '3/10.'),
    ('Two marbles are drawn at random, without replacement, from a bag of 3 red and 2 blue ones. Find the probability that both marbles are red.', '3/10.'),
    ('I reach into a bag holding 3 red marbles and 2 blue marbles and take 2 at once. How likely is it that I get two red ones?', '3/10.'),
    ('An urn holds 4 white balls and 6 black balls. One ball is drawn at random. What is the probability that it is white?', '2/5.'),
    ('An urn holds 4 white balls and 6 black balls. Three balls are chosen at random. What is the probability that at least one of them is white?', '5/6.'),
    ('A drawer has 5 black socks and 3 grey socks. Lee pulls out 2 socks at random. What is the probability that they are the same color?', '13/28.'),
    ('A drawer has 5 black socks and 3 grey socks. Lee pulls out 2 socks at random. What is the probability that they are of different colors?', '15/28.'),
    ('A box holds 2 green pens, 3 red pens and 5 blue pens. Three pens are taken at random. What is the probability of getting one of each color?', '1/4.'),
    ('A bag has 3 red and 2 blue marbles. Two are drawn with replacement. What is the probability that both are red?', '9/25.'),
    ('A bag has 3 red and 2 blue marbles. Two are drawn at random. What is the probability that neither is red?', '1/10.'),
]
NOT_DRAWN = [
    'A bag has 3 red and 2 blue marbles. Two are drawn at random. What is the probability that the second is red given that the first is blue?',
    'A bag has 3 red and 2 blue marbles. What is the probability that it rains?',
    'A bag has 3 red marbles and 2 blue cups. Two marbles are drawn at random. What is the probability that both are shiny?',
    'A club has 11 pairs of shoes: six black pairs, three brown pairs and two gray pairs. If two shoes are picked at random, what is the probability that they are the same color and that one is a left shoe?',
]


@pytest.mark.parametrize(("told", "first"), IN_ORDER)
def test_the_order_is_read_however_it_is_said(told, first):
    assert asked_what_came_first(told).answers[0][1] == first


@pytest.mark.parametrize("told", NO_ORDER)
def test_no_order_is_made_up(told):
    assert asked_what_came_first(told) is None


@pytest.mark.parametrize(("told", "asked"), [
    ("Ivan finished the race ahead of Julia, and Karl came in after both of them. Who came last?", "Karl."),
    ("Sana arrived earlier than Tina but later than Uma. Who got there last?", "Tina."),
    ("My cousin graduated a year after my uncle did, and I graduated a year before him. Who graduated first?", "You did."),
    ("Lee joined the club two years after Mia, and Ned joined before Lee but after Mia. Who joined the club second?", "Ned."),
    ("Rosa was born in 1984, Theo in 1979 and Una in 1991. Who was born second?", "Rosa."),
    ("The vote took place in June. The debate had been held in April and the results came out in July. What happened between the debate and the results?", "The vote."),
    ("The telephone was invented before the radio, and the television was invented after the radio. Which was invented right after the telephone?", "The radio."),
    ("We went for a swim. Then we had lunch. Finally we took a nap. What did we do last?", "The nap."),
    ("The concert came before the auction. Did the auction come before the concert?", "No."),
    ("The council met before the election. Was the meeting before the election?", "Yes."),
])
def test_places_in_the_order_and_people_in_it(told, asked):
    assert asked_what_came_first(told).answers[0][1] == asked


@pytest.mark.parametrize("told", [
    # The beginning of a thing and its end are not one time.
    "The bridge was started before the king died, and it was finished after the war. What came first, the war or the king?",
    "Tom washed the car before lunch. He sold the car after dinner. Who came last?",
    "Ann arrived before Bo. Who complained first?",
    # A supper is no bird, and one bird is no order of birds.
    "One bird sang before supper. Which bird sang first?",
    "Mia keeps three birds, one bird always sings before supper, and the grey bird sang second. Which bird sang first?",
    # There is room for somebody before the second, and nobody is told of there.
    "Bo arrived second and Cy arrived last. Who arrived first?",
])
def test_what_the_order_does_not_settle_is_left_open(told):
    assert asked_what_came_first(told) is None


@pytest.mark.parametrize(("told", "chance"), DRAWN)
def test_the_chance_is_counted(told, chance):
    assert asked_of_a_draw(told).answers[0][1] == chance


@pytest.mark.parametrize("told", NOT_DRAWN)
def test_a_condition_that_is_not_read_leaves_the_chance_open(told):
    assert asked_of_a_draw(told) is None


def test_four_to_a_committee_is_how_many_are_drawn():
    told = "The chess club has 12 members: 6 boys and 6 girls. A 2-person team is chosen at random. What is the probability that the team has at least 1 boy and at least 1 girl?"
    assert asked_of_a_draw(told).answers[0][1] == "6/11."


@pytest.mark.parametrize(("told", "chance"), [
    ("You roll a fair six-sided die. What is the probability of getting a number less than 3?", "1/3."),
    ("If you roll a twelve-sided die, how likely are you to roll a multiple of 4?", "1/4."),
    ("A coin is flipped 4 times. What is the probability of getting at least one tail?", "15/16."),
    ("Three coins are tossed. What is the probability of exactly two heads?", "3/8."),
    ("Two dice are rolled. What is the probability that the sum is 5?", "1/9."),
    ("Eight dice are rolled. What is the probability that the sum is 9?", "1/209952."),
    ("Two dice are rolled. What is the probability that the sum is at least 5 and at most 7?", "5/12."),
    ("Two dice are rolled. What is the probability that the sum is not 5?", "8/9."),
    ("Two dice are rolled. What is the probability that their total exceeds 10?", "1/12."),
    ("Two dice are rolled. What is the probability that the sum is divisible by 3?", "1/3."),
    ("A jar holds 3 white beads and 5 black ones. Two are taken out without putting the first back. What is the probability that both are white?", "3/28."),
    ("A team of 2 is picked at random from 4 women and 3 men. What is the probability that it is made up only of women?", "2/7."),
    # The seven cups are as many as the plates and bowls, and are cups all the same.
    ("A shelf has 7 cups, 4 plates and 3 bowls. I take one without looking. How likely am I to get something other than a cup?", "1/2."),
])
def test_throws_and_other_wordings_of_a_draw(told, chance):
    assert asked_of_a_draw(told).answers[0][1] == chance


def test_a_throw_with_a_condition_is_left_open():
    assert asked_of_a_draw("A coin is flipped twice. What is the probability that the second is heads given that the first is tails?") is None
    assert asked_of_a_draw("Two dice are rolled. What is the probability that the sum is 5 or 6?") is None
    assert asked_of_a_draw("Two dice are rolled. What is the probability that the sum is 5 and doubles were rolled?") is None
