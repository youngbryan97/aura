"""Amounts a story tells of are read by its grammar and worked out as equations, or left alone. Every story is made up here."""
from __future__ import annotations

import re

import pytest

from core.cognition.amounts_in_a_story import asked_of_amounts
from core.cognition.settled_from_the_words import AMOUNTS, asks_nothing_else, settled_parts

TOLD = [
    ('There were 45 cookies in the jar. The kids ate a third of them, and then Dad took 6. How many cookies are in the jar now?', '24'),
    ('Omar saved $35 in May and twice that much in June. How much did he save in the two months?', '105'),
    ('Ana earned $30 on Friday and twice that on Saturday. How much did she earn in all?', '90'),
    ('A ticket costs $12 for an adult and half that for a child. What do two adults and three children pay?', '42'),
    ('Priya is 9 and her brother is 4 years younger than she is. How old will her brother be in 6 years?', '11'),
    ('Eva and Finn have 50 marbles between them. Eva has 8 more than Finn. How many does Finn have?', '21'),
    ('A baker had 60 rolls. She sold a quarter of them, then gave away 5. How many rolls does she have now?', '40'),
    ('There were 20 apples in the bowl. Nia took 4 apples and Raj added 1. How many apples are in the bowl now?', '17'),
    ('There are 8 birds on the fence. 5 more birds land on the fence. How many birds are on the fence now?', '13'),
    ('Eli read 30 pages on Monday and 50 pages on Tuesday. How many pages did he read on Monday and Tuesday?', '80'),
    ('Mia has three times as many shells as Theo. Together they have 16 shells. How many shells does Mia have?', '12'),
    ('A kettle costs three times as much as a mug. The two of them cost $16. How much does the kettle cost?', '12'),
    ('Theo is a third as old as Mia, and their ages add up to 16. How old is Mia?', '12'),
    ('There are 16 birds in the yard. Three quarters of them are sparrows. How many sparrows are there?', '12'),
    ('Ben read 8 fewer pages than Ana. If the two of them read 16 pages in all, how many pages did Ana read?', '12'),
    ('A baker made 16 rolls and sold 4. How many are left?', '12'),
    ('The rope is three times the string. The rope and the string together are 16. What is the rope?', '12'),
    ("Raj is 4 years older than twice Kim's age. Kim is 7. How old is Raj?", '18'),
    ('There are twice as many girls as boys in the class. There are 9 boys. How many girls are there?', '18'),
    ('The red rope is 5 feet longer than the blue rope. The blue rope is 12 feet long. How long is the red rope?', '17'),
    ('There are 20 birds in the yard. A quarter of them are robins. The rest are finches. How many finches are there?', '15'),
    ('Half of the 24 students walk to school. How many students walk to school?', '12'),
    ('Lena had 15 stamps. She gave 6 to her brother and bought 4 more. How many stamps does she have now?', '13'),
    ('Otto weighs 12 pounds more than Ida. Ida weighs 90 pounds. How much does Otto weigh?', '102'),
    ('Sam has 14 marbles and Pat has 9 marbles. How many more marbles does Sam have than Pat?', '5'),
    ('Sam has 14 marbles and Pat has 9 marbles. How many marbles do they have altogether?', '23'),
    ('Sam bought 4 tickets for $3 each. How much did he spend?', '12'),
    ('Each ticket costs $3. Sam bought 4 tickets. How much did Sam spend?', '12'),
    ('Pat has 5 more than twice as many cards as Lee. Lee has 6 cards. How many cards does Pat have?', '17'),
    ('After giving away 7 cards, Lee has 12 cards left. How many did Lee have at first?', '19'),
    ('Ana picked 12 apples on Monday and 15 apples on Tuesday. How many apples did she pick in all?', '27'),
    ('Three friends share 24 cookies equally. How many cookies does each friend get?', '8'),
    ('Sam has 5 pens. Pat has 9 pens. Pat gives 3 pens to Sam. How many pens does Sam have now?', '8'),
    ('Sam has 5 pens. Pat gives 3 pens to Sam. How many pens does Sam have now?', '8'),
    ('Sam has 5 pens and Pat has 9 pens. Pat gives Sam 3 pens. How many pens does Pat have now?', '6'),
    ('Ida had some buttons. She lost 4 buttons and now has 9 buttons. How many buttons did Ida have at first?', '13'),
    ('A farmer has 12 cows and 3 times as many hens as cows. How many hens does the farmer have?', '36'),
    ("Lee's brother is 6 years younger than Lee. Lee is 15 years old. How old is Lee's brother?", '9'),
    ('Bo had $20 and spent $8. How much money does he have left?', '12'),
    ('A pencil and a pen cost $5 together. The pen costs $1 more than the pencil. How much does the pencil cost?', '2'),
    ('The ratio of cats to dogs at the pet store is 2:3. There are 14 cats. How many dogs are there at the pet store?', '21'),
    ('The ratio of red beads to white beads to black beads is 1:5:3. There are 27 black beads. How many white beads are there?', '45'),
    ('One in five students walks to school. There are 60 students. How many students walk to school?', '12'),
    ('Lou bought 3 shirts for $12 each. How much did Lou pay?', '36'),
    ('Kim picked 5 plums and 7 pears. How many plums did Kim pick?', '5'),
    ('Kim has 5 plums and 7 pears. How many plums does Kim have?', '5'),
    ('Lee is twice as old as Bo. Bo is 3 years older than Mia. Mia is 9. How old is Lee?', '24'),
    ('Mr. Hart planted 14 trees. Ms. Dole planted 5 trees fewer than Mr. Hart. How many trees did they plant in total?', '23'),
    ('Nina had 24 beads. She used a third of them. How many beads does she have left?', '16'),
    ('Jo has 3 boxes. Each box holds 8 pens. How many pens does Jo have?', '24'),
    ('Ella has 10 stickers. She gives half of her stickers to Finn. How many stickers does Ella have now?', '5'),
    ('Otis has 5 coins, and Ruth has 3 fewer than Otis. How many coins does Ruth have?', '2'),
    ('Sam had 10 cups. He washed 3 cups. How many cups did he wash?', '3'),
    ('Liz has 4 times as many coins as Max, and Max has 3 coins. How many coins do Liz and Max have together?', '15'),
    ('Ivy sold 12 cakes in the morning and 9 cakes in the afternoon. How many cakes did Ivy sell altogether?', '21'),
    ('There are 12 red pens and 8 blue pens on the desk. How many more red pens than blue pens are there?', '4'),
    ('Dan has 9 pens. Dan has 4 red pens. How many pens does Dan have?', '9'),
]
LEFT_OPEN = [
    "Ben has 9 pens. Ola took 4. How many pens does Ola have?",
    "Ana earned $30 on Friday and twice that on Saturday. How much did she earn on Saturday and Sunday?",
    "Eli read 30 pages on Monday and 50 pages on Tuesday. How many pages did he read on Wednesday?",
    "There were 20 apples in the bowl. Raj painted 3 apples. How many apples are left in the bowl?",
    'Mia has some shells. Theo has 5 shells. How many shells does Mia have?',
    'Mia has about 16 shells. How many shells does Mia have?',
    'Mia does not have 16 shells. How many shells does Mia have?',
    'Mia has half as many shells as Theo. Together they have 16 shells. How many shells does Mia have?',
    'Ana picked 12 apples on Monday and 15 apples on Tuesday. How many apples did she pick on Monday?',
    'Kim ate 5 plums. How many plums does Kim have left?',
    'Kim ate 5 plums more than Lou. How many plums did Kim eat?',
    'Mia has 3 shells. Theo has 5 shells. How many shells does Zoe have?',
    'Mia has 3 shells. How many red shells does Mia have?',
    'Mia bought 6 shells and 4 stones. How many things did Mia buy?',
    'Tom is taller than Ben. Ben is 150 cm tall. How tall is Tom?',
    'Otis has at least 5 coins. How many coins does Otis have?',
    'Otis has 5 or 6 coins. How many coins does Otis have?',
]


@pytest.mark.parametrize(("story", "comes_to"), TOLD)
def test_what_is_asked_of_a_story_is_worked_out(story, comes_to):
    said = asked_of_amounts(story)
    assert said is not None and re.search(r"\d+(?:\.\d+)?", said.answers[0][1])[0] == comes_to


@pytest.mark.parametrize("story", LEFT_OPEN)
def test_what_a_story_does_not_settle_is_left_open(story):
    assert asked_of_amounts(story) is None


def test_money_is_said_as_money_and_feet_as_feet():
    assert asked_of_amounts("Lou bought 3 shirts for $12 each. How much did Lou pay?").answers[0][1] == "$36."
    assert asked_of_amounts("The red rope is 5 feet longer than the blue rope. The blue rope is 12 feet long. How long is the red rope?").answers[0][1] == "17 feet."


@pytest.mark.parametrize("reverse", [False, True])
def test_units_belong_to_each_holder_and_property(reverse):
    facts = ["The copper rod is 3 meters long.", "The oak rod is 80 centimeters long."]
    told = " ".join(reversed(facts) if reverse else facts)
    reply = asked_of_amounts(told + " How long is the copper rod? What is the length of the oak rod?")
    assert [answer for _, answer in reply.answers] == ["3 meters.", "80 centimeters."]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("reference", ["The blue rope is 2 meters long.", "The blue rope is 2 meters."])
def test_a_comparison_converts_only_the_gap_and_keeps_both_units(reverse, reference):
    facts = ["The red rope is 25 centimeters longer than the blue rope.", reference]
    told = " ".join(reversed(facts) if reverse else facts)
    reply = asked_of_amounts(told + " How long is the red rope? How long is the blue rope?")
    assert [answer for _, answer in reply.answers] == ["225 centimeters.", "2 meters."]


def test_a_word_in_common_does_not_link_independent_measurements():
    told = "The copper rod is 3 meters long. The film is 2 hours long."
    reply = asked_of_amounts(told + " How long is the copper rod? How long is the film?")
    assert [answer for _, answer in reply.answers] == ["3 meters.", "2 hours."]


def test_different_properties_of_the_same_holder_keep_their_own_units():
    told = "The copper rod is 3 meters long and 80 centimeters wide."
    reply = asked_of_amounts(told + " How long is the copper rod? How wide is the copper rod?")
    assert [answer for _, answer in reply.answers] == ["3 meters.", "80 centimeters."]


@pytest.mark.parametrize(("story", "expected"), [
    ("The cat weighs 2 kilograms and 50 grams. How much does the cat weigh?", "2.05 kilograms."),
    ("The copper rod is 3 meters long. The copper rod is 300 centimeters long. How long is the copper rod?", "3 meters."),
    ("The blue rope is 2 feet long. The red rope is 3 inches shorter than the blue rope. How long is the red rope?", "21 inches."),
    ("The blue rope is 1234567 centimeters long. The red rope is 2 meters longer than the blue rope. How long is the red rope?", "12347.67 meters."),
    ("The blue rope is 1 inch long. The red rope is 2 meters longer than the blue rope. How long is the red rope?", "2.0254 meters."),
    ("Ida weighs 2 kilograms. Otto weighs 125 grams more than Ida. How much do they weigh together?", "4.125 kilograms."),
    ("The blue rope is 2 meters long. The red rope is 25 centimeters longer than the blue rope. "
     "The green rope is 25 millimeters longer than the red rope. How long is the green rope?", "2275 millimeters."),
])
def test_measurements_combine_exactly(story, expected):
    assert asked_of_amounts(story).answers[0][1] == expected


@pytest.mark.parametrize("story", [
    "The cat weighs 2 kilograms and 50 meters. How much does the cat weigh?",
    "The cat weighs 2 kilograms and 0 meters. How much does the cat weigh?",
    "The copper rod is 3 meters long. The copper rod is 3 centimeters long. How long is the copper rod?",
    "The blue rope is 2 meters long. The red rope is 25 seconds longer than the blue rope. How long is the red rope?",
    "The blue rope is 2 meters. The red rope is 25 seconds longer than the blue rope. How long is the red rope?",
    "The blue rope is 2 meters long. The red rope is 25 square centimeters longer than the blue rope. How long is the red rope?",
    "The blue rope is 2 meters long. The red rope is 25 cubits longer than the blue rope. How long is the red rope?",
])
def test_incompatible_or_contradictory_measures_are_left_open(story):
    assert asked_of_amounts(story) is None


def test_what_was_done_to_something_unknown_leaves_how_many_there_are_open():
    told = "Sam had 10 cups. He washed 3 cups. "
    assert asked_of_amounts(told + "How many cups did he wash?").answers[0][1] == "3."
    assert asked_of_amounts(told + "How many cups does he have?") is None


def test_a_story_reaches_her_reply_by_one_way_alone():
    # "2:3" is a ratio here and no time of day.
    asked = "The ratio of cats to dogs at the pet store is 2:3. There are 14 cats. How many dogs are there at the pet store?"
    parts = settled_parts(asked)
    assert [part.producer for part in parts] == [AMOUNTS.producer] and asks_nothing_else(asked, parts)
