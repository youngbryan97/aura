"""The same questions as anybody would put them, read by her grammar and by what the words mean. Every text is made up here."""
from __future__ import annotations

import pytest

from core.cognition.a_table_and_its_mistakes import asked_of_a_table_told_wrongly
from core.cognition.amounts_in_a_story import asked_of_amounts
from core.cognition.drawn_at_random import asked_of_a_draw
from core.cognition.events_in_time import asked_what_came_first
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.cognition.what_a_table_says import asked_of_a_table
from core.cognition.where_and_when import asked_of_places_and_times
from core.cognition.worked_out_in_time import asked_in_time

SCORES = "Team | Mon | Wed\nReds | 14 | 20\nBlues | 9 | 31\nGreens | 25 | 6\n\n"
SAID = [
    # amounts in a story
    (asked_of_amounts, "Grandma put 18 cookies on a tray. By noon the kids had eaten a third of them. How many cookies were left on the tray?", "12."),
    (asked_of_amounts, "Tom placed 10 plates on the table. Ana took 3 of them away. How many plates are left on the table?", "7."),
    (asked_of_amounts, "There were 45 people on the bus. At the first stop 12 got off and 8 got on. How many people are on the bus now?", "41."),
    (asked_of_amounts, "There were 20 guests at the party. Nine guests left early. How many guests are still there?", "11."),
    (asked_of_amounts, "A baker packs muffins into boxes of 6. She has 54 muffins. How many boxes does she fill?", "9."),
    (asked_of_amounts, "Eggs are sold in cartons of 12. A farmer has 84 eggs. How many cartons can he fill?", "7."),
    (asked_of_amounts, "A ticket for the museum costs $9 for adults and $4 for children. What do two adults and three children pay altogether?", "$30."),
    (asked_of_amounts, "Pens cost $2 each and notebooks cost $4 each. How much do 3 pens and 2 notebooks cost?", "$14."),
    (asked_of_amounts, "A pizza costs $9. Sam bought 3 pizzas. How much did Sam pay?", "$27."),
    (asked_of_amounts, "Ravi is twice as old as his sister. His sister is 7. How old will Ravi be in 5 years?", "19."),
    (asked_of_amounts, "Noor is 28 years old. How old was Noor 8 years ago?", "20 years."),
    (asked_of_amounts, "Lena has 6 fewer stickers than Omar, and Omar has 20. How many stickers do they have between them?", "34."),
    # what came first
    (asked_what_came_first, "We ate dinner after the movie. The movie started once the shops had closed. Which happened first: dinner, the movie, or the shops closing?", "The shops."),
    (asked_what_came_first, "Before the concert there was a dinner, and before the dinner a lecture. Which event was last?", "The concert."),
    (asked_what_came_first, "The flood happened two years before the fire. The earthquake came after the fire. Which disaster was the earliest?", "The flood."),
    # chances
    (asked_of_a_draw, "In a class of 4 boys and 6 girls, two students are chosen at random. What's the probability that both are girls?", "1/3."),
    (asked_of_a_draw, "A box contains 2 broken bulbs and 8 working bulbs. If you take out 2 bulbs at random, how likely is it that neither is broken?", "28/45."),
    (asked_of_a_draw, "A choir has 9 members, 4 men and 5 women. Two of the members are picked at random. What is the probability that both are men?", "1/6."),
    (asked_of_a_draw, "A bag has 3 red and 2 blue marbles. Kim draws a marble, puts it back, and draws another. What is the probability that both are red?", "9/25."),
    (asked_of_a_draw, "What are the odds of drawing a blue sock at random from a drawer with 6 blue socks and 9 white socks?", "2/5 (2 to 3)."),
    # ways
    (asked_of_places_and_times, "The library is 6 minutes from the school. The park is 4 minutes from the library. The school and the park are 15 minutes apart. "
                                "What is the shortest way from the school to the park?", "School → library → park takes 10 minutes."),
    # clocks and days
    (asked_in_time, "My train leaves at 2:45 PM and the trip lasts 3 hours and 30 minutes. What time do I arrive?", "6:15 PM"),
    (asked_in_time, "A meeting started at 9:50 AM and ended at 11:20 AM. How long was it?", "1 hour and 30 minutes"),
    # tables
    (asked_of_a_table, SCORES + "How many points did the Blues score on Wednesday?", "31."),
    (asked_of_a_table, SCORES + "How many more points did the Greens score on Monday than on Wednesday?", "19."),
    (asked_of_a_table_told_wrongly, "Name | Age\nAna | 31\nBen | 44\nCal | 27\n\nAna and Ben were swapped by mistake. How old is Ana?", "44."),
]
OPEN = [
    (asked_of_amounts, "Mia had 20 cards. She put 12 on the table. How many cards does she have?"),
    (asked_of_amounts, "A baker packs muffins into boxes of 6. She has 55 muffins. How many boxes does she fill?"),
    (asked_of_amounts, "Tom has 12 apples. How many apples can he eat?"),
    (asked_of_amounts, "Pens cost $2 each. How much do 3 pencils cost?"),
    (asked_of_amounts, "A ticket costs $9 for adults and $4 for children. What do two adults and three seniors pay?"),
    (asked_of_a_draw, "A bag has 3 red and 2 blue marbles. Two are drawn at random. What is the probability that the second is red given that the first is blue?"),
    (asked_of_places_and_times, "The cat was in the house for 5 minutes and in the park for 3 minutes. How long was it at the school?"),
]
NUMBERS = [
    ("What is the sum of the first 20 positive odd numbers?", "400"),
    ("What is the average of the first 5 multiples of 6?", "18"),
    ("Find the smallest whole number bigger than 50 that can be divided evenly by both 6 and 8.", "72"),
    ("If 3x - 7 = 11, what is x squared?", "36"),
    ("If a + 4 = 9, what is 2a?", "10"),
    ("What do you get when you multiply the largest prime below 20 by 5?", "95"),
    ("What do you get if you subtract 13 from the square of 7?", "36"),
    ("The product of two consecutive positive integers is 72. What is the larger one?", "9"),
    ("The sum of two consecutive even integers is 46. What is the smaller number?", "22"),
]


@pytest.mark.parametrize(("reader", "asked", "said"), SAID)
def test_a_question_put_in_everyday_words_is_worked_out(reader, asked, said):
    assert [answer for _, answer in reader(asked).answers] == [said]


@pytest.mark.parametrize(("reader", "asked"), OPEN)
def test_what_is_not_settled_by_the_words_is_left_open(reader, asked):
    assert reader(asked) is None


@pytest.mark.parametrize(("asked", "said"), NUMBERS)
def test_a_number_is_found_by_an_everyday_description(asked, said):
    assert come_to(asked_in_numbers(words_of(asked), asked))[0] == said


def test_a_letter_in_a_sentence_without_algebra_stays_a_word():
    assert not any(one.tag == "MATH" for sentence in words_of("Is a cat x-rayed on day 3 - or was it 4?") for one in sentence)
