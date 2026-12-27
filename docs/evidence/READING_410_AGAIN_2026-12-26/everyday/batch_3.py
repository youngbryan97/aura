# written 02:59-03:03 on 27 December, before any of these was tried
Q=[
("amounts",'''Omar saved $35 in May and twice that much in June. How much did he save in the two months?''','105'),
("amounts",'''A ticket costs $12 for an adult and half that for a child. What do two adults and three children pay?''','42'),
("amounts",'''There were 45 cookies in the jar. The kids ate a third of them, and then Dad took 6. How many cookies are in the jar now?''','24'),
("amounts",'''Priya is 9 and her brother is 4 years younger than she is. How old will her brother be in 6 years?''','11'),
("amounts",'''A printer prints 25 pages a minute. How many minutes does it need for a 300-page report?''','12'),
("amounts",'''Eva and Finn have 50 marbles between them. Eva has 8 more than Finn. How many does Finn have?''','21'),
("order",'''The bakery opened in 1998, the bookshop in 2004 and the bank in 1987. Which of the three opened first?''','bank'),
("order",'''Before the concert we had dinner, and after the concert we went for ice cream. What did we do last?''','ice cream'),
("order",'''Dan finished the race ahead of Eli. Fay crossed the line before Dan did. Who won the race?''','Fay'),
("order",'''The wedding was three weeks before the move, and the move was in the same month as the graduation, one week after it. Which came first, the wedding or the graduation?''','wedding'),
("order",'''My flight landed at 4:10, Jo's landed forty minutes earlier and Kim's landed at 3:55. Whose flight landed first?''',"Jo"),
("order",'''The bridge was built after the mill but before the station. Which is the oldest?''','mill'),
("chance",'''A bag has 6 green balls and 4 yellow balls. If you pull one out at random, what is the chance that it is yellow?''','2/5'),
("chance",'''What are the odds of rolling an even number on a standard die?''','1/2'),
("chance",'''You toss two coins. What's the probability that they land the same way up?''','1/2'),
("chance",'''In a class of 12 boys and 8 girls, one student is chosen at random. What is the probability that a girl is chosen?''','2/5'),
("chance",'''A box contains 5 good bulbs and 3 broken ones. Two bulbs are picked at random. What is the probability that neither is broken?''','5/14'),
("chance",'''A card is drawn from a standard deck of 52 cards. What is the probability that it is a heart?''','1/4'),
("routes",'''It's 12 km from Ashby to Corin by the main road. Going through Brill is 5 km to Brill and then 6 km on to Corin. Which way is shorter?''','Brill'),
("routes",'''The bus takes 35 minutes to get downtown. Biking takes 20 minutes and driving takes 15 minutes plus 10 minutes to park. What is the fastest way to get downtown?''','[Bb]ik'),
("routes",'''Walking from the hotel to the museum takes 15 minutes, and from the museum to the harbor it's another 10. How long does it take to walk from the hotel to the harbor by way of the museum?''','25'),
("routes",'''Flights go from Oslo to Paris in 2 hours, from Paris to Rome in 2 hours and from Oslo straight to Rome in 3 hours. What is the quickest way from Oslo to Rome?''','direct|straight|Oslo.*Rome.*3'),
("routes",'''Town P is linked to Q by a 4 mile road and to R by a 9 mile road. Q and R are 3 miles apart. What is the shortest distance from P to R?''','7'),
("routes",'''The drive from home to the lake is 50 minutes. If we stop at the store, it's 20 minutes to the store and 35 minutes from there to the lake. How much longer is the trip with the stop?''','5'),
("time",'''The movie begins at 7:40 and runs for 2 hours and 25 minutes. When is it over?''','10:05'),
("time",'''Today is Thursday. What day of the week will it be in 10 days?''','Sunday'),
("time",'''Rent is due on the first of every month. Today is March 28. In how many days is rent due?''','4'),
("time",'''Lou was born on July 9, 1990. How old was Lou on July 1, 2020?''','29'),
("time",'''How many hours are there between 9:30 AM and 4:00 PM?''','6.5|6 hours and 30|six and a half'),
("time",'''A cake went into the oven at 2:50 PM and came out at 3:35 PM. How long was it in the oven?''','45'),
("counting",'''My toolbox has two hammers, a saw, an apple and three screwdrivers. How many tools are in my toolbox?''','6'),
("counting",'''At the zoo we saw a lion, three penguins, two parrots and an owl. How many birds did we see?''','6'),
("counting",'''The shelf holds four novels, a vase, two dictionaries and a clock. How many books are on the shelf?''','6'),
("counting",'''Nadia ordered a coffee, two teas and a sandwich. How many drinks did she order?''','3'),
("counting",'''There are three roses, two tulips, a cactus and a candle on the windowsill. How many flowers are there?''','5'),
("counting",'''Sam owns a guitar, two flutes and a bicycle, and his sister owns a piano. How many instruments does Sam own?''','3'),
("math",'''What is 15% of 80?''','12'),
("math",'''If 3x + 7 = 25, what is x?''','6'),
("math",'''The product of two consecutive positive integers is 72. What is the larger one?''','9'),
("math",'''How many prime numbers are there between 20 and 40?''','4'),
("math",'''A triangle has angles of 50 and 60 degrees. What is the third angle?''','70'),
("math",'''What number do you get when you add 14 to three times 9?''','41'),
("table",'''Player | Goals
Ann | 7
Bea | 12
Cal | 9

Who scored the most goals?''','Bea'),
("table",'''| City | High | Low |
| Lima | 24 | 17 |
| Oslo | 6 | -2 |
| Cairo | 31 | 19 |

Which city had the biggest gap between its high and its low?''','Cairo'),
("table",'''Item,Price
Pen,2
Notebook,5
Bag,30

How much would two notebooks and a bag cost?''','40'),
("table",'''| Student | Math | Art |
| Ida | 80 | 95 |
| Jon | 90 | 70 |
| Kay | 85 | 88 |

What is the average math score?''','85'),
("table",'''Day | Visitors
Mon | 120
Tue | 95
Wed | 140

How many more people visited on Wednesday than on Tuesday?''','45'),
("table",'''| Name | Team |
| Ola | Red |
| Per | Blue |
| Quin | Red |
| Rae | Blue |

Who else is on the same team as Ola?''','Quin'),
("truth",'''Every student who studies passes. Nora did not pass. Did Nora study?''','[Nn]o'),
("truth",'''Some dogs are friendly. Rex is a dog. Does it follow that Rex is friendly?''','[Nn]o'),
("truth",'''Anna says that Ben is lying. Ben says that Carl is lying. Carl always tells the truth. Is Anna telling the truth?''','[Yy]es'),
("truth",'''If it rains, the match is cancelled. The match was not cancelled. Did it rain?''','[Nn]o'),
("truth",'''No cats are dogs. All poodles are dogs. Can a poodle be a cat?''','[Nn]o'),
("truth",'''Either Mia or Noah broke the lamp. Mia was not home. Mia didn't do it. Who broke the lamp?''','Noah'),
("places",'''The red house is next to the blue house, and the blue house is next to the green house, which is at the right end. There are three houses in a row. Which house is on the left?''','red'),
("places",'''Ivy sits between Jack and Kate. Jack is on the far left. There are three of them. Who sits on the right?''','Kate'),
("places",'''Walk 3 blocks north, then 4 blocks east. How far are you from where you started, in a straight line?''','5'),
("places",'''My office is on the 4th floor. I go up 3 floors and then down 5. Which floor am I on?''','2'),
("places",'''The fork is to the left of the plate and the knife is to the right of the plate. What is in the middle?''','plate'),
("places",'''You are facing west and you turn left. Which way are you facing now?''','south|South'),
("swaps",'''Ann has the red ball, Bob has the blue ball and Cat has the green ball. Ann and Bob trade balls. Then Bob and Cat trade balls. Who has the red ball now?''','Cat'),
("swaps",'''Three friends swap hats. At first Ed has the cap, Flo has the beret and Gus has the bowler. Ed swaps with Gus. Which hat does Gus have?''','cap'),
("swaps",'''I put a key in the blue box and a coin in the red box. Then I swapped what was in the two boxes. What is in the blue box?''','coin'),
("swaps",'''Lea gives her book to Max. Max gives it to Nel. Who has the book?''','Nel'),
("swaps",'''The milk was on the top shelf and the juice on the bottom shelf. Tom switched them. Where is the milk now?''','bottom'),
("swaps",'''Pat starts in goal, Raj in defense and Sue in attack. At half time Pat and Sue change places. Who is in goal in the second half?''','Sue'),
("words",'''Which of these words comes first in the dictionary: plum, peach, pear, pineapple?''','peach'),
("words",'''How many times does the letter s appear in "possession"?''','4'),
("words",'''Spell the word "garden" backwards.''','nedrag'),
("words",'''Put these names in alphabetical order: Wes, Ada, Mia, Lou.''','Ada,? Lou,? Mia,? (and )?Wes'),
("words",'''What is the third letter of "planet"?''','a|A'),
("words",'''Close all the brackets in this: ( [ {''','\\} \\] \\)'),
]
