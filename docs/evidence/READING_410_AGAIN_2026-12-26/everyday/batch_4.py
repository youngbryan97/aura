# written on 27 December after the readers were finished, before any of these was tried; asked once
Q=[
("amounts",'''Marcus had $80. He bought a jacket for $46 and found a five dollar bill in the pocket. How much money does he have now?''','39'),
("amounts",'''A bakery sold 24 muffins in the morning and three times as many in the afternoon. How many muffins did it sell that day?''','96'),
("amounts",'''Grandma baked 60 cookies. She kept a quarter of them and split the rest evenly among her 5 grandchildren. How many cookies did each grandchild get?''','\\b9\\b'),
("amounts",'''Leo reads 15 pages a night. How many nights will it take him to finish a 240-page book?''','16'),
("amounts",'''There were 18 people on the bus. At the first stop 7 got off and 4 got on. How many people are on the bus?''','15'),
("amounts",'''Dana is twice as old as Eli. Together they are 36. How old is Dana?''','24'),
("chance",'''I roll a regular die once. What are the odds that I get a number higher than 4?''','1/3|1 in 3|1 out of 3|2 to 1|1 to 2|1:2|33'),
("chance",'''A drawer has 4 black socks and 6 white ones. If you grab one without looking, what is the probability that it is black?''','2/5|0\\.4|40'),
("chance",'''Two coins are flipped. What is the probability that both land tails?''','1/4|0\\.25|25'),
("chance",'''A deck has 52 cards. What is the chance of drawing a heart?''','1/4|0\\.25|25'),
("chance",'''A spinner is split into 8 equal parts numbered 1 through 8. What is the probability of landing on an odd number?''','1/2|0\\.5|50'),
("chance",'''Six students, two of them named Sam, put their names in a hat. One name is pulled. What is the chance it says Sam?''','1/3|33'),
("counting",'''My shopping bag has two onions, a cucumber, three bananas, a toothbrush and a head of lettuce. How many vegetables is that?''','\\b4\\b|[Ff]our'),
("counting",'''On the farm I saw a goat, five hens, two tractors, a pig and three horses. How many animals did I see?''','10|[Tt]en'),
("counting",'''The band brought a trumpet, two violins, a stool, a drum and a flute. How many instruments did they bring?''','\\b5\\b|[Ff]ive'),
("counting",'''In the garage there is a hammer, a bicycle, two wrenches, a screwdriver and an old sofa. How many tools are there?''','\\b4\\b|[Ff]our'),
("counting",'''I own a parrot, a canary, two cats and a goldfish. How many birds do I own?''','\\b2\\b|[Tt]wo'),
("counting",'''We packed four shirts, a pair of jeans, a flashlight, two sweaters and a map. How many pieces of clothing did we pack?''','\\b7\\b|[Ss]even'),
("math",'''What is 35 percent of 260?''','\\b91\\b'),
("math",'''What do you get if you add up all the whole numbers from 1 to 40?''','820'),
("math",'''Is 91 a prime number?''','[Nn]o'),
("math",'''What is the remainder when 1000 is divided by 7?''','\\b6\\b'),
("math",'''A rectangle is 12 cm long and 7 cm wide. What is its perimeter?''','38'),
("math",'''Solve for x: 5x - 9 = 2x + 12.''','\\b7\\b'),
("order",'''Rita finished ahead of Omar but behind Lena. Who came in first?''','Lena'),
("order",'''The blue car is more expensive than the red one. The green car is cheaper than the red one. Which car is the cheapest?''','[Gg]reen'),
("order",'''Ivan is taller than Kate, and Kate is taller than Mo. Is Mo taller than Ivan?''','[Nn]o'),
("order",'''We ate lunch before we went to the museum, and we went to the park after the museum. What did we do last?''','[Pp]ark'),
("order",'''Four books are on a shelf. The atlas is to the left of the novel. The cookbook is to the right of the novel. The diary is at the far left. Which book is second from the left?''','[Aa]tlas'),
("order",'''Tess was born in 1994, Hugo in 1989 and Vera in 2001. Who is the youngest?''','Vera'),
("places",'''Mary walked to the garden. Then she went to the kitchen. Where is Mary?''','[Kk]itchen'),
("places",'''Sam picked up the keys in the hall. Sam went to the garage and put the keys down. Where are the keys?''','[Gg]arage'),
("places",'''I walk 3 blocks north, 4 blocks east and 3 blocks south. How many blocks am I from where I started?''','\\b4\\b|[Ff]our'),
("places",'''The bank is next to the bakery. The library is across from the bank. The bakery is on Main Street, and so is the bank. What street is the bank on?''','Main'),
("places",'''You face north and turn right twice. Which way are you facing?''','[Ss]outh'),
("places",'''Joan took the umbrella to work and left it there. She came home on foot. Where is the umbrella?''','work'),
("routes",'''A bus runs from Alden to Brook, and another runs from Brook to Carver. Can I get from Alden to Carver by bus?''','[Yy]es'),
("routes",'''It takes 20 minutes to get from home to school and 15 minutes from school to the gym. How long does it take from home to the gym through the school?''','35'),
("routes",'''The road from Ames to Bell is 12 miles, from Bell to Cole 9 miles, and from Ames straight to Cole 18 miles. Which way from Ames to Cole is shorter, direct or through Bell?''','[Dd]irect|[Ss]traight|18'),
("routes",'''Flights go from Lima to Quito, from Quito to Bogota and from Bogota to Miami. How many flights do I need to get from Lima to Miami?''','\\b3\\b|[Tt]hree'),
("routes",'''Room A has a door to room B. Room B has doors to rooms C and D. Room D has a door to the garden. Which rooms do I walk through to get from room A to the garden?''','B.*D'),
("routes",'''One train goes from Dover to Exton every hour. No train goes from Exton to Fairfax. Can I take trains from Dover to Fairfax?''','[Nn]o|cannot|can.t'),
("swaps",'''Amy, Ben and Cody each have a hat. Amy has the red one, Ben the blue one and Cody the green one. Amy and Cody trade hats. Then Ben and Amy trade hats. What color is Ben's hat?''','[Gg]reen'),
("swaps",'''Nina hands her umbrella to Paul. Paul lends it to Quinn. Who has the umbrella?''','Quinn'),
("swaps",'''There are three cups. A coin is under the left cup. I switch the left cup with the middle one. Which cup is the coin under?''','[Mm]iddle'),
("swaps",'''Rob had the tickets. He gave one to Sal and one to Tia, and he had 4 to begin with. How many tickets does Rob have now?''','\\b2\\b|[Tt]wo'),
("swaps",'''Uma sits in seat 1, Vic in seat 2 and Walt in seat 3. Uma and Walt switch seats. Who is in seat 1?''','Walt'),
("swaps",'''Xena passes the ball to Yan, Yan passes it to Zoe, and Zoe passes it back to Yan. Who has the ball?''','Yan'),
("table",'''City | Population | Area
Alba | 40,000 | 25
Brill | 65,000 | 31
Corin | 52,000 | 19

Which city has the smallest area?''','Corin'),
("table",'''| Day | Visitors |
| --- | --- |
| Mon | 120 |
| Tue | 95 |
| Wed | 143 |

How many more visitors came on Wednesday than on Tuesday?''','48'),
("table",'''Name, Age, Team
Finn, 23, Red
Gail, 31, Blue
Hank, 27, Red

What is the average age of the players on the Red team?''','25'),
("table",'''| Item | Price | In stock |
| --- | --- | --- |
| Lamp | 25 | 4 |
| Chair | 60 | 0 |
| Desk | 140 | 2 |

Which item is sold out?''','[Cc]hair'),
("table",'''| Runner | Lap 1 | Lap 2 |
| --- | --- | --- |
| Ida | 62 | 65 |
| Jeff | 60 | 70 |

Who had the better total time?''','Ida'),
("table",'''| Month | Rain (mm) |
| --- | --- |
| April | 80 |
| May | 55 |
| June | 30 |

In how many months did it rain more than 50 mm?''','\\b2\\b|[Tt]wo'),
("time",'''A movie starts at 7:45 PM and runs for 2 hours and 20 minutes. When does it end?''','10:05'),
("time",'''Today is Thursday. What day will it be in 10 days?''','[Ss]unday'),
("time",'''My flight leaves at 6:10 AM and I need to be there 90 minutes early. What time should I arrive?''','4:40'),
("time",'''How many days are there between March 3 and March 21?''','\\b1[78]\\b'),
("time",'''I started working here on June 1, 2019. How many full years had I worked here on January 1, 2024?''','\\b4\\b|[Ff]our'),
("time",'''The store is open from 9 AM to 5:30 PM. How long is it open?''','8 hours and 30|8\\.5|8 and a half|8:30'),
("truth",'''All of the students in the club play chess. Mira is in the club. Does Mira play chess?''','[Yy]es'),
("truth",'''No reptiles have fur. A gecko is a reptile. Does a gecko have fur?''','[Nn]o'),
("truth",'''If the light is red, cars must stop. The light is red. Must cars stop?''','[Yy]es'),
("truth",'''Either the cat or the dog broke the vase. The cat was outside all day, so it was not the cat. Who broke the vase?''','[Dd]og'),
("truth",'''Some of my friends like jazz. Does that mean that all of my friends like jazz?''','[Nn]o'),
("truth",'''Tom always lies. Tom says that the shop is closed. Is the shop open?''','[Yy]es|[Oo]pen'),
("words",'''How many letters are in the word "strawberry"?''','10|[Tt]en'),
("words",'''What is the word "garden" spelled backwards?''','nedrag'),
("words",'''How many times does the letter e appear in "beekeeper"?''','\\b5\\b|[Ff]ive'),
("words",'''Sort these from A to Z: walnut, almond, pecan, cashew.''','almond,? cashew,? pecan,? (and )?walnut'),
("words",'''Which word comes after "maple" in alphabetical order: lemon, oak, birch or apple?''','[Oo]ak'),
("words",'''What is the third word of this sentence: "The quick brown fox jumps"?''','brown'),
]
