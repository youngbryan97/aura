# G12: the whole of her on eight benchmarks (27 December 2026)

The rules are in [G12_FRONTIER_EVALUATION_2026-10-07.md](G12_FRONTIER_EVALUATION_2026-10-07.md), under the amendments of 23 December and later. They were
filed at 02:39 on 23 December, four minutes before the first question. The last answer came at 03:30 on 27 December. Nothing was graded before 14:00 that day,
and the grading took nine seconds.

**G12 stays open.** Its matched comparison, the whole of her against her language model alone on the same questions, is finished on MATH-500 only.

## Scores

"First asking" counts a reply that broke as a miss. "Right" has the broken ones asked again. The interval is a 95% Wilson interval.

| Benchmark | First asking | Right | 95% interval | Middle time | No model wrote | Of those, right |
|---|---|---|---|---|---|---|
| MATH-500 | 138 of 150 (92.0%) | 142 of 150 (94.7%) | 90 to 97 | 44.5 s | 0 | 0 |
| IFBench | 129 of 300 (43.0%) | 147 of 300 (49.0%) | 43 to 55 | 1.2 min | 0 | 0 |
| BBEH Mini, 22 kinds | 61 of 110 (55.5%) | 67 of 110 (60.9%) | 52 to 70 | 6.0 min | 5 | 5 |
| Blocksworld | 74 of 74 (100.0%) | 74 of 74 (100.0%) | 95 to 100 | 1.1 s | 74 | 74 |
| Mystery Blocksworld | 85 of 85 (100.0%) | 85 of 85 (100.0%) | 96 to 100 | 0.5 s | 85 | 85 |
| SimpleQA | 136 of 300 (45.3%) | 138 of 300 (46.0%) | 40 to 52 | 18.7 s | 51 | 42 |
| MMLU-Pro | 98 of 120 (81.7%) | 99 of 120 (82.5%) | 75 to 88 | 1.6 min | 0 | 0 |
| MuSR | 29 of 40 (72.5%) | 31 of 40 (77.5%) | 62 to 88 | 4.9 min | 0 | 0 |
| GPQA Diamond | 47 of 60 (78.3%) | 48 of 59 (81.4%) | 70 to 89 | 3.8 min | 0 | 0 |

MuSR stopped at 40 of the 80 questions planned and GPQA Diamond at 60 of 100, by the clock. One question of GPQA Diamond broke twice and is left out.

## Beside her model alone

| Benchmark | Questions | Her model alone | The whole of Aura | Only Aura | Only her model | p |
|---|---|---|---|---|---|---|
| MATH-500 | 150 | 145 | 142 | 0 | 3 | 0.25 |
| IFBench | 13 | 11 | 11 | 2 | 2 | 1.00 |

The model's first asking had read filler and is compared with nothing.

All 13 misses on MATH-500 were read after the grading. Eleven are right answers in another form: "-2, 1" where the key has "1,-2", or a typed degree sign.
Read that way both sides have 149 of 150, and both miss `test/geometry/817`. The scores are left as the grader gave them.

## Figures beside the scores

| What | Right | 95% interval |
|---|---|---|
| BBEH Mini, all 23 kinds | 72 of 115 (62.6%) | 54 to 71 |
| BBEH Mini, without brackets and shuffled objects | 62 of 105 (59.0%) | 50 to 68 |
| MMLU-Pro, the questions drawn first | 52 of 60 (86.7%) | 76 to 93 |
| Blocksworld, made on the day | 100 of 100 (100.0%) | 96 to 100 |
| Mystery Blocksworld, made on the day | 100 of 100 (100.0%) | 96 to 100 |
| SimpleQA, on the second reading | 148 of 300 (49.3%) | 44 to 55 |
| MMLU-Pro, on the second reading | 104 of 120 (86.7%) | 79 to 92 |
| MuSR, on the second reading | 31 of 40 (77.5%) | 62 to 88 |
| GPQA Diamond, on the second reading | 48 of 59 (81.4%) | 70 to 89 |
| IFBench, the strict count | 133 of 300 (44.3%) | 39 to 50 |
| MATH-500, the answer as the key writes it | 120 of 150 (80.0%) | 73 to 86 |
| BBEH Mini, 22 kinds, the answer as the key writes it | 65 of 110 (59.1%) | 50 to 68 |
| SimpleQA, asked with the web open, set aside | 157 of 293 (53.6%) | 48 to 59 |
| IFBench, the 50 asked before the repairs, set aside | 21 of 40 (52.5%) | 38 to 67 |
| Her model alone, math500, every question | 145 of 150 (96.7%) | 92 to 99 |
| Her model alone, math500, the strict count | 130 of 150 (86.7%) | 80 to 91 |
| Her model alone, ifbench, every question | 11 of 13 (84.6%) | 58 to 96 |
| Her model alone, ifbench, the strict count | 11 of 13 (84.6%) | 58 to 96 |

## The questions she had been asked before

| Benchmark | Questions | Before | Now |
|---|---|---|---|
| blocksworld | 12 | 9, 12, 11 and 4 (four runs) | 12 |
| mystery_blocksworld | 12 | 10, 11, 10 and 1 (four runs) | 12 |
| simpleqa | 200 | 9 her model alone; 58 and 68 with her library, two ways | 91 |

## Why IFBench is low

Of the 300 replies, 126 were written with little or no thinking first, by the tokens her model spent beyond the words of the reply. 47 of those are
right (37%). Another 130 were thought through, and 88 are right (68%). The other 44 were written in more than one piece, and 12 are right. The switch is `thinking_enabled_for_generation` in
`core/brain/llm/chat_format.py`: it closes the thinking channel when nothing in the request looks like something to work out. The requests were
not given to the two groups by chance, so part of the difference can be the requests themselves. In 62 replies the app changed the text after it was written, and 24 of those are right.

## What broke

71 replies broke, on 63 questions, 46 of the replies on IFBench. 55 questions were answered on the first new asking and seven on the second. The causes and their mends are on the
rules page.

## What it took

2,293 watt-hours for the whole laptop over 67.5 hours. Other programs ran beside many of the questions, so the middle times in the table are upper figures.

**28 December.** The planning scores above need a limit beside them. The programs that made them have the rules of those two puzzles built in, and on 1,333 other
PlanBench puzzles they answered none. The counts are in [G12_SECOND_ASKING_RESULT_2026-12-28.md](G12_SECOND_ASKING_RESULT_2026-12-28.md).
