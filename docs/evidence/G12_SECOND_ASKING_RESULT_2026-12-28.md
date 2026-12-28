# G12: the second asking (28 December 2026)

The rules are in [G12_FRONTIER_EVALUATION_2026-10-07.md](G12_FRONTIER_EVALUATION_2026-10-07.md), under "A second asking of three benchmarks, on the night of
27 December" and the changes dated after it. The first scores are in [G12_WHOLE_OF_HER_RESULT_2026-12-27.md](G12_WHOLE_OF_HER_RESULT_2026-12-27.md), and they
stand. Asking stopped at 08:00 PST on 28 December.

## Scores

"Gained" counts questions that were wrong the first time and right the second. "Lost" counts the other way around.

| Benchmark | Questions | First time | Second time | Gained | Lost |
|---|---|---|---|---|---|
| BBEH Mini, never asked before, 21 kinds | 105 | not asked | 83 | | |
| BBEH Mini, the ones her programs take | 78 | 53 | 76 | 23 | 0 |
| MATH-500, the ones her programs take | 40 | 38 | 36 | 0 | 2 |
| SimpleQA, with no internet | 300 | 138 | 166 | 33 | 5 |
| IFBench, the first ones in the same order | 62 | 30 | 38 | 15 | 7 |

The rows are not whole benchmarks. The 78 of BBEH Mini and the 40 of MATH-500 are the questions her programs now answer, so they say nothing about the rest.

Of the 105 new puzzles, her programs answered 64 and got 63 right. Her model answered the other 41 and got 20. The programs were written on practice puzzles
of the same kinds, from outside BBEH Mini.

On IFBench the difference could be chance (p = 0.13).

## What went wrong

* **Four replies broke.** Three were mended and asked again. The fourth, on IFBench, was not. With all four counted as misses, the new puzzles are 82 and SimpleQA
  is 165, and no other row changes.
* **IFBench was not finished.** The laptop got hot, and from about 03:30 her model wrote about 9 tokens a second where it had written 25 to 35. Of the 300
  questions, 62 were asked. The one in hand at 08:00 was stopped and is not counted.
* **Two answers in mathematics are wrong and were right before.** In one, her program took the name of a function for the unknown. In the other, it tried only
  real numbers for a complex one. Two more of the four misses there are right answers in another form.

## How hard her model thinks

Her model has three settings for this: low, medium and xhigh. Its default is xhigh. Her app has held it at medium on every turn since September, because the
sentence that the other settings add stops her from reusing what she has already read of a conversation. Every G12 score was made at medium, for the whole of
her and for her model alone. The rules say "at her serving effort" and do not say which setting that is, and the first results do not mention it.

The scores that the makers of the model publish are higher than hers on GPQA Diamond (89.2 against 81.4) and on IFBench (79.5 against 49.0). What the setting
has to do with that is not known. A test of it began on 28 December, on questions already asked.

## Her programs alone, on the morning of 28 December

These two were asked after the second asking had stopped, at `6b8598761`, with no language model and at most 30 seconds a puzzle. The rules were written before
the first puzzle, on this laptop. They were not published first.

**BBEH Mini, every puzzle she had never met: 108 right of 172 (62.8%, 95% interval 55 to 70).** She answered 109. The 172 are in 21 kinds. Her programs answered
nothing in seven of those, because she has none for them. Another 29 puzzles had not been asked in any kept run, but she had met their two kinds in October.
They are left out, and she got 28 of them.

**PlanBench, eight sets she had never been given: 0 answered of 1,333.**

| Set | Puzzles | Answered |
|---|---|---|
| Blocksworld with random names | 499 and 100 | 0 |
| Hard Blocksworld, in PDDL | 109 | 0 |
| Logistics, in PDDL | 199 | 0 |
| Logistics with random names, in PDDL | 199 | 0 |
| Sokoban, in PDDL | 29 | 0 |
| Blocksworld with no solution, in words | 99 | 0 |
| Blocksworld with no solution, random names, in PDDL | 99 | 0 |

On the 600 with random names in words, o1-preview's answers in PlanBench's repository are right 224 times. The first puzzle of seven of the sets was opened to
learn the layout and is not counted. The same script got an answer to all eight practice puzzles in the usual wording.

**What this says of the 359 of 359.** Her programs for Blocksworld and Mystery Blocksworld have the rules of the puzzle built in. They read the start and the
goal, and they do not read the rules. On four practice puzzles, other names were enough to stop them, and so was taking out the solved example. The 359 hold for
those two puzzles in their usual wording. They do not show that she can plan under rules she is told, and the scores of systems that read the rules are for a
harder job.
