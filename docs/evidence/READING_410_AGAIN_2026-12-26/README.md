# The 410 questions, asked again on 26 and 27 December 2026

On 21 December her 14 readers that call no language model were given 410 public practice questions. They read 7, and one of the 7 wrongly.

| | right | not as the published key | planning puzzles, graded apart | left open |
| --- | --- | --- | --- | --- |
| the first 410 on the code of 21 December, counted this way | 6 | 0 | 0 | 404 |
| the first 410 at `1de6e61fa`, 26 December | 116 | 2 | 12 | 280 |
| the first 410 with the readers of 27 December | 213 | 4 | 12 | 181 |
| a second 410 at `1de6e61fa` | 115 | 1 | 12 | 282 |
| the second 410 with the readers of 27 December | 207 | 4 | 12 | 187 |
| a sealed 410 at `1de6e61fa` | 117 | 1 | 12 | 280 |
| the sealed 410 with the readers of 27 December | 215 | 8 | 12 | 175 |

- The readers of 26 December looked for phrases. The readers of 27 December take a sentence apart by its grammar and take what a word means from WordNet.
- The sealed set was drawn on 26 December. Its fingerprint is in `sealed_draw.sha256`. It was opened once, at 05:33 on 27 December, after the building had stopped, and was then given to the older readers too. While the readers were rebuilt, only the counts by kind of the first two sets were looked at, and `draw.py` kept all three sets out of the practice questions. Some questions of BIG-Bench Hard had been read on 23 December.
- After the sealed set had been opened, the tests of the repository found six faults, and none of them came from these questions. Two readers tied over a definition, and neither answered. The reader of mathematics took requests that belong to other parts of her. It also read a sentence that was only quoted, or that another part had answered. One reader answered for each of a kind from what is said of the kind in general. Two missed somebody in a list of names. Calls to SymPy could have run text as code. All six were mended, and the three sets were asked again on that code from 07:56 on 27 December. No count changed. One question of the second set ran out of its six seconds while other tests kept the machine busy. Asked again by itself, it got the same answer as before.
- Six of the eight wrong answers on the sealed set are contest mathematics. Three of those on the first two sets are two circles and a rectangle, which the key calls "ellipse" and "trapezoid".
- Of the 24 planning puzzles of the first two sets, 19 are not among the scored questions, and her plan of 26 December was right in all 19. The other five are graded with the scored run, and so are the twelve of the sealed set.
- In each set 15 to 18 of the answers were worked out by her programs and left for her language model to put into a sentence. They count.
- Until 27 December the count gave the grader of mathematics her answer with the sentence behind it that says how it was found, and took a right one for wrong. It gives the answer alone now. That changes no count of 26 December.

## A fourth set, named before it is opened

Written at 19:17 on 27 December 2026, before the set is opened. The readers have been worked on all day by two AI agents since the sealed set was asked, so there is a fourth set of 410: drawn at 13:46 with seed 2026122713, the same make-up, and no question of the other three. Its fingerprint is in `fourth_draw.sha256`.

- It is given to the newest code on main, `3d3f0d15a5`, and to the readers of the morning, `d53541e0a`. The first three sets are given to `3d3f0d15a5` as well, and those are not new to anybody.
- It is graded as the others were, with no language model, and whatever comes out is what goes here.
- Until 13:47 its questions were among those open for practice, and the practice of this evening went over whole collections. How many of the 410 anyone who builds may have read is counted from the records and given beside the score, and so is the score without them.
- If newer code comes tonight, the set may be given to it too, and every version's score is given. Nobody builds from it.

### What came of it

Opened at 19:18. Five versions have been given the set, all with no language model. The last is of 21:55 the same evening.

| | morning, `d53541e0a` | `3d3f0d15a5` | `104aaa4002` | `d1544e61fb` | `06c653a85b` |
| --- | --- | --- | --- | --- | --- |
| BIG-Bench Hard (135) | 96 | 96 | 96 | 96 | 96 |
| BIG-Bench Extra Hard (138) | 87 | 89 | 89 | 89 | 89 |
| MATH (98) | 17 | 16 | 17 | 17 | 23 |
| Natural Plan (15) | 15 | 10 | 15 | 15 | 15 |
| MuSR (12) | 0 | 0 | 0 | 0 | 0 |
| PlanBench (12) | 12 | 12 | 12 | 12 | 12 |
| **right, of 410** | **227** | **223** | **229** | **229** | **235** |
| wrong | 4 | 3 | 3 | 3 | 4 |
| left open | 179 | 184 | 178 | 178 | 171 |

- `3d3f0d15a5` worked out five meeting plans and left them to the language model to put in words. All five were right. They are counted as left open here. A change made that evening had caused it, and `018430d6c2` fixed it.
- `104aaa4002` narrows four checks that had cost right answers on open practice problems. `d1544e61fb` corrects four kinds of wrong answer, also found on practice problems.
- Of the 410, 375 have a stretch of text of their own to search for. Thirty-four of those turn up in the records of the two agents that build the readers: 34 in Claude's, none in Codex's. Without the 34, the morning's version has 207 of 376 and `d1544e61fb` has 209 of 376. Counted again at 21:51, 38 had come up. Without the 38, the morning's version has 207 of 372, `d1544e61fb` has 209, and `06c653a85b` has 213.
- The first three sets at `d1544e61fb`: 225, 223 and 229 right. In the morning they were 225, 219 and 227.
- Only counts by kind were looked at. No question of the set and no wrong answer was read.

**Why a day of work moved it by two.** 1,200 other problems from the training half of MATH were put to `d1544e61fb` as plain questions. The reader of mathematics could not account for every word of 927 of them. It read 55 more, and nothing worked those out. The other 218 were answered, 202 of them right by the MATH-500 grader. The morning's version has 191 right on the same problems. Most of the day's work was on solving and checking, which begins only once a problem has been read. With a closing sentence that says how the answer is to be given, the morning's version answered 6 of the 1,200, and `d1544e61fb` answers 146, with 138 right. No question of the 410 ends that way.

**What the evening after it did.** The work from 20:00 to 21:50 went into reading: more of the ways a problem is put in words. It was built from the practice problems that `d1544e61fb` could not read. Of the 1,200, 66 were in one of the four draws and were taken out before it began, which leaves 1,134. Another 1,135 were kept closed until the code was on main and then given to both versions once.

| problems answered | `d1544e61fb` | `06c653a85b` |
| --- | --- | --- |
| practice problems the work was built from (1,134) | 201 | 383 |
| practice problems nobody had looked at (1,135) | 214 | 275 |
| contest problems of the fourth set (98), right | 17 | 23 |

- Of the 275 answers on the closed half, 272 are right. The other three have the right value and are left as an expression nobody has finished working out, and the grader does not take those.
- One problem of the closed half made the reader fail with an error instead of leaving it open. `06c653a85b` still does that.
- 811 of the 1,135 are still not read.
- The one more wrong answer in the fourth set is a contest problem. It stands.

## Everyday questions in fresh wording

Benchmarks fill in patterns, so four batches of everyday questions were written, each before any of it was tried, and each asked once. What a batch showed was mended before the next one was written. The last was written after the readers were finished.

| batch | questions | right | wrong | left open |
| --- | --- | --- | --- | --- |
| 1 | 48 | 16 | 2 | 30 |
| 2 | 60 | 19 | 0 | 41 |
| 3 | 72 | 27 | 2 | 43 |
| 4 | 72 | 32 | 1 | 39 |

The questions are in `everyday/`, and `ask.py` there asks them. `counts.json` has batch 3 as the key has it, 26 right and 3 wrong: one answer was in minutes where the key had hours. The one wrong answer of batch 4 names the two months where their number was asked for. The questions were written by Claude, which also wrote the readers, so another writer's may come out differently.

`draw.py` makes the first two draws, `draw_four.py` makes all four, and `by_collection.py` counts one by collection, with and without the questions that may have been read. `again.py` asks, `count.py` counts, `plans.py` grades the planning puzzles, `which_reader.py` asks each reader by itself, and `first_count.py` is the script of 21 December. `counts.json` has the counts by kind. The 410 questions belong to the authors of the collections and are not here.
