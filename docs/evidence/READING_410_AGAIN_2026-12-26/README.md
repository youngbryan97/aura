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

## Everyday questions in fresh wording

Benchmarks fill in patterns, so four batches of everyday questions were written, each before any of it was tried, and each asked once. What a batch showed was mended before the next one was written. The last was written after the readers were finished.

| batch | questions | right | wrong | left open |
| --- | --- | --- | --- | --- |
| 1 | 48 | 16 | 2 | 30 |
| 2 | 60 | 19 | 0 | 41 |
| 3 | 72 | 27 | 2 | 43 |
| 4 | 72 | 32 | 1 | 39 |

The questions are in `everyday/`, and `ask.py` there asks them. `counts.json` has batch 3 as the key has it, 26 right and 3 wrong: one answer was in minutes where the key had hours. The one wrong answer of batch 4 names the two months where their number was asked for. The questions were written by Claude, which also wrote the readers, so another writer's may come out differently.

`draw.py` makes the draws, `again.py` asks, `count.py` counts, `plans.py` grades the planning puzzles, `which_reader.py` asks each reader by itself, and `first_count.py` is the script of 21 December. `counts.json` has the counts by kind. The 410 questions belong to the authors of the collections and are not here.
