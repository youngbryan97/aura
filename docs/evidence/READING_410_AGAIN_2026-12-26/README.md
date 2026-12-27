# The 410 questions, asked again on 26 December 2026

On 21 December her 14 readers that call no language model were given 410 public practice questions. They read 7, and one of the 7 wrongly.

| | read | right | not as the published key | planning puzzles, graded apart | left open |
| --- | --- | --- | --- | --- | --- |
| the same 410 on the code of 21 December, counted this way | 6 | 6 | 0 | 0 | 404 |
| the same 410 at `1de6e61fa` | 130 | 116 | 2 | 12 | 280 |
| 410 new ones at `1de6e61fa` | 128 | 115 | 1 | 12 | 282 |

- The three that differ from the key are two circles and a rectangle, which the key calls "ellipse" and "trapezoid".
- Of the 24 planning puzzles, 19 are not among the scored questions, and her plan was right in all 19. The other five are graded with the scored run.
- In each draw 15 of the answers were worked out by her programs and left for her language model to put into a sentence. They count as read.
- Nearly all of the gain is in kinds of question that a reader had been built for, and some of these questions were seen while the readers were built. The new draw leaves out the first one and not everything that had been seen.
- `which_reader.py` asks each of her 15 whole-message readers by itself about the 280 left open. One of them takes 6, all counting questions with more in them than it can settle, and the others take none. No reader was found that exists and is not connected.

`draw.py` makes the two draws, `again.py` asks, `count.py` counts, `plans.py` grades the planning puzzles, and `first_count.py` is the script of 21 December. `counts.json` has the counts by kind. The questions belong to the authors of the collections and are not here.
