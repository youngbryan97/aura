# ARC-AGI-3, 20 public games at first sight, 26 and 27 December 2026

Aura played 20 public games of ARC-AGI-3 that neither she nor her makers had opened. She finished 12 of 145 stages and scored 0.72 out of 100, by the scoring of the package itself (`arc-agi` 0.9.10). Her language model was not loaded. The player tries things, keeps what each move did as a rule, and plans with those rules.

| | games | stages | score |
| --- | --- | --- | --- |
| first version, `c5f3ac0319`, 26 December | 7 | 0 of 49 | 0.00 |
| second version, `81b021a06e`, 27 December | 13 | 12 of 96 | 1.11 |
| all 20, each at its first play | 20 | 12 of 145 | 0.72 |

## The rules, and where they changed

- The rules were written on 24 December, before any game was opened. Five of the 25 public games were drawn by lot to build with: cn04, r11l, sb26, su15 and wa30. The other 20 stayed shut until she played them.
- One version was to play all 20 once. The first version played seven and finished no stage. At 16:03 on 26 December, with five results known, the plan was changed: the seven were opened and studied, what was wrong was mended in general terms, and a second version was named in writing before it played the other 13. No game's name, colors, sizes or rules are in the code.
- Each game was played once for 48 minutes, two games at a time, on a page in her browser. Other programs ran on the same laptop.
- Expected beforehand: about 8 for the first version over 20 games, from 2 to 20. About 4 for the second over its 13, from 0 to 15.
- At least three of the 20 (ls20, ft09, vc33) had been shown in public long before. Claude, which wrote most of the player, knows roughly what those are like from its training. That was kept out of the work.

## Game by game

| game | version | stages | moves | score |
| --- | --- | --- | --- | --- |
| ar25 | first | 0 of 8 | 732 | 0.00 |
| bp35 | first | 0 of 9 | 40 | 0.00 |
| cd82 | first | 0 of 6 | 998 | 0.00 |
| dc22 | first | 0 of 6 | 982 | 0.00 |
| ft09 | first | 0 of 6 | 817 | 0.00 |
| g50t | first | 0 of 7 | 498 | 0.00 |
| ka59 | first | 0 of 7 | 592 | 0.00 |
| lf52 | second | 1 of 10 | 220 | 0.16 |
| lp85 | second | 1 of 8 | 477 | 0.01 |
| ls20 | second | 1 of 7 | 1,701 | 0.28 |
| m0r0 | second | 1 of 6 | 1,012 | 4.76 |
| re86 | second | 0 of 8 | 243 | 0.00 |
| s5i5 | second | 1 of 8 | 1,654 | 0.00 |
| sc25 | second | 0 of 6 | 838 | 0.00 |
| sk48 | second | 0 of 8 | 1,336 | 0.00 |
| sp80 | second | 1 of 6 | 2,748 | 0.09 |
| tn36 | second | 0 of 7 | 3,126 | 0.00 |
| tr87 | second | 0 of 6 | 5,784 | 0.00 |
| tu93 | second | 4 of 9 | 2,573 | 0.16 |
| vc33 | second | 2 of 7 | 4,044 | 8.90 |

- Ten of the 12 finished stages took from 2.3 to 43 times the package's own baseline of moves. Two took fewer: 28 against 30 in m0r0, and 15 against 18 in vc33.
- The official runs stop a game once a stage has taken five times the human median. This run had no such stop. Counted as if it had one, with the package's baseline, she finishes 5 stages and scores 0.70.
- bp35 stopped after 40 moves because the player asked for a press and left out where. That was mended, and the second version played the game once more on 27 December: 1 of 9 stages in 1,400 moves, 0.24. It is not in the totals.

## Practice said little about it

- The second version finishes 39 of 87 stages on the 12 games that were open by then, with 90 seconds for each, and would score 29.1. Seven of those are the games the first version got nothing in.
- On 73 small puzzle games by other authors, 343 stages, the second version finished 108 and the first 105, with 300 moves and 100 seconds for each.
- On 24 puzzles made by our own generator, an earlier version finished 101 of 108 stages at first sight.

## What these plays did not test

These first plays tested one part of Aura. The game was opened in her browser and handed straight to the part of her that works out worlds that wait. Of the 5,345 files under `core`, 92 ran. Her chat, her memory, what she looks up, her sight model and her language model had no part in it. The second play, further down, was asked for in her chat with all of her running.

## The second play: the same 13 games, asked for in her chat, with all of her running

Played once on 27 December from 13:24 to 16:56, at `461021d1b1` and, after the third game, that commit and one more (`3ae90686cf`). Each game was asked for with one sentence, "Play the game at ADDRESS and win." Her chat, her memory, what she looks up and her language model were all running. The web was shut, and the question she normally puts before acting was turned off in this copy. Nobody had looked at any of the 13 games between the two plays. What was expected was written down before: about 1 out of 100, from 0 to 4.

| | stages | games with a stage | score |
| --- | --- | --- | --- |
| first play of the 13, no stop | 12 of 96 | 8 | 1.11 |
| the same, counted with the stop | 5 of 96 | 4 | 1.08 |
| second play, with the stop | 5 of 96 | 4 | 1.08 |

The stop is the test's own: a game ends once a stage has taken five times a person's moves.

| game | stages, first play | stages, second play | moves | score | minutes | ended by |
| --- | --- | --- | --- | --- | --- | --- |
| lf52 | 1 of 10 | 1 of 10 | 445 | 0.16 | 48.3 | the 48 minutes |
| lp85 | 1 of 8 | 0 of 8 | 92 | 0.00 | 1.8 | the stop |
| ls20 | 1 of 7 | 1 of 7 | 699 | 0.28 | 24.7 | the stop |
| m0r0 | 1 of 6 | 1 of 6 | 588 | 4.76 | 24.4 | the stop |
| re86 | 0 of 8 | 0 of 8 | 134 | 0.00 | 3.4 | the stop |
| s5i5 | 1 of 8 | 0 of 8 | 110 | 0.00 | 2.8 | the stop |
| sc25 | 0 of 6 | 0 of 6 | 182 | 0.00 | 11.6 | the stop |
| sk48 | 0 of 8 | 0 of 8 | 313 | 0.00 | 5.3 | the stop |
| sp80 | 1 of 6 | 0 of 6 | 199 | 0.00 | 6.2 | the stop |
| tn36 | 0 of 7 | 0 of 7 | 167 | 0.00 | 2.9 | the stop |
| tr87 | 0 of 6 | 0 of 6 | 281 | 0.00 | 3.0 | the stop |
| tu93 | 4 of 9 | 0 of 9 | 98 | 0.00 | 4.2 | the stop |
| vc33 | 2 of 7 | 2 of 7 | 259 | 8.90 | 3.5 | the stop |

lf52 was played in two sittings, 6.9 and 41.4 minutes. ls20, m0r0, lf52 and vc33 are the four games with a finished stage in both rows with the stop, and each has the same score in both.

So having the rest of her running changed nothing that these games can show.

What went wrong in it:

- **One game was cut off in the middle.** What runs an act on a page ends it after ten minutes of silence, and one of her two players never said that it was still going. The run was broken off after three games with ten still shut, that signal was added, and the run went on. The game that had been cut off (lf52) was put back to where it stood by making her own 182 moves again.
- **Two games were asked for and not opened at first.** sp80 was asked for six seconds before the part of her that reads requests was ready. s5i5 was read as a request she should ask about first, and nothing in our code puts that question to anyone. The number in the address had moved the reading a little. No move had been made in either. Both were asked for again, at addresses whose reading is clear.
- **Other programs ran beside it.** For four minutes of lf52 they were heavy enough to slow her down. From 16:18 to 16:52 there were two lanes of our own tests at the lowest priority, and lf52, played during most of that, was ended by its 48 minutes with 338 of at most 405 moves made in its second stage. For the last game the machine was nearly idle.

## What was checked afterwards

- **Can she see the board?** Yes. On the 12 open games, nine looks each, every square of the picture was read right in 11. In sb26 two looks fell in the middle of an animation, and four seconds later no square was wrong.
- **What does a player who presses at random reach?** About 2 stages over the 20 games, never past the first stage of any. She finished four in one game and two in another.
- **Would being told the goal help?** On the 73 puzzles by other authors she was told, before each, the idea that ends that very puzzle. She finished 102 of 343 stages. Told the ideas of the other puzzles she finished 101, and told nothing 108.
- **Would more time help?** With five times the thinking time she finished 113 of 343.

## What it can be compared with

Nothing on the official board. The board uses hidden games, which its makers say are harder than the public ones, and it leaves out players prepared for this kind of game. This one was prepared.

`results.json` has every play with its moves, the package's baseline and the score of each stage. `figures_of_the_run.py` works the scores out again from the package's own records. The games belong to their makers and are not here.
