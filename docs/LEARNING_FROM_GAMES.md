# How Aura learns a board game

<!-- reader-navigation:start -->
> For visual control, Aura connects what it sees on the screen to an object, its motion, and the effect of an action.
>
> The software needs to keep track of the same object over time while the screen and controls update at different speeds. In Pong, the ball can move between the frame the system reads and the moment its key press reaches the game.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#vision) · [Terms and examples](VARIABLES_EXPLAINED.md#vision) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#agents)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

Aura isn't told the rules of a board game. It reads the board off the screen,
watches what happens when somebody moves, and works out what each piece can do.
Then it uses that to pick a move, plays it with the mouse, and looks again.

Most of what you'll read here is about chess, because that's where we've
pushed it the furthest. The code isn't about chess. The same learner works out
checkers and a game we made up, and the same search plays all three.
[Watch a game](DEMOS_AND_RELATED_WORK.md#demo-08) ·
[How the search and the judgment work](BOARD_GAME_SEARCH.md)

## From seeing the board to making a move

The learner groups pieces by appearance and side. It records moves offered
by the game, moves it sees, captures, and relevant squares the board
withholds. Evidence can support or weaken an inferred rule. A frozen
screen or unaccepted input supplies no example of a legal or illegal move.
The engine checks the position before treating a move as accepted. When
the request names an on-screen numeric setting, the
[settings reader](../core/skills/screen_pursuit_a_setting.py) looks for a
label and checks the result after using the control. It keeps the earlier
value when idle practice changes it.

The [rule learner](../core/agency/how_the_pieces_move.py) and
[piece representation](../core/agency/pieces_by_their_kind.py) keep these
observations. The [board controller](../core/agency/playing_pieces_by_kind.py)
connects them to perception, turn timing, and action. It can begin reading the next frames while the current comparison runs.
[Source change](https://github.com/youngbryan97/aura/commit/2619d7d9f)

### Starting, resuming, and finishing

Aura can recognize a board already in play, update which side it controls
when En Croissant rotates the view, and reconcile the observed position
before acting. If a highlighted destination briefly fails to appear,
it can check again before abandoning a candidate. The visible clock,
where available, constrains those decisions. With an untimed board,
the engine uses its search and task budgets. A stopped game can keep
observations it learned before the stop. A finished game clears its resume
checkpoint, and the app remains open after a user-requested game.
[Board controller](../core/agency/playing_pieces_by_kind.py) ·
[Stop and resume test](../tests/test_a_board_session_resumes_after_a_stopped_turn.py) ·
[Completion receipt test](../tests/test_a_game_a_run_played_is_what_its_later_looks_see.py)

### Marks drawn under the pieces

A game's window draws marks under its pieces: the squares of the last
move, a glow under a piece that must be kept safe when it is attacked,
the piece picked up, and the squares it may go to. A piece's look is cut
from the empty square around it, so a mark under the piece changes its
look. At the start of a game nothing is marked, and each piece's drawing
is kept: its colours on a 48 by 48 grid, and the cells it wholly covers.
A square that shows more of a drawing's own cells than any other drawing
or a bare square shows of them is read as that piece, whatever is drawn
under it. Across 42 piece sets on two boards, pieces under these four
marks were read wrong 1,895 times in 3,712 by their looks alone, and no
times with their drawings.

When the board shows something Aura's moves don't explain, the move it made
and saw accepted is read first, and no explanation may take a piece the game
keeps safe. On December 9, 2026 the glow under Aura's attacked king was read
as another piece. Its record then had its king taken, and every move it made
after that was refused.
[Piece reader](../core/perception/pieces_by_their_look.py) ·
[Moves seen](../core/agency/how_the_pieces_move.py)

### The same kind on either colour of square

A board drawn at whole pixels draws two pieces of one kind identically on
squares of one colour. On squares of the other colour the same piece
differs at its rim, where its smoothed edge takes in the square below it.
Before 10 December 2026 each of those looks was read as a kind of its own,
so a knight would have become another kind every time it moved. Looks are
now joined where only the colour of their square, or the end of the board
they began at, tells them apart. Each side's colour is read at the level
of its pieces' brightness that parts the two ends of the board at the
start. Across the same 42 piece sets on two boards, 72 pixels to a
square, the start was read right on 16 of 84 boards before and on 73
after. On 5 of them a king and a queen differ by less than any two kinds
that stand on one colour of square, and are still read as one kind.

### A board shown at a scale that is not whole

A window scaled by a fraction puts every square at its own place among the
pixels, so no two pieces are drawn alike to the pixel. The cut between
kinds then found nothing to cut by, and a start of one kind was read as
two or three. Now each start look is also redrawn half a pixel over, eight
ways, and two looks no further apart than that redrawing moves them are
one kind. At 90 pixels a square shown at 0.8317, the start was read right
on 13 of 84 boards before and on 63 after; at 128 shown at 0.47, on 5 and
48. A start of one kind was read as one on 19 and 56 boards at 0.8317. No
board read right before is read wrong after. Two kinds that differ by less
than the redrawing are still joined.

## Looking ahead and practising

Search explores moves allowed by the rules learned so far. It can use time
budgets, stored positions, and learned estimates of how a position will turn
out. In a small enough position space it can evaluate endings within the
declared bounds. Those results depend on the rules and state the system
inferred. The engine can recheck a prepared move if those rules changed.

During idle practice, the system can rehearse a board it played before.
Candidate position estimates are compared in games, from both sides of the
same opening where the test allows it, and retained under the test's
selection rule. Aura can also reopen a checked ending when the applicable
rules and position match. A separate check reads previously stored worlds
through the current code to catch cases that fresh fixtures would miss.
[Stored ending proofs](../core/agency/retained_ending_proofs.py)

[Search](../core/agency/searching_by_kind.py) ·
[Position evaluation](../core/agency/what_a_kind_is_worth.py) ·
[Idle practice](../core/agency/practising_between_games.py) ·
[Retained-world checks](../core/runtime/what_she_learned_still_holds.py)

### Learning how to evaluate a position

During self-play, Aura can ask several judges to score the same positions.
Its records compare how well each judge's scores predict game results. Aura
can fit its own evaluator to the scores of a judge that does better. The
learned evaluator must improve the choices it produces in a separate test
before Aura keeps it. When the examiner can play, the test compares the
candidate and incumbent on matched openings.
[Judge comparison](../core/cognition/who_judges_better.py) ·
[Training and selection](../core/agency/learning_from_a_better_one_at_a_board.py)

The teacher can be anything that gives a position a score. Aura picks its
teachers by their record, and the code that does the picking only ever sees
situations, scores, and how things ended. So far two teachers have been tried,
both in chess: Stockfish, and Aura's own longer search. Both made it better.
For the December games Stockfish scored about 21 million positions ahead of
time. During a game nobody helps, and Aura's own search and judgment pick the
moves. [The numbers](BOARD_GAME_SEARCH.md#who-teaches-it)
[General learning code](../core/cognition/learning_from_a_better_one.py) ·
[Demo 08 match notes](DEMOS_AND_RELATED_WORK.md#demo-08)

### Checking an ending exactly

For supported material classes, the solver works backward from terminal
positions to prove outcomes under declared rules. It can read saved
capture dependencies, check an entry position's transient rights and
draw history, and reuse a proved outcome when the scope holds. A practice
round can pick up a newly published ending proof in a later round without
discarding the already checked curriculum.
[Retained endings](../core/agency/retained_ending_proofs.py) ·
[Practice tests](../tests/test_what_a_small_ending_comes_to.py)

The December reference-rule runs checked six-piece classes on an 8×8
board, including 2.35 billion legal placements for king and four queens
against king and 9.64 billion for king and three queens against king and
knight. Independent Syzygy samples checked both. A fresh loader verified
the reference scope, and Aura's learned desktop board could decline a
table when the learned movements differed. These offline proofs measure
ending coverage under their rules. The recording measures a played game.
[Detailed endgame results](F25_SYMBOLIC_REASONING_PLAN.md#verified-outcome-classes-and-endgame-scaling)

## What to count as evidence

A move that was offered, an input that was sent, a move that the game
accepted, and a result displayed at the end are separate events. The
[receipt reader](../tools/board_game_receipts.py) ties these back to
recorded games, the opponent, and changes between matches.

The same rule learner is tested on chess, checkers, and a made-up game. Demo
08 is a 63-move draw against Stockfish 19 at the recorded settings, one of
four draws and three losses in the games that were finished. The Pong and 2048 videos show
different game-control paths.
[Rule-learning fixtures](../tests/test_she_learns_a_game_of_pieces.py) ·
[Match settings and result](DEMOS_AND_RELATED_WORK.md#demo-08)

The ledger also records a separate 19 December game started from a set
position against Stockfish. It ended in a draw after the board player
recorded 141 accepted Aura moves and 140 opponent moves. The enclosing
task initially misclassified that result. A subsequent regression
checks that the completed game is credited to the work that played it.
[December work record](AURA_1_0_MASTER_TODO.md#original-13-item-continuation-docket) ·
[Receipt regression](../tests/test_a_game_a_run_played_is_what_its_later_looks_see.py)

A December untimed-game analysis found that checking alternate moves
could be made faster on 80 retained positions. It found no improvement
in move quality from the alternatives. An early-stop search comparison
also saved time in short offline matches while leaving a small loss of
strength possible. Longer live search still needs a paired comparison.
[Timing and search comparisons](AURA_1_0_MASTER_TODO.md#6-bryans-evaluation-fixes-f01-to-f12)

[Game practice tests](../tests/test_she_practises_between_games.py) ·
[Recorded demonstrations](DEMOS_AND_RELATED_WORK.md#recorded-demos)

## Carrying observations into action in a physics world

Rockstar describes using terrain and obstacle observations to change how a
horse moves. ARK's DevKit exposes candidate targeting separately from the
creature's response. Subnautica players describe Stalkers picking up both
salvage and camera drones. The transferable idea is to look for things by
what the body can do with them and to check the conditions again at action
time. [Rockstar's GDC talk](https://media.gdcvault.com/GDC%2B2021/making_horses_gdc2021.pdf)
· [ARK DevKit controller reference](https://hypernatrema.com/ark/devkit/reference/creature-ai)
· [Subnautica community observations](https://forums.unknownworlds.com/discussion/154137/stalker-tooth-tip-for-any-newbies)

Aura's World Forge now offers a read-only grasp scan. It tests the current
body's reach and a clear ray to each candidate. Grasp checks the geometry
again. The scan reports a surface contact point and simulation tick.
Walking also checks the upward contact normal at terrain edges, where a
ray beneath the body's center can miss the supporting face. These paths
run on the hosted simulator's realized geometry.
[Embodiment tests](../tests/test_worlds_embodied.py)
