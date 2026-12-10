# How Aura learns a board game

<!-- reader-navigation:start -->
> For visual control, Aura connects what it sees on the screen to an object, its motion, and the effect of an action.
>
> The software needs to keep track of the same object over time while the screen and controls update at different speeds. In Pong, the ball can move between the frame the system reads and the moment its key press reaches the game.
>
> [Plain-language guide](PLAIN_ENGLISH_GUIDE.md#vision) · [Terms and examples](VARIABLES_EXPLAINED.md#vision) · [Evidence and related work](DEMOS_AND_RELATED_WORK.md#agents)
> [All docs](DOCUMENTATION_INDEX.md) · [Glossary](GLOSSARY.md) · [Worked formulas](FORMULAS.md)
<!-- reader-navigation:end -->

Aura's board-game path tries to learn which moves the game allows from what
appears on the screen and what happens when a player moves. The engine
then uses those guesses to choose a move, and checks the board again.
This guide describes the code reviewed on 30 November 2026.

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
connects them to perception, turn timing, and action. As of the reviewed
revision it can begin reading the next frames while the current comparison
runs. [Source change](https://github.com/youngbryan97/aura/commit/2619d7d9f)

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

When the board shows something her moves do not explain, the move she
made and saw accepted is read first, and no explanation may take a piece
the game keeps safe. On 9 December 2026 the glow under her attacked king
was read as another piece. Her record then had her king taken, and every
move she made after that was refused.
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
selection rule. A separate check reads previously stored worlds through
the current code to catch cases that fresh fixtures would miss.

[Search](../core/agency/searching_by_kind.py) ·
[Position evaluation](../core/agency/what_a_kind_is_worth.py) ·
[Idle practice](../core/agency/practising_between_games.py) ·
[Retained-world checks](../core/runtime/what_she_learned_still_holds.py)

## What to count as evidence

A move that was offered, an input that was sent, a move that the game
accepted, and a result displayed at the end are separate events. The
[receipt reader](../tools/board_game_receipts.py) ties these back to
recorded games, the opponent, and changes between matches.

The November commits include learning and control paths for chess-like
boards and draughts. The tests cover particular rules and failure
conditions. A claim about strength against a named opponent needs a
recorded match with counts, opponent configuration, clock, and version.
The older Pong and 2048 videos show different recorded tasks.

[Game practice tests](../tests/test_she_practises_between_games.py) ·
[Recorded demonstrations](DEMOS_AND_RELATED_WORK.md#the-seven-recordings)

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
